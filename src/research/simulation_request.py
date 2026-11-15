"""Setup-driven simulation request model.

The user's mental model is *"for this setup, simulate it"*.  A :class:`SimulationRequest` therefore
names one saved ``SetupDefinition`` and one manually chosen configuration, built from five
deliberately separate concepts::

    SetupDefinition  -- WHEN does a market opportunity qualify?            (saved, immutable)
    TradingPolicy    -- GIVEN a qualifying opportunity, may I trade it?    (stateful: prior trades)
    ExecutionPolicy  -- HOW is the trade executed?  direction, break-even, fees, execution penalty
    RiskPolicy       -- HOW MUCH capital is risked on it?                  (saved presets)
    AccountRulebook  -- WHAT account / evaluation constraints apply?       (Prop Evaluation only)

``one trade per session`` is a TradingPolicy: whether a later signal is tradeable depends on what was
already traded, which is simulation state, so it can never be a SetupDefinition condition.  Likewise
the current MLL buffer, balance and pass/fail status are simulation state, not configuration.

Nothing here runs a simulation or reads market data.  ``parse_simulation_request`` validates a JSON
payload into this model and raises :class:`SimulationRequestError` (a ``ValueError``) with a message
fit to show a user; ``canonical()`` yields the name-free semantic form that simulation identity is
hashed from.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
import hashlib
import json
import math
from typing import Any, Mapping, Optional

import duckdb

from src.replay.exit_management import ExitManagement, ExitManagementError
from src.replay.fees import get_fee_profile
from src.replay.slippage import get_slippage_profile
from src.research.path_simulator import normalize_lens
from src.research.prop_simulator import (
    PROP_RULEBOOK_PRESETS,
    PROP_SIMULATOR_VERSION,
    PropConfigError,
    PropRuleBook,
)
from src.research.risk_policies import (
    DEFAULT_PROP_RISK_POLICY_ID,
    DEFAULT_STRATEGY_RISK_POLICY_ID,
    RiskPolicyDefinition,
    RiskPolicyError,
    TYPE_FIXED,
    require_risk_policy,
    resolve_risk_policy,
)

SIMULATION_ENGINE_VERSION = "1"

MODE_STRATEGY = "strategy"
MODE_PROP = "prop"
SIMULATION_MODES: Mapping[str, str] = {MODE_STRATEGY: "Strategy", MODE_PROP: "Prop Evaluation"}

STARTS_ALL = "all"
STARTS_SAMPLE = "sample"
SUPPORTED_RESOLUTIONS = ("1m", "1s")
DEFAULT_TARGET_R = 2.0
# Break-even triggers the managed replay stores results for (mirrors ``run_managed_results`` and the
# dashboard's break-even lens); only triggers strictly below the target apply.
BREAK_EVEN_OPTIONS = (0.5, 0.75, 1.0, 1.25, 1.5)


class SimulationRequestError(ValueError):
    """The requested configuration is invalid or unsupported (a user error, never a server fault)."""


class ReplayCoverageError(SimulationRequestError):
    """The matched opportunities have no stored replay result for the requested configuration."""

    def __init__(self, message: str, coverage: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.coverage = dict(coverage)


class NoEligibleStartsError(SimulationRequestError):
    """No 30-calendar-day window fits the requested period and available market data."""


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _finite_positive(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise SimulationRequestError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise SimulationRequestError(f"{name} must be a positive finite number, got {value!r}")
    return number


def _bool(value: Any, name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ("true", "1", "yes", "on"):
        return True
    if isinstance(value, str) and value.strip().lower() in ("false", "0", "no", "off", ""):
        return False
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    raise SimulationRequestError(f"{name} must be true or false, got {value!r}")


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TradingPolicy:
    """Stateful rules deciding whether a *matched* opportunity is tradeable.

    ``one_trade_per_session`` -- at most one trade is taken in each session (``session_date``).  The slot is
    consumed by a trade that is actually taken; an opportunity skipped for sizing (zero contracts) does
    not use it.  Off by default: the existing 30-Day Paths and Prop Evaluation have always traded every
    matched opportunity, and enabling a rule is an explicit choice, never a silent change of results.
    """

    one_trade_per_session: bool = False

    def canonical(self) -> dict[str, Any]:
        return {"one_trade_per_session": self.one_trade_per_session}

    def describe(self) -> str:
        return (
            "One trade per session (first taken trade of each session; later matches are skipped)"
            if self.one_trade_per_session else "Every matched opportunity is tradeable"
        )

    @classmethod
    def from_payload(cls, data: Any) -> "TradingPolicy":
        if data in (None, ""):
            return cls()
        if not isinstance(data, Mapping):
            raise SimulationRequestError("trading_policy must be an object")
        unknown = sorted(set(data) - {"one_trade_per_session"})
        if unknown:
            raise SimulationRequestError(f"Unknown trading policy field(s): {', '.join(unknown)}")
        return cls(one_trade_per_session=_bool(data.get("one_trade_per_session", False), "one_trade_per_session"))


@dataclass(frozen=True)
class ExecutionPolicy:
    """How a taken trade is executed.  Names are canonical profile names, never aliases.

    ``exit_management`` is the general stop management (break-even, trailing stops, profit lock); ``None`` is the plain
    fixed target.  It is the same :class:`ExitManagement` Automation carries in every deployment configuration, so a result
    loaded from Automation is exactly this policy.  It is exclusive with the legacy ``break_even_trigger_r`` lens (a
    Strategy-mode view of stored break-even results) and applies to Prop Evaluation.
    """

    direction: str = "original"
    break_even_trigger_r: float | None = None
    fee_profile: str = "prop_firm_standard"
    penalty_profile: str = "moderate"
    exit_management: Optional[ExitManagement] = None

    @property
    def managed_exit(self) -> Optional[ExitManagement]:
        """The managed exit, or ``None`` for the plain fixed target (a fixed target is not 'managed')."""
        return self.exit_management if self.exit_management is not None and self.exit_management.is_managed else None

    def canonical(self) -> dict[str, Any]:
        out = {
            "direction": self.direction, "break_even_trigger_r": self.break_even_trigger_r,
            "fee_profile": self.fee_profile, "penalty_profile": self.penalty_profile,
        }
        # Only a managed exit enters the identity, so every existing simulation keeps its identity.
        if self.managed_exit is not None:
            out["exit_management"] = self.managed_exit.canonical()
        return out

    @classmethod
    def from_payload(cls, data: Any) -> "ExecutionPolicy":
        data = {} if data in (None, "") else data
        if not isinstance(data, Mapping):
            raise SimulationRequestError("execution_policy must be an object")
        unknown = sorted(set(data) - {"direction", "break_even_trigger_r", "fee_profile", "penalty_profile", "exit_management"})
        if unknown:
            raise SimulationRequestError(f"Unknown execution policy field(s): {', '.join(unknown)}")
        try:
            direction, be = normalize_lens(data.get("direction") or "original", data.get("break_even_trigger_r"))
        except ValueError as exc:
            raise SimulationRequestError(str(exc)) from exc
        if be is not None and (not math.isfinite(be) or be <= 0):
            raise SimulationRequestError("break_even_trigger_r must be a positive number or off")
        try:
            exit_management = ExitManagement.from_payload(data.get("exit_management"))
        except ExitManagementError as exc:
            raise SimulationRequestError(str(exc)) from exc
        if exit_management.is_managed and be is not None:
            raise SimulationRequestError("Give either break_even_trigger_r or exit_management, not both")
        try:
            fee = get_fee_profile(str(data.get("fee_profile") or "prop_firm_standard")).name
            penalty = get_slippage_profile(str(data.get("penalty_profile") or "moderate")).name
        except ValueError as exc:
            raise SimulationRequestError(str(exc)) from exc
        return cls(direction, be, fee, penalty, exit_management if exit_management.is_managed else None)


@dataclass(frozen=True)
class ReplayPolicy:
    """Which stored replay results the simulation reads (nothing is re-replayed)."""

    target_r: float = DEFAULT_TARGET_R
    execution_model_version: str = "v1"
    resolution: str = "1m"

    def canonical(self) -> dict[str, Any]:
        return {"target_r": self.target_r, "execution_model_version": self.execution_model_version,
                "resolution": self.resolution}

    @classmethod
    def from_payload(cls, data: Any) -> "ReplayPolicy":
        data = {} if data in (None, "") else data
        if not isinstance(data, Mapping):
            raise SimulationRequestError("replay_policy must be an object")
        unknown = sorted(set(data) - {"target_r", "execution_model_version", "resolution"})
        if unknown:
            raise SimulationRequestError(f"Unknown replay policy field(s): {', '.join(unknown)}")
        resolution = str(data.get("resolution") or "1m").strip().lower()
        if resolution not in SUPPORTED_RESOLUTIONS:
            raise SimulationRequestError(f"resolution must be one of {', '.join(SUPPORTED_RESOLUTIONS)}, got {resolution!r}")
        version = str(data.get("execution_model_version") or "v1").strip()
        return cls(_finite_positive(data.get("target_r", DEFAULT_TARGET_R), "target_r"), version, resolution)


@dataclass(frozen=True)
class PeriodSpec:
    """Requested session-date bounds.  ``None`` bounds mean *the full available period*."""

    start: date | None = None
    end: date | None = None

    @property
    def mode(self) -> str:
        return "full" if self.start is None and self.end is None else "custom"

    @classmethod
    def from_payload(cls, data: Any) -> "PeriodSpec":
        if data in (None, "", "full"):
            return cls()
        if isinstance(data, str):
            # URL form: "YYYY-MM-DD..YYYY-MM-DD" with either side optional.
            if ".." not in data:
                raise SimulationRequestError(f"period must be 'full' or 'START..END', got {data!r}")
            start, _, end = data.partition("..")
            data = {"start": start, "end": end}
        if not isinstance(data, Mapping):
            raise SimulationRequestError("period must be 'full' or an object with start/end")

        def parse(value: Any, name: str) -> date | None:
            if value in (None, ""):
                return None
            try:
                return date.fromisoformat(str(value).strip()[:10])
            except ValueError as exc:
                raise SimulationRequestError(f"period {name} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc

        start, end = parse(data.get("start"), "start"), parse(data.get("end"), "end")
        if start and end and start > end:
            raise SimulationRequestError(f"period start {start} is after period end {end}")
        return cls(start, end)


@dataclass(frozen=True)
class StartsSpec:
    """Which historical 30-day start dates to run.  The default -- and the only default -- is ALL."""

    requested: int | None = None  # None == all eligible starts

    @property
    def mode(self) -> str:
        return STARTS_ALL if self.requested is None else STARTS_SAMPLE

    @classmethod
    def from_payload(cls, mode: Any, count: Any) -> "StartsSpec":
        label = str(STARTS_ALL if mode in (None, "") else mode).strip().lower()
        if label == STARTS_ALL:
            if count not in (None, ""):
                raise SimulationRequestError("starts_count is only valid with starts_mode 'sample'")
            return cls(None)
        if label != STARTS_SAMPLE:
            raise SimulationRequestError(f"starts_mode must be 'all' or 'sample', got {mode!r}")
        try:
            n = int(count)
        except (TypeError, ValueError) as exc:
            raise SimulationRequestError(f"starts_count must be a positive integer, got {count!r}") from exc
        if n <= 0:
            raise SimulationRequestError(f"starts_count must be a positive integer, got {count!r}")
        return cls(n)


# ---------------------------------------------------------------------------
# Request
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SimulationRequest:
    setup_definition_id: str
    mode: str
    period: PeriodSpec
    starts: StartsSpec
    trading_policy: TradingPolicy
    execution_policy: ExecutionPolicy
    replay_policy: ReplayPolicy
    risk_policy: RiskPolicyDefinition
    rulebook: PropRuleBook | None = None
    compare_accounts: bool = False
    detail_start_date: date | None = None
    include_paths: bool = True

    @property
    def mode_label(self) -> str:
        return SIMULATION_MODES[self.mode]

    def canonical(self) -> dict[str, Any]:
        """Name-free semantic configuration (human names and risk-policy IDs are not identity)."""

        rulebook = None
        if self.rulebook is not None:
            full = self.rulebook.to_dict()
            full.pop("display_name", None)
            full.pop("notes", None)
            full.pop("rulebook_id", None)
            full.pop("is_official", None)
            rulebook = full
        canonical = {
            "engine_version": SIMULATION_ENGINE_VERSION,
            "setup_definition_id": self.setup_definition_id,
            "mode": self.mode,
            "starts": {"mode": self.starts.mode, "requested": self.starts.requested},
            "trading_policy": self.trading_policy.canonical(),
            "execution_policy": self.execution_policy.canonical(),
            "replay_policy": self.replay_policy.canonical(),
            "risk_policy": self.risk_policy.semantic(),
            "rulebook": rulebook,
            "compare_accounts": self.compare_accounts if self.mode == MODE_PROP else False,
        }
        if self.mode == MODE_PROP:
            # The account rules (for example how a daily loss limit behaves) are part of what a Prop simulation
            # means; a Strategy simulation does not depend on them, so its identity is left untouched.
            canonical["prop_simulator_version"] = PROP_SIMULATOR_VERSION
        return canonical


def simulation_identity(request: SimulationRequest, resolved_period: tuple[date, date]) -> str:
    """``SIM-`` + hash of the canonical configuration and the *resolved* period.

    The resolved bounds (not the requested ones) are hashed so that "full available period" is a
    different simulation after market data is extended.  Detail views, path inspection and display
    options are not part of identity: they do not change the simulated outcome.
    """

    payload = {**request.canonical(), "period": [resolved_period[0].isoformat(), resolved_period[1].isoformat()]}
    return "SIM-" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:16]


def resolve_rulebook(data: Any) -> PropRuleBook:
    """A preset ID or a complete/overridden rulebook mapping -> :class:`PropRuleBook`."""

    if data in (None, ""):
        return PROP_RULEBOOK_PRESETS["custom_50k"]
    try:
        if isinstance(data, str):
            key = data.strip().lower()
            if key not in PROP_RULEBOOK_PRESETS:
                raise SimulationRequestError(
                    f"Unknown rulebook '{data}'. Presets: {', '.join(PROP_RULEBOOK_PRESETS)} (or send a full rulebook object)."
                )
            return PROP_RULEBOOK_PRESETS[key]
        if isinstance(data, Mapping):
            return PropRuleBook.from_mapping(data)
    except PropConfigError as exc:
        raise SimulationRequestError(str(exc)) from exc
    raise SimulationRequestError("rulebook must be a preset ID or an object")


_PAYLOAD_KEYS = {
    "setup_definition_id", "mode", "period", "starts_mode", "starts_count", "trading_policy",
    "execution_policy", "replay_policy", "risk_policy", "rulebook", "compare_accounts",
    "detail_start_date", "include_paths",
}


def parse_simulation_request(payload: Any, con: duckdb.DuckDBPyConnection) -> SimulationRequest:
    """Validate a JSON payload into a :class:`SimulationRequest`.

    Unspecified ``starts_mode`` means ALL eligible starts -- the backend default does not depend on
    the frontend.  ``con`` is only used to resolve a saved risk policy by ID.
    """

    if not isinstance(payload, Mapping):
        raise SimulationRequestError("Request body must be a JSON object")
    unknown = sorted(set(payload) - _PAYLOAD_KEYS)
    if unknown:
        raise SimulationRequestError(f"Unknown field(s): {', '.join(unknown)}")
    setup_id = str(payload.get("setup_definition_id") or "").strip()
    if not setup_id:
        raise SimulationRequestError("setup_definition_id is required")
    mode = str(payload.get("mode") or MODE_STRATEGY).strip().lower()
    if mode not in SIMULATION_MODES:
        raise SimulationRequestError(f"Unsupported simulation mode '{payload.get('mode')}'. Supported: strategy, prop")

    execution = ExecutionPolicy.from_payload(payload.get("execution_policy"))
    replay = ReplayPolicy.from_payload(payload.get("replay_policy"))
    if execution.break_even_trigger_r is not None and execution.break_even_trigger_r >= replay.target_r:
        raise SimulationRequestError(
            f"break_even_trigger_r {execution.break_even_trigger_r:g} must be strictly below target_r {replay.target_r:g}"
        )
    managed = execution.managed_exit
    if managed is not None:
        if mode != MODE_PROP:
            raise SimulationRequestError(
                f"Exit management '{managed.label()}' runs in Prop Evaluation mode; Strategy mode supports the fixed "
                "target and the stored break-even lens only."
            )
        if replay.resolution != "1m":
            raise SimulationRequestError(
                "Managed exits are replayed on one-minute bars only: complete sub-minute history does not exist for the "
                "whole research period."
            )
        try:
            managed.validate_against_target(replay.target_r)
        except ExitManagementError as exc:
            raise SimulationRequestError(str(exc)) from exc

    raw_risk = payload.get("risk_policy")
    default_id = DEFAULT_STRATEGY_RISK_POLICY_ID if mode == MODE_STRATEGY else DEFAULT_PROP_RISK_POLICY_ID
    try:
        risk = require_risk_policy(con, default_id) if raw_risk in (None, "") else resolve_risk_policy(con, raw_risk)
    except RiskPolicyError as exc:
        raise SimulationRequestError(f"Invalid risk policy: {exc}") from exc
    if mode == MODE_STRATEGY and risk.type != TYPE_FIXED:
        raise SimulationRequestError(
            f"{risk.type_label} sizes risk from the remaining account buffer, so it needs an account rulebook. "
            "Strategy mode sizes net-R with a Fixed Dollar policy; use Prop Evaluation for buffer-based risk."
        )

    rulebook = None
    if mode == MODE_PROP:
        rulebook = resolve_rulebook(payload.get("rulebook"))

    detail = payload.get("detail_start_date")
    if detail in (None, ""):
        detail_date = None
    else:
        try:
            detail_date = date.fromisoformat(str(detail)[:10])
        except ValueError as exc:
            raise SimulationRequestError(f"detail_start_date must be an ISO date, got {detail!r}") from exc

    return SimulationRequest(
        setup_definition_id=setup_id,
        mode=mode,
        period=PeriodSpec.from_payload(payload.get("period")),
        starts=StartsSpec.from_payload(payload.get("starts_mode"), payload.get("starts_count")),
        trading_policy=TradingPolicy.from_payload(payload.get("trading_policy")),
        execution_policy=execution,
        replay_policy=replay,
        risk_policy=risk,
        rulebook=rulebook,
        compare_accounts=_bool(payload.get("compare_accounts", False), "compare_accounts"),
        detail_start_date=detail_date,
        include_paths=_bool(payload.get("include_paths", True), "include_paths"),
    )
