"""Automation configuration and validation.

RESEARCH answers *what should I trade?*  A Research candidate is a SetupDefinition + RiskPolicy + Direction.

AUTOMATION answers *given a Research candidate, how should I deploy it?*  It takes one or more FIXED candidates and
exhaustively tests the deployment space around each of them:

* target R and exit management: fixed target, break-even, R trail, previous-1m-bar trail, BE -> trail, profit lock (with
  their arming thresholds, trail mode and trail distance);
* account rules: daily loss limit (DLL), one trade per session, minimum trading days.

It does NOT search the candidate's RiskPolicy, Direction or setup conditions; those are Research's.  Everything else is fixed
for a run: the base PropRuleBook, the fee profile, ONE execution-penalty profile (a robustness scenario, never a strategy
knob), the replay resolution, the Discovery / Confirmation periods and the simulator / replay / managed-exit versions.

``automation_version`` 2 is this model.  Version 1 (one setup, with Direction and RiskPolicy swept) is still READABLE from the
store; it can no longer be started.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import date, timedelta
import hashlib
import json
import math
from typing import Any, Mapping, Optional, Sequence

from src.automation.candidates import (
    DIRECTION_LABELS,
    CandidateSource,
    ResearchCandidate,
    candidate_sort_key,
    normalize_candidates,
)
from src.automation.compat import (  # noqa: F401  (re-exported for the rest of the package)
    PROP_SIMULATOR_VERSION,
    SUPPORTED_FEE_PROFILES,
    SUPPORTED_PENALTY_PROFILES,
    TRAILING_EOD,
    TRAILING_MODES,
    TRAILING_REALIZED,
    TRAILING_STATIC,
    TYPE_BUFFER,
    TYPE_FIXED,
    UNSUPPORTED_TRAILING_MODES,
    PropConfigError,
    PropRuleBook,
    RiskPolicyDefinition,
    RiskPolicyError,
)
from src.automation.errors import AutomationConfigError
from src.automation.exit_space import (  # noqa: F401
    DEFAULT_BE_ARM_RS,
    DEFAULT_LOCK_ARM_RS,
    DEFAULT_LOCK_RS,
    DEFAULT_TARGET_RS,
    DEFAULT_TRAIL_ARM_RS,
    DEFAULT_TRAIL_DISTANCE_RS,
    ExitConfig,
    ExitSearchSpace,
)
from src.replay.exit_management import MANAGED_EXIT_VERSION

AUTOMATION_SCHEMA_VERSION = 2
AUTOMATION_ENGINE_VERSION = "automation-v2"
LEGACY_ENGINE_VERSION = "automation-v1"
RUN_TYPE = "deployment_search"
RUN_TYPE_LABEL = "Deployment Search"
SIMULATION_ENGINE_VERSION = "1"

PRODUCT_SUMMARY = (
    "Automation takes a fixed Research candidate (Setup + Risk + Direction) and exhaustively tests how to deploy it: "
    "target R, exit management, break-even, trailing stops, arming thresholds, DLL, one trade per session and minimum "
    "trading days."
)

# Suggested values the planner offers (each one is a deliberate selection, never an implicit default of a run).
DEFAULT_DLLS_USD: tuple[float, ...] = (500.0, 750.0, 1000.0, 1250.0, 1500.0, 2000.0)
DEFAULT_DLL_FRACTIONS_OF_MLL: tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
DEFAULT_ONE_TRADE_PER_SESSION: tuple[bool, ...] = (False, True)
DEFAULT_MIN_TRADING_DAYS: tuple[int, ...] = (0, 1, 2, 3, 5)

DEFAULT_FEE_PROFILE = "prop_firm_standard"
DEFAULT_PENALTY_PROFILE = "moderate"
DEFAULT_RESOLUTION = "1m"
DEFAULT_EXECUTION_MODEL = "v1"
DEFAULT_DISCOVERY_END = "2019-12-31"

# Experiment-size thresholds.  They only warn: an overnight run is never blocked for being large.
LARGE_EXPERIMENT_CONFIGURATIONS = 25_000
VERY_LARGE_EXPERIMENT_CONFIGURATIONS = 100_000

NOT_PROOF_NOTICE = (
    "Sweeping many historical deployment configurations can select historical noise. "
    "The confirmation period is evaluated under frozen configuration to assess stability, "
    "not as another tuning dimension. High historical pass rates do not guarantee future performance."
)

_PRECISION = 6


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _number(value: Any, name: str, *, positive: bool = True) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise AutomationConfigError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise AutomationConfigError(
            f"{name} must be a {'positive' if positive else 'non-negative'} finite number, got {value!r}"
        )
    return number


def _int(value: Any, name: str, *, minimum: int = 0) -> int:
    try:
        number = int(value)
        if isinstance(value, float) and value != number:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise AutomationConfigError(f"{name} must be an integer, got {value!r}") from exc
    if number < minimum:
        raise AutomationConfigError(f"{name} must be at least {minimum}, got {value!r}")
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
    raise AutomationConfigError(f"{name} must be true or false, got {value!r}")


def _iso_date(value: Any, name: str, *, required: bool = False) -> Optional[date]:
    if value in (None, ""):
        if required:
            raise AutomationConfigError(f"{name} is required")
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise AutomationConfigError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


def _list(value: Any, name: str) -> list:
    if value is None or isinstance(value, (str, bytes)) or not hasattr(value, "__iter__") or isinstance(value, Mapping):
        raise AutomationConfigError(f"{name} must be a list")
    return list(value)


# ---------------------------------------------------------------------------
# Account search space (DLL, one trade per session, minimum trading days)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AccountSearchSpace:
    """The account-rule dimensions: they change the ACCOUNT simulation, never a trade's market outcome.

    ``dlls_usd`` are absolute dollar limits (``None`` is Off).  ``dll_fractions_of_mll`` are fractions of the base rulebook's
    max loss (MLL); they are resolved to exact dollars when the run is created and the dollars are what the run freezes, so a
    fraction never stays dynamic.
    """

    dlls_usd: tuple[Optional[float], ...] = (None,)
    dll_fractions_of_mll: tuple[float, ...] = ()
    one_trade_per_session: tuple[bool, ...] = (False,)
    min_trading_days: tuple[int, ...] = (0,)

    def __post_init__(self) -> None:
        for dll in self.dlls_usd:
            if dll is not None and (not math.isfinite(dll) or dll <= 0):
                raise AutomationConfigError(f"DLL values must be positive numbers or Off, got {dll!r}")
        for fraction in self.dll_fractions_of_mll:
            if not math.isfinite(fraction) or not 0 < fraction <= 1:
                raise AutomationConfigError(f"A DLL fraction of the MLL must be greater than 0 and at most 100%, got {fraction!r}")
        if not self.dlls_usd and not self.dll_fractions_of_mll:
            raise AutomationConfigError("Select at least one DLL setting (Off, a dollar amount or a fraction of the MLL)")
        if not self.one_trade_per_session:
            raise AutomationConfigError("Select at least one One Trade / Session setting")
        if not self.min_trading_days:
            raise AutomationConfigError("Select at least one Minimum Trading Days setting")
        for days in self.min_trading_days:
            if days < 0:
                raise AutomationConfigError(f"Minimum trading days cannot be negative, got {days!r}")

    def resolve_dlls(self, max_loss_usd: float) -> tuple[tuple[Optional[float], ...], list[dict[str, Any]]]:
        """(frozen DLL dollars: Off first then ascending, the fractions' resolution record)."""
        values: dict[Optional[float], None] = {}
        for dll in self.dlls_usd:
            values[None if dll is None else round(float(dll), 2)] = None
        resolution = []
        for fraction in self.dll_fractions_of_mll:
            usd = round(fraction * max_loss_usd, 2)
            resolution.append({"fraction_of_mll": fraction, "mll_usd": max_loss_usd, "usd": usd})
            values[usd] = None
        ordered = sorted(values, key=lambda x: (-1.0 if x is None else x))
        return tuple(ordered), resolution

    def to_dict(self) -> dict[str, Any]:
        return {
            "dlls_usd": [None if d is None else float(d) for d in self.dlls_usd],
            "dll_fractions_of_mll": list(self.dll_fractions_of_mll),
            "one_trade_per_session": list(self.one_trade_per_session),
            "min_trading_days": list(self.min_trading_days),
        }

    @classmethod
    def from_payload(cls, data: Any) -> "AccountSearchSpace":
        if data in (None, ""):
            return cls()
        if not isinstance(data, Mapping):
            raise AutomationConfigError("account_space must be an object")
        unknown = sorted(set(data) - {"dlls_usd", "dll_fractions_of_mll", "one_trade_per_session", "min_trading_days"})
        if unknown:
            hint = (" Direction and Risk Policy belong to the fixed Research candidate; Automation does not search them."
                    if {"directions", "risk_sweep", "risk", "target_rs"} & set(unknown) else "")
            raise AutomationConfigError(f"Unknown account_space field(s): {', '.join(unknown)}.{hint}")

        raw_dlls, raw_fractions = data.get("dlls_usd"), data.get("dll_fractions_of_mll")
        dlls: list[Optional[float]] = []
        if raw_dlls is not None or raw_fractions is None:
            for item in _list(raw_dlls if raw_dlls is not None else [None], "dlls_usd"):
                if item in (None, "", "off", "Off", "None"):
                    dlls.append(None)
                else:
                    dlls.append(round(_number(item, "DLL"), 2))
        fractions = [round(_number(v, "DLL fraction of MLL"), _PRECISION) for v in _list(raw_fractions or [], "dll_fractions_of_mll")]
        one_trade = sorted({_bool(v, "one_trade_per_session") for v in _list(
            data.get("one_trade_per_session", [False]), "one_trade_per_session")})
        days = sorted({_int(v, "min_trading_days") for v in _list(data.get("min_trading_days", [0]), "min_trading_days")})
        return cls(
            dlls_usd=tuple(sorted(set(dlls), key=lambda x: (-1.0 if x is None else x))),
            dll_fractions_of_mll=tuple(sorted(set(fractions))),
            one_trade_per_session=tuple(one_trade),
            min_trading_days=tuple(days),
        )


# ---------------------------------------------------------------------------
# Base Rulebook Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class BaseRuleBookConfig:
    """Base PropRuleBook parameters frozen across the Automation run.

    DLL and Minimum Trading Days are controlled by the account search space and override these fields per configuration.
    """

    starting_balance_usd: float = 50000.0
    profit_target_usd: float = 3000.0
    max_loss_usd: float = 2000.0
    trailing_mode: str = TRAILING_STATIC
    trailing_lock_threshold_usd: Optional[float] = None
    notes: str = ""

    def __post_init__(self) -> None:
        start = _number(self.starting_balance_usd, "starting_balance_usd")
        _number(self.profit_target_usd, "profit_target_usd")
        max_loss = _number(self.max_loss_usd, "max_loss_usd")
        if max_loss >= start:
            raise AutomationConfigError("max_loss_usd must be smaller than starting_balance_usd")
        mode = str(self.trailing_mode).strip().lower()
        if mode in UNSUPPORTED_TRAILING_MODES:
            raise AutomationConfigError(f"Unsupported trailing mode '{mode}': {UNSUPPORTED_TRAILING_MODES[mode]}")
        if mode not in TRAILING_MODES:
            raise AutomationConfigError(f"Unknown trailing mode '{mode}'. Supported: {', '.join(TRAILING_MODES)}")
        if self.trailing_lock_threshold_usd is not None:
            lock = _number(self.trailing_lock_threshold_usd, "trailing_lock_threshold_usd")
            if mode == TRAILING_STATIC:
                raise AutomationConfigError("trailing_lock_threshold_usd only applies to a trailing drawdown mode")
            if lock < start - max_loss:
                raise AutomationConfigError("trailing_lock_threshold_usd cannot be below the initial failure threshold")

    def build_rulebook(
        self,
        *,
        dll_usd: Optional[float],
        minimum_trading_days: int,
        rulebook_id: str = "automation_frozen_rulebook",
        display_name: str = "Automation Rulebook",
    ) -> PropRuleBook:
        """Construct the frozen PropRuleBook for one specific configuration."""
        return PropRuleBook(
            rulebook_id=rulebook_id,
            display_name=display_name,
            starting_balance_usd=self.starting_balance_usd,
            profit_target_usd=self.profit_target_usd,
            max_loss_usd=self.max_loss_usd,
            trailing_mode=self.trailing_mode,
            trailing_lock_threshold_usd=self.trailing_lock_threshold_usd,
            daily_loss_limit_usd=dll_usd,
            minimum_trading_days=minimum_trading_days,
            notes=self.notes,
            is_official=False,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "starting_balance_usd": self.starting_balance_usd,
            "profit_target_usd": self.profit_target_usd,
            "max_loss_usd": self.max_loss_usd,
            "trailing_mode": self.trailing_mode,
            "trailing_lock_threshold_usd": self.trailing_lock_threshold_usd,
            "notes": self.notes,
        }


# ---------------------------------------------------------------------------
# Execution and Period Configs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ExecutionConfig:
    """Fixed execution environment for the whole run.

    The penalty profile is a robustness scenario, not a strategy knob: ONE profile is fixed per run (Moderate by default),
    and fee and penalty are never swept.
    """

    fee_profile: str = DEFAULT_FEE_PROFILE
    penalty_profile: str = DEFAULT_PENALTY_PROFILE
    resolution: str = DEFAULT_RESOLUTION
    execution_model_version: str = DEFAULT_EXECUTION_MODEL
    managed_exit_version: str = MANAGED_EXIT_VERSION

    def __post_init__(self) -> None:
        try:
            from src.replay.fees import get_fee_profile
            get_fee_profile(self.fee_profile)
        except (ImportError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise AutomationConfigError(f"Invalid fee_profile '{self.fee_profile}': {exc}") from exc
            if self.fee_profile not in SUPPORTED_FEE_PROFILES:
                raise AutomationConfigError(f"Unsupported fee profile '{self.fee_profile}'")

        try:
            from src.replay.slippage import get_slippage_profile
            get_slippage_profile(self.penalty_profile)
        except (ImportError, ValueError) as exc:
            if isinstance(exc, ValueError):
                raise AutomationConfigError(f"Invalid penalty_profile '{self.penalty_profile}': {exc}") from exc
            if self.penalty_profile not in SUPPORTED_PENALTY_PROFILES:
                raise AutomationConfigError(f"Unsupported penalty profile '{self.penalty_profile}'")

        if self.resolution not in ("1m", "1s"):
            raise AutomationConfigError(f"Unsupported resolution '{self.resolution}'. Supported: 1m, 1s")
        if self.managed_exit_version != MANAGED_EXIT_VERSION:
            raise AutomationConfigError(
                f"Unsupported managed exit version '{self.managed_exit_version}'. Supported: {MANAGED_EXIT_VERSION}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fee_profile": self.fee_profile,
            "penalty_profile": self.penalty_profile,
            "resolution": self.resolution,
            "execution_model_version": self.execution_model_version,
            "managed_exit_version": self.managed_exit_version,
        }


@dataclass(frozen=True)
class PeriodsConfig:
    """Anti-overfitting periods: Discovery and Confirmation."""

    discovery_start: Optional[date] = None
    discovery_end: date = date.fromisoformat(DEFAULT_DISCOVERY_END)
    confirmation_start: Optional[date] = None
    confirmation_end: Optional[date] = None

    def __post_init__(self) -> None:
        if self.discovery_end is None:
            raise AutomationConfigError("discovery_end date is required")
        conf_start = self.confirmation_start or (self.discovery_end + timedelta(days=1))
        object.__setattr__(self, "confirmation_start", conf_start)

        if self.discovery_start and self.discovery_start > self.discovery_end:
            raise AutomationConfigError(f"discovery_start ({self.discovery_start}) cannot be after discovery_end ({self.discovery_end})")
        if self.confirmation_start <= self.discovery_end:
            raise AutomationConfigError(f"confirmation_start ({self.confirmation_start}) must be strictly after discovery_end ({self.discovery_end})")
        if self.confirmation_end and self.confirmation_end < self.confirmation_start:
            raise AutomationConfigError(f"confirmation_end ({self.confirmation_end}) cannot be before confirmation_start ({self.confirmation_start})")

    def to_dict(self) -> dict[str, Any]:
        return {
            "discovery_start": None if self.discovery_start is None else self.discovery_start.isoformat(),
            "discovery_end": self.discovery_end.isoformat(),
            "confirmation_start": self.confirmation_start.isoformat() if self.confirmation_start else None,
            "confirmation_end": None if self.confirmation_end is None else self.confirmation_end.isoformat(),
        }


# ---------------------------------------------------------------------------
# Automation Config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AutomationConfig:
    """Complete, frozen specification of an Automation run: fixed candidates x deployment search space."""

    candidates: tuple[ResearchCandidate, ...]
    exit_space: ExitSearchSpace = field(default_factory=ExitSearchSpace)
    account_space: AccountSearchSpace = field(default_factory=AccountSearchSpace)
    base_rulebook: BaseRuleBookConfig = field(default_factory=BaseRuleBookConfig)
    execution: ExecutionConfig = field(default_factory=ExecutionConfig)
    periods: PeriodsConfig = field(default_factory=PeriodsConfig)
    source: CandidateSource = field(default_factory=CandidateSource)
    # Frozen at creation: the DLL dollars (fractions of the MLL resolved against the base rulebook).
    dll_values: tuple[Optional[float], ...] = field(init=False, default=())
    dll_resolution: tuple[Mapping[str, Any], ...] = field(init=False, default=())

    def __post_init__(self) -> None:
        if not self.candidates:
            raise AutomationConfigError("At least one Research candidate is required")
        ordered = tuple(sorted(self.candidates, key=candidate_sort_key))
        keys = [c.candidate_key() for c in ordered]
        if len(set(keys)) != len(keys):
            raise AutomationConfigError(
                "Two candidates resolve to the same Setup + Risk Policy + Direction; normalise them with normalize_candidates()"
            )
        object.__setattr__(self, "candidates", ordered)
        if self.exit_space.has_managed_strategy and self.execution.resolution != "1m":
            raise AutomationConfigError(
                "Managed exits (break-even, trailing stops, profit lock) are replayed on one-minute bars only: complete "
                "sub-minute history does not exist for the whole research period."
            )
        dlls, resolution = self.account_space.resolve_dlls(self.base_rulebook.max_loss_usd)
        object.__setattr__(self, "dll_values", dlls)
        object.__setattr__(self, "dll_resolution", tuple(resolution))

    # -- sizing ----------------------------------------------------------------------------------------------------------

    @property
    def account_configuration_count(self) -> int:
        return len(self.dll_values) * len(self.account_space.one_trade_per_session) * len(self.account_space.min_trading_days)

    def size(self) -> dict[str, Any]:
        """The exact experiment size.  Combinatorics are never hidden; large runs warn but are never blocked."""
        exits = self.exit_space.expand()
        accounts = self.account_configuration_count
        n = len(self.candidates)
        per_candidate = len(exits) * accounts
        total = n * per_candidate
        groups = len({(c.setup_definition_id, c.direction) for c in self.candidates})
        managed = sum(1 for e in exits if e.exit_management.is_managed)
        breakdown = []
        for row in self.exit_space.breakdown():
            breakdown.append({**row, "configurations_total": row["configurations"] * accounts * n})
        warning = None
        if total >= VERY_LARGE_EXPERIMENT_CONFIGURATIONS:
            warning = "very_large"
        elif total >= LARGE_EXPERIMENT_CONFIGURATIONS:
            warning = "large"
        return {
            "candidate_count": n,
            "exit_configurations_per_candidate": len(exits),
            "account_configurations": accounts,
            "configurations_per_candidate": per_candidate,
            "total_configurations": total,
            "exit_breakdown": breakdown,
            "managed_exit_configurations_per_candidate": managed,
            "replay_groups": groups,
            "managed_replays": groups * managed,
            "warning": warning,
            "warning_message": {
                None: None,
                "large": f"Large experiment: {total:,} configurations. It will take a while; it can run unattended.",
                "very_large": f"Very large experiment: {total:,} configurations. Expect a long run; consider fewer candidates "
                              "or fewer values per dimension.",
            }[warning],
        }

    # -- identity --------------------------------------------------------------------------------------------------------

    def canonical(self) -> dict[str, Any]:
        """Name-free semantic configuration for deterministic hashing (identity of the run)."""
        return {
            "automation_version": AUTOMATION_SCHEMA_VERSION,
            "run_type": RUN_TYPE,
            "engine_version": AUTOMATION_ENGINE_VERSION,
            "simulation_engine_version": SIMULATION_ENGINE_VERSION,
            "prop_simulator_version": PROP_SIMULATOR_VERSION,
            "source": self.source.canonical(),
            "candidates": [c.canonical() for c in self.candidates],
            "exit_space": self.exit_space.to_dict(),
            "account_space": {
                **self.account_space.to_dict(),
                # The frozen dollars: what actually runs, with the fraction -> dollars record beside the request.
                "dlls_resolved_usd": [None if d is None else d for d in self.dll_values],
                "dll_resolution": [dict(r) for r in self.dll_resolution],
            },
            "base_rulebook": self.base_rulebook.to_dict(),
            "execution": self.execution.to_dict(),
            "periods": self.periods.to_dict(),
        }

    def run_id(self) -> str:
        """Deterministic run ID: 'AUT-' + sha256 of canonical configuration (computed once: the config is immutable)."""
        cached = self.__dict__.get("_run_id")
        if cached is None:
            digest = hashlib.sha256(_stable_json(self.canonical()).encode("utf-8")).hexdigest()[:12]
            cached = f"AUT-{digest}"
            object.__setattr__(self, "_run_id", cached)
        return cached

    def display(self) -> dict[str, Any]:
        """User-friendly display representation (canonical + sizing + the display-only candidate labels)."""
        data = self.canonical()
        data["run_id"] = self.run_id()
        data["run_type_label"] = RUN_TYPE_LABEL
        data["candidate_labels"] = [c.to_dict() for c in self.candidates]
        data["size"] = self.size()
        data["configuration_count"] = data["size"]["total_configurations"]
        data["notice"] = NOT_PROOF_NOTICE
        return data


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def parse_base_rulebook(data: Any) -> BaseRuleBookConfig:
    if data in (None, ""):
        return BaseRuleBookConfig()
    if not isinstance(data, Mapping):
        raise AutomationConfigError("base_rulebook must be an object")

    start = _number(data.get("starting_balance_usd", 50000.0), "starting_balance_usd")
    target = _number(data.get("profit_target_usd", 3000.0), "profit_target_usd")
    max_loss = _number(data.get("max_loss_usd", 2000.0), "max_loss_usd")
    mode = str(data.get("trailing_mode", TRAILING_STATIC)).strip().lower()

    lock = data.get("trailing_lock_threshold_usd")
    lock_val = None if lock in (None, "", "none") else _number(lock, "trailing_lock_threshold_usd")

    return BaseRuleBookConfig(
        starting_balance_usd=start,
        profit_target_usd=target,
        max_loss_usd=max_loss,
        trailing_mode=mode,
        trailing_lock_threshold_usd=lock_val,
        notes=str(data.get("notes") or "").strip(),
    )


def parse_execution_config(data: Any) -> ExecutionConfig:
    if data in (None, ""):
        return ExecutionConfig()
    if not isinstance(data, Mapping):
        raise AutomationConfigError("execution must be an object")
    if data.get("break_even") not in (None, False, "off"):
        raise AutomationConfigError(
            "execution.break_even is no longer a run setting: break-even is an exit strategy in exit_space")

    fee = str(data.get("fee_profile") or DEFAULT_FEE_PROFILE).strip()
    penalty = str(data.get("penalty_profile") or DEFAULT_PENALTY_PROFILE).strip()
    resolution = str(data.get("resolution") or DEFAULT_RESOLUTION).strip().lower()
    version = str(data.get("execution_model_version") or DEFAULT_EXECUTION_MODEL).strip()
    managed = str(data.get("managed_exit_version") or MANAGED_EXIT_VERSION).strip()

    return ExecutionConfig(
        fee_profile=fee,
        penalty_profile=penalty,
        resolution=resolution,
        execution_model_version=version,
        managed_exit_version=managed,
    )


def parse_periods_config(data: Any) -> PeriodsConfig:
    if data in (None, ""):
        return PeriodsConfig()
    if not isinstance(data, Mapping):
        raise AutomationConfigError("periods must be an object")

    disc_start = _iso_date(data.get("discovery_start"), "discovery_start")
    disc_end_val = data.get("discovery_end") or DEFAULT_DISCOVERY_END
    disc_end = _iso_date(disc_end_val, "discovery_end", required=True)
    conf_start = _iso_date(data.get("confirmation_start"), "confirmation_start")
    conf_end = _iso_date(data.get("confirmation_end"), "confirmation_end")

    return PeriodsConfig(
        discovery_start=disc_start,
        discovery_end=disc_end,
        confirmation_start=conf_start,
        confirmation_end=conf_end,
    )


_PAYLOAD_KEYS = {
    "candidates", "source", "exit_space", "account_space", "base_rulebook", "rulebook", "execution",
    "execution_policy", "periods", "force", "candidate_source",
}


def parse_automation_config(payload: Any) -> AutomationConfig:
    """Validate a JSON payload of FROZEN candidates into an immutable AutomationConfig.

    ``candidates`` are the fixed Research candidates (Setup + Risk Policy + Direction, with provenance), as produced by the
    candidate resolvers; Automation never searches those three.  Accidental duplicates are collapsed and recorded.
    """
    if not isinstance(payload, Mapping):
        raise AutomationConfigError("Payload must be a JSON object")
    if "search_space" in payload or "setup_definition_id" in payload:
        raise AutomationConfigError(
            "Automation no longer sweeps Direction or Risk Policy for one setup. Send the fixed Research candidates "
            "(Setup + Risk Policy + Direction) in 'candidates', and the deployment search in 'exit_space' / 'account_space'."
        )
    unknown = sorted(set(payload) - _PAYLOAD_KEYS)
    if unknown:
        raise AutomationConfigError(f"Unknown field(s): {', '.join(unknown)}")

    raw_candidates = _list(payload.get("candidates"), "candidates")
    if not raw_candidates:
        raise AutomationConfigError("At least one Research candidate is required")
    parsed = [ResearchCandidate.from_payload(item) for item in raw_candidates]
    candidates, duplicates = normalize_candidates(parsed)

    source = CandidateSource.from_payload(payload.get("source"))
    known = {d.get("candidate_key") for d in source.duplicates}
    extra = [d for d in duplicates if d["candidate_key"] not in known]
    if extra:
        source = replace(source, duplicates=tuple(list(source.duplicates) + extra))

    return AutomationConfig(
        candidates=candidates,
        exit_space=ExitSearchSpace.from_payload(payload.get("exit_space")),
        account_space=AccountSearchSpace.from_payload(payload.get("account_space")),
        base_rulebook=parse_base_rulebook(payload.get("base_rulebook", payload.get("rulebook"))),
        execution=parse_execution_config(payload.get("execution", payload.get("execution_policy"))),
        periods=parse_periods_config(payload.get("periods")),
        source=source,
    )
