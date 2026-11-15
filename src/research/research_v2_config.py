"""Research V2 run configuration: everything that is chosen once, frozen, and recorded with the run.

A Research V2 run searches three things jointly under ONE fixed simulation configuration:

    SetupDefinition   which opportunities qualify          (registry predicates, 0-3 on top of the origin gates)
    RiskPolicy        how much is risked                    (a finite, explicit grid of canonical policies)
    Direction         Original or Reverse                   (not a setup predicate)

Everything else -- rulebook (incl. DLL), target R, break-even, fees, execution penalty, the trading policy,
the discovery / confirmation periods, the minimum support, the search depth, the screening sample, the
predicate registry, the risk grid, the direction modes and the simulator versions -- is run metadata.  It is not
searched, and once a run starts it never changes.

Nothing here reads the database.  Risk policies are compiled through the existing ``RiskPolicyDefinition``
(its validation, its identity); this module has no sizing formula.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
import hashlib
import json
import math
from typing import Any, Mapping, Sequence

from src.replay.fees import get_fee_profile
from src.replay.slippage import get_slippage_profile
from src.research import research_v2_predicates as registry
from src.research.prop_simulator import PROP_SIMULATOR_VERSION, PropRuleBook
from src.research.risk_policies import (
    TYPE_BUFFER,
    TYPE_FIXED,
    RiskPolicyDefinition,
    RiskPolicyError,
)
from src.research.setup_definitions import OPPORTUNITY_UNIVERSE_ID, OPPORTUNITY_UNIVERSE_DISPLAY
from src.research.simulation_request import SIMULATION_ENGINE_VERSION, SimulationRequestError, resolve_rulebook

# Bump whenever search, screening, retention, evaluation, freeze or identity logic changes.
ENGINE_VERSION = "research-v2-1"
RUN_TYPE = "prop_setup_risk_search"
RUN_TYPE_LABEL = "Prop Setup + Risk Search"

DIRECTIONS = ("original", "reverse")
DIRECTION_LABELS = {"original": "Original", "reverse": "Reverse"}

# Discovery / confirmation: the standing convention of the repository (whole calendar years).
DEFAULT_DISCOVERY_END = "2019-12-31"
DEFAULT_MIN_SUPPORT = 250                       # opportunities in DISCOVERY; a screening criterion, not statistical proof
DEFAULT_TARGET_R = 2.0
DEFAULT_SCREENING_STARTS = 100
SCREENING_STARTS_MIN = 20

# The default risk grid: finite, explicit and editable before the run starts.
DEFAULT_FIXED_RISK_USD: tuple[float, ...] = (100.0, 200.0, 300.0, 400.0, 500.0)
DEFAULT_BUFFER_DIVISORS: tuple[float, ...] = (2.0, 3.0, 4.0, 5.0, 6.0)
DEFAULT_BUFFER_FLOORS_USD: tuple[float, ...] = (100.0, 200.0, 300.0, 400.0)
MAX_RISK_POLICIES = 200                          # a runaway grid must not start millions of simulations
MAX_SETUP_RISK_DIRECTION_PAIRS = 400_000

# Screening retention: broad Pareto retention, not a raw pass-rate cut (see ``research_v2_engine.retain``).
DEFAULT_RETENTION_Z = 2.0
DEFAULT_MAX_SURVIVORS = 1000

NOT_PROOF_NOTICE = (
    "Exploratory historical research. This search tests many setup, risk and direction combinations, so the best-looking "
    "rows partly reflect selection from many tries. The confirmation period has been inspected within this project and is "
    "not a pristine untouched test set. A high rank is not proof of an edge."
)


class ResearchV2ConfigError(ValueError):
    """The requested Research V2 run configuration is invalid or unsupported."""


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _number(value: Any, name: str, *, positive: bool = True) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ResearchV2ConfigError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or (number <= 0 if positive else number < 0):
        raise ResearchV2ConfigError(f"{name} must be a {'positive' if positive else 'non-negative'} finite number, got {value!r}")
    return number


def _int(value: Any, name: str, *, minimum: int, maximum: int | None = None) -> int:
    try:
        number = int(value)
        if isinstance(value, float) and value != number:
            raise ValueError
    except (TypeError, ValueError) as exc:
        raise ResearchV2ConfigError(f"{name} must be a whole number, got {value!r}") from exc
    if number < minimum or (maximum is not None and number > maximum):
        bound = f"at least {minimum}" if maximum is None else f"between {minimum} and {maximum}"
        raise ResearchV2ConfigError(f"{name} must be {bound}, got {value!r}")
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
    raise ResearchV2ConfigError(f"{name} must be true or false, got {value!r}")


def _iso_date(value: Any, name: str, *, required: bool = False) -> date | None:
    if value in (None, ""):
        if required:
            raise ResearchV2ConfigError(f"{name} is required")
        return None
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise ResearchV2ConfigError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


# ---------------------------------------------------------------------------
# Risk grid
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RiskGrid:
    """The exact, finite set of risk policies a run searches (frozen at start; never densified)."""

    fixed_usd: tuple[float, ...]
    divisors: tuple[float, ...]
    floors_usd: tuple[float, ...]

    def specs(self) -> list[tuple[str, dict[str, float]]]:
        specs: list[tuple[str, dict[str, float]]] = [(TYPE_FIXED, {"risk_usd": value}) for value in self.fixed_usd]
        specs += [(TYPE_BUFFER, {"divisor": divisor, "floor_usd": floor}) for divisor in self.divisors for floor in self.floors_usd]
        return specs

    def policies(self) -> tuple[RiskPolicyDefinition, ...]:
        """Canonical risk policies, in grid order.  Semantically identical policies (``3`` vs ``3.0``) collapse to one."""
        seen: dict[str, RiskPolicyDefinition] = {}
        for policy_type, parameters in self.specs():
            try:
                definition = RiskPolicyDefinition.build(
                    name=_policy_name(policy_type, parameters), type=policy_type, parameters=parameters,
                    provenance={"kind": "research_v2_grid"},
                )
            except RiskPolicyError as exc:
                raise ResearchV2ConfigError(f"Invalid risk policy {policy_type} {parameters}: {exc}") from exc
            seen.setdefault(definition.id, definition)
        return tuple(seen.values())

    def to_dict(self) -> dict[str, Any]:
        return {"fixed_usd": list(self.fixed_usd), "buffer": {"divisors": list(self.divisors), "floors_usd": list(self.floors_usd)}}


def _policy_name(policy_type: str, parameters: Mapping[str, float]) -> str:
    if policy_type == TYPE_FIXED:
        return f"Fixed ${parameters['risk_usd']:g}"
    return f"Buffer / {parameters['divisor']:g} · ${parameters['floor_usd']:g} floor"


def _unique_sorted(values: Sequence[float]) -> tuple[float, ...]:
    return tuple(sorted(set(float(v) for v in values)))


def parse_risk_grid(data: Any) -> RiskGrid:
    """``{"fixed": [..], "buffer": {"divisors": [..], "floors": [..]}}``; omitted -> the default grid."""
    if data in (None, ""):
        grid = RiskGrid(DEFAULT_FIXED_RISK_USD, DEFAULT_BUFFER_DIVISORS, DEFAULT_BUFFER_FLOORS_USD)
    else:
        if not isinstance(data, Mapping):
            raise ResearchV2ConfigError("risk must be an object with 'fixed' and 'buffer'")
        unknown = sorted(set(data) - {"fixed", "buffer"})
        if unknown:
            raise ResearchV2ConfigError(f"Unknown risk field(s): {', '.join(unknown)}")
        buffer = data.get("buffer", {}) or {}
        if not isinstance(buffer, Mapping) or sorted(set(buffer) - {"divisors", "floors"}):
            raise ResearchV2ConfigError("risk.buffer must be an object with 'divisors' and 'floors'")
        fixed = [_number(v, "fixed risk") for v in (data.get("fixed") or [])]
        divisors = [_number(v, "divisor") for v in (buffer.get("divisors") or [])]
        floors = [_number(v, "floor", positive=False) for v in (buffer.get("floors") or [])]
        if bool(divisors) != bool(floors):
            raise ResearchV2ConfigError("Buffer risk needs at least one divisor AND at least one floor (or neither)")
        grid = RiskGrid(_unique_sorted(fixed), _unique_sorted(divisors), _unique_sorted(floors))
    policies = grid.policies()
    if not policies:
        raise ResearchV2ConfigError("Select at least one risk policy to search")
    if len(policies) > MAX_RISK_POLICIES:
        raise ResearchV2ConfigError(f"The risk grid has {len(policies)} policies; the limit is {MAX_RISK_POLICIES}")
    return grid


# ---------------------------------------------------------------------------
# Run configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ResearchV2Config:
    target_r: float = DEFAULT_TARGET_R
    families: tuple[str, ...] = tuple(family.id for family in registry.FAMILIES)
    max_depth: int = registry.MAX_SEARCH_DEPTH
    min_support: int = DEFAULT_MIN_SUPPORT
    directions: tuple[str, ...] = DIRECTIONS
    risk_grid: RiskGrid = field(default_factory=lambda: RiskGrid(DEFAULT_FIXED_RISK_USD, DEFAULT_BUFFER_DIVISORS, DEFAULT_BUFFER_FLOORS_USD))
    rulebook: PropRuleBook = field(default_factory=lambda: resolve_rulebook(None))
    one_trade_per_session: bool = False
    fee_profile: str = "prop_firm_standard"
    penalty_profile: str = "moderate"
    discovery_start: date | None = None
    discovery_end: date = date.fromisoformat(DEFAULT_DISCOVERY_END)
    confirmation_end: date | None = None
    screening_starts: int = DEFAULT_SCREENING_STARTS
    retention_z: float = DEFAULT_RETENTION_Z
    max_survivors: int = DEFAULT_MAX_SURVIVORS
    execution_model_version: str = "v1"
    resolution: str = "1m"
    workers: int = 1                      # parallelism only: never part of the run's identity

    # ---- derived -------------------------------------------------------------------------------------------------

    @property
    def confirmation_start(self) -> date:
        return self.discovery_end + timedelta(days=1)

    @property
    def break_even(self) -> None:
        return None                       # not searched, not supported by Prop in this version

    def policies(self) -> tuple[RiskPolicyDefinition, ...]:
        return self.risk_grid.policies()

    def predicate_ids(self) -> list[str]:
        return [d.id for d in registry.predicates() if d.family in self.families]

    def canonical(self) -> dict[str, Any]:
        """Name-free semantic configuration: what the run id is hashed from and what the run records."""
        rulebook = self.rulebook.to_dict()
        for key in ("display_name", "notes", "rulebook_id", "is_official"):
            rulebook.pop(key, None)
        return {
            "run_type": RUN_TYPE,
            "engine_version": ENGINE_VERSION,
            "registry_version": registry.REGISTRY_VERSION,
            "simulation_engine_version": SIMULATION_ENGINE_VERSION,
            "prop_simulator_version": PROP_SIMULATOR_VERSION,
            "opportunity_universe": OPPORTUNITY_UNIVERSE_ID,
            "target_r": self.target_r,
            "break_even": None,
            "families": [family for family in (f.id for f in registry.FAMILIES) if family in self.families],
            "predicate_ids": self.predicate_ids(),
            "max_depth": self.max_depth,
            "min_support": self.min_support,
            "directions": [d for d in DIRECTIONS if d in self.directions],
            "risk_grid": self.risk_grid.to_dict(),
            "risk_policy_ids": [policy.id for policy in self.policies()],
            "rulebook": rulebook,
            "trading_policy": {"one_trade_per_session": self.one_trade_per_session},
            "fee_profile": self.fee_profile,
            "penalty_profile": self.penalty_profile,
            "periods": {
                "discovery_start": None if self.discovery_start is None else self.discovery_start.isoformat(),
                "discovery_end": self.discovery_end.isoformat(),
                "confirmation_start": self.confirmation_start.isoformat(),
                "confirmation_end": None if self.confirmation_end is None else self.confirmation_end.isoformat(),
            },
            "screening": {"starts": self.screening_starts, "sampling": "evenly_spaced_eligible_discovery_starts"},
            "retention": {"rule": "epsilon_pareto_pass_fail", "z": self.retention_z, "max_survivors": self.max_survivors},
            "replay": {"execution_model_version": self.execution_model_version, "resolution": self.resolution},
        }

    def display(self) -> dict[str, Any]:
        """Canonical configuration plus human labels (for the run page)."""
        data = self.canonical()
        data["opportunity_universe_label"] = OPPORTUNITY_UNIVERSE_DISPLAY
        data["rulebook_display_name"] = self.rulebook.display_name
        data["direction_labels"] = [DIRECTION_LABELS[d] for d in data["directions"]]
        data["risk_policies"] = [{"id": p.id, "label": p.describe(), "type": p.type, "parameters": dict(p.parameters)} for p in self.policies()]
        return data

    def run_id(self, data_fingerprint: Mapping[str, Any] | None = None) -> str:
        """``RV2-`` + hash of the canonical configuration (and the data span it ran over)."""
        payload = {"config": self.canonical(), "data": dict(data_fingerprint or {})}
        return "RV2-" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:12]


def estimated_pair_count(config: ResearchV2Config, setups: int) -> int:
    return setups * len(config.policies()) * len(config.directions)


def parse_config(payload: Any) -> ResearchV2Config:
    """Validate a JSON payload into a :class:`ResearchV2Config` (raises :class:`ResearchV2ConfigError`)."""
    payload = {} if payload in (None, "") else payload
    if not isinstance(payload, Mapping):
        raise ResearchV2ConfigError("Request body must be a JSON object")
    allowed = {
        "opportunity_universe", "target_r", "families", "max_depth", "min_support", "directions", "risk", "rulebook",
        "one_trade_per_session", "break_even", "break_even_trigger_r", "fee_profile", "penalty_profile", "discovery_start",
        "discovery_end", "confirmation_end", "screening_starts", "max_survivors", "retention_z", "workers", "force",
        "execution_model_version", "resolution", "name",
    }
    unknown = sorted(set(payload) - allowed)
    if unknown:
        raise ResearchV2ConfigError(f"Unknown field(s): {', '.join(unknown)}")

    universe = payload.get("opportunity_universe") or OPPORTUNITY_UNIVERSE_ID
    if universe != OPPORTUNITY_UNIVERSE_ID:
        raise ResearchV2ConfigError(
            f"Opportunity universe '{universe}' is unavailable. Research searches only '{OPPORTUNITY_UNIVERSE_ID}'."
        )
    for key in ("break_even", "break_even_trigger_r"):
        if payload.get(key) not in (None, "", "off", "none", "null", False):
            raise ResearchV2ConfigError(
                "Break-even is not searched or supported in Research V2 v1 (Prop has no break-even dollar outcomes); it is Off."
            )

    families = payload.get("families")
    if families in (None, ""):
        chosen = tuple(family.id for family in registry.FAMILIES)
    else:
        if isinstance(families, str) or not isinstance(families, Sequence):
            raise ResearchV2ConfigError("families must be a list of family ids")
        unknown_families = sorted(set(families) - set(registry.FAMILY_BY_ID))
        if unknown_families:
            raise ResearchV2ConfigError(f"Unknown predicate family(ies): {', '.join(map(str, unknown_families))}")
        chosen = tuple(family.id for family in registry.FAMILIES if family.id in set(families))

    directions_raw = payload.get("directions", list(DIRECTIONS))
    if isinstance(directions_raw, str) or not isinstance(directions_raw, Sequence) or not directions_raw:
        raise ResearchV2ConfigError("Select at least one direction (original, reverse)")
    bad = sorted(set(map(str, directions_raw)) - set(DIRECTIONS))
    if bad:
        raise ResearchV2ConfigError(f"Unknown direction(s): {', '.join(bad)}. Choose from: original, reverse")
    directions = tuple(d for d in DIRECTIONS if d in set(directions_raw))

    try:
        rulebook = resolve_rulebook(payload.get("rulebook"))
    except SimulationRequestError as exc:
        raise ResearchV2ConfigError(str(exc)) from exc
    try:
        fee = get_fee_profile(str(payload.get("fee_profile") or "prop_firm_standard")).name
        penalty = get_slippage_profile(str(payload.get("penalty_profile") or "moderate")).name
    except ValueError as exc:
        raise ResearchV2ConfigError(str(exc)) from exc

    discovery_end = _iso_date(payload.get("discovery_end", DEFAULT_DISCOVERY_END), "discovery_end", required=True)
    discovery_start = _iso_date(payload.get("discovery_start"), "discovery_start")
    confirmation_end = _iso_date(payload.get("confirmation_end"), "confirmation_end")
    if discovery_start is not None and discovery_start > discovery_end:
        raise ResearchV2ConfigError(f"discovery_start {discovery_start} is after discovery_end {discovery_end}")
    if confirmation_end is not None and confirmation_end <= discovery_end:
        raise ResearchV2ConfigError(f"confirmation_end {confirmation_end} must be after discovery_end {discovery_end}")

    target_r = _number(payload.get("target_r", DEFAULT_TARGET_R), "target_r")
    return ResearchV2Config(
        target_r=target_r,
        families=chosen,
        max_depth=_int(payload.get("max_depth", registry.MAX_SEARCH_DEPTH), "max_depth", minimum=0, maximum=registry.MAX_SEARCH_DEPTH),
        min_support=_int(payload.get("min_support", DEFAULT_MIN_SUPPORT), "min_support", minimum=1),
        directions=directions,
        risk_grid=parse_risk_grid(payload.get("risk")),
        rulebook=rulebook,
        one_trade_per_session=_bool(payload.get("one_trade_per_session", False), "one_trade_per_session"),
        fee_profile=fee,
        penalty_profile=penalty,
        discovery_start=discovery_start,
        discovery_end=discovery_end,
        confirmation_end=confirmation_end,
        screening_starts=_int(payload.get("screening_starts", DEFAULT_SCREENING_STARTS), "screening_starts", minimum=SCREENING_STARTS_MIN),
        retention_z=_number(payload.get("retention_z", DEFAULT_RETENTION_Z), "retention_z", positive=False),
        max_survivors=_int(payload.get("max_survivors", DEFAULT_MAX_SURVIVORS), "max_survivors", minimum=1),
        execution_model_version=str(payload.get("execution_model_version") or "v1").strip(),
        resolution=str(payload.get("resolution") or "1m").strip().lower(),
        workers=_int(payload.get("workers", 1), "workers", minimum=1, maximum=64),
    )
