"""The exit-management search space: how Automation may MANAGE a fixed Research candidate's trades.

Automation takes a fixed Research candidate (SetupDefinition + RiskPolicy + Direction) and tests how to deploy it.  Its
deployment dimensions that touch the trade itself are the hard target and the stop management (break-even, trailing stops,
arming thresholds, trail distance, profit lock).  This module expands the selected values into the exact, valid, deterministic
list of configurations -- a CONDITIONAL grid, never a blind Cartesian product:

* a strategy contributes only its own parameters (a fixed target has no arm point, a previous-bar trail has no distance);
* every arm point must lie strictly below the hard target it is paired with (otherwise it could never arm first);
* BE -> Trail needs ``trail_arm >= be_arm``; a profit lock needs ``lock < arm``.

Combinations that violate a rule are not configurations: they are excluded and COUNTED (``excluded``), so the planner can
state exactly how many were skipped and why, while the configuration count it shows is the number that will really run.
The expansion order and every value are deterministic.  No trade-management maths lives here: each configuration is an
:class:`~src.replay.exit_management.ExitManagement` for the shared replay layer to interpret.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math
from typing import Any, Iterable, Mapping, Optional, Sequence

from src.automation.errors import AutomationConfigError
from src.replay.exit_management import (
    STRATEGY_BE_THEN_TRAIL,
    STRATEGY_BREAK_EVEN,
    STRATEGY_FIXED_TARGET,
    STRATEGY_LABELS,
    STRATEGY_ORDER,
    STRATEGY_PREV_BAR_TRAIL,
    STRATEGY_PROFIT_LOCK,
    STRATEGY_R_TRAIL,
    TRAIL_MODES,
    TRAIL_PREV_BAR,
    TRAIL_R_DISTANCE,
    ExitManagement,
    ExitManagementError,
)

DEFAULT_TARGET_RS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0)
DEFAULT_BE_ARM_RS = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5)
DEFAULT_TRAIL_ARM_RS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
DEFAULT_TRAIL_DISTANCE_RS = (0.25, 0.5, 0.75, 1.0, 1.5)
DEFAULT_LOCK_ARM_RS = (1.0, 1.5, 2.0, 2.5, 3.0)
DEFAULT_LOCK_RS = (0.0, 0.25, 0.5, 0.75, 1.0)

_PRECISION = 6


def _values(raw: Any, name: str, *, allow_zero: bool = False) -> tuple[float, ...]:
    """A non-empty, validated, de-duplicated, ascending tuple of positive (or non-negative) finite numbers."""
    if raw is None or isinstance(raw, (str, bytes)) or not isinstance(raw, Iterable):
        raise AutomationConfigError(f"{name} must be a list of numbers")
    out = set()
    for item in raw:
        try:
            number = float(item)
        except (TypeError, ValueError) as exc:
            raise AutomationConfigError(f"{name} must contain numbers, got {item!r}") from exc
        if not math.isfinite(number) or number < 0 or (number == 0 and not allow_zero):
            kind = "non-negative" if allow_zero else "positive"
            raise AutomationConfigError(f"{name} must be {kind} finite numbers, got {item!r}")
        out.add(round(number, _PRECISION))
    if not out:
        raise AutomationConfigError(f"Select at least one value for {name}")
    return tuple(sorted(out))


def _r(value: float) -> str:
    return f"{value:g}"


@dataclass(frozen=True)
class ExitConfig:
    """One exit configuration of a candidate's deployment: the hard target plus how the stop is managed."""

    target_r: float
    exit_management: ExitManagement

    def canonical(self) -> dict[str, Any]:
        return {"target_r": self.target_r, "exit": self.exit_management.canonical()}

    def label(self) -> str:
        return f"{_r(self.target_r)}R target · {self.exit_management.label()}"

    def key(self) -> str:
        return f"{self.target_r:g}|{self.exit_management.policy_id()}"

    @property
    def strategy(self) -> str:
        return self.exit_management.strategy


# --- strategy parameter sets ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class BreakEvenSpace:
    be_arm_rs: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"be_arm_rs": list(self.be_arm_rs)}


@dataclass(frozen=True)
class RTrailSpace:
    trail_arm_rs: tuple[float, ...]
    trail_distance_rs: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"trail_arm_rs": list(self.trail_arm_rs), "trail_distance_rs": list(self.trail_distance_rs)}


@dataclass(frozen=True)
class PrevBarTrailSpace:
    trail_arm_rs: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"trail_arm_rs": list(self.trail_arm_rs)}


@dataclass(frozen=True)
class BeThenTrailSpace:
    be_arm_rs: tuple[float, ...]
    trail_arm_rs: tuple[float, ...]
    trail_modes: tuple[str, ...]
    trail_distance_rs: tuple[float, ...]       # used by the R-distance mode only

    def to_dict(self) -> dict[str, Any]:
        return {
            "be_arm_rs": list(self.be_arm_rs), "trail_arm_rs": list(self.trail_arm_rs),
            "trail_modes": list(self.trail_modes), "trail_distance_rs": list(self.trail_distance_rs),
        }


@dataclass(frozen=True)
class ProfitLockSpace:
    lock_arm_rs: tuple[float, ...]
    lock_rs: tuple[float, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"lock_arm_rs": list(self.lock_arm_rs), "lock_rs": list(self.lock_rs)}


def _build(factory, **kwargs) -> Optional[ExitManagement]:
    try:
        return factory(**kwargs)
    except ExitManagementError:
        return None


@dataclass(frozen=True)
class ExitSearchSpace:
    """The selected target values and exit strategies.  A strategy is selected iff its space is present."""

    target_rs: tuple[float, ...] = DEFAULT_TARGET_RS
    fixed_target: bool = True
    break_even: Optional[BreakEvenSpace] = None
    r_trail: Optional[RTrailSpace] = None
    prev_bar_trail: Optional[PrevBarTrailSpace] = None
    be_then_trail: Optional[BeThenTrailSpace] = None
    profit_lock: Optional[ProfitLockSpace] = None

    def __post_init__(self) -> None:
        if not self.target_rs:
            raise AutomationConfigError("Select at least one Target R")
        for target in self.target_rs:
            if not math.isfinite(target) or target <= 0:
                raise AutomationConfigError(f"Target R must be a positive finite number, got {target!r}")
        if not self.selected_strategies:
            raise AutomationConfigError("Select at least one exit strategy")
        if self.be_then_trail is not None:
            for mode in self.be_then_trail.trail_modes:
                if mode not in TRAIL_MODES:
                    raise AutomationConfigError(f"trail_modes must be from {', '.join(TRAIL_MODES)}, got {mode!r}")
            if TRAIL_R_DISTANCE in self.be_then_trail.trail_modes and not self.be_then_trail.trail_distance_rs:
                raise AutomationConfigError("BE → Trail with an R-distance trail needs at least one trail distance")
        if self.count() == 0:
            raise AutomationConfigError(
                "The selected values produce no valid exit configuration (for example every arm point is at or above every target)"
            )

    # -- selection -------------------------------------------------------------------------------------------------------

    @property
    def selected_strategies(self) -> tuple[str, ...]:
        chosen = {
            STRATEGY_FIXED_TARGET: self.fixed_target,
            STRATEGY_BREAK_EVEN: self.break_even is not None,
            STRATEGY_R_TRAIL: self.r_trail is not None,
            STRATEGY_PREV_BAR_TRAIL: self.prev_bar_trail is not None,
            STRATEGY_BE_THEN_TRAIL: self.be_then_trail is not None,
            STRATEGY_PROFIT_LOCK: self.profit_lock is not None,
        }
        return tuple(s for s in STRATEGY_ORDER if chosen[s])

    @property
    def has_managed_strategy(self) -> bool:
        return any(s != STRATEGY_FIXED_TARGET for s in self.selected_strategies)

    # -- the conditional grid --------------------------------------------------------------------------------------------

    def _candidates(self, strategy: str) -> Iterable[Optional[ExitManagement]]:
        """EVERY combination of a strategy's values, valid or not (invalid ones come back as ``None``)."""
        if strategy == STRATEGY_FIXED_TARGET:
            yield ExitManagement()
        elif strategy == STRATEGY_BREAK_EVEN:
            for be in self.break_even.be_arm_rs:
                yield _build(ExitManagement, strategy=strategy, be_arm_r=be)
        elif strategy == STRATEGY_R_TRAIL:
            for arm, dist in itertools.product(self.r_trail.trail_arm_rs, self.r_trail.trail_distance_rs):
                yield _build(ExitManagement, strategy=strategy, trail_arm_r=arm, trail_distance_r=dist)
        elif strategy == STRATEGY_PREV_BAR_TRAIL:
            for arm in self.prev_bar_trail.trail_arm_rs:
                yield _build(ExitManagement, strategy=strategy, trail_arm_r=arm)
        elif strategy == STRATEGY_BE_THEN_TRAIL:
            space = self.be_then_trail
            modes = [m for m in TRAIL_MODES if m in space.trail_modes]
            for be, arm, mode in itertools.product(space.be_arm_rs, space.trail_arm_rs, modes):
                if mode == TRAIL_R_DISTANCE:
                    for dist in space.trail_distance_rs:
                        yield _build(ExitManagement, strategy=strategy, be_arm_r=be, trail_arm_r=arm,
                                     trail_mode=mode, trail_distance_r=dist)
                else:
                    yield _build(ExitManagement, strategy=strategy, be_arm_r=be, trail_arm_r=arm, trail_mode=mode)
        elif strategy == STRATEGY_PROFIT_LOCK:
            for arm, lock in itertools.product(self.profit_lock.lock_arm_rs, self.profit_lock.lock_rs):
                yield _build(ExitManagement, strategy=strategy, lock_arm_r=arm, lock_r=lock)

    def _for_target(self, strategy: str, target_r: float) -> tuple[list[ExitManagement], int]:
        valid: list[ExitManagement] = []
        excluded = 0
        for em in self._candidates(strategy):
            if em is None:
                excluded += 1
                continue
            try:
                em.validate_against_target(target_r)
            except ExitManagementError:
                excluded += 1
                continue
            valid.append(em)
        return valid, excluded

    def expand(self) -> list[ExitConfig]:
        """Every valid configuration, in deterministic order: target ascending, strategy order, parameters ascending."""
        out: list[ExitConfig] = []
        for target in self.target_rs:
            for strategy in self.selected_strategies:
                out.extend(ExitConfig(target, em) for em in self._for_target(strategy, target)[0])
        return out

    def count(self) -> int:
        return sum(len(self._for_target(s, t)[0]) for t in self.target_rs for s in self.selected_strategies)

    def breakdown(self) -> list[dict[str, Any]]:
        """Per strategy: valid configurations per candidate, and how many combinations were excluded as invalid."""
        rows = []
        for strategy in self.selected_strategies:
            valid = excluded = 0
            for target in self.target_rs:
                v, e = self._for_target(strategy, target)
                valid += len(v)
                excluded += e
            rows.append({"strategy": strategy, "label": STRATEGY_LABELS[strategy], "configurations": valid, "excluded": excluded})
        return rows

    # -- serialisation ---------------------------------------------------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        strategies: dict[str, Any] = {}
        if self.fixed_target:
            strategies[STRATEGY_FIXED_TARGET] = {}
        for name, space in ((STRATEGY_BREAK_EVEN, self.break_even), (STRATEGY_R_TRAIL, self.r_trail),
                            (STRATEGY_PREV_BAR_TRAIL, self.prev_bar_trail), (STRATEGY_BE_THEN_TRAIL, self.be_then_trail),
                            (STRATEGY_PROFIT_LOCK, self.profit_lock)):
            if space is not None:
                strategies[name] = space.to_dict()
        return {"target_rs": list(self.target_rs), "strategies": strategies}

    @classmethod
    def from_payload(cls, data: Any) -> "ExitSearchSpace":
        """Validate a JSON object.  An OMITTED space is the documented default (fixed target over the default targets);
        an explicitly empty selection is an error, never a silent substitution."""
        if data in (None, ""):
            return cls()
        if not isinstance(data, Mapping):
            raise AutomationConfigError("exit_space must be an object")
        unknown = sorted(set(data) - {"target_rs", "strategies"})
        if unknown:
            raise AutomationConfigError(f"Unknown exit_space field(s): {', '.join(unknown)}")
        targets = _values(DEFAULT_TARGET_RS if data.get("target_rs") is None else data.get("target_rs"), "target_rs")
        raw = data.get("strategies")
        if raw is None:
            raw = {STRATEGY_FIXED_TARGET: {}}
        if not isinstance(raw, Mapping):
            raise AutomationConfigError("exit_space.strategies must be an object")
        unknown = sorted(set(raw) - set(STRATEGY_ORDER))
        if unknown:
            raise AutomationConfigError(f"Unknown exit strategy: {', '.join(unknown)}. Supported: {', '.join(STRATEGY_ORDER)}")
        # A client may mirror each strategy's toggle as a boolean: ``false`` means the strategy is not selected.
        raw = {name: value for name, value in raw.items() if value is not False}

        def params(strategy: str, allowed: Sequence[str]) -> Mapping[str, Any]:
            value = raw[strategy]
            value = {} if value in (True, None) else value
            if not isinstance(value, Mapping):
                raise AutomationConfigError(f"exit_space.strategies.{strategy} must be an object")
            extra = sorted(set(value) - set(allowed))
            if extra:
                raise AutomationConfigError(f"Unknown {STRATEGY_LABELS[strategy]} field(s): {', '.join(extra)}")
            return value

        fixed = STRATEGY_FIXED_TARGET in raw
        if fixed:
            params(STRATEGY_FIXED_TARGET, ())
        kwargs: dict[str, Any] = {"target_rs": targets, "fixed_target": fixed}
        if STRATEGY_BREAK_EVEN in raw:
            p = params(STRATEGY_BREAK_EVEN, ("be_arm_rs",))
            kwargs["break_even"] = BreakEvenSpace(_values(p.get("be_arm_rs", DEFAULT_BE_ARM_RS), "be_arm_rs"))
        if STRATEGY_R_TRAIL in raw:
            p = params(STRATEGY_R_TRAIL, ("trail_arm_rs", "trail_distance_rs"))
            kwargs["r_trail"] = RTrailSpace(
                _values(p.get("trail_arm_rs", DEFAULT_TRAIL_ARM_RS), "trail_arm_rs"),
                _values(p.get("trail_distance_rs", DEFAULT_TRAIL_DISTANCE_RS), "trail_distance_rs"),
            )
        if STRATEGY_PREV_BAR_TRAIL in raw:
            p = params(STRATEGY_PREV_BAR_TRAIL, ("trail_arm_rs",))
            kwargs["prev_bar_trail"] = PrevBarTrailSpace(_values(p.get("trail_arm_rs", DEFAULT_TRAIL_ARM_RS), "trail_arm_rs"))
        if STRATEGY_BE_THEN_TRAIL in raw:
            p = params(STRATEGY_BE_THEN_TRAIL, ("be_arm_rs", "trail_arm_rs", "trail_modes", "trail_distance_rs"))
            raw_modes = p.get("trail_modes", TRAIL_MODES)
            if isinstance(raw_modes, (str, bytes)) or not isinstance(raw_modes, Iterable):
                raise AutomationConfigError("trail_modes must be a list")
            requested = {str(m).strip().lower() for m in raw_modes}
            if not requested:
                raise AutomationConfigError("Select at least one trail mode for BE → Trail")
            unknown_modes = sorted(requested - set(TRAIL_MODES))
            if unknown_modes:
                raise AutomationConfigError(f"trail_modes must be from {', '.join(TRAIL_MODES)}, got {', '.join(unknown_modes)}")
            modes = tuple(m for m in TRAIL_MODES if m in requested)
            kwargs["be_then_trail"] = BeThenTrailSpace(
                _values(p.get("be_arm_rs", DEFAULT_BE_ARM_RS), "be_arm_rs"),
                _values(p.get("trail_arm_rs", DEFAULT_TRAIL_ARM_RS), "trail_arm_rs"),
                modes,
                # The distance only exists for the R-distance mode; a previous-bar-only selection carries none.
                _values(p.get("trail_distance_rs", DEFAULT_TRAIL_DISTANCE_RS), "trail_distance_rs")
                if TRAIL_R_DISTANCE in modes else (),
            )
        if STRATEGY_PROFIT_LOCK in raw:
            p = params(STRATEGY_PROFIT_LOCK, ("lock_arm_rs", "lock_rs"))
            kwargs["profit_lock"] = ProfitLockSpace(
                _values(p.get("lock_arm_rs", DEFAULT_LOCK_ARM_RS), "lock_arm_rs"),
                _values(p.get("lock_rs", DEFAULT_LOCK_RS), "lock_rs", allow_zero=True),
            )
        return cls(**kwargs)
