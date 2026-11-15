"""Exit-management policy: HOW an open trade's stop is managed on the way to its hard target.

This is the one shared description of managed exits.  Research, Simulate and Automation all carry it (Simulate through
``ExecutionPolicy.exit_management``, Automation through every deployment configuration) and the one replay state machine
in :mod:`src.replay.managed_exit` interprets it.  Nothing here touches market data, pandas or DuckDB.

Strategies (an explicit enum, never a pile of booleans):

``fixed_target``     initial structural stop + hard target, no stop movement (the existing fixed-R replay).
``break_even``       once +``be_arm_r`` is reached, move the stop to the entry fill (the existing break-even replay).
``r_trail``          once +``trail_arm_r`` is reached, trail ``trail_distance_r`` behind the favourable extreme.
``prev_bar_trail``   once +``trail_arm_r`` is reached, trail the previous completed 1-minute bar's low (long) / high (short).
``be_then_trail``    break-even at ``be_arm_r``, then a trail from ``trail_arm_r`` (``trail_arm_r >= be_arm_r``) in either
                     ``r_distance`` or ``prev_bar`` mode.
``profit_lock``      once +``lock_arm_r`` is reached, move the stop to +``lock_r`` (``0 <= lock_r < lock_arm_r``).

Every strategy keeps the HARD target (the replay's ``target_r``): a managed trade ends at whichever comes first of the
active stop, the hard target, or the replay boundary.  The target is not part of this object (it is the replay target); the
arm points must lie strictly below it (:meth:`ExitManagement.validate_against_target`).

A field that does not belong to a strategy must be ``None``; passing one is an error, so a configuration can never carry a
meaningless parameter (a trail distance on a fixed target, an arm point on a previous-bar trail's distance, ...).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from typing import Any, Mapping, Optional

# The managed-exit replay semantics (completed-bar stop updates, next-bar activation, ratchet-only, gap fills).  Part of
# every Automation run's execution identity: a change of these rules must change the version.
MANAGED_EXIT_VERSION = "managed-exit-v1"

STRATEGY_FIXED_TARGET = "fixed_target"
STRATEGY_BREAK_EVEN = "break_even"
STRATEGY_R_TRAIL = "r_trail"
STRATEGY_PREV_BAR_TRAIL = "prev_bar_trail"
STRATEGY_BE_THEN_TRAIL = "be_then_trail"
STRATEGY_PROFIT_LOCK = "profit_lock"

STRATEGY_ORDER = (
    STRATEGY_FIXED_TARGET,
    STRATEGY_BREAK_EVEN,
    STRATEGY_R_TRAIL,
    STRATEGY_PREV_BAR_TRAIL,
    STRATEGY_BE_THEN_TRAIL,
    STRATEGY_PROFIT_LOCK,
)

STRATEGY_LABELS = {
    STRATEGY_FIXED_TARGET: "Fixed Target",
    STRATEGY_BREAK_EVEN: "Break Even",
    STRATEGY_R_TRAIL: "R Trail",
    STRATEGY_PREV_BAR_TRAIL: "Previous 1m Bar Trail",
    STRATEGY_BE_THEN_TRAIL: "BE → Trail",
    STRATEGY_PROFIT_LOCK: "Profit Lock",
}

STRATEGY_DESCRIPTIONS = {
    STRATEGY_FIXED_TARGET: "Initial structural stop and a hard target; the stop never moves.",
    STRATEGY_BREAK_EVEN: "After the arm point is reached the stop moves to the entry fill; the hard target stays.",
    STRATEGY_R_TRAIL: "After the arm point is reached the stop trails a fixed number of R behind the favourable extreme.",
    STRATEGY_PREV_BAR_TRAIL: "After the arm point is reached the stop trails the previous completed 1-minute bar's extreme.",
    STRATEGY_BE_THEN_TRAIL: "Break-even first, then a trailing stop from a later arm point.",
    STRATEGY_PROFIT_LOCK: "After the arm point is reached the stop moves to a locked profit (for example +0.5R).",
}

TRAIL_R_DISTANCE = "r_distance"
TRAIL_PREV_BAR = "prev_bar"
TRAIL_MODES = (TRAIL_R_DISTANCE, TRAIL_PREV_BAR)
TRAIL_MODE_LABELS = {TRAIL_R_DISTANCE: "R distance", TRAIL_PREV_BAR: "Previous 1m bar"}

# Strategies that need the managed (completed-bar) replay; fixed_target is the existing stored fixed-R replay.
MANAGED_STRATEGIES = tuple(s for s in STRATEGY_ORDER if s != STRATEGY_FIXED_TARGET)

# Field -> strategies it belongs to.  Anything outside its strategies must be None.
_FIELD_STRATEGIES = {
    "be_arm_r": (STRATEGY_BREAK_EVEN, STRATEGY_BE_THEN_TRAIL),
    "trail_arm_r": (STRATEGY_R_TRAIL, STRATEGY_PREV_BAR_TRAIL, STRATEGY_BE_THEN_TRAIL),
    "trail_mode": (STRATEGY_R_TRAIL, STRATEGY_PREV_BAR_TRAIL, STRATEGY_BE_THEN_TRAIL),
    "trail_distance_r": (STRATEGY_R_TRAIL, STRATEGY_BE_THEN_TRAIL),
    "lock_arm_r": (STRATEGY_PROFIT_LOCK,),
    "lock_r": (STRATEGY_PROFIT_LOCK,),
}
PARAMETER_FIELDS = tuple(_FIELD_STRATEGIES)

_PRECISION = 6


class ExitManagementError(ValueError):
    """The requested exit management is invalid (a user error, never a server fault)."""


def _positive(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ExitManagementError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number <= 0:
        raise ExitManagementError(f"{name} must be a positive finite number, got {value!r}")
    return round(number, _PRECISION)


def _non_negative(value: Any, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ExitManagementError(f"{name} must be a number, got {value!r}") from exc
    if not math.isfinite(number) or number < 0:
        raise ExitManagementError(f"{name} must be a non-negative finite number, got {value!r}")
    return round(number, _PRECISION)


def _num(value: float) -> str:
    return f"{value:g}"


@dataclass(frozen=True)
class ExitManagement:
    """One exit-management configuration (strategy plus only the parameters that strategy uses)."""

    strategy: str = STRATEGY_FIXED_TARGET
    be_arm_r: Optional[float] = None
    trail_arm_r: Optional[float] = None
    trail_mode: Optional[str] = None
    trail_distance_r: Optional[float] = None
    lock_arm_r: Optional[float] = None
    lock_r: Optional[float] = None

    def __post_init__(self) -> None:
        strategy = str(self.strategy or "").strip().lower()
        if strategy not in STRATEGY_ORDER:
            raise ExitManagementError(
                f"Unknown exit strategy '{self.strategy}'. Supported: {', '.join(STRATEGY_ORDER)}"
            )
        object.__setattr__(self, "strategy", strategy)

        # A trail strategy that fixes its own mode must not contradict it; BE -> Trail chooses one explicitly.
        implied_mode = {STRATEGY_R_TRAIL: TRAIL_R_DISTANCE, STRATEGY_PREV_BAR_TRAIL: TRAIL_PREV_BAR}.get(strategy)
        mode = self.trail_mode
        if mode is not None:
            mode = str(mode).strip().lower()
            if mode not in TRAIL_MODES:
                raise ExitManagementError(f"trail_mode must be one of {', '.join(TRAIL_MODES)}, got {self.trail_mode!r}")
        if implied_mode is not None:
            if mode not in (None, implied_mode):
                raise ExitManagementError(f"{STRATEGY_LABELS[strategy]} uses trail_mode '{implied_mode}', got '{mode}'")
            mode = implied_mode
        object.__setattr__(self, "trail_mode", mode)

        for name, strategies in _FIELD_STRATEGIES.items():
            value = getattr(self, name)
            if strategy not in strategies:
                if value is not None:
                    raise ExitManagementError(f"{name} does not apply to {STRATEGY_LABELS[strategy]}")
                continue
            if name == "trail_distance_r":
                needed = strategy == STRATEGY_R_TRAIL or (strategy == STRATEGY_BE_THEN_TRAIL and mode == TRAIL_R_DISTANCE)
                if not needed:
                    if value is not None:
                        raise ExitManagementError("trail_distance_r only applies to an R-distance trail")
                    continue
            if value is None:
                raise ExitManagementError(f"{STRATEGY_LABELS[strategy]} requires {name}")
            if name == "trail_mode":
                continue
            cleaned = _non_negative(value, name) if name == "lock_r" else _positive(value, name)
            object.__setattr__(self, name, cleaned)

        if strategy == STRATEGY_BE_THEN_TRAIL and self.trail_arm_r < self.be_arm_r:
            raise ExitManagementError(
                f"trail_arm_r ({_num(self.trail_arm_r)}) must be at least be_arm_r ({_num(self.be_arm_r)}) in BE → Trail"
            )
        if strategy == STRATEGY_PROFIT_LOCK and self.lock_r >= self.lock_arm_r:
            raise ExitManagementError(
                f"lock_r ({_num(self.lock_r)}) must be below lock_arm_r ({_num(self.lock_arm_r)})"
            )

    # -- classification ---------------------------------------------------------------------------------------------

    @property
    def is_managed(self) -> bool:
        """Needs the managed replay (anything but the plain fixed target)."""
        return self.strategy != STRATEGY_FIXED_TARGET

    @property
    def has_break_even(self) -> bool:
        return self.strategy in (STRATEGY_BREAK_EVEN, STRATEGY_BE_THEN_TRAIL)

    @property
    def has_trail(self) -> bool:
        return self.strategy in (STRATEGY_R_TRAIL, STRATEGY_PREV_BAR_TRAIL, STRATEGY_BE_THEN_TRAIL)

    @property
    def has_lock(self) -> bool:
        return self.strategy == STRATEGY_PROFIT_LOCK

    @property
    def arm_points(self) -> tuple[float, ...]:
        """Every arm point (in R); each must lie strictly below the hard target."""
        return tuple(v for v in (self.be_arm_r, self.trail_arm_r, self.lock_arm_r) if v is not None)

    def validate_against_target(self, target_r: float) -> None:
        """Raise unless every arm point is strictly below the hard target (otherwise it could never arm)."""
        target = _positive(target_r, "target_r")
        for name in ("be_arm_r", "trail_arm_r", "lock_arm_r"):
            value = getattr(self, name)
            if value is not None and value >= target:
                raise ExitManagementError(
                    f"{name} ({_num(value)}R) must be strictly below the {_num(target)}R target"
                )

    # -- identity and display ---------------------------------------------------------------------------------------

    def canonical(self) -> dict[str, Any]:
        """Name-free semantic form: only the fields this strategy uses, normalised floats (identity is hashed from it)."""
        out: dict[str, Any] = {"strategy": self.strategy}
        for name in PARAMETER_FIELDS:
            value = getattr(self, name)
            if value is not None:
                out[name] = value
        return out

    def policy_id(self) -> str:
        """``XP-`` + hash of the canonical form and the managed-exit semantics version."""
        payload = json.dumps(
            {"exit": self.canonical(), "managed_exit_version": MANAGED_EXIT_VERSION},
            sort_keys=True, separators=(",", ":"),
        )
        return "XP-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]

    def label(self) -> str:
        s = self.strategy
        if s == STRATEGY_FIXED_TARGET:
            return "Fixed target"
        if s == STRATEGY_BREAK_EVEN:
            return f"Break-even @ {_num(self.be_arm_r)}R"
        if s == STRATEGY_PROFIT_LOCK:
            return f"Lock +{_num(self.lock_r)}R @ {_num(self.lock_arm_r)}R"
        trail = (
            f"R trail {_num(self.trail_distance_r)}R" if self.trail_mode == TRAIL_R_DISTANCE else "previous 1m bar trail"
        )
        text = f"{trail} after {_num(self.trail_arm_r)}R"
        if s == STRATEGY_BE_THEN_TRAIL:
            return f"BE @ {_num(self.be_arm_r)}R → {text}"
        return text[0].upper() + text[1:]

    def to_dict(self) -> dict[str, Any]:
        return {**self.canonical(), "policy_id": self.policy_id(), "strategy_label": STRATEGY_LABELS[self.strategy],
                "label": self.label()}

    # -- construction -----------------------------------------------------------------------------------------------

    @classmethod
    def from_payload(cls, data: Any) -> "ExitManagement":
        """Strictly validate a JSON object (unknown keys are rejected, a missing strategy means ``fixed_target``)."""
        if data in (None, ""):
            return cls()
        if isinstance(data, str):
            return cls(strategy=data)
        if not isinstance(data, Mapping):
            raise ExitManagementError("exit_management must be an object")
        allowed = {"strategy", *PARAMETER_FIELDS}
        # Display fields a canonical()/to_dict() round trip carries are tolerated; anything else is a typo.
        extra = sorted(set(data) - allowed - {"policy_id", "strategy_label", "label"})
        if extra:
            raise ExitManagementError(f"Unknown exit_management field(s): {', '.join(extra)}")
        values = {name: (None if data.get(name) in ("", None) else data.get(name)) for name in PARAMETER_FIELDS}
        return cls(strategy=data.get("strategy") or STRATEGY_FIXED_TARGET, **values)

    @classmethod
    def break_even(cls, be_arm_r: float) -> "ExitManagement":
        return cls(strategy=STRATEGY_BREAK_EVEN, be_arm_r=be_arm_r)


FIXED_TARGET = ExitManagement()
