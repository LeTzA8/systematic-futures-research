"""One stored fixed-target replay LAYER, and the one entry point that builds it.

A layer is the unit stored replay is written and read in: every canonical opportunity replayed for one
``(direction, target R, execution penalty, execution-model version, resolution)``.  The stored tables are keyed by opportunity
(``setup_id``), not by SetupDefinition, and every reader treats a layer as all-or-nothing, so a layer is built over the whole
``setups`` relation, exactly as the CLI and the Fixed-R replay manager already do.

* zero penalty  -> the GROSS outcome: ``fixed_r_results`` (Original) / ``reverse_fixed_r_results`` (Reverse);
* any other penalty -> the penalty outcome: ``slipped_fixed_r_results`` / ``reverse_slipped_fixed_r_results``.

A penalty layer is only complete for a consumer next to its gross layer (Prop Evaluation reads both), which is why a coverage
plan treats the gross layer as a prerequisite of a penalty layer.

This module contains NO replay maths.  It names a layer and dispatches to the shared builders in :mod:`src.replay.results`
(``run_fixed_r_all_setups`` and ``batch_run_slipped_fixed_r``) that the CLI and the dashboard already use, so a layer built here
is byte-for-byte the layer the CLI would build.  Both builders compute everything in memory, honour ``cancel_check`` before they
write, and persist with ONE upsert statement: a cancelled or failed build leaves every stored row exactly as it was.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable, Optional

import duckdb

from src.replay.slippage import get_slippage_profile

DIRECTIONS = ("original", "reverse")
DIRECTION_LABELS = {"original": "Original", "reverse": "Reverse"}
ZERO_PROFILES = frozenset({"zero", "ideal"})
SUPPORTED_EXECUTION_MODEL_VERSIONS = ("v1",)    # the only version the shared builders write (FixedRPolicy default)
SUPPORTED_RESOLUTIONS = ("1m", "1s")
TARGET_DECIMALS = 4                             # coverage matches stored targets to 4 dp; a finer target cannot be told apart

GROSS_TABLES = {"original": "fixed_r_results", "reverse": "reverse_fixed_r_results"}
PENALTY_TABLES = {"original": "slipped_fixed_r_results", "reverse": "reverse_slipped_fixed_r_results"}

ProgressCallback = Callable[[int, int], None]


class LayerNotBuildable(ValueError):
    """The requested layer cannot be built; the message is the exact reason (never a rounded or substituted layer)."""


@dataclass(frozen=True, slots=True)
class ReplayLayer:
    direction: str
    target_r: float
    penalty_profile: str = "zero"
    execution_model_version: str = "v1"
    resolution: str = "1m"

    def __post_init__(self) -> None:
        object.__setattr__(self, "direction", str(self.direction).strip().lower())
        profile = str(self.penalty_profile).strip().lower()
        object.__setattr__(self, "penalty_profile", "zero" if profile in ZERO_PROFILES else profile)
        object.__setattr__(self, "resolution", str(self.resolution).strip().lower())
        object.__setattr__(self, "execution_model_version", str(self.execution_model_version).strip())

    @property
    def is_gross(self) -> bool:
        return self.penalty_profile == "zero"

    @property
    def table(self) -> str:
        return (GROSS_TABLES if self.is_gross else PENALTY_TABLES)[self.direction]

    def gross(self) -> "ReplayLayer":
        """The gross (zero-penalty) layer of the same direction / target / version / resolution."""
        return ReplayLayer(self.direction, self.target_r, "zero", self.execution_model_version, self.resolution)

    @property
    def key(self) -> str:
        """The layer's identity: what a stored row is keyed by, apart from the opportunity."""
        return "|".join((self.direction, f"{self.target_r:.{TARGET_DECIMALS}f}", self.penalty_profile,
                         self.execution_model_version, self.resolution))

    @property
    def label(self) -> str:
        direction = DIRECTION_LABELS.get(self.direction, self.direction)
        profile = "Gross" if self.is_gross else self.penalty_profile.title()
        return f"{direction} · {self.target_r:g}R · {profile}"

    def to_dict(self) -> dict:
        return {
            "key": self.key, "label": self.label, "direction": self.direction,
            "direction_label": DIRECTION_LABELS.get(self.direction, self.direction), "target_r": self.target_r,
            "penalty_profile": self.penalty_profile, "layer": "gross" if self.is_gross else "penalty",
            "execution_model_version": self.execution_model_version, "resolution": self.resolution, "table": self.table,
        }

    def problem(self) -> Optional[str]:
        """Why the shared builders cannot produce exactly this layer, or ``None`` when they can."""
        if self.direction not in DIRECTIONS:
            return f"Unknown direction '{self.direction}'"
        try:
            target = float(self.target_r)
        except (TypeError, ValueError):
            return f"Target R '{self.target_r}' is not a number"
        if not math.isfinite(target) or target <= 0:
            return f"Target R must be a positive number, got {self.target_r!r}"
        if abs(target - round(target, TARGET_DECIMALS)) > 1e-9:
            return (f"Target R {target!r} has more than {TARGET_DECIMALS} decimal places; stored replay is identified to "
                    f"{TARGET_DECIMALS} places, so a finer target cannot be told apart from its neighbours and is not built")
        if self.execution_model_version not in SUPPORTED_EXECUTION_MODEL_VERSIONS:
            return f"Execution-model version '{self.execution_model_version}' is not supported (only v1 can be built)"
        if self.resolution not in SUPPORTED_RESOLUTIONS:
            return f"Resolution '{self.resolution}' is not supported (1m or 1s)"
        if not self.is_gross:
            try:
                get_slippage_profile(self.penalty_profile)
            except ValueError as exc:
                return str(exc)
        return None

    def validate(self) -> None:
        reason = self.problem()
        if reason:
            raise LayerNotBuildable(f"{self.label} cannot be built because {reason[0].lower()}{reason[1:]}")


def build_layer(
    con: duckdb.DuckDBPyConnection,
    layer: ReplayLayer,
    *,
    progress_callback: Optional[ProgressCallback] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    persist: bool = True,
) -> int:
    """Replay every canonical opportunity for ``layer`` with the shared builders; returns the outcomes computed.

    ``ReplayCancelledError`` is raised before anything is written when ``cancel_check`` turns true.  Rows already stored for the
    layer are upserted with the deterministic replay's own values (never deleted); rows of other layers are not touched.
    """
    from src.replay.results import batch_run_slipped_fixed_r, run_fixed_r_all_setups

    layer.validate()
    if layer.is_gross:
        _summary, outcomes = run_fixed_r_all_setups(
            target_r=layer.target_r, resolution=layer.resolution, con=con, persist=persist,
            direction_mode=layer.direction, break_even_trigger_r=None,
            progress_callback=progress_callback, cancel_check=cancel_check,
        )
        return len(outcomes)
    by_key = batch_run_slipped_fixed_r(
        con, target_rs=[layer.target_r], slippage_profiles=[layer.penalty_profile], resolution=layer.resolution,
        persist=persist, direction_mode=layer.direction, progress_callback=progress_callback, cancel_check=cancel_check,
    )
    return sum(len(outcomes) for outcomes in by_key.values())


__all__ = [
    "DIRECTIONS", "DIRECTION_LABELS", "GROSS_TABLES", "PENALTY_TABLES", "LayerNotBuildable", "ReplayLayer", "build_layer",
]
