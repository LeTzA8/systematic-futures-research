"""Frozen study semantics, validated before any outcomes are calculated."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date
import hashlib
import json
from typing import Any, Mapping

from src.research.research_v2_config import DEFAULT_DISCOVERY_END
from src.research.setup_definitions import OPPORTUNITY_UNIVERSE_ID

VERSION = "event-study-1"
ANCHOR = "exact_order_creation_1m_open"


def identity(payload: Any) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str,
                                     allow_nan=False).encode()).hexdigest()[:24]


def integer(value: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer")
    try:
        result = int(value)
        if float(value) != result or not lo <= result <= hi:
            raise ValueError
        return result
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}") from exc


@dataclass(frozen=True)
class StudyRequest:
    setup_definition_id: str | None = None
    horizons: tuple[int, ...] = (5, 15, 30, 60)
    primary_horizon: int = 15
    period: str = "all"
    discovery_end: str = DEFAULT_DISCOVERY_END
    start: str | None = None
    end: str | None = None
    bootstrap_replications: int = 1000
    random_replications: int = 1000
    seed: int = 1729
    bootstrap_seed: int = 1730
    cluster_unit: str = "day"
    direction_display: str = "comparative"

    @classmethod
    def parse(cls, payload: Mapping[str, Any]) -> "StudyRequest":
        if not isinstance(payload, Mapping):
            raise ValueError("Study request must be an object")
        unknown = set(payload) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown study fields: {', '.join(sorted(unknown))}")
        values = dict(payload)
        horizons = values.get("horizons", cls.horizons)
        if not isinstance(horizons, (list, tuple)) or not 1 <= len(horizons) <= 12:
            raise ValueError("Provide 1–12 integer-minute horizons")
        values["horizons"] = tuple(sorted(set(integer(h, "horizon", 1, 240) for h in horizons)))
        for field, lo, hi in (("primary_horizon", 1, 240), ("bootstrap_replications", 100, 10000),
                              ("random_replications", 100, 10000), ("seed", 0, 2**32-1),
                              ("bootstrap_seed", 0, 2**32-1)):
            if field in values:
                values[field] = integer(values[field], field, lo, hi)
        for field in ("discovery_end", "start", "end"):
            if field in values:
                values[field] = date.fromisoformat(str(values[field])).isoformat() if values[field] else None
        if values.get("discovery_end", DEFAULT_DISCOVERY_END) is None:
            raise ValueError("discovery_end is required")
        result = cls(**values)
        result.validate()
        return result

    def validate(self) -> None:
        if not self.horizons or len(self.horizons) > 12:
            raise ValueError("Provide 1–12 horizons")
        for h in self.horizons:
            integer(h, "horizon", 1, 240)
        for value, name, lo, hi in (
            (self.primary_horizon, "primary_horizon", 1, 240),
            (self.bootstrap_replications, "bootstrap_replications", 100, 10000),
            (self.random_replications, "random_replications", 100, 10000),
            (self.seed, "seed", 0, 2**32-1), (self.bootstrap_seed, "bootstrap_seed", 0, 2**32-1),
        ):
            integer(value, name, lo, hi)
        date.fromisoformat(self.discovery_end)
        for bound in (self.start, self.end):
            if bound is not None:
                date.fromisoformat(bound)
        if self.primary_horizon not in self.horizons:
            raise ValueError("Primary horizon must be included in horizons before execution")
        if self.period not in ("all", "discovery", "confirmation"):
            raise ValueError("Period must be all, discovery or confirmation")
        if self.cluster_unit not in ("day", "week"):
            raise ValueError("Cluster unit must be day or week")
        if self.direction_display not in ("original", "reverse", "comparative"):
            raise ValueError("Invalid direction display")
        if self.start and self.end and self.start > self.end:
            raise ValueError("Start must not follow end")
        if self.setup_definition_id is not None and (not isinstance(self.setup_definition_id, str)
                                                     or not self.setup_definition_id.strip()):
            raise ValueError("SetupDefinition identity must be a nonempty string or null")

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "horizons": list(self.horizons), "version": VERSION,
                "universe": OPPORTUNITY_UNIVERSE_ID, "anchor": ANCHOR,
                "horizon_convention": "consecutive_elapsed_minutes_endpoint_last_close",
                "session_policy": "exclude_after_chicago_1600_no_gaps_no_contract_change",
                "period_boundary_policy": "entire_window_within_anchor_period",
                "primary_normalization": "original_anchor_to_structural_stop_R",
                "interval_method": "percentile_95", "quantiles": "linear", "minimum_clusters": 10}

    @property
    def request_id(self) -> str:
        return identity(self.to_dict())
