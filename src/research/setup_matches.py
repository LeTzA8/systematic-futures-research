"""Authoritative resolver from a saved SetupDefinition to its matched opportunities.

``SetupDefinition`` answers *when does a market opportunity qualify?*  This module is the one place
that turns a saved definition into the ordered list of legacy opportunities that qualify, so match
pages, the simulators and tests cannot disagree about membership or order.

Scope (V2, explicit): matching runs only over ``canonical_setups_v1`` -- the canonical setup
event stream.  A definition cannot match an opportunity that stream never emitted, and
this module never detects, replays or computes a feature.  It is read-only against ``setups``,
``setups_sequenced`` and ``setup_features``.

Guarantees:

* server-side and deterministic: predicates compile from catalog-validated :class:`Predicate`
  objects; callers never supply SQL;
* chronological and stable: ``session_date, order_creation_ts, setup_id`` -- the order that defines
  the legacy ``setup_sequence``;
* never renumbered: ``legacy_setup_sequence`` is the unfiltered master-stream sequence, so a filtered
  match set can show 3, 7, 9 and never 1, 2, 3;
* stateless: stateful rules such as one trade per session belong to the trading policy and are
  applied by the simulator, not here.  The match count is the raw population *before* them.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

import duckdb

from src.research.setup_definitions import (
    MATCH_ORDER_SQL,
    OPPORTUNITY_UNIVERSE_ID,
    SetupDefinition,
    build_match_query,
    current_setup_definition,
    load_setup_definition,
    stop_ticks_select,
)


class SetupNotFoundError(KeyError):
    """The requested SetupDefinition ID is not saved (and is not the version-controlled current setup)."""


@dataclass(frozen=True)
class PeriodBounds:
    """Inclusive ``session_date`` bounds; ``None`` is open-ended."""

    start: date | None = None
    end: date | None = None

    def __post_init__(self) -> None:
        if self.start is not None and self.end is not None and self.start > self.end:
            raise ValueError(f"Period start {self.start} is after period end {self.end}")

    @classmethod
    def of(cls, start: Any = None, end: Any = None) -> "PeriodBounds":
        return cls(_as_date(start, "period start"), _as_date(end, "period end"))

    @property
    def is_open(self) -> bool:
        return self.start is None and self.end is None

    def to_dict(self) -> dict[str, str | None]:
        return {"start": None if self.start is None else self.start.isoformat(),
                "end": None if self.end is None else self.end.isoformat()}


def _as_date(value: Any, name: str) -> date | None:
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value).strip()[:10])
    except ValueError as exc:
        raise ValueError(f"{name} must be an ISO date (YYYY-MM-DD), got {value!r}") from exc


@dataclass(frozen=True)
class MatchedOpportunity:
    """One matched legacy opportunity with the canonical fields downstream simulation needs.

    Values that live in authoritative stores (fills, outcomes, fees) are deliberately absent: the
    simulator reads them from the replay tables using :attr:`replay_key`.
    """

    opportunity_id: str
    session_date: date
    order_creation_ts: Any
    direction: str
    instrument: str
    entry_ticks: int | None
    stop_ticks: int | None
    legacy_setup_sequence: int

    @property
    def legacy_setup_id(self) -> str:
        return self.opportunity_id

    @property
    def replay_key(self) -> str:
        """Key into the stored replay results.  In the legacy universe ``opportunity_id == setup_id``."""

        return self.opportunity_id

    def to_dict(self) -> dict[str, Any]:
        stamp = self.order_creation_ts
        return {
            "opportunity_id": self.opportunity_id,
            "session_date": self.session_date.isoformat(),
            "order_creation_ts": stamp.isoformat() if hasattr(stamp, "isoformat") else stamp,
            "direction": self.direction,
            "instrument": self.instrument,
            "entry_ticks": self.entry_ticks,
            "stop_ticks": self.stop_ticks,
            "legacy_setup_sequence": self.legacy_setup_sequence,
            "replay_key": self.replay_key,
        }


@dataclass(frozen=True)
class SetupMatchSet:
    """Ordered matches of one saved definition inside one period."""

    setup_definition_id: str
    opportunity_universe: str
    period: PeriodBounds
    opportunities: tuple[MatchedOpportunity, ...]

    def __len__(self) -> int:
        return len(self.opportunities)

    @property
    def opportunity_ids(self) -> list[str]:
        return [item.opportunity_id for item in self.opportunities]

    @property
    def replay_keys(self) -> list[str]:
        return [item.replay_key for item in self.opportunities]


def load_definition_or_raise(con: duckdb.DuckDBPyConnection, setup_definition_id: str) -> SetupDefinition:
    """Saved definition by exact ID.  The version-controlled current setup is always resolvable."""

    current = current_setup_definition()
    if setup_definition_id == current.id:
        return load_setup_definition(con, setup_definition_id) or current
    definition = load_setup_definition(con, setup_definition_id)
    if definition is None:
        raise SetupNotFoundError(f"SetupDefinition '{setup_definition_id}' not found")
    return definition


def resolve_setup_matches(
    con: duckdb.DuckDBPyConnection,
    setup: SetupDefinition | str,
    *,
    period: PeriodBounds | tuple[Any, Any] | None = None,
) -> SetupMatchSet:
    """Ordered legacy opportunities matched by a saved SetupDefinition.

    ``setup`` is a definition or its exact ID.  ``period`` limits ``session_date`` (inclusive); the
    default is the whole stream.  Raises :class:`SetupNotFoundError` for an unknown ID and
    ``ValueError`` for an unsupported universe or an inverted period.
    """

    definition = load_definition_or_raise(con, setup) if isinstance(setup, str) else setup
    if definition.opportunity_universe != OPPORTUNITY_UNIVERSE_ID:
        raise ValueError(
            f"Unsupported opportunity universe '{definition.opportunity_universe}'; "
            f"V2 resolves matches only within '{OPPORTUNITY_UNIVERSE_ID}'."
        )
    bounds = period if isinstance(period, PeriodBounds) else PeriodBounds.of(*(period or (None, None)))
    base, params = build_match_query(con, definition, session_start=bounds.start, session_end=bounds.end)
    schema = {column[0] for column in con.execute("SELECT * FROM setups_sequenced LIMIT 0").description}
    entry_sql = "s.entry_ticks" if "entry_ticks" in schema else "NULL"
    rows = con.execute(
        "SELECT s.setup_id, s.session_date, s.order_creation_ts, s.side, s.instrument, "
        f"{entry_sql} AS entry_ticks, {stop_ticks_select(con, required=False)}, s.setup_sequence {base} ORDER BY {MATCH_ORDER_SQL}",
        params,
    ).fetchall()
    opportunities = tuple(
        MatchedOpportunity(
            opportunity_id=str(row[0]),
            session_date=_as_date(row[1], "session_date"),
            order_creation_ts=row[2],
            direction=str(row[3]),
            instrument=str(row[4]),
            entry_ticks=None if row[5] is None else int(row[5]),
            stop_ticks=None if row[6] is None else int(row[6]),
            legacy_setup_sequence=int(row[7]),
        )
        for row in rows
    )
    return SetupMatchSet(definition.id, definition.opportunity_universe, bounds, opportunities)
