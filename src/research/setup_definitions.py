"""Immutable, full signal definitions for Setup Architecture V2.

A setup definition is a conjunction of point-in-time predicates over one bounded ``OpportunityUniverse``: the
events in the canonical setup table.  The boundary is explicit in every model and API response.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import threading
from typing import Any, Iterable, Sequence

import duckdb

from src.research.store_utils import table_exists
from src.research.feature_catalog import (
    CATALOG_VERSION,
    Deployability,
    FeatureDefinition,
    get_feature_definition,
)


OPPORTUNITY_UNIVERSE_ID = "canonical_setups_v1"
OPPORTUNITY_UNIVERSE_LABEL = "Canonical setup events"
OPPORTUNITY_UNIVERSE_DISPLAY = "Canonical Setups v1"
OPPORTUNITY_UNIVERSE_VERSION = "v1"
CURRENT_SETUP_NAME = "All canonical setups"
CURRENT_SETUP_DESCRIPTION = (
    "Every event in the canonical setup table, with no research conditions added."
)
SETUP_DEFINITIONS_TABLE = "setup_definitions_v2"
SETUP_PREDICATES_TABLE = "setup_definition_predicates_v2"

_TRUE_ORIGIN_GATES = (
    "origin.signal_event",
    "origin.positive_structural_risk",
)


# Public name of the origin gates every opportunity of the universe satisfies.
ORIGIN_GATE_FEATURE_IDS = _TRUE_ORIGIN_GATES


@dataclass(frozen=True)
class OpportunityEvent:
    """Neutral identity wrapper around an event in an opportunity universe.

    This is an additive projection over a canonical row: ``opportunity_id`` is deliberately the existing
    ``setup_id`` so stored links and replay identities remain resolvable.  A different event source would use a new
    event-source/version, not mutate these identities.
    """

    opportunity_id: str
    decision_ts: str | None
    session_date: str | None
    instrument: str | None
    direction: str | None
    event_source: str = OPPORTUNITY_UNIVERSE_ID
    event_version: str = OPPORTUNITY_UNIVERSE_VERSION
    legacy_setup_id: str | None = None

    @classmethod
    def from_legacy_row(cls, row: dict[str, Any]) -> "OpportunityEvent":
        return cls(
            opportunity_id=str(row["setup_id"]),
            decision_ts=_iso(row.get("order_creation_ts")),
            session_date=_iso(row.get("session_date")),
            instrument=row.get("instrument"), direction=row.get("side"),
            legacy_setup_id=str(row["setup_id"]),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _iso(value: Any) -> str | None:
    if value is None:
        return None
    return value.isoformat() if hasattr(value, "isoformat") else str(value)


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def _value_key(value: Any) -> str:
    return _stable_json(value)


@dataclass(frozen=True, order=True)
class Predicate:
    feature_id: str
    operator: str
    value: Any

    def __post_init__(self) -> None:
        definition = get_feature_definition(self.feature_id)
        if not definition.point_in_time:
            raise ValueError(f"Feature '{self.feature_id}' is not point-in-time and cannot enter a SetupDefinition")
        if self.operator not in definition.allowed_operators:
            raise ValueError(
                f"Operator '{self.operator}' is not allowed for feature '{self.feature_id}'; "
                f"allowed: {list(definition.allowed_operators)}"
            )
        if self.value is None:
            raise ValueError(f"Predicate '{self.feature_id}' needs a value")

    @property
    def feature(self) -> FeatureDefinition:
        return get_feature_definition(self.feature_id)

    def canonical(self) -> dict[str, Any]:
        return {"feature_id": self.feature_id, "operator": self.operator, "value": self.value}

    def to_dict(self) -> dict[str, Any]:
        return {**self.canonical(), "feature": self.feature.to_dict()}


def canonicalize_predicates(predicates: Iterable[Predicate | dict[str, Any]]) -> tuple[Predicate, ...]:
    """Normalize conjunction order and reject duplicate feature predicates.

    Existing combination runs preserve their own predicate IDs and semantics.
    This applies only to V2 definitions, where one complete conjunction has a
    stable semantic identity regardless of picker order.
    """

    normalized: list[Predicate] = []
    seen: set[tuple[str, str, str]] = set()
    fields: set[str] = set()
    for raw in predicates:
        predicate = raw if isinstance(raw, Predicate) else Predicate(
            str(raw.get("feature_id", raw.get("field", ""))), str(raw.get("operator", "")), raw.get("value")
        )
        key = (predicate.feature_id, predicate.operator, _value_key(predicate.value))
        if key in seen:
            continue
        if predicate.feature_id in fields:
            raise ValueError(f"SetupDefinition cannot contain multiple predicates for '{predicate.feature_id}'")
        seen.add(key)
        fields.add(predicate.feature_id)
        normalized.append(predicate)
    return tuple(sorted(normalized, key=lambda p: (p.feature_id, p.operator, _value_key(p.value))))


def definition_id(opportunity_universe: str, predicates: Sequence[Predicate]) -> str:
    payload = {
        "catalog_version": CATALOG_VERSION,
        "opportunity_universe": opportunity_universe,
        "predicates": [predicate.canonical() for predicate in canonicalize_predicates(predicates)],
    }
    return "SD-" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class SetupDefinition:
    """A full, immutable conjunction of point-in-time predicates."""

    id: str
    name: str
    description: str
    opportunity_universe: str
    predicates: tuple[Predicate, ...]
    provenance: dict[str, Any]
    version: int = 1
    created_at: str | None = None

    @classmethod
    def build(
        cls,
        *,
        name: str,
        description: str = "",
        predicates: Iterable[Predicate | dict[str, Any]],
        opportunity_universe: str = OPPORTUNITY_UNIVERSE_ID,
        provenance: dict[str, Any] | None = None,
        version: int = 1,
        created_at: str | None = None,
    ) -> "SetupDefinition":
        if opportunity_universe != OPPORTUNITY_UNIVERSE_ID:
            raise ValueError(
                f"Unknown opportunity universe '{opportunity_universe}'. V2 currently supports only "
                f"'{OPPORTUNITY_UNIVERSE_ID}'."
            )
        if not name or not name.strip():
            raise ValueError("A SetupDefinition name is required")
        canonical = canonicalize_predicates(predicates)
        if not canonical:
            raise ValueError("A SetupDefinition requires at least one point-in-time predicate")
        return cls(
            id=definition_id(opportunity_universe, canonical), name=name.strip(), description=description.strip(),
            opportunity_universe=opportunity_universe, predicates=canonical,
            provenance=dict(provenance or {"kind": "manual"}), version=int(version), created_at=created_at,
        )

    @property
    def deployability(self) -> Deployability:
        return max((predicate.feature.deployability for predicate in self.predicates), key=_deployability_rank)

    @property
    def deployability_breakdown(self) -> dict[str, list[str]]:
        result = {level.value: [] for level in Deployability}
        for predicate in self.predicates:
            result[predicate.feature.deployability.value].append(predicate.feature_id)
        return {level: values for level, values in result.items() if values}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "opportunity_universe": {
                "id": self.opportunity_universe,
                "label": OPPORTUNITY_UNIVERSE_LABEL,
                "display_name": OPPORTUNITY_UNIVERSE_DISPLAY,
                "version": OPPORTUNITY_UNIVERSE_VERSION,
                "scope_note": "This universe holds only the events in the canonical setup table.",
            },
            "predicates": [predicate.to_dict() for predicate in self.predicates],
            "provenance": self.provenance,
            "version": self.version,
            "catalog_version": CATALOG_VERSION,
            "deployability": self.deployability.value,
            "deployability_breakdown": self.deployability_breakdown,
            "created_at": self.created_at,
        }


def _deployability_rank(level: Deployability) -> int:
    return {Deployability.MANUAL: 0, Deployability.ASSISTED: 1, Deployability.AUTOMATED: 2}[level]


def current_setup_definition() -> SetupDefinition:
    """The baseline setup (origin gates only), intentionally version-controlled."""

    return SetupDefinition.build(
        name=CURRENT_SETUP_NAME,
        description=CURRENT_SETUP_DESCRIPTION,
        predicates=[Predicate(feature_id, "=", True) for feature_id in _TRUE_ORIGIN_GATES],
        provenance={
            "kind": "canonical_baseline",
            "legacy_mapping": "opportunity_id == setup_id",
        },
    )


def init_setup_definition_tables(con: duckdb.DuckDBPyConnection) -> None:
    """Create additive immutable V2 storage; historical research tables are untouched."""

    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {SETUP_DEFINITIONS_TABLE} (
            setup_definition_id VARCHAR PRIMARY KEY,
            name VARCHAR NOT NULL,
            description VARCHAR NOT NULL,
            opportunity_universe VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            catalog_version VARCHAR NOT NULL,
            provenance_json VARCHAR NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """)
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {SETUP_PREDICATES_TABLE} (
            setup_definition_id VARCHAR NOT NULL,
            ordinal INTEGER NOT NULL,
            feature_id VARCHAR NOT NULL,
            operator VARCHAR NOT NULL,
            value_json VARCHAR NOT NULL,
            PRIMARY KEY (setup_definition_id, ordinal)
        )
    """)


# The dashboard serves requests on several threads, each with its own cursor.  A page that loads a setup
# fires several API calls at once, and the first of them saves the version-controlled current setup; without
# serialization two of them can both see "not saved yet" and both insert.  One process-wide lock makes the
# check-then-insert atomic (the semantic ID makes the second caller a no-op that returns the first record).
_SAVE_LOCK = threading.Lock()


def save_setup_definition(con: duckdb.DuckDBPyConnection, definition: SetupDefinition) -> SetupDefinition:
    """Persist a definition once. Existing semantic IDs are never overwritten."""

    with _SAVE_LOCK:
        return _save_setup_definition_locked(con, definition)


def _save_setup_definition_locked(con: duckdb.DuckDBPyConnection, definition: SetupDefinition) -> SetupDefinition:
    # The baseline setup is version-controlled: whichever route saves it first (a library action, a Research
    # result, a candidate promotion), the stored record is the canonical one, so its name never depends on the route.
    current = current_setup_definition()
    if definition.id == current.id:
        definition = current
    init_setup_definition_tables(con)
    existing = load_setup_definition(con, definition.id)
    if existing is not None:
        if [p.canonical() for p in existing.predicates] != [p.canonical() for p in definition.predicates]:
            raise RuntimeError(f"SetupDefinition ID collision for '{definition.id}'")
        return existing

    created_at = definition.created_at or datetime.now(timezone.utc).isoformat()
    con.execute("BEGIN TRANSACTION")
    try:
        con.execute(
            f"INSERT INTO {SETUP_DEFINITIONS_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            [definition.id, definition.name, definition.description, definition.opportunity_universe,
             definition.version, CATALOG_VERSION, _stable_json(definition.provenance), created_at],
        )
        con.executemany(
            f"INSERT INTO {SETUP_PREDICATES_TABLE} VALUES (?, ?, ?, ?, ?)",
            [(definition.id, index, predicate.feature_id, predicate.operator, _stable_json(predicate.value))
             for index, predicate in enumerate(definition.predicates)],
        )
        con.execute("COMMIT")
    except Exception:
        try:
            con.execute("ROLLBACK")
        except duckdb.Error:
            pass                                    # the failed COMMIT already ended the transaction
        raise
    return SetupDefinition(
        id=definition.id, name=definition.name, description=definition.description,
        opportunity_universe=definition.opportunity_universe, predicates=definition.predicates,
        provenance=definition.provenance, version=definition.version, created_at=created_at,
    )


def load_setup_definition(con: duckdb.DuckDBPyConnection, setup_definition_id: str) -> SetupDefinition | None:
    # A read never creates the store: a library that was never written holds no saved definitions.
    if not (table_exists(con, SETUP_DEFINITIONS_TABLE) and table_exists(con, SETUP_PREDICATES_TABLE)):
        return None
    row = con.execute(
        f"SELECT setup_definition_id, name, description, opportunity_universe, version, provenance_json, created_at "
        f"FROM {SETUP_DEFINITIONS_TABLE} WHERE setup_definition_id = ?", [setup_definition_id]
    ).fetchone()
    if row is None:
        return None
    predicates = con.execute(
        f"SELECT feature_id, operator, value_json FROM {SETUP_PREDICATES_TABLE} "
        "WHERE setup_definition_id = ? ORDER BY ordinal", [setup_definition_id]
    ).fetchall()
    return SetupDefinition(
        id=row[0], name=row[1], description=row[2], opportunity_universe=row[3], version=int(row[4]),
        predicates=canonicalize_predicates(Predicate(field, operator, json.loads(value)) for field, operator, value in predicates),
        provenance=json.loads(row[5]), created_at=row[6].isoformat() if row[6] else None,
    )


def ensure_current_setup_definition(con: duckdb.DuckDBPyConnection) -> SetupDefinition:
    return save_setup_definition(con, current_setup_definition())


def list_setup_definitions(con: duckdb.DuckDBPyConnection) -> list[dict[str, Any]]:
    """Return the immutable library, including the version-controlled current setup.

    A read: it never creates a table or inserts a row.  The current setup is defined in code, so it is listed (first, from
    code) even before anything has been saved; it is persisted only by an explicit save.
    """

    saved: list[SetupDefinition] = []
    if table_exists(con, SETUP_DEFINITIONS_TABLE) and table_exists(con, SETUP_PREDICATES_TABLE):
        rows = con.execute(
            f"SELECT setup_definition_id FROM {SETUP_DEFINITIONS_TABLE} ORDER BY created_at ASC, setup_definition_id ASC"
        ).fetchall()
        saved = [definition for definition in (load_setup_definition(con, row[0]) for row in rows) if definition is not None]
    current = current_setup_definition()
    if all(definition.id != current.id for definition in saved):
        saved.insert(0, current)
    return [definition.to_dict() for definition in saved]


def clone_setup_definition(definition: SetupDefinition, *, name: str, description: str | None = None) -> SetupDefinition:
    """Build an unsaved new definition without mutating its source."""

    return SetupDefinition.build(
        name=name, description=definition.description if description is None else description,
        predicates=definition.predicates, opportunity_universe=definition.opportunity_universe,
        provenance={"kind": "clone", "source_setup_definition_id": definition.id},
    )


def _predicate_sql(predicate: Predicate) -> tuple[str, list[Any]]:
    """Compile a catalog-validated predicate into allowlisted query SQL."""

    if predicate.feature_id in _TRUE_ORIGIN_GATES:
        # Every event in the canonical table passed its origin gates when it was written.
        return "TRUE", []

    from src.replay.slicing import FILTER_DEFINITIONS
    dimension = FILTER_DEFINITIONS.get(predicate.feature_id)
    if dimension is None:
        raise ValueError(f"Feature '{predicate.feature_id}' has no query adapter in the canonical opportunity universe")
    return dimension.predicate(predicate.operator, predicate.value)


def _matching_conditions(definition: SetupDefinition) -> tuple[str, list[Any]]:
    """Compile one definition once for match pages and parity proofs."""

    clauses: list[str] = []
    params: list[Any] = []
    for predicate in definition.predicates:
        sql, values = _predicate_sql(predicate)
        clauses.append(f"({sql})")
        params.extend(values)
    return " AND ".join(clauses) if clauses else "TRUE", params


# Chronological order of the legacy master event stream.  ``setup_sequence`` is
# defined over exactly this order (per session), so every consumer of matched
# opportunities -- match pages, the match resolver and the simulators -- shares it.
MATCH_ORDER_SQL = "s.session_date, s.order_creation_ts, s.setup_id"


def stop_ticks_select(con: duckdb.DuckDBPyConnection, *, required: bool = True) -> str:
    """SELECT expression for the structural stop in ticks, whichever column the source row carries.

    The shipped canonical schema calls it ``structural_stop_ticks``; compact historical/test
    adapters used ``stop_ticks``.  Read either without changing the immutable source row.  A
    display page requires the column (a missing stop geometry is never masked); the match
    resolver passes ``required=False`` because simulation reads stops from stored replay results.
    """

    schema = {column[0] for column in con.execute("SELECT * FROM setups_sequenced LIMIT 0").description}
    if "structural_stop_ticks" in schema:
        return "s.structural_stop_ticks AS stop_ticks"
    if "stop_ticks" in schema:
        return "s.stop_ticks"
    if required:
        raise ValueError("Legacy opportunity universe has no structural stop tick column")
    return "NULL AS stop_ticks"


def build_match_query(
    con: duckdb.DuckDBPyConnection,
    definition: SetupDefinition,
    *,
    session_start: Any = None,
    session_end: Any = None,
    read_only: bool = False,
) -> tuple[str, list[Any]]:
    """``FROM ... WHERE ...`` fragment (alias ``s``) selecting a definition's matched opportunities.

    This is the single compilation of a saved definition into a membership query.  Predicates come
    only from catalog-validated :class:`Predicate` objects; callers never supply SQL.  The optional
    bounds are inclusive ``session_date`` limits. ``read_only=True`` refuses missing
    derived relations rather than creating them; existing callers retain initialization behavior.
    """

    if definition.opportunity_universe != OPPORTUNITY_UNIVERSE_ID:
        raise ValueError(f"Unsupported opportunity universe '{definition.opportunity_universe}'")
    from src.research.feature_schema import FEATURE_VERSION, init_setup_features_table

    # Both exist on any initialised dashboard database; they are (re)created only when absent, never on every read.
    if not table_exists(con, "setup_features"):
        if read_only:
            raise ValueError("Saved setup matching requires existing setup_features; build features separately")
        init_setup_features_table(con)
    where, predicate_params = _matching_conditions(definition)
    params: list[Any] = [FEATURE_VERSION, *predicate_params]
    joins = "LEFT JOIN setup_features f ON f.setup_id = s.setup_id AND f.feature_version = ?"
    clauses = [f"({where})"]
    if session_start is not None:
        clauses.append("s.session_date >= ?")
        params.append(str(session_start))
    if session_end is not None:
        clauses.append("s.session_date <= ?")
        params.append(str(session_end))
    return f"FROM setups_sequenced s {joins} WHERE {' AND '.join(clauses)}", params


def matching_summary(con: duckdb.DuckDBPyConnection, definition: SetupDefinition) -> dict[str, Any]:
    """How many opportunities match, and the session dates they span (one read-only query)."""

    base, params = build_match_query(con, definition)
    total, first, last = con.execute(f"SELECT count(*), min(s.session_date), max(s.session_date) {base}", params).fetchone()
    return {
        "count": int(total),
        "first_session": None if first is None else first.isoformat(),
        "last_session": None if last is None else last.isoformat(),
    }


def matching_opportunity_page(
    con: duckdb.DuckDBPyConnection,
    definition: SetupDefinition,
    *,
    limit: int = 100,
    offset: int = 0,
) -> dict[str, Any]:
    """Bounded server-side match view over the master chronological event stream."""

    limit = max(1, min(int(limit), 500))
    offset = max(0, int(offset))
    base, params = build_match_query(con, definition)
    total = int(con.execute(f"SELECT count(*) {base}", params).fetchone()[0])
    stop_sql = stop_ticks_select(con)
    columns = (
        "s.setup_id AS opportunity_id, s.setup_id AS legacy_setup_id, s.session_date, s.side, s.instrument, "
        f"s.signal_ts, s.confirm_ts, s.order_creation_ts, {stop_sql}, s.setup_sequence AS legacy_setup_sequence"
    )
    page = con.execute(
        f"SELECT {columns} {base} ORDER BY {MATCH_ORDER_SQL} LIMIT ? OFFSET ?", params + [limit, offset]
    )
    names = [column[0] for column in page.description]
    rows = [dict(zip(names, record)) for record in page.fetchall()]
    for row in rows:
        event = OpportunityEvent.from_legacy_row({
            "setup_id": row["legacy_setup_id"], "order_creation_ts": row["order_creation_ts"],
            "session_date": row["session_date"], "instrument": row["instrument"], "side": row["side"],
        })
        for key, value in list(row.items()):
            if hasattr(value, "isoformat"):
                row[key] = value.isoformat()
        row["event_source"] = event.event_source
        row["event_version"] = event.event_version
    return {"total": total, "limit": limit, "offset": offset, "rows": rows, "has_more": offset + len(rows) < total}


def parity_report(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Exact database parity evidence for the baseline setup."""

    definition = current_setup_definition()
    matches = matching_opportunity_page(con, definition, limit=1)
    legacy_count = int(con.execute("SELECT count(*) FROM setups_sequenced").fetchone()[0])
    where, params = _matching_conditions(definition)
    schema = {column[0] for column in con.execute("SELECT * FROM setups_sequenced LIMIT 0").description}
    stop_column = "structural_stop_ticks" if "structural_stop_ticks" in schema else "stop_ticks"
    entry_column = "s.entry_ticks" if "entry_ticks" in schema else "NULL"

    def _difference_count(columns: str) -> tuple[int, int]:
        legacy = f"SELECT {columns} FROM setups_sequenced s"
        explicit = f"SELECT {columns} FROM setups_sequenced s WHERE {where}"
        missing = int(con.execute(f"SELECT count(*) FROM ({legacy} EXCEPT {explicit})", params).fetchone()[0])
        extra = int(con.execute(f"SELECT count(*) FROM ({explicit} EXCEPT {legacy})", params).fetchone()[0])
        return missing, extra

    identity_missing, identity_extra = _difference_count("s.setup_id")
    timing_missing, timing_extra = _difference_count("s.setup_id, s.signal_ts, s.confirm_ts, s.order_creation_ts")
    direction_missing, direction_extra = _difference_count("s.setup_id, s.side, s.instrument")
    stop_missing, stop_extra = _difference_count(f"s.setup_id, {entry_column}, s.{stop_column}, s.risk_ticks")
    sequence_missing, sequence_extra = _difference_count("s.setup_id, s.setup_sequence, s.order_creation_ts")
    legacy_range = con.execute("SELECT min(session_date), max(session_date) FROM setups_sequenced").fetchone()
    explicit_range = con.execute(
        f"SELECT min(s.session_date), max(s.session_date) FROM setups_sequenced s WHERE {where}", params
    ).fetchone()
    def _equal_difference(missing: int, extra: int) -> dict[str, Any]:
        return {"missing": missing, "extra": extra, "equal": missing == 0 and extra == 0}

    comparisons = {
        "count": {"legacy": legacy_count, "explicit": matches["total"], "equal": legacy_count == matches["total"]},
        "session_range": {"legacy": [_iso(value) for value in legacy_range], "explicit": [_iso(value) for value in explicit_range], "equal": legacy_range == explicit_range},
        "identity_mapping": {"legacy": "setup_id", "explicit": "opportunity_id == legacy_setup_id == setup_id", **_equal_difference(identity_missing, identity_extra)},
        "timestamps": {"legacy": "signal_ts, confirm_ts, order_creation_ts", "explicit": "same fields on matched events", **_equal_difference(timing_missing, timing_extra)},
        "direction": {"legacy": "side, instrument", "explicit": "same fields on matched events", **_equal_difference(direction_missing, direction_extra)},
        "stop_geometry": {"legacy": f"entry_ticks, {stop_column}, risk_ticks", "explicit": "same fields on matched events", **_equal_difference(stop_missing, stop_extra)},
        "event_ordering": {"legacy": "order_creation_ts, setup_id", "explicit": "same master-stream ordering", **_equal_difference(sequence_missing, sequence_extra)},
        "legacy_sequence": {"legacy": "ROW_NUMBER by session_date/order_creation_ts/setup_id", "explicit": "exposed unchanged as legacy_setup_sequence", **_equal_difference(sequence_missing, sequence_extra)},
    }
    return {
        "setup_definition": definition.to_dict(),
        "comparisons": comparisons,
        "parity": all(item["equal"] for item in comparisons.values()),
        "origin_gate_audit": origin_gate_audit(con),
    }


def origin_gate_audit(con: duckdb.DuckDBPyConnection) -> dict[str, Any]:
    """Re-check, from stored columns only, what each origin gate implies.

    The baseline setup's origin gates compile to a constant because the universe is the canonical table itself, so
    membership parity alone is tautological.  This audit is the independent evidence: every violation count must be 0.
    """

    description = con.execute("SELECT * FROM setups_sequenced LIMIT 0").description
    types = {column[0]: str(column[1]) for column in description}
    checks: dict[str, dict[str, Any]] = {}

    def _count(name: str, gate: str, needs: Sequence[str], where: str) -> None:
        if not all(column in types for column in needs):
            checks[name] = {"gate": gate, "violations": None, "status": "column_unavailable"}
            return
        violations = int(con.execute(f"SELECT count(*) FROM setups_sequenced s WHERE {where}").fetchone()[0])
        checks[name] = {"gate": gate, "violations": violations, "status": "ok" if violations == 0 else "violated"}

    _count("confirm_not_before_signal", "origin.signal_event", ["signal_ts", "confirm_ts"],
           "s.confirm_ts < s.signal_ts")
    _count("order_created_one_minute_after_confirm", "origin.signal_event", ["confirm_ts", "order_creation_ts"],
           "s.order_creation_ts <> s.confirm_ts + INTERVAL 1 MINUTE")
    _count("positive_risk", "origin.positive_structural_risk", ["risk_ticks"],
           "s.risk_ticks IS NULL OR s.risk_ticks <= 0")
    _count("setup_id_unique", "identity", ["setup_id"],
           "s.setup_id IN (SELECT setup_id FROM setups_sequenced GROUP BY setup_id HAVING count(*) > 1)")
    return {"checks": checks, "all_clear": all(item["status"] != "violated" for item in checks.values())}


def candidate_setup_definition(
    con: duckdb.DuckDBPyConnection, run_id: str, candidate_id: str, *, name: str | None = None
) -> SetupDefinition:
    """Expand a frozen historical candidate into its full V2 setup conjunction."""

    # Read the immutable stored candidate payload directly.  The public
    # Combination Store reader initializes tables defensively, which is useful
    # for normal dashboard startup but emits CREATE statements and therefore
    # cannot be used by read-only audit connections.
    try:
        row = con.execute(
            "SELECT predicate_spec_json FROM combination_results WHERE run_id = ? AND candidate_id = ?",
            [run_id, candidate_id],
        ).fetchone()
    except duckdb.Error as exc:
        raise ValueError("Combination Research result store is unavailable") from exc
    if row is None:
        raise KeyError(f"Candidate '{candidate_id}' not found in run '{run_id}'")
    added = [Predicate(item["field"], item["operator"], item["value"]) for item in json.loads(row[0])]
    full = [Predicate(feature_id, "=", True) for feature_id in _TRUE_ORIGIN_GATES] + added
    return SetupDefinition.build(
        name=name or f"Candidate {candidate_id}",
        description="Full V2 setup expanded from a frozen historical Combination Research candidate.",
        predicates=full,
        provenance={"kind": "promoted_candidate", "source_run_id": run_id, "source_candidate_id": candidate_id,
                    "candidate_added_predicate_count": len(added), "base_predicate_count": len(_TRUE_ORIGIN_GATES)},
    )
