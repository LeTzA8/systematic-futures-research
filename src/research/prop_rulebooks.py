"""Reusable Prop rulebooks: *the rules of an evaluation account*, independent of any setup, risk policy or run.

A :class:`PropRulebookDefinition` is the saved, immutable form of the existing :class:`~src.research.prop_simulator.PropRuleBook`.
It adds identity, a human name, provenance and storage; it does **not** reimplement any account rule: ``to_prop_rulebook()``
returns the simulator's own object and validation is that object's own validation (positive balance/target/MLL, MLL below
the balance, supported trailing modes, a lock only on a trailing mode and not below the initial threshold, a positive DLL).

Identity
--------
``rulebook_definition_id`` is ``PR-`` plus a hash of the canonical rule VALUES -- never the name or the notes.  Saving the
same values under another name resolves to the first saved record (the rule SetupDefinitions and RiskPolicies follow), and a
saved rulebook is never edited in place: to change a value, clone it into a draft and save a new definition.

Reproducibility
---------------
A saved ID is a convenience and provenance, never the only source of a run's meaning.  A Simulation or Research run always
carries the FULL rulebook values (``PropRuleBook.to_dict()``), so creating, renaming or cloning a rulebook later can never
change what a historical run meant.

Built-in templates (``custom_50k`` ...) are code-registered, not stored.  Only user-saved definitions are persisted, in
``prop_rulebook_definitions_v1`` (additive; no existing table is touched).  Reads never create the table; only a save does.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import threading
from typing import Any, Mapping

import duckdb

from src.research.prop_simulator import PROP_RULEBOOK_PRESETS, PropConfigError, PropRuleBook, TRAILING_STATIC
from src.research.store_utils import table_exists

RULEBOOK_TABLE = "prop_rulebook_definitions_v1"
RULEBOOK_VERSION = 1

# The rule values: the whole of an account rulebook, and everything identity is hashed from.
RULE_FIELDS = (
    "starting_balance_usd", "profit_target_usd", "max_loss_usd", "trailing_mode", "trailing_lock_threshold_usd",
    "daily_loss_limit_usd", "minimum_trading_days",
)


class PropRulebookError(ValueError):
    """Invalid rulebook values or an unsupported rule."""


class PropRulebookNotFoundError(KeyError):
    """No built-in template or saved rulebook has this ID."""


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _canonical_values(values: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the raw values through the simulator's own rulebook and return its normalized rule values."""
    unknown = sorted(set(values) - set(RULE_FIELDS))
    if unknown:
        raise PropRulebookError(f"Unknown rulebook field(s): {', '.join(unknown)}")
    missing = [name for name in ("starting_balance_usd", "profit_target_usd", "max_loss_usd") if values.get(name) in (None, "")]
    if missing:
        raise PropRulebookError(f"Missing rulebook field(s): {', '.join(missing)}")

    def blank_to_none(value: Any) -> Any:
        return None if value in (None, "", "off", "none") else value

    try:
        book = PropRuleBook(
            rulebook_id="validation", display_name="validation",
            starting_balance_usd=values["starting_balance_usd"], profit_target_usd=values["profit_target_usd"],
            max_loss_usd=values["max_loss_usd"], trailing_mode=values.get("trailing_mode") or TRAILING_STATIC,
            trailing_lock_threshold_usd=blank_to_none(values.get("trailing_lock_threshold_usd")),
            daily_loss_limit_usd=blank_to_none(values.get("daily_loss_limit_usd")),
            minimum_trading_days=int(values.get("minimum_trading_days") or 0),
        )
    except (PropConfigError, TypeError, ValueError) as exc:
        raise PropRulebookError(str(exc)) from exc
    return {name: getattr(book, name) for name in RULE_FIELDS}


def rulebook_definition_id(values: Mapping[str, Any]) -> str:
    """``PR-`` + hash of the canonical rule values (name-free)."""
    return "PR-" + hashlib.sha256(_stable_json(_canonical_values(values)).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class PropRulebookDefinition:
    id: str
    name: str
    values: Mapping[str, Any]
    notes: str = ""
    provenance: Mapping[str, Any] | None = None
    version: int = RULEBOOK_VERSION
    created_at: str | None = None
    builtin: bool = False
    template_key: str | None = None

    @classmethod
    def build(
        cls,
        *,
        name: str,
        values: Mapping[str, Any],
        notes: str = "",
        provenance: Mapping[str, Any] | None = None,
        builtin: bool = False,
        template_key: str | None = None,
        created_at: str | None = None,
    ) -> "PropRulebookDefinition":
        if not name or not str(name).strip():
            raise PropRulebookError("A rulebook name is required")
        canonical = _canonical_values(values)
        return cls(
            id=rulebook_definition_id(canonical), name=str(name).strip(), values=canonical, notes=str(notes or "").strip(),
            provenance=dict(provenance or {"kind": "manual"}), created_at=created_at, builtin=builtin, template_key=template_key,
        )

    @classmethod
    def from_prop_rulebook(
        cls, book: PropRuleBook, *, name: str | None = None, provenance: Mapping[str, Any] | None = None,
        builtin: bool = False, template_key: str | None = None,
    ) -> "PropRulebookDefinition":
        return cls.build(
            name=name or book.display_name, values={field: getattr(book, field) for field in RULE_FIELDS}, notes=book.notes,
            provenance=provenance, builtin=builtin, template_key=template_key,
        )

    # ---- views ----------------------------------------------------------------------------------------------------

    @property
    def rulebook_id(self) -> str:
        """The ID editors select and ``PropRuleBook.rulebook_id`` carries: a template key, or the saved semantic ID."""
        return self.template_key or self.id

    def to_prop_rulebook(self) -> PropRuleBook:
        """The existing simulator object this definition denotes (full values, never a reference)."""
        return PropRuleBook(
            rulebook_id=self.rulebook_id, display_name=self.name, notes=self.notes, is_official=False,
            **{field: self.values[field] for field in RULE_FIELDS},
        )

    def semantic(self) -> dict[str, Any]:
        """Name-free canonical form: what identity is keyed on."""
        return {field: self.values[field] for field in RULE_FIELDS}

    def describe(self) -> str:
        v = self.values
        trailing = "static drawdown" if v["trailing_mode"] == TRAILING_STATIC else f"{v['trailing_mode']} trailing" + (
            "" if v["trailing_lock_threshold_usd"] is None else f", locks at ${v['trailing_lock_threshold_usd']:,.0f}")
        dll = "DLL off" if v["daily_loss_limit_usd"] is None else f"DLL ${v['daily_loss_limit_usd']:,.0f} session lockout"
        return (f"${v['starting_balance_usd']:,.0f} start · ${v['profit_target_usd']:,.0f} target · MLL ${v['max_loss_usd']:,.0f} · "
                f"{trailing} · {dll} · {v['minimum_trading_days']} minimum trading days")

    def to_dict(self) -> dict[str, Any]:
        """The ``PropRuleBook.to_dict()`` shape (so existing editors keep working) plus identity and provenance."""
        return {
            **self.to_prop_rulebook().to_dict(),
            "id": self.id,
            "name": self.name,
            "label": self.describe(),
            "builtin": self.builtin,
            "template_key": self.template_key,
            "provenance": dict(self.provenance or {}),
            "version": self.version,
            "created_at": self.created_at,
            "immutable": True,
        }


# ---------------------------------------------------------------------------
# Built-in templates (code-registered; the values are exactly PROP_RULEBOOK_PRESETS)
# ---------------------------------------------------------------------------


def _builtin_templates() -> tuple[PropRulebookDefinition, ...]:
    return tuple(
        PropRulebookDefinition.from_prop_rulebook(
            book, provenance={"kind": "builtin_template", "template_key": key}, builtin=True, template_key=key,
        )
        for key, book in PROP_RULEBOOK_PRESETS.items()
    )


BUILTIN_PROP_RULEBOOKS: tuple[PropRulebookDefinition, ...] = _builtin_templates()


def builtin_by_id() -> dict[str, PropRulebookDefinition]:
    return {definition.id: definition for definition in BUILTIN_PROP_RULEBOOKS}


def builtin_by_template_key(key: str) -> PropRulebookDefinition | None:
    return next((definition for definition in BUILTIN_PROP_RULEBOOKS if definition.template_key == key), None)


# ---------------------------------------------------------------------------
# Storage (additive, immutable; reads never create the table)
# ---------------------------------------------------------------------------


def init_prop_rulebook_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RULEBOOK_TABLE} (
            rulebook_definition_id VARCHAR PRIMARY KEY,
            name VARCHAR NOT NULL,
            starting_balance_usd DOUBLE NOT NULL,
            profit_target_usd DOUBLE NOT NULL,
            max_loss_usd DOUBLE NOT NULL,
            trailing_mode VARCHAR NOT NULL,
            trailing_lock_threshold_usd DOUBLE,
            daily_loss_limit_usd DOUBLE,
            minimum_trading_days INTEGER NOT NULL,
            notes VARCHAR NOT NULL,
            provenance_json VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """)


_COLUMNS = (
    "rulebook_definition_id, name, starting_balance_usd, profit_target_usd, max_loss_usd, trailing_mode, "
    "trailing_lock_threshold_usd, daily_loss_limit_usd, minimum_trading_days, notes, provenance_json, version, created_at"
)


def _row_to_definition(row: tuple[Any, ...]) -> PropRulebookDefinition:
    values = {
        "starting_balance_usd": float(row[2]), "profit_target_usd": float(row[3]), "max_loss_usd": float(row[4]),
        "trailing_mode": row[5], "trailing_lock_threshold_usd": None if row[6] is None else float(row[6]),
        "daily_loss_limit_usd": None if row[7] is None else float(row[7]), "minimum_trading_days": int(row[8]),
    }
    return PropRulebookDefinition(
        id=row[0], name=row[1], values=values, notes=row[9], provenance=json.loads(row[10]), version=int(row[11]),
        created_at=row[12].astimezone(timezone.utc).isoformat() if row[12] else None,
    )


_SAVE_LOCK = threading.Lock()   # check-then-insert must be atomic across the dashboard's request threads


def save_prop_rulebook(con: duckdb.DuckDBPyConnection, definition: PropRulebookDefinition) -> PropRulebookDefinition:
    """Persist once.  An existing semantic ID (built-in or saved) is returned unchanged, never overwritten."""

    builtin = builtin_by_id().get(definition.id)
    if builtin is not None:
        return builtin
    with _SAVE_LOCK:
        init_prop_rulebook_table(con)
        existing = load_prop_rulebook(con, definition.id)
        if existing is not None:
            return existing
        created_at = definition.created_at or datetime.now(timezone.utc).isoformat()
        v = definition.values
        con.execute(
            f"INSERT INTO {RULEBOOK_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [definition.id, definition.name, v["starting_balance_usd"], v["profit_target_usd"], v["max_loss_usd"],
             v["trailing_mode"], v["trailing_lock_threshold_usd"], v["daily_loss_limit_usd"], v["minimum_trading_days"],
             definition.notes, _stable_json(dict(definition.provenance or {})), definition.version, created_at],
        )
    return replace(definition, created_at=created_at)


def load_prop_rulebook(con: duckdb.DuckDBPyConnection, identifier: str) -> PropRulebookDefinition | None:
    """A built-in template (by key or semantic ID) or a saved rulebook by exact ID; ``None`` when absent."""

    builtin = builtin_by_id().get(identifier) or builtin_by_template_key(identifier)
    if builtin is not None:
        return builtin
    if not table_exists(con, RULEBOOK_TABLE):
        return None
    row = con.execute(f"SELECT {_COLUMNS} FROM {RULEBOOK_TABLE} WHERE rulebook_definition_id = ?", [identifier]).fetchone()
    return None if row is None else _row_to_definition(row)


def require_prop_rulebook(con: duckdb.DuckDBPyConnection, identifier: str) -> PropRulebookDefinition:
    definition = load_prop_rulebook(con, identifier)
    if definition is None:
        raise PropRulebookNotFoundError(f"Prop rulebook '{identifier}' not found")
    return definition


def list_prop_rulebooks(con: duckdb.DuckDBPyConnection) -> list[PropRulebookDefinition]:
    """Built-in templates first (fixed order), then saved rulebooks oldest first."""

    if not table_exists(con, RULEBOOK_TABLE):
        return list(BUILTIN_PROP_RULEBOOKS)
    rows = con.execute(f"SELECT {_COLUMNS} FROM {RULEBOOK_TABLE} ORDER BY created_at ASC, rulebook_definition_id ASC").fetchall()
    builtin_ids = set(builtin_by_id())
    saved = [_row_to_definition(row) for row in rows if row[0] not in builtin_ids]
    return [*BUILTIN_PROP_RULEBOOKS, *saved]


def clone_prop_rulebook(
    source: PropRulebookDefinition, *, name: str, values: Mapping[str, Any] | None = None, notes: str | None = None,
) -> PropRulebookDefinition:
    """Unsaved draft derived from ``source`` (optionally with changed values); the source is never modified."""

    return PropRulebookDefinition.build(
        name=name, values=dict(source.values) if values is None else {**source.values, **values},
        notes=source.notes if notes is None else notes,
        provenance={"kind": "clone", "source_rulebook_definition_id": source.id},
    )
