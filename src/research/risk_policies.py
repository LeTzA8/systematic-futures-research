"""Risk policy definitions: *how much capital is risked on a trade*, independent of any setup.

A :class:`RiskPolicyDefinition` is the saved, immutable form of the two runtime policies that
``prop_simulator`` already implements (``FixedDollarRiskPolicy`` and ``RemainingBufferRiskPolicy``).
It adds identity, a human name, provenance and storage; it does **not** reimplement sizing: ``runtime()``
returns the existing policy object, and validation is that object's own validation.

Identity
--------
``risk_policy_id`` is ``RP-`` plus a hash of the policy ``type`` and canonical ``parameters`` -- never
its name.  Saving the same parameters under another name resolves to the first saved record (the
same rule SetupDefinitions follow), so a result keyed by ``risk_policy_id`` is reproducible and a
rename can never change what a simulation meant.  A saved policy is never edited in place: to change
a value, clone it into a draft and save a new definition.

Built-in presets are code-registered (not stored), so they exist before any database write.  Only
user-saved policies are persisted, in ``risk_policy_definitions_v1`` (additive; no other table is touched).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import datetime, timezone
import hashlib
import json
import threading
from typing import Any, Mapping

import duckdb

from src.research.store_utils import table_exists
from src.research.prop_simulator import (
    CURRENT_RISK_PRESET_ID,
    FixedDollarRiskPolicy,
    PropConfigError,
    RISK_POLICY_PRESETS,
    RemainingBufferRiskPolicy,
    RiskPolicy,
)

RISK_POLICY_TABLE = "risk_policy_definitions_v1"
RISK_POLICY_VERSION = 1

TYPE_FIXED = "fixed"
TYPE_BUFFER = "buffer_divisor"

# Types double as the ``policy`` discriminator of the existing runtime ``to_dict()`` payloads.
RISK_POLICY_TYPES: Mapping[str, dict[str, Any]] = {
    TYPE_FIXED: {
        "label": "Fixed Dollar",
        "description": "The same dollar risk budget for every trade.",
        "parameters": ("risk_usd",),
        "needs_account": False,
    },
    TYPE_BUFFER: {
        "label": "Remaining Buffer / Divisor + Floor",
        "description": "max(remaining MLL buffer / divisor, minimum risk). Needs an account rulebook, so it is Prop Evaluation only.",
        "parameters": ("divisor", "floor_usd"),
        "needs_account": True,
    },
}


class RiskPolicyError(ValueError):
    """Invalid risk policy type or parameters."""


class RiskPolicyNotFoundError(KeyError):
    """No built-in or saved risk policy has this exact ID."""


def _stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _canonical_parameters(policy_type: str, parameters: Mapping[str, Any]) -> dict[str, float]:
    spec = RISK_POLICY_TYPES.get(policy_type)
    if spec is None:
        raise RiskPolicyError(f"Unknown risk policy type '{policy_type}'. Supported: {', '.join(RISK_POLICY_TYPES)}")
    expected = spec["parameters"]
    unknown = sorted(set(parameters) - set(expected))
    if unknown:
        raise RiskPolicyError(f"Unknown parameter(s) for {spec['label']}: {', '.join(unknown)}")
    missing = [name for name in expected if parameters.get(name) in (None, "")]
    if missing:
        raise RiskPolicyError(f"Missing parameter(s) for {spec['label']}: {', '.join(missing)}")
    values = {name: parameters[name] for name in expected}
    try:
        # The runtime policy owns the numeric rules (positive risk, positive divisor, non-negative floor,
        # finite values); constructing it is the validation.
        runtime = _build_runtime(policy_type, values)
    except PropConfigError as exc:
        raise RiskPolicyError(str(exc)) from exc
    return {name: float(getattr(runtime, name)) for name in expected}


def _build_runtime(policy_type: str, values: Mapping[str, Any]) -> RiskPolicy:
    if policy_type == TYPE_FIXED:
        return FixedDollarRiskPolicy(values["risk_usd"])
    return RemainingBufferRiskPolicy(values["divisor"], values["floor_usd"])


def risk_policy_id(policy_type: str, parameters: Mapping[str, float]) -> str:
    payload = {"type": policy_type, "parameters": dict(sorted(parameters.items()))}
    return "RP-" + hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class RiskPolicyDefinition:
    id: str
    name: str
    type: str
    parameters: Mapping[str, float]
    provenance: Mapping[str, Any]
    version: int = RISK_POLICY_VERSION
    created_at: str | None = None
    builtin: bool = False

    @classmethod
    def build(
        cls,
        *,
        name: str,
        type: str,  # noqa: A002 - mirrors the stored column and API field
        parameters: Mapping[str, Any],
        provenance: Mapping[str, Any] | None = None,
        builtin: bool = False,
        created_at: str | None = None,
    ) -> "RiskPolicyDefinition":
        if not name or not str(name).strip():
            raise RiskPolicyError("A risk policy name is required")
        policy_type = str(type or "").strip().lower()
        canonical = _canonical_parameters(policy_type, parameters)
        return cls(
            id=risk_policy_id(policy_type, canonical), name=str(name).strip(), type=policy_type,
            parameters=canonical, provenance=dict(provenance or {"kind": "manual"}),
            created_at=created_at, builtin=builtin,
        )

    @classmethod
    def from_runtime(cls, policy: RiskPolicy, *, name: str | None = None, provenance: Mapping[str, Any] | None = None) -> "RiskPolicyDefinition":
        data = policy.to_dict()
        kind = data.pop("policy")
        return cls.build(name=name or policy.describe(), type=kind, parameters=data, provenance=provenance)

    @property
    def type_label(self) -> str:
        return str(RISK_POLICY_TYPES[self.type]["label"])

    @property
    def needs_account(self) -> bool:
        return bool(RISK_POLICY_TYPES[self.type]["needs_account"])

    def runtime(self) -> RiskPolicy:
        """The existing simulator policy object this definition denotes."""

        return _build_runtime(self.type, self.parameters)

    def describe(self) -> str:
        return self.runtime().describe()

    def semantic(self) -> dict[str, Any]:
        """Name-free canonical form: what simulation identity and result provenance are keyed on."""

        return {"type": self.type, "parameters": dict(sorted(self.parameters.items()))}

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "type": self.type,
            "type_label": self.type_label,
            "parameters": dict(self.parameters),
            "label": self.describe(),
            "needs_account": self.needs_account,
            "builtin": self.builtin,
            "provenance": dict(self.provenance),
            "version": self.version,
            "created_at": self.created_at,
            "immutable": True,
        }


# ---------------------------------------------------------------------------
# Built-in presets (code-registered; behaviour identical to RISK_POLICY_PRESETS)
# ---------------------------------------------------------------------------

def _builtin_presets() -> tuple[RiskPolicyDefinition, ...]:
    # The existing "current" preset (Buffer / 3, $300 floor) leads, then the remaining presets in registry order.
    ordered = [CURRENT_RISK_PRESET_ID] + [key for key in RISK_POLICY_PRESETS if key != CURRENT_RISK_PRESET_ID]
    out = []
    for key in ordered:
        label, policy = RISK_POLICY_PRESETS[key]
        out.append(replace(
            RiskPolicyDefinition.from_runtime(policy, name=label, provenance={"kind": "builtin_preset", "preset_key": key}),
            builtin=True,
        ))
    return tuple(out)


BUILTIN_RISK_POLICIES: tuple[RiskPolicyDefinition, ...] = _builtin_presets()


def builtin_by_id() -> dict[str, RiskPolicyDefinition]:
    return {policy.id: policy for policy in BUILTIN_RISK_POLICIES}


def builtin_by_preset_key(key: str) -> RiskPolicyDefinition | None:
    for policy in BUILTIN_RISK_POLICIES:
        if policy.provenance.get("preset_key") == key:
            return policy
    return None


# The defaults the existing Prop (Buffer / 3, $300 floor) and Strategy ($300 net-R sizing) pages used.
DEFAULT_PROP_RISK_POLICY_ID = builtin_by_preset_key(CURRENT_RISK_PRESET_ID).id
DEFAULT_STRATEGY_RISK_POLICY_ID = builtin_by_preset_key("fixed_300").id


# ---------------------------------------------------------------------------
# Storage (additive, immutable)
# ---------------------------------------------------------------------------


def init_risk_policy_table(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(f"""
        CREATE TABLE IF NOT EXISTS {RISK_POLICY_TABLE} (
            risk_policy_id VARCHAR PRIMARY KEY,
            name VARCHAR NOT NULL,
            policy_type VARCHAR NOT NULL,
            parameters_json VARCHAR NOT NULL,
            provenance_json VARCHAR NOT NULL,
            version INTEGER NOT NULL,
            created_at TIMESTAMPTZ NOT NULL
        )
    """)


def _row_to_definition(row: tuple[Any, ...]) -> RiskPolicyDefinition:
    return RiskPolicyDefinition(
        id=row[0], name=row[1], type=row[2], parameters=json.loads(row[3]), provenance=json.loads(row[4]),
        version=int(row[5]), created_at=row[6].astimezone(timezone.utc).isoformat() if row[6] else None,
    )


_SAVE_LOCK = threading.Lock()   # check-then-insert must be atomic across the dashboard's request threads


def save_risk_policy(con: duckdb.DuckDBPyConnection, definition: RiskPolicyDefinition) -> RiskPolicyDefinition:
    """Persist once.  An existing semantic ID (built-in or saved) is returned unchanged, never overwritten."""

    builtin = builtin_by_id().get(definition.id)
    if builtin is not None:
        return builtin
    with _SAVE_LOCK:
        init_risk_policy_table(con)
        existing = load_risk_policy(con, definition.id)
        if existing is not None:
            return existing
        created_at = definition.created_at or datetime.now(timezone.utc).isoformat()
        con.execute(
            f"INSERT INTO {RISK_POLICY_TABLE} VALUES (?, ?, ?, ?, ?, ?, ?)",
            [definition.id, definition.name, definition.type, _stable_json(dict(definition.parameters)),
             _stable_json(dict(definition.provenance)), definition.version, created_at],
        )
    return RiskPolicyDefinition(
        id=definition.id, name=definition.name, type=definition.type, parameters=definition.parameters,
        provenance=definition.provenance, version=definition.version, created_at=created_at,
    )


def load_risk_policy(con: duckdb.DuckDBPyConnection, policy_id: str) -> RiskPolicyDefinition | None:
    """Built-in or saved definition by exact ID (``None`` when absent)."""

    builtin = builtin_by_id().get(policy_id)
    if builtin is not None:
        return builtin
    if not table_exists(con, RISK_POLICY_TABLE):          # a read never creates the store; only a save does
        return None
    row = con.execute(
        f"SELECT risk_policy_id, name, policy_type, parameters_json, provenance_json, version, created_at "
        f"FROM {RISK_POLICY_TABLE} WHERE risk_policy_id = ?", [policy_id],
    ).fetchone()
    return None if row is None else _row_to_definition(row)


def require_risk_policy(con: duckdb.DuckDBPyConnection, policy_id: str) -> RiskPolicyDefinition:
    definition = load_risk_policy(con, policy_id)
    if definition is None:
        raise RiskPolicyNotFoundError(f"Risk policy '{policy_id}' not found")
    return definition


def list_risk_policies(con: duckdb.DuckDBPyConnection) -> list[RiskPolicyDefinition]:
    """Built-in presets first (fixed order), then saved policies oldest first."""

    if not table_exists(con, RISK_POLICY_TABLE):
        return list(BUILTIN_RISK_POLICIES)
    rows = con.execute(
        f"SELECT risk_policy_id, name, policy_type, parameters_json, provenance_json, version, created_at "
        f"FROM {RISK_POLICY_TABLE} ORDER BY created_at ASC, risk_policy_id ASC"
    ).fetchall()
    builtin_ids = {policy.id for policy in BUILTIN_RISK_POLICIES}
    saved = [_row_to_definition(row) for row in rows if row[0] not in builtin_ids]
    return [*BUILTIN_RISK_POLICIES, *saved]


def clone_risk_policy(
    source: RiskPolicyDefinition, *, name: str, parameters: Mapping[str, Any] | None = None,
) -> RiskPolicyDefinition:
    """Unsaved draft derived from ``source``; the source is never modified."""

    return RiskPolicyDefinition.build(
        name=name, type=source.type, parameters=dict(source.parameters) if parameters is None else parameters,
        provenance={"kind": "clone", "source_risk_policy_id": source.id},
    )


def resolve_risk_policy(con: duckdb.DuckDBPyConnection, spec: Any) -> RiskPolicyDefinition:
    """Resolve a request's risk policy: an exact saved/built-in ID, a legacy preset key, or inline parameters.

    Accepted forms: ``"RP-..."``; ``"buffer_div3_floor300"`` (a legacy preset key); ``{"id": "RP-..."}``;
    inline ``{"type": "fixed", "risk_usd": 300}`` / ``{"type": "buffer_divisor", "divisor": 3, "floor_usd": 300}``
    (``policy`` is accepted as a synonym of ``type``).  Inline policies are not persisted.
    """

    if isinstance(spec, RiskPolicyDefinition):
        return spec
    if isinstance(spec, str):
        spec = {"id": spec}
    if not isinstance(spec, Mapping):
        raise RiskPolicyError("risk_policy must be a risk policy ID or an object")
    identifier = str(spec.get("id") or "").strip()
    if identifier:
        preset = builtin_by_preset_key(identifier)
        if preset is not None:
            return preset
        try:
            return require_risk_policy(con, identifier)
        except RiskPolicyNotFoundError as exc:
            raise RiskPolicyError(str(exc)) from exc
    kind = str(spec.get("type") or spec.get("policy") or "").strip().lower()
    if kind == "fixed_dollar":
        kind = TYPE_FIXED
    if kind == "remaining_buffer":
        kind = TYPE_BUFFER
    parameters = {key: value for key, value in spec.items() if key not in ("type", "policy", "name", "id")}
    return RiskPolicyDefinition.build(
        name=str(spec.get("name") or "").strip() or "Inline policy", type=kind, parameters=parameters,
        provenance={"kind": "inline"},
    )
