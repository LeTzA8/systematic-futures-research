"""The frozen candidate manifest of a nested walk-forward study (Level A: a small, predefined candidate universe).

Level A tests a *selection procedure* over a short list that is fixed BEFORE any fold is examined.  Everything that can influence a
selection is written here, validated and hashed: which SetupDefinitions, which RiskPolicies, which directions, which three exit
policies, which account rulebook and execution profile, the support floors and the one ranking rule.  A manifest cannot be
altered by an outcome because it contains none.

Bounds (initial engineering limits, not statistically optimised values): at most 6 SetupDefinitions, 2 RiskPolicies, both directions
(24 Research-style arms), a shortlist of at most 2, and exactly the three controlled exit policies (at most 6 inner-validation
deployments).

Identity.  ``manifest_id`` hashes SEMANTICS only (resolved SetupDefinition ids, canonical risk policy ids, directions, account,
execution, selection rules, reference).  The order the entries were typed in, their display names and their written rationale do not
change it; two manifests that mean the same thing are the same manifest.

Honesty about provenance.  Every candidate records why it is included and whether it is ``predefined`` (fixed by a rule that uses
no result) or ``retrospective`` (designed or chosen with knowledge of historical results).  Even a ``predefined`` setup is drawn from
a registry whose predicates were explored on the full history, so the study reports retrospective exposure for all of them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from typing import Any, Iterable, Mapping, Optional

from src.replay.exit_management import ExitManagement
from src.research.prop_simulator import PropRuleBook
from src.research.risk_policies import RiskPolicyDefinition
from src.research.setup_definitions import SetupDefinition

WALKFORWARD_VERSION = "nested-walkforward-v1"             # the default, and the version of every export made before v1.1 existed
# v1.1 runs the SAME procedure (candidates, ranking, replay, accounts, calendar) and changes only the study identity: it also binds each
# fold's reference-arm outer book (``reference_fingerprint``), which v1's ``study_id`` never covered.  Opt-in per request; the manifest
# contract (``Manifest.canonical``) keeps carrying ``WALKFORWARD_VERSION`` so every ``MAN-`` id is the same under both versions.
WALKFORWARD_VERSION_V1_1 = "nested-walkforward-v1.1"
WALKFORWARD_VERSIONS = (WALKFORWARD_VERSION, WALKFORWARD_VERSION_V1_1)
IDENTITY_VERSION_V1_1 = "nested-wf-identity-v1.1"
MANIFEST_VERSION = "nested-wf-manifest-v1"
SELECTION_RULE_VERSION = "pass-rate-lexicographic-v1"
ID_PREFIX = "WFN-"

MAX_CANDIDATES = 6
MAX_RISK_POLICIES = 2
MAX_SHORTLIST = 2
MAX_FOLDS = 12
DIRECTIONS = ("original", "reverse")

PROVENANCE_PREDEFINED = "predefined"
PROVENANCE_RETROSPECTIVE = "retrospective"
PROVENANCES = (PROVENANCE_PREDEFINED, PROVENANCE_RETROSPECTIVE)

# The three controlled exit policies of the Exit Policy Diagnostic (the +2.25R arm level is an illustrative choice).  Fixed constants: the walk-forward never searches an exit.
MANAGED_3R = ExitManagement(strategy="be_then_trail", be_arm_r=2.25, trail_arm_r=2.25, trail_mode="prev_bar")
EXIT_POLICIES: dict[str, tuple[float, ExitManagement]] = {
    "fixed_2r": (2.0, ExitManagement()),
    "fixed_3r": (3.0, ExitManagement()),
    "managed_3r": (3.0, MANAGED_3R),
}
EXIT_ORDER = tuple(EXIT_POLICIES)
TRAINING_EXIT = "fixed_2r"         # the Research-style context: Research V2 searches at a fixed 2R target with no management


class ManifestError(ValueError):
    """The manifest is invalid, over a bound, or ambiguous (always the user's input, never a server fault)."""


def stable_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str, allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(stable_json(value).encode("utf-8")).hexdigest()


def _reject_unknown(data: Mapping[str, Any], allowed: Iterable[str], where: str) -> None:
    extra = sorted(set(data) - set(allowed))
    if extra:
        raise ManifestError(f"Unknown {where} field(s): {', '.join(extra)}")


def _text(value: Any, name: str) -> str:
    text = "" if value is None else str(value).strip()
    if not text:
        raise ManifestError(f"{name} is required")
    return text


# ---------------------------------------------------------------------------------------------------------------------
# Entries
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class CandidateEntry:
    """One SetupDefinition of the universe, with the reason it is there."""

    key: str
    rationale: str
    provenance: str = PROVENANCE_RETROSPECTIVE
    predicate_ids: Optional[tuple[str, ...]] = None       # Research V2 registry predicates ([] = the baseline alone)
    setup_definition_id: Optional[str] = None              # or a saved SetupDefinition

    def __post_init__(self) -> None:
        _text(self.key, "candidate key")
        _text(self.rationale, f"candidate '{self.key}' rationale")
        if self.provenance not in PROVENANCES:
            raise ManifestError(f"candidate '{self.key}' provenance must be one of {PROVENANCES}")
        if (self.predicate_ids is None) == (self.setup_definition_id is None):
            raise ManifestError(f"candidate '{self.key}' needs exactly one of predicate_ids or setup_definition_id")

    def to_dict(self) -> dict[str, Any]:
        return {"key": self.key, "rationale": self.rationale, "provenance": self.provenance,
                "predicate_ids": None if self.predicate_ids is None else list(self.predicate_ids),
                "setup_definition_id": self.setup_definition_id}

    @classmethod
    def from_payload(cls, data: Any) -> "CandidateEntry":
        if not isinstance(data, Mapping):
            raise ManifestError("each candidate must be an object")
        _reject_unknown(data, ("key", "rationale", "provenance", "predicate_ids", "setup_definition_id"), "candidate")
        ids = data.get("predicate_ids")
        if ids is not None and (isinstance(ids, str) or not isinstance(ids, (list, tuple))):
            raise ManifestError("predicate_ids must be a list")
        return cls(key=_text(data.get("key"), "candidate key"), rationale=data.get("rationale") or "",
                   provenance=data.get("provenance") or PROVENANCE_RETROSPECTIVE,
                   predicate_ids=None if ids is None else tuple(str(i) for i in ids),
                   setup_definition_id=data.get("setup_definition_id"))


@dataclass(frozen=True)
class RiskEntry:
    type: str
    parameters: Mapping[str, float]
    rationale: str

    def definition(self) -> RiskPolicyDefinition:
        try:
            return RiskPolicyDefinition.build(name=f"Walk-forward {self.type}", type=self.type, parameters=dict(self.parameters))
        except Exception as exc:                                    # the policy layer names what is wrong
            raise ManifestError(f"invalid risk policy: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {"type": self.type, "parameters": dict(self.parameters), "rationale": self.rationale}

    @classmethod
    def from_payload(cls, data: Any) -> "RiskEntry":
        if not isinstance(data, Mapping):
            raise ManifestError("each risk policy must be an object")
        _reject_unknown(data, ("type", "parameters", "rationale"), "risk policy")
        params = data.get("parameters")
        if not isinstance(params, Mapping):
            raise ManifestError("a risk policy needs a parameters object")
        entry = cls(type=_text(data.get("type"), "risk policy type"), parameters=dict(params),
                    rationale=_text(data.get("rationale"), "risk policy rationale"))
        entry.definition()
        return entry


@dataclass(frozen=True)
class AccountSpec:
    """The frozen prop rulebook the whole study uses (fold to fold it never changes)."""

    starting_balance_usd: float = 50000.0
    profit_target_usd: float = 3000.0
    max_loss_usd: float = 2000.0
    trailing_mode: str = "eod"
    trailing_lock_threshold_usd: Optional[float] = 50000.0
    daily_loss_limit_usd: Optional[float] = None
    minimum_trading_days: int = 3
    one_trade_per_session: bool = False

    def rulebook(self) -> PropRuleBook:
        try:
            return PropRuleBook(
                rulebook_id="nested_walkforward_frozen", display_name="Nested walk-forward frozen rulebook",
                starting_balance_usd=self.starting_balance_usd, profit_target_usd=self.profit_target_usd,
                max_loss_usd=self.max_loss_usd, trailing_mode=self.trailing_mode,
                trailing_lock_threshold_usd=self.trailing_lock_threshold_usd,
                daily_loss_limit_usd=self.daily_loss_limit_usd, minimum_trading_days=self.minimum_trading_days)
        except Exception as exc:
            raise ManifestError(f"invalid account rulebook: {exc}") from exc

    def to_dict(self) -> dict[str, Any]:
        return {"starting_balance_usd": self.starting_balance_usd, "profit_target_usd": self.profit_target_usd,
                "max_loss_usd": self.max_loss_usd, "trailing_mode": self.trailing_mode,
                "trailing_lock_threshold_usd": self.trailing_lock_threshold_usd,
                "daily_loss_limit_usd": self.daily_loss_limit_usd, "minimum_trading_days": self.minimum_trading_days,
                "one_trade_per_session": bool(self.one_trade_per_session)}

    @classmethod
    def from_payload(cls, data: Any) -> "AccountSpec":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ManifestError("account must be an object")
        _reject_unknown(data, cls().to_dict(), "account")
        spec = cls(**{k: data[k] for k in data})
        spec.rulebook()
        return spec


@dataclass(frozen=True)
class ExecutionSpec:
    fee_profile: str = "prop_firm_standard"
    penalty_profile: str = "moderate"
    resolution: str = "1m"
    execution_model_version: str = "v1"

    def to_dict(self) -> dict[str, Any]:
        return {"fee_profile": self.fee_profile, "penalty_profile": self.penalty_profile,
                "resolution": self.resolution, "execution_model_version": self.execution_model_version}

    @classmethod
    def from_payload(cls, data: Any) -> "ExecutionSpec":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ManifestError("execution must be an object")
        _reject_unknown(data, cls().to_dict(), "execution")
        spec = cls(**{k: data[k] for k in data})
        if spec.resolution != "1m" or spec.execution_model_version != "v1":
            raise ManifestError("the walk-forward replays canonical 1m bars under entry execution v1 only")
        return spec


@dataclass(frozen=True)
class SelectionRules:
    """Fixed support floors and the shortlist size.  The ranking rule itself is the versioned constant, not a parameter."""

    shortlist_size: int = 2
    min_training_support: int = 100       # matched opportunities inside the training segment
    min_inner_support: int = 30           # matched opportunities inside the inner-validation segment
    min_starts: int = 20                  # eligible 30-day account starts in a selection segment (Research V2 screens >= 20)
    min_training_years: int = 3

    def __post_init__(self) -> None:
        for name in ("shortlist_size", "min_training_support", "min_inner_support", "min_starts", "min_training_years"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ManifestError(f"{name} must be a positive integer")
        if self.shortlist_size > MAX_SHORTLIST:
            raise ManifestError(f"shortlist_size is limited to {MAX_SHORTLIST}")

    def to_dict(self) -> dict[str, Any]:
        return {"shortlist_size": self.shortlist_size, "min_training_support": self.min_training_support,
                "min_inner_support": self.min_inner_support, "min_starts": self.min_starts,
                "min_training_years": self.min_training_years, "rule": SELECTION_RULE_VERSION}

    @classmethod
    def from_payload(cls, data: Any) -> "SelectionRules":
        if data is None:
            return cls()
        if not isinstance(data, Mapping):
            raise ManifestError("selection must be an object")
        _reject_unknown(data, [*cls().to_dict(), "rule"], "selection")
        if data.get("rule", SELECTION_RULE_VERSION) != SELECTION_RULE_VERSION:
            raise ManifestError(f"the only supported ranking rule is '{SELECTION_RULE_VERSION}'")
        return cls(**{k: v for k, v in data.items() if k != "rule"})


@dataclass(frozen=True)
class ReferenceArm:
    """A pre-registered naive comparator evaluated ONLY on outer-test years and never fed back into any selection."""

    candidate: str
    risk_index: int = 0
    direction: str = "original"
    exit: str = "fixed_2r"

    def to_dict(self) -> dict[str, Any]:
        return {"candidate": self.candidate, "risk_index": self.risk_index, "direction": self.direction, "exit": self.exit}


# ---------------------------------------------------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ResolvedCandidate:
    """One SetupDefinition x RiskPolicy x direction arm of the universe, with its stable identity."""

    entry_key: str
    definition: SetupDefinition
    risk_id: str
    risk_index: int
    direction: str

    @property
    def key(self) -> str:
        return "WFC-" + digest([self.definition.id, self.risk_id, self.direction])[:16]

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_key": self.key, "entry": self.entry_key, "setup_definition_id": self.definition.id,
                "setup": self.definition.name, "risk_policy_id": self.risk_id, "direction": self.direction}


@dataclass(frozen=True)
class Manifest:
    name: str
    candidates: tuple[CandidateEntry, ...]
    risk_policies: tuple[RiskEntry, ...]
    directions: tuple[str, ...] = DIRECTIONS
    account: AccountSpec = field(default_factory=AccountSpec)
    execution: ExecutionSpec = field(default_factory=ExecutionSpec)
    selection: SelectionRules = field(default_factory=SelectionRules)
    reference: Optional[ReferenceArm] = None

    def __post_init__(self) -> None:
        _text(self.name, "manifest name")
        if not 1 <= len(self.candidates) <= MAX_CANDIDATES:
            raise ManifestError(f"a manifest needs 1 to {MAX_CANDIDATES} candidates, got {len(self.candidates)}")
        if len({c.key for c in self.candidates}) != len(self.candidates):
            raise ManifestError("candidate keys must be unique")
        if not 1 <= len(self.risk_policies) <= MAX_RISK_POLICIES:
            raise ManifestError(f"a manifest needs 1 to {MAX_RISK_POLICIES} risk policies")
        if not self.directions or any(d not in DIRECTIONS for d in self.directions) or len(set(self.directions)) != len(self.directions):
            raise ManifestError(f"directions must be a non-empty subset of {DIRECTIONS}")
        if self.reference is not None:
            ref = self.reference
            if ref.candidate not in {c.key for c in self.candidates}:
                raise ManifestError("the reference arm must name a candidate of the manifest")
            if not 0 <= ref.risk_index < len(self.risk_policies) or ref.direction not in self.directions or ref.exit not in EXIT_POLICIES:
                raise ManifestError("the reference arm names an unknown risk policy, an unlisted direction or an unknown exit")

    # -- sizes -------------------------------------------------------------------------------------------------------

    @property
    def arms(self) -> int:
        return len(self.candidates) * len(self.risk_policies) * len(self.directions)

    @property
    def inner_deployments(self) -> int:
        return self.selection.shortlist_size * len(EXIT_POLICIES)

    # -- resolution --------------------------------------------------------------------------------------------------

    def risk_ids(self) -> list[str]:
        return [entry.definition().id for entry in self.risk_policies]

    def resolve(self, con: Any = None) -> list[ResolvedCandidate]:
        """Every arm, in a deterministic order independent of the order the manifest was written in."""
        from src.automation.engine import resolve_definition
        from src.research import research_v2_predicates as registry
        resolved: list[ResolvedCandidate] = []
        risk_ids = self.risk_ids()
        for entry in self.candidates:
            if entry.predicate_ids is not None:
                try:
                    definition = registry.build_setup_definition(entry.predicate_ids)
                except Exception as exc:
                    raise ManifestError(f"candidate '{entry.key}': {exc}") from exc
            else:
                if con is None:
                    raise ManifestError("resolving a saved SetupDefinition needs the database")
                try:
                    definition = resolve_definition(con, str(entry.setup_definition_id))
                except Exception as exc:
                    raise ManifestError(f"candidate '{entry.key}': {exc}") from exc
            for index, risk_id in enumerate(risk_ids):
                for direction in self.directions:
                    resolved.append(ResolvedCandidate(entry.key, definition, risk_id, index, direction))
        if len({r.key for r in resolved}) != len(resolved):
            raise ManifestError("two candidates resolve to the same SetupDefinition and risk policy: remove the duplicate")
        return sorted(resolved, key=lambda r: r.key)

    # -- identity ----------------------------------------------------------------------------------------------------

    def canonical(self, con: Any = None) -> dict[str, Any]:
        arms = self.resolve(con)
        definitions = sorted({r.definition.id for r in arms})
        ref = None
        if self.reference is not None:
            by_entry = {r.entry_key: r.definition.id for r in arms}
            ref = {"definition": by_entry[self.reference.candidate], "risk_policy_id": self.risk_ids()[self.reference.risk_index],
                   "direction": self.reference.direction, "exit": self.reference.exit}
        return {"version": MANIFEST_VERSION, "walkforward_version": WALKFORWARD_VERSION, "setup_definitions": definitions,
                "risk_policies": sorted(self.risk_ids()), "directions": sorted(self.directions),
                "exit_policies": {n: {"target_r": t, "exit": m.canonical()} for n, (t, m) in EXIT_POLICIES.items()},
                "training_exit": TRAINING_EXIT, "account": self.account.to_dict(), "execution": self.execution.to_dict(),
                "selection": self.selection.to_dict(), "reference": ref}

    def manifest_id(self, con: Any = None) -> str:
        return "MAN-" + digest(self.canonical(con))[:16]

    def normalized_dict(self) -> dict[str, Any]:
        """``to_dict`` with every order-dependent part put in one canonical order (needs no database)."""
        data = self.to_dict()
        ids = self.risk_ids()
        data["candidates"] = sorted(data["candidates"], key=lambda c: c["key"])
        data["risk_policies"] = [r for _, r in sorted(zip(ids, data["risk_policies"]), key=lambda pair: pair[0])]
        data["directions"] = sorted(data["directions"])
        if data["reference"] is not None:
            ref = dict(data["reference"])
            ref["risk_policy_id"] = ids[ref.pop("risk_index")]
            data["reference"] = ref
        return data

    def to_dict(self) -> dict[str, Any]:
        return {"version": MANIFEST_VERSION, "name": self.name, "candidates": [c.to_dict() for c in self.candidates],
                "risk_policies": [r.to_dict() for r in self.risk_policies], "directions": list(self.directions),
                "account": self.account.to_dict(), "execution": self.execution.to_dict(), "selection": self.selection.to_dict(),
                "reference": None if self.reference is None else self.reference.to_dict()}

    @classmethod
    def from_payload(cls, data: Any) -> "Manifest":
        if not isinstance(data, Mapping):
            raise ManifestError("manifest must be an object")
        _reject_unknown(data, ("version", "name", "candidates", "risk_policies", "directions", "account", "execution",
                               "selection", "reference"), "manifest")
        if data.get("version", MANIFEST_VERSION) != MANIFEST_VERSION:
            raise ManifestError(f"unsupported manifest version; this study reads '{MANIFEST_VERSION}'")
        candidates, risks = data.get("candidates"), data.get("risk_policies")
        if not isinstance(candidates, (list, tuple)) or not isinstance(risks, (list, tuple)):
            raise ManifestError("candidates and risk_policies must be lists")
        ref = data.get("reference")
        reference = None
        if ref is not None:
            if not isinstance(ref, Mapping):
                raise ManifestError("reference must be an object")
            _reject_unknown(ref, ("candidate", "risk_index", "direction", "exit"), "reference")
            reference = ReferenceArm(**dict(ref))
        directions = data.get("directions", DIRECTIONS)
        if isinstance(directions, str) or not isinstance(directions, (list, tuple)):
            raise ManifestError("directions must be a list")
        return cls(name=data.get("name") or "", candidates=tuple(CandidateEntry.from_payload(c) for c in candidates),
                   risk_policies=tuple(RiskEntry.from_payload(r) for r in risks), directions=tuple(directions),
                   account=AccountSpec.from_payload(data.get("account")), execution=ExecutionSpec.from_payload(data.get("execution")),
                   selection=SelectionRules.from_payload(data.get("selection")), reference=reference)


# ---------------------------------------------------------------------------------------------------------------------
# The default manifest: a procedure-test fixture chosen by registry order, not by any result
# ---------------------------------------------------------------------------------------------------------------------

_REFERENCE_RULE = (
    "Included by a mechanical rule that uses no result: the baseline alone, plus the FIRST-LISTED predicate of each of the "
    "Research V2 registry families (opportunity sequence, market, direction, weekday, risk size). It is a "
    "procedure-test fixture, not a claim that these are good setups."
)
_RETROSPECTIVE_NOTE = (
    " Retrospective exposure: the registry's predicates were explored on the full history in earlier Research runs, so the choice of "
    "family cannot be called blind even though the value was chosen by registry order."
)


def reference_manifest() -> Manifest:
    """``wf-reference-v1``: the baseline alone and five single-predicate setups, two repository RiskPolicy presets, both directions."""
    rule = _REFERENCE_RULE
    return Manifest(
        name="wf-reference-v1",
        candidates=(
            CandidateEntry("baseline_all", "Every canonical event with no research condition: the naive population every other "
                           "candidate is a subset of. " + rule, PROVENANCE_PREDEFINED, predicate_ids=()),
            CandidateEntry("sequence_first", "First registry predicate of the 'opportunity sequence' family (first opportunity of the "
                           "session). " + rule + _RETROSPECTIVE_NOTE, PROVENANCE_RETROSPECTIVE, predicate_ids=("sequence.first",)),
            CandidateEntry("market_es", "First registry predicate of the 'market' family (traded on ES). " + rule
                           + _RETROSPECTIVE_NOTE, PROVENANCE_RETROSPECTIVE, predicate_ids=("market.es",)),
            CandidateEntry("direction_bullish", "First registry predicate of the 'direction' family (the setup buys). "
                           + rule + _RETROSPECTIVE_NOTE, PROVENANCE_RETROSPECTIVE, predicate_ids=("direction.bullish",)),
            CandidateEntry("weekday_monday", "First registry predicate of the 'weekday' family (a Monday session). "
                           + rule + _RETROSPECTIVE_NOTE, PROVENANCE_RETROSPECTIVE, predicate_ids=("weekday.mon",)),
            CandidateEntry("risk_ge8", "First registry predicate of the 'risk size' family (stop at least 8 ticks away). "
                           + rule + _RETROSPECTIVE_NOTE, PROVENANCE_RETROSPECTIVE, predicate_ids=("risk.ge8",)),
        ),
        risk_policies=(
            RiskEntry("buffer_divisor", {"divisor": 3.0, "floor_usd": 300.0},
                      "The repository's default preset 'Current · Buffer / 3 · $300 floor', which predates this study."),
            RiskEntry("fixed", {"risk_usd": 300.0}, "The repository's 'Fixed $300' preset, which predates this study."),
        ),
        reference=ReferenceArm("baseline_all", 0, "original", "fixed_2r"),
    )
