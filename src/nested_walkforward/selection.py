"""The fixed selection rules of ``pass-rate-lexicographic-v1``: pure functions over metrics, no database, no randomness.

One rule ranks everything: more account passes, then fewer failures, then higher mean ending P&L (whole cents), then more
supporting opportunities, then the candidate key.  Every component is an exact integer (counts, cents) or a hash, so equal
metrics always tie-break identically on every machine.  There is no composite score, no weight and no tunable threshold: the
objective is one transparent lexicographic order, written down before any outer-test outcome exists.

Selection happens in two stages with different data:

* Research-style stage (training segment, fixed 2R): rank the SetupDefinition x RiskPolicy x direction arms, drop arms that
  duplicate another arm's opportunities, keep at most ``shortlist_size``;
* deployment stage (inner-validation segment): rank the shortlisted candidates under the three exit policies, keep one.

A stage with no arm that meets its support floors yields ``NO_SELECTION``.  There is no fallback and nothing is borrowed from a
later segment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from src.nested_walkforward.manifest import EXIT_ORDER

RANK_COMPONENTS = ("passed (more)", "failed (fewer)", "mean ending P&L cents (higher)", "support (more)", "candidate key (lexicographic)")


@dataclass(frozen=True)
class ArmMetrics:
    """What the account simulator reported for one arm over one segment, reduced to exact numbers."""

    candidate_key: str
    definition_id: str
    risk_id: str
    direction: str
    support: int                       # matched opportunities inside the segment
    evaluations: int                   # 30-day account paths
    passed: int
    failed: int
    expired: int
    mean_pnl: float
    exit_policy: str = "fixed_2r"
    membership_digest: str = ""
    training_rank: int = 0             # position of the candidate in the training shortlist (deployment stage only)

    @property
    def mean_pnl_cents(self) -> int:
        return int(round(self.mean_pnl * 100))

    @property
    def pass_pct(self) -> Optional[float]:
        return None if not self.evaluations else 100.0 * self.passed / self.evaluations

    def rank_key(self) -> tuple[int, int, int, int, str]:
        return (-self.passed, self.failed, -self.mean_pnl_cents, -self.support, self.candidate_key)

    def to_dict(self) -> dict[str, Any]:
        return {"candidate_key": self.candidate_key, "setup_definition_id": self.definition_id, "risk_policy_id": self.risk_id,
                "direction": self.direction, "exit_policy": self.exit_policy, "support": self.support,
                "evaluations": self.evaluations, "passed": self.passed, "failed": self.failed, "expired": self.expired,
                "pass_pct": self.pass_pct, "fail_pct": None if not self.evaluations else 100.0 * self.failed / self.evaluations,
                "expire_pct": None if not self.evaluations else 100.0 * self.expired / self.evaluations,
                "mean_ending_pnl": self.mean_pnl, "rank_key": list(self.rank_key())}


def deployment_rank_key(m: ArmMetrics) -> tuple:
    """Deployment stage: the same order, then the candidate's training rank, then the fixed exit order (all deterministic)."""
    return (*m.rank_key()[:4], m.training_rank, EXIT_ORDER.index(m.exit_policy), m.candidate_key)


def ineligible_reason(m: ArmMetrics, *, min_support: int, min_starts: int) -> Optional[str]:
    if m.evaluations < min_starts:
        return f"fewer than {min_starts} eligible account starts ({m.evaluations})"
    if m.support < min_support:
        return f"fewer than {min_support} matched opportunities ({m.support})"
    return None


def first_difference(a: tuple, b: tuple, names: Sequence[str]) -> Optional[str]:
    for left, right, name in zip(a, b, names):
        if left != right:
            return name
    return None


def dedupe_aliases(arms: Sequence[ArmMetrics]) -> dict[str, str]:
    """``candidate_key -> kept candidate_key`` for arms with the same opportunities, risk policy and direction as another arm.

    The smallest candidate key is kept, so the survivor never depends on the order anything was written or evaluated in.  Two arms
    that trade the same opportunities the same way are one hypothesis; letting both fill a shortlist would waste a slot.
    """
    groups: dict[tuple, list[str]] = {}
    for m in arms:
        groups.setdefault((m.membership_digest, m.risk_id, m.direction), []).append(m.candidate_key)
    return {key: min(keys) for keys in groups.values() if len(keys) > 1 for key in keys if key != min(keys)}


def shortlist(arms: Sequence[ArmMetrics], *, size: int, min_support: int, min_starts: int) -> dict[str, Any]:
    """Research-style stage: the ranked arms with each arm's eligibility, its alias (if any) and the shortlist."""
    aliases = dedupe_aliases(arms)
    rows, eligible = [], []
    for m in arms:
        reason = ineligible_reason(m, min_support=min_support, min_starts=min_starts)
        alias = aliases.get(m.candidate_key)
        ok = reason is None and alias is None
        rows.append({**m.to_dict(), "eligible": ok, "ineligible_reason": reason, "alias_of": alias})
        if ok:
            eligible.append(m)
    ranked = sorted(eligible, key=lambda m: m.rank_key())
    chosen = ranked[:size]
    order = {m.candidate_key: i + 1 for i, m in enumerate(ranked)}
    for row in rows:
        row["rank"] = order.get(row["candidate_key"])
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, r["candidate_key"]))
    return {"arms": rows, "shortlist": [m.candidate_key for m in chosen], "eligible": len(eligible), "ranked": [m.candidate_key for m in ranked],
            "tie_trace": _tie_trace(ranked[: size + 1], lambda m: m.rank_key(), RANK_COMPONENTS)}


def select_deployment(deployments: Sequence[ArmMetrics], *, min_support: int, min_starts: int) -> dict[str, Any]:
    """Deployment stage: one (candidate, exit policy) or ``None`` when nothing met the inner-validation floors."""
    rows, eligible = [], []
    for m in deployments:
        reason = ineligible_reason(m, min_support=min_support, min_starts=min_starts)
        rows.append({**m.to_dict(), "training_rank": m.training_rank, "eligible": reason is None, "ineligible_reason": reason})
        if reason is None:
            eligible.append(m)
    ranked = sorted(eligible, key=deployment_rank_key)
    order = {(m.candidate_key, m.exit_policy): i + 1 for i, m in enumerate(ranked)}
    for row in rows:
        row["rank"] = order.get((row["candidate_key"], row["exit_policy"]))
    rows.sort(key=lambda r: (r["rank"] is None, r["rank"] or 0, r["candidate_key"], EXIT_ORDER.index(r["exit_policy"])))
    names = (*RANK_COMPONENTS[:4], "training rank (earlier)", "exit policy order", "candidate key")
    return {"deployments": rows, "selected": None if not ranked else {"candidate_key": ranked[0].candidate_key, "exit_policy": ranked[0].exit_policy},
            "eligible": len(eligible), "tie_trace": _tie_trace(ranked[:3], deployment_rank_key, names)}


def _tie_trace(ranked: Sequence[ArmMetrics], key, names: Sequence[str]) -> list[dict[str, Any]]:
    """For each adjacent pair at the top, the first component that separated them: exact tie-break reasoning."""
    trace = []
    for upper, lower in zip(ranked, ranked[1:]):
        trace.append({"above": [upper.candidate_key, upper.exit_policy], "below": [lower.candidate_key, lower.exit_policy],
                      "separated_by": first_difference(key(upper), key(lower), names)})
    return trace
