"""Opt-in controlled exit comparison; all replay and account maths stay shared."""
from collections import Counter
from dataclasses import dataclass
import math

from src.baseline.config import BaselineRequest, digest
from src.baseline.statistics import distribution
from src.replay.exit_management import ExitManagement
from src.replay.slippage import get_slippage_profile

DIAGNOSTIC_VERSION = "controlled-exits-v1"
MAX_DIAGNOSTIC_EVALUATIONS = 15_000_000
MANAGED_3R = ExitManagement(
    strategy="be_then_trail",
    be_arm_r=2.25,
    trail_arm_r=2.5,
    trail_mode="r_distance",
    trail_distance_r=0.75,
)


@dataclass(frozen=True)
class ExitDiagnosticRequest(BaselineRequest):
    def to_dict(self):
        return {**super().to_dict(), "diagnostic_version": DIAGNOSTIC_VERSION}

    @property
    def request_id(self):
        return "EXIT-" + digest(self.to_dict())[:20]


def diagnostic_policies(spec):
    # A compatible source reproduces C exactly, rather than silently replacing
    # a different selected policy or optimizing new arm points.
    if spec.target_r != 3.0 or spec.exit_management != MANAGED_3R:
        raise ValueError("Exit Policy Diagnostic requires stored 3R BE at +2.25R + 0.75R trail from +2.5R")
    return {"fixed_2r": (2.0, ExitManagement()),
            "fixed_3r": (3.0, ExitManagement()),
            "managed_3r": (spec.target_r, spec.exit_management)}


def paired_effects(data):
    pairs = (("target", "fixed_3r", "fixed_2r"),
             ("management", "managed_3r", "fixed_3r"),
             ("combined", "managed_3r", "fixed_2r"))
    effects = {}
    for name, left, right in pairs:
        a, b = data["exits"][left], data["exits"][right]
        assert [t["trial"] for t in a["random_trials"]] == [t["trial"] for t in b["random_trials"]]
        diffs = [x["pass_pct"] - y["pass_pct"] for x, y in zip(a["random_trials"], b["random_trials"])]
        effects[name] = {"left": left, "right": right, "unit": "percentage points",
                         "random_distribution_pp": distribution(diffs), "trial_differences_pp": diffs,
                         **{d: a[d]["pass_pct"] - b[d]["pass_pct"] for d in ("original", "reverse")}}
    return effects


def outcome_diagnostics(outcomes):
    """Describe exported replay facts; no second bar walk and no intrabar inference."""
    durations, realized = [], []
    for o in outcomes:
        if o.exit_time is not None:
            durations.append((o.exit_time - o.order_creation_ts).total_seconds() / 60)
        if (o.outcome in {"WIN", "LOSS", "BREAK_EVEN", "MANAGED_EXIT"}
                and o.fill_price is not None and o.exit_price is not None and o.risk_points):
            r = (o.exit_price - o.fill_price) * (1 if o.side == "buy" else -1) / o.risk_points
            if math.isfinite(r):
                realized.append(r)
    armed = [o for o in outcomes if o.be_active]
    counts = dict(Counter(o.outcome for o in outcomes))
    return {"eligible": len(outcomes), "outcomes": counts,
            "outcome_fractions_of_eligible": {k: v/len(outcomes) for k, v in counts.items()},
            "exit_reasons": dict(Counter(o.exit_reason for o in outcomes)),
            "resolved_holding_minutes": distribution(durations),
            "resolved_realized_r_before_fees": distribution(realized),
            "recorded_be_active": len(armed),
            "recorded_be_active_exit_reasons": dict(Counter(o.exit_reason for o in armed)),
            "limitations": ["Market replay population before account eligibility/sizing; R uses executed fill-to-stop risk and excludes fees.",
                            "Holding time is order-to-resolution bar timestamp, not known intrabar fill time; NO_EXIT has no duration.",
                            "be_active records confirmed BE state, not every +2.25R touch: target/ambiguity on the arming bar may return before state is set.",
                            "+2R/+2.25R/+2.5R/+3R touch frequencies are unavailable: replay stops at policy-specific resolution and stores no complete excursion path."]}


class ObservedReplaySource:
    """Collect summaries during the shared adapter's existing gross/slipped calls."""
    def __init__(self, source):
        self.source = source
        self.diagnostics = {}

    def __getattr__(self, name):
        return getattr(self.source, name)

    def outcomes(self, **kwargs):
        result = self.source.outcomes(**kwargs)
        key = (kwargs["direction_mode"], kwargs["target_r"], kwargs["exit_management"])
        layer = "gross" if get_slippage_profile(kwargs.get("slippage")).name == "zero" else "slipped"
        self.diagnostics.setdefault(key, {})[layer] = outcome_diagnostics(result)
        return result


def run_exit_diagnostic(con, request, *, progress=None, cancel=None):
    from src.baseline.engine import _run_comparison
    if not isinstance(request, ExitDiagnosticRequest):
        raise ValueError("Controlled exits require a separately versioned ExitDiagnosticRequest")
    return _run_comparison(con, request, progress=progress, cancel=cancel, diagnostic=True)
