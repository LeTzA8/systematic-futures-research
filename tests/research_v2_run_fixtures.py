"""Hand-built, stored Research V2 runs for the run-page tests.

No search and no simulation: a run is its frozen configuration, its metadata and a few result rows, written through the real
``research_v2_store.save_run``.  That makes it cheap to store a run whose configuration differs from today's defaults, or
one stripped to look like an older record, and to check that a page shows exactly what was stored.
"""

from __future__ import annotations

from typing import Any, Callable, Sequence

from src.research import research_v2_predicates as registry
from src.research import research_v2_store as store
from src.research.research_v2_config import ENGINE_VERSION, NOT_PROOF_NOTICE, RUN_TYPE, ResearchV2Config
from src.research.research_v2_engine import RunResult, result_identity
from src.research.research_v2_search import setup_label
from src.research.prop_simulator import PROP_SIMULATOR_VERSION

METRICS = {
    "evaluations": 40, "support": 300, "passed": 20, "failed": 10, "expired": 10, "pass_pct": 50.0, "fail_pct": 25.0, "expire_pct": 25.0,
    "pass_fail_ratio": 2.0, "median_days_to_pass": 9, "median_max_drawdown_usd": 800.0, "dll_total_lockouts": 0,
    "zero_contract_rate_pct": 0.0,
}


def build_run(
    config: ResearchV2Config,
    *,
    run_id: str,
    policy_indexes: Sequence[int] = (0,),
    direction: str | None = None,
    edit_config: Callable[[dict[str, Any]], None] | None = None,
    edit_metadata: Callable[[dict[str, Any]], None] | None = None,
) -> RunResult:
    """A finished run over the baseline for the chosen risk policies of ``config``.

    ``edit_config`` / ``edit_metadata`` mutate the STORED copies, which is how a test makes an older-looking record.
    """
    policies = config.policies()
    definition = registry.build_setup_definition([])
    chosen_direction = direction or config.directions[0]
    rows = []
    for index in policy_indexes:
        policy = policies[index]
        rows.append({
            "run_id": run_id, "result_id": result_identity(run_id, definition.id, policy.id, chosen_direction),
            "setup_definition_id": definition.id, "predicate_ids": [], "setup_label": setup_label([]), "aliases": [], "depth": 0,
            "is_baseline": True, "risk_policy_id": policy.id,
            "risk_policy": {"id": policy.id, "type": policy.type, "parameters": dict(policy.parameters), "label": policy.describe()},
            "direction": chosen_direction, "discovery_support": 300, "confirmation_support": 120, "total_support": 420,
            "screening": {"evaluations": 20, "passed": 10, "failed": 5, "expired": 5, "pass_pct": 50.0, "fail_pct": 25.0, "expire_pct": 25.0},
            "discovery": dict(METRICS), "confirmation": dict(METRICS), "pareto_discovery": False, "frozen_sha256": "frozen-test-hash",
        })
    stored_config = config.display()
    if edit_config:
        edit_config(stored_config)
    metadata: dict[str, Any] = {
        "run_id": run_id, "run_type": RUN_TYPE, "engine_version": ENGINE_VERSION, "registry_version": registry.REGISTRY_VERSION,
        "prop_simulator_version": PROP_SIMULATOR_VERSION, "config": stored_config,
        "period": {
            "coverage": {"start": "2016-01-04", "end": "2021-06-30"}, "window_days": 30,
            "discovery": {"start": "2016-01-04", "end": config.discovery_end.isoformat(), "eligible_starts": 100},
            "confirmation": {"start": config.confirmation_start.isoformat(), "end": "2022-12-30", "eligible_starts": 50},
        },
        "search": {"unique_masks": 1}, "risk_policies": len(policies), "directions": list(config.directions),
        "setup_risk_direction_pairs": len(policies) * len(config.directions), "full_discovery": {"survivors": len(rows), "starts": 100},
        "freeze": {"candidates": len(rows), "sha256": "frozen-test-hash"}, "stage_seconds": {"total": 1.0}, "notice": NOT_PROOF_NOTICE,
    }
    if edit_metadata:
        edit_metadata(metadata)
    return RunResult(run_id=run_id, config=config, metadata=metadata, rows=rows)


def store_run(con, config: ResearchV2Config, **kwargs: Any) -> RunResult:
    result = build_run(config, **kwargs)
    store.save_run(con, result, runtime_seconds=1.0)
    return result
