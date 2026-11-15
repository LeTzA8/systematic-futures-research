"""The anti-leakage battery against the production engine (the A / B / C world; see ``audit_world`` and ``leakage_checks``)."""

from __future__ import annotations

import pytest

from src.nested_walkforward.engine import WalkForwardRequest, run_walkforward
from tests.nested_walkforward import leakage_checks as lc
from tests.nested_walkforward.audit_world import abc_manifest


def production_run(con, years, manifest, **kw):
    return run_walkforward(con, WalkForwardRequest(manifest, tuple(years)), **kw)


@pytest.fixture(scope="module", autouse=True)
def _release_worlds():
    yield
    lc.close_worlds()


@pytest.mark.parametrize("name", list(lc.CHECKS))
def test_the_production_engine_satisfies(name):
    lc.CHECKS[name](production_run)


# --- structural and cache-soundness evidence --------------------------------------------------------------------------------------------------

def test_the_walkforward_package_imports_no_stored_ranking_or_result_reader():
    """Selection starts from canonical setups, features and bars only: no Research/Automation/combination store or runner is imported."""
    import ast
    from pathlib import Path

    package = Path(__file__).resolve().parents[2] / "src" / "nested_walkforward"
    forbidden = ("store", "research_v2_runner", "research_v2_engine", "research_v2_search", "research_v2_summary", "combination_runner",
                 "combination_search", "combination_walkforward", "combination_stability", "automation.config", "baseline.runner", "sensitivity.runner")
    allowed = {"src.automation.engine"}                     # resolve_definition: loads a saved SetupDefinition (a definition, never a result)
    offenders = []
    for path in sorted(package.glob("*.py")):
        if path.name in {"runner.py", "s3_diagnostic.py"}:  # the job lifecycle and the opt-in post-hoc diagnostic are not part of selection
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            names = [node.module] if isinstance(node, ast.ImportFrom) and node.module else [a.name for a in node.names] if isinstance(node, ast.Import) else []
            for name in names:
                if name not in allowed and any(token in name for token in forbidden):
                    offenders.append((path.name, name))
    assert offenders == []


def test_a_replayed_trade_does_not_depend_on_which_other_events_share_its_request():
    """The event cache is only sound if one event's replay is a function of its own bars: same trade alone, in any subset, or in a huge batch."""
    from itertools import combinations

    from src.nested_walkforward.books import TradeCache, trade_signature
    from tests.nested_walkforward.audit_world import shared_series_world
    from tests.nested_walkforward.test_chronology import ORDERS, SERIES, SESSION

    manifest = abc_manifest()
    ids = [o[0] for o in ORDERS]
    con = shared_series_world(SESSION, SERIES, ORDERS)                    # three events share ONE continuous bar series in ONE session
    try:
        for direction, exit_name in (("original", "fixed_2r"), ("original", "managed_3r"), ("reverse", "fixed_3r")):
            full = {t.setup_id: trade_signature(t) for t in TradeCache(manifest.execution).book(con, ids, direction, exit_name).trades}
            assert set(full) == set(ids)
            for size in (1, 2):
                for subset in combinations(ids, size):
                    part = {t.setup_id: trade_signature(t) for t in TradeCache(manifest.execution).book(con, list(subset), direction, exit_name).trades}
                    assert part == {i: full[i] for i in subset}, (direction, exit_name, subset)
    finally:
        con.close()
    abc = lc.world("base")
    everything = [e.setup_id for e in lc._WORLDS["base"][1]]
    sample = [e.setup_id for e in lc._WORLDS["base"][1] if e.session.year == 2014][:40]
    for direction, exit_name in (("original", "managed_3r"), ("reverse", "fixed_3r")):
        alone = {t.setup_id: trade_signature(t) for t in TradeCache(manifest.execution).book(abc, sample, direction, exit_name).trades}
        batch = {t.setup_id: trade_signature(t) for t in TradeCache(manifest.execution).book(abc, everything, direction, exit_name).trades}
        assert alone == {i: batch[i] for i in sample}
