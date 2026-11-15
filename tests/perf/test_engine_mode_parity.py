"""Whole-study parity: every engine, run in the default reference mode and in the fast mode, returns the same study.

The studies run over controlled synthetic worlds (scripted bars in an in-memory DuckDB) with many overlapping evaluation
windows per period, Original / Reverse / paired-random arms, and the ambiguous, losing, winning and managed outcomes that make
account paths differ.  Everything except wall-clock fields must be identical.
"""

from __future__ import annotations

import json

import pytest

from src.automation.config import parse_automation_config
from src.automation.engine import run_automation
from src.baseline.config import BaselineRequest
from src.baseline.engine import run_baseline
from src.baseline.exit_diagnostic import ExitDiagnosticRequest, run_exit_diagnostic
from src.perf import modes
from src.sensitivity.engine import run_sensitivity
from src.sensitivity.next_bar_be import NextBarBERequest, run_next_bar_be
from tests.automation.conftest import BUFFER_3, FIXED_300, candidate, payload
from tests.sensitivity.test_next_bar_be_accounts import ARM_ENTRY, ARM_STOP, TARGET_ENTRY
from tests.sensitivity.world import AMBIGUOUS_BAR, Script, build_controlled_world, freeze_source, win

LOSS = (5000.0, 5001.0, 4980.0, 4985.0)

# Two months of Discovery and two of Confirmation, one setup most sessions, so 30-day windows overlap heavily.
SCRIPTS = (
    [Script(f"D{i:02d}", day, [bars]) for i, (day, bars) in enumerate([
        ("2016-01-06", AMBIGUOUS_BAR), ("2016-01-07", win()), ("2016-01-08", LOSS), ("2016-01-11", win()),
        ("2016-01-12", ARM_STOP), ("2016-01-13", LOSS), ("2016-01-14", win()), ("2016-01-15", AMBIGUOUS_BAR),
        ("2016-01-19", win()), ("2016-01-20", LOSS), ("2016-01-21", win()), ("2016-01-22", TARGET_ENTRY),
        ("2016-01-25", LOSS), ("2016-01-26", win()), ("2016-01-27", win()), ("2016-02-01", AMBIGUOUS_BAR),
        ("2016-02-02", win()), ("2016-02-03", LOSS), ("2016-02-08", win()), ("2016-02-09", win())])]
    + [Script(f"C{i:02d}", day, bars) for i, (day, bars) in enumerate([
        ("2016-03-07", [win()]), ("2016-03-08", [LOSS]), ("2016-03-09", [AMBIGUOUS_BAR]), ("2016-03-10", [win()]),
        ("2016-03-14", [ARM_ENTRY, (5005, 5033, 5004, 5030)]), ("2016-03-15", [win()]), ("2016-03-16", [LOSS]),
        ("2016-03-17", [win()]), ("2016-03-18", [LOSS]), ("2016-03-21", [win()]), ("2016-03-22", [AMBIGUOUS_BAR]),
        ("2016-03-23", [win()]), ("2016-03-28", [win()]), ("2016-03-29", [LOSS]), ("2016-04-04", [win()]),
        ("2016-04-05", [win()])])]
)
PERIODS = {"discovery_start": "2016-01-06", "discovery_end": "2016-02-22",
           "confirmation_start": "2016-03-07", "confirmation_end": "2016-04-25"}


@pytest.fixture(scope="module")
def world():
    built = build_controlled_world(SCRIPTS)
    yield built
    built["con"].close()


@pytest.fixture(scope="module", params=["original", "reverse"])
def source(world, request):
    return freeze_source(world, request.param, periods=PERIODS, trials=24)


def scrub(value):
    """Drop wall-clock fields; everything else must match."""
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items() if k not in {"runtime_seconds", "performance"}}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


def both(fn):
    with modes.override("reference"):
        reference = fn()
    with modes.override("fast"):
        fast = fn()
    return scrub(reference), scrub(fast)


def test_the_synthetic_world_has_many_overlapping_accounts(world, source):
    request, _ = source
    study = run_sensitivity(world["con"], request)
    assert all(len(p["starts"]) >= 12 for p in study["periods"].values())


def test_sensitivity_s0_s1_s2_are_identical(world, source):
    request, _ = source
    reference, fast = both(lambda: run_sensitivity(world["con"], request))
    assert fast == reference
    json.dumps(fast, allow_nan=False)


def test_next_bar_be_s3_is_identical(world, source):
    old, _ = source
    request = NextBarBERequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    reference, fast = both(lambda: run_next_bar_be(world["con"], request))
    assert fast == reference


def test_baseline_comparison_is_identical(world, source):
    old, _ = source
    request = BaselineRequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    reference, fast = both(lambda: run_baseline(world["con"], request))
    assert fast == reference


def test_exit_policy_diagnostic_is_identical(world, source):
    old, _ = source
    request = ExitDiagnosticRequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    reference, fast = both(lambda: run_exit_diagnostic(world["con"], request))
    assert fast == reference


@pytest.mark.parametrize("risk", [BUFFER_3, FIXED_300], ids=["buffer", "fixed"])
@pytest.mark.parametrize("one_trade", [False, True])
def test_automation_search_rows_are_identical(world, risk, one_trade):
    data = payload([candidate(world["es"], "original", risk), candidate(world["es"], "reverse", risk)],
                   targets=(2.0, 3.0), strategies={"break_even": {"be_arm_rs": [1.0]}}, dlls_usd=[None, 600.0],
                   one_trade_per_session=[one_trade], min_trading_days=[0, 3])
    data["periods"] = PERIODS
    config = parse_automation_config(data)
    reference, fast = both(lambda: run_automation(world["con"], config).rows)
    assert fast == reference and len(fast) >= 8


def test_cancellation_is_honoured_in_fast_mode(world, source):
    from src.baseline.engine import BaselineCancelled
    request, _ = source
    with modes.override("fast"), pytest.raises(BaselineCancelled):
        run_baseline(world["con"], BaselineRequest(request.run_id, request.result_id, request.source_digest, trials=3),
                     cancel=lambda: True)


def test_fast_mode_really_runs_the_fast_kernel_and_reference_mode_never_does(world, source, monkeypatch):
    """Guards the parity tests above against passing vacuously because both runs took the same path."""
    from src.perf.account_fast import FastAccountSimulator
    calls = []
    real = FastAccountSimulator.simulate
    monkeypatch.setattr(FastAccountSimulator, "simulate", lambda self, *a, **k: calls.append(1) or real(self, *a, **k))
    request, _ = source
    with modes.override("reference"):
        run_sensitivity(world["con"], request)
    assert calls == []
    with modes.override("fast"):
        run_sensitivity(world["con"], request)
    assert len(calls) > 100


def test_environment_selects_the_mode_and_bad_values_fail_loudly(monkeypatch):
    monkeypatch.delenv(modes.ENV_MODE, raising=False)
    assert modes.current().mode == "reference" and not modes.current().fast
    monkeypatch.setenv(modes.ENV_MODE, "FAST")
    assert modes.current().mode == "fast"
    monkeypatch.setenv(modes.ENV_MODE, "turbo")
    with pytest.raises(modes.PerfConfigError):
        modes.current()
    monkeypatch.setenv(modes.ENV_MODE, "parallel")
    monkeypatch.setenv(modes.ENV_WORKERS, "0")
    with pytest.raises(modes.PerfConfigError):
        modes.current()
    monkeypatch.setenv(modes.ENV_WORKERS, "three")
    with pytest.raises(modes.PerfConfigError):
        modes.current()


# ---------------------------------------------------------------------------
# Parallel mode: bounded worker processes over independent trials
# ---------------------------------------------------------------------------


@pytest.fixture
def real_pool(monkeypatch):
    """Use worker processes even for these small studies, on a scripted (quiet) machine."""
    import src.perf.trials as trials_module
    from tests.perf.fakes import FakeSampler
    monkeypatch.setattr(trials_module, "DEFAULT_MIN_PARALLEL_SECONDS", 0.0)
    monkeypatch.setattr(trials_module, "PsutilSampler", lambda: FakeSampler(cores=32, cpu=5.0))


def parallel_and_reference(fn, workers=3):
    with modes.override("reference"):
        reference = fn()
    with modes.override("parallel", workers=workers):
        parallel = fn()
    return reference, parallel


def test_sensitivity_in_parallel_mode_is_identical_and_really_used_the_pool(world, source, real_pool):
    request, _ = source
    reference, parallel = parallel_and_reference(lambda: run_sensitivity(world["con"], request))
    assert parallel["performance"]["trials"]["mode"] == "parallel"
    assert parallel["performance"]["trials"]["pool"]["trials"] == request.trials - 1
    assert scrub(parallel) == scrub(reference)
    assert "performance" not in reference


def test_s3_in_parallel_mode_is_identical(world, source, real_pool):
    old, _ = source
    request = NextBarBERequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    reference, parallel = parallel_and_reference(lambda: run_next_bar_be(world["con"], request), workers=2)
    assert parallel["performance"]["trials"]["mode"] == "parallel"
    assert scrub(parallel) == scrub(reference)


def test_baseline_and_exit_diagnostic_in_parallel_mode_are_identical(world, source, real_pool):
    old, _ = source
    baseline = BaselineRequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    diagnostic = ExitDiagnosticRequest(old.run_id, old.result_id, old.source_digest, trials=old.trials)
    for fn in (lambda: run_baseline(world["con"], baseline), lambda: run_exit_diagnostic(world["con"], diagnostic)):
        reference, parallel = parallel_and_reference(fn)
        assert parallel["performance"]["trials"]["mode"] == "parallel"
        assert scrub(parallel) == scrub(reference)


@pytest.mark.parametrize("workers", [1, 2, 4])
def test_results_do_not_depend_on_the_worker_count(world, source, real_pool, workers):
    request, _ = source
    with modes.override("reference"):
        reference = scrub(run_sensitivity(world["con"], request))
    with modes.override("parallel", workers=workers):
        assert scrub(run_sensitivity(world["con"], request)) == reference


def test_cancelling_a_parallel_study_raises_the_engines_own_cancellation(world, source, real_pool):
    from src.baseline.engine import BaselineCancelled
    request, _ = source
    ticks = {"n": 0}

    def cancel():
        ticks["n"] += 1
        return ticks["n"] > 6

    with modes.override("parallel", workers=2), pytest.raises(BaselineCancelled):
        run_sensitivity(world["con"], request, cancel=cancel)
    import multiprocessing
    assert multiprocessing.active_children() == []


def test_tiny_studies_do_not_start_worker_processes_even_when_parallel_is_requested(world, source, monkeypatch):
    import src.perf.trials as trials_module
    from tests.perf.fakes import FakeSampler
    monkeypatch.setattr(trials_module, "PsutilSampler", lambda: FakeSampler(cores=32, cpu=5.0))
    request, _ = source
    with modes.override("parallel", workers=3):
        study = run_sensitivity(world["con"], request)
    assert study["performance"]["trials"]["mode"] == "serial" and "below" in study["performance"]["trials"]["reason"]


# ---------------------------------------------------------------------------
# Research V2 (screening / discovery / confirmation over the synthetic combination database)
# ---------------------------------------------------------------------------


def test_research_v2_runs_are_identical_in_reference_and_fast_mode_serial_and_with_workers(combination_rows, combination_db, no_replay):
    from src.research.research_v2_config import parse_config
    from src.research.research_v2_engine import run_research_v2
    from tests.combination_fixtures import add_original_penalty_results, add_reverse_results, prepare_simulation_db
    con = combination_db(combination_rows)
    prepare_simulation_db(con)
    add_reverse_results(con, profiles=("moderate",), mirror="invert")
    add_original_penalty_results(con, "moderate")
    base = {"discovery_end": "2018-12-31", "min_support": 60, "max_depth": 1, "screening_starts": 20, "penalty_profile": "zero",
            "risk": {"fixed": [200], "buffer": {"divisors": [3], "floors": [300]}}}

    def rows(**extra):
        result = run_research_v2(con, parse_config({**base, **extra}))
        return [{k: v for k, v in r.items()} for r in result.rows]

    with modes.override("reference"):
        reference = rows()
    with modes.override("fast"):
        fast = rows()
        fast_workers = rows(workers=2)
    assert reference and fast == reference and fast_workers == reference


def test_research_v2_workers_are_capped_and_leased_only_in_parallel_mode(monkeypatch):
    import src.research.research_v2_engine as v2
    import src.perf.resources as resources
    from tests.perf.fakes import FakeSampler
    monkeypatch.setattr(resources, "PsutilSampler", lambda: FakeSampler(cores=32, cpu=5.0))
    shared = object()
    with modes.override("reference"):
        evaluator = v2.Evaluator.__new__(v2.Evaluator)
        evaluator.shared, evaluator.workers, evaluator._pool, evaluator._tmp = shared, 24, None, None
        assert evaluator.workers == 24                       # untouched: parallelism there is the user's explicit choice
    with modes.override("parallel"):
        held = []

        class Spy(resources.CapacityManager):
            def acquire(self, *a, **k):
                lease = super().acquire(*a, **k)
                held.append(lease.workers)
                return lease
        monkeypatch.setattr(resources, "_capacity", Spy())
        monkeypatch.setattr(v2, "_init_worker", None, raising=False)
        evaluator = v2.Evaluator.__new__(v2.Evaluator)
        evaluator.shared, evaluator.workers, evaluator._pool, evaluator._tmp = v2.SharedState.__new__(v2.SharedState), 24, None, None
        monkeypatch.setattr("tempfile.mkstemp", lambda **k: (_ for _ in ()).throw(RuntimeError("stop before spawning")))
        with pytest.raises(RuntimeError, match="stop before spawning"):
            evaluator.__enter__()
        assert held == [8] and evaluator.workers == 8        # BALANCED provisional cap, not 24
        evaluator._lease.release()
        assert resources.capacity().snapshot()["workers_in_use"] == 0
