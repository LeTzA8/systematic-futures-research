"""The ordered process pool and the trial runner: order, completeness, determinism, failure, cancellation, cleanup.

Workers are real ``spawn`` processes (the Windows start method), so what passes here does not depend on ``fork``.
"""

from __future__ import annotations

import time

import psutil
import pytest

from src.perf import modes
from src.perf.parallel import OrderedTrialPool, PoolCancelled, WorkerCrashed, WorkerTaskError
from src.perf.reference import fast_trial_kernel, reference_trial
from src.perf.resources import ResourceController
from src.perf.synthetic import build_synthetic_study
from src.perf.trials import TrialRunner, TrialsCancelled
from tests.perf.fakes import FakeClock, FakeSampler
from tests.perf.os_priority import expected_description, expected_os_priority, os_priority

K = "tests.perf.pool_kernels:"


def children_alive(pids):
    alive = []
    for pid in pids:
        try:
            process = psutil.Process(pid)
            if process.is_running() and process.status() != psutil.STATUS_ZOMBIE:
                alive.append(pid)
        except psutil.NoSuchProcess:
            pass
    return alive


def run_pool(ctx, kernel, trials, **kw):
    pool = OrderedTrialPool(ctx, K + kernel, **kw)
    with pool:
        out = list(pool.map(trials))
    return out, pool


# ---------------------------------------------------------------------------
# Ordering and completeness
# ---------------------------------------------------------------------------


def test_results_come_back_in_trial_order_even_when_workers_finish_out_of_order():
    trials = list(range(24))
    out, pool = run_pool({"count": 24}, "slow_early_trials", trials, workers=3, chunk_trials=2)
    assert [t for t, _ in out] == trials and [r["trial"] for _, r in out] == trials
    assert pool.stats.out_of_order_chunks > 0, "the scenario never completed chunks out of order, so it proved nothing"
    assert len({r["pid"] for _, r in out}) > 1, "more than one worker process must have contributed"


@pytest.mark.parametrize("workers,chunk", [(1, 1), (2, 3), (4, 1), (3, 7)])
def test_every_trial_is_produced_exactly_once_for_any_worker_count_and_chunk_size(workers, chunk):
    trials = [5, 9, 2, 40, 41, 7, 100, 13, 0, 3, 77]            # unsorted, with gaps: order is the caller's, not numeric
    out, _ = run_pool({"offset": 11}, "identity", trials, workers=workers, chunk_trials=chunk)
    assert [t for t, _ in out] == trials
    assert all(r["offset"] == 11 and r["trial"] == t for t, r in out)


def test_duplicate_trial_indices_are_refused():
    pool = OrderedTrialPool({"offset": 0}, K + "identity", workers=1)
    try:
        with pytest.raises(ValueError):
            list(pool.map([1, 2, 2]))
    finally:
        pool.close(terminate=True)


def test_an_empty_job_returns_nothing_and_leaves_no_workers():
    out, pool = run_pool({"offset": 0}, "identity", [], workers=2)
    assert out == [] and pool.live_workers() == 0


def test_workers_are_spawned_lazily_and_never_beyond_the_cap():
    out, pool = run_pool({"offset": 0}, "identity", list(range(3)), workers=8, chunk_trials=1)
    assert 1 <= pool.stats.workers_started <= 8 and pool.stats.start_method == "spawn"


def test_workers_run_below_normal_priority():
    """The workers report the platform's priority text AND the operating system really holds that priority for them."""
    expected = expected_os_priority("below_normal")
    with OrderedTrialPool({"offset": 0}, K + "identity", workers=2, chunk_trials=1, priority="below_normal") as pool:
        out = list(pool.map(list(range(4))))
        ready_pids = list(pool._pids.values())                  # workers that have reported in, so have applied their priority
        held = {pid: os_priority(pid) for pid in ready_pids}   # the workers are still alive inside the ``with``
    assert [t for t, _ in out] == list(range(4))
    assert pool.stats.priorities and all(p == expected_description("below_normal") for p in pool.stats.priorities)
    assert len(pool.stats.priorities) == len(ready_pids) >= 1
    assert held and all(value == expected for value in held.values()), held
    assert children_alive([p.pid for p in pool._procs]) == []


def test_idle_priority_is_applied_to_workers_by_the_operating_system():
    expected = expected_os_priority("idle")
    with OrderedTrialPool({"offset": 0}, K + "identity", workers=1, chunk_trials=1, priority="idle") as pool:
        list(pool.map([0, 1]))
        held = [os_priority(pid) for pid in pool._pids.values()]
    assert pool.stats.priorities == [expected_description("idle")]
    assert held == [expected]


def test_a_cancelled_pool_held_low_priority_until_stopped_and_leaves_no_workers():
    """Priority must be in force while workers run (not only reported), and cancelling must still clean them all up."""
    expected = expected_os_priority("below_normal")
    pool = OrderedTrialPool({"seconds": 30.0}, K + "sleepy", workers=2, chunk_trials=1, priority="below_normal")
    started = time.monotonic()
    held: dict[int, object] = {}

    def cancel():
        if len(pool._pids) == 2 or time.monotonic() - started > 25:
            held.update({pid: os_priority(pid) for pid in pool._pids.values()})
            return True
        return False

    with pytest.raises(PoolCancelled):
        with pool:
            list(pool.map(range(20), cancel_check=cancel))
    pids = [p.pid for p in pool._procs]
    assert len(held) == 2 and all(value == expected for value in held.values()), held
    assert pool.stats.cancel_latency_seconds is not None and pool.stats.cancel_latency_seconds < 5
    assert children_alive(pids) == [] and not any(psutil.pid_exists(pid) for pid in pids)


# ---------------------------------------------------------------------------
# Determinism against the serial reference
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def study():
    return build_synthetic_study("tiny", 17)


@pytest.mark.parametrize("workers,chunk", [(1, 1), (2, 2), (3, 1)])
def test_pooled_fast_trials_equal_the_serial_reference_exactly(study, workers, chunk):
    trials = list(range(10))
    expected = [reference_trial(study, t) for t in trials]
    with OrderedTrialPool(study, "src.perf.reference:fast_trial_kernel", workers=workers, chunk_trials=chunk) as pool:
        got = [result for _, result in pool.map(trials)]
    assert got == expected


def test_different_seeds_give_different_trials_and_the_same_seed_the_same_ones(study):
    a = [reference_trial(study, t, seed=1) for t in range(4)]
    b = [reference_trial(study, t, seed=2) for t in range(4)]
    again = [fast_trial_kernel(study, t) for t in range(4)]
    assert a != b and again == [reference_trial(study, t) for t in range(4)]


# ---------------------------------------------------------------------------
# Failure
# ---------------------------------------------------------------------------


def test_a_kernel_error_stops_the_pool_with_the_remote_traceback_and_leaves_no_workers():
    pool = OrderedTrialPool({"bad": 5}, K + "fail_on", workers=2, chunk_trials=1)
    with pytest.raises(WorkerTaskError) as info:
        with pool:
            list(pool.map(range(12)))
    assert "boom at trial 5" in str(info.value) and "ValueError" in str(info.value)
    assert children_alive([p.pid for p in pool._procs]) == []


def test_a_crashed_worker_is_reported_and_nothing_is_silently_recomputed():
    pool = OrderedTrialPool({"bad": 6}, K + "crash_on", workers=2, chunk_trials=1)
    seen = []
    with pytest.raises(WorkerCrashed) as info:
        with pool:
            for trial, _ in pool.map(range(20)):
                seen.append(trial)
    assert "code 7" in str(info.value)
    assert seen == sorted(set(seen)) and 6 not in seen and set(seen) <= set(range(6)), "delivered results must be a clean prefix"
    assert children_alive([p.pid for p in pool._procs]) == []


def test_an_unimportable_kernel_is_rejected_before_any_process_starts():
    with pytest.raises((AttributeError, ModuleNotFoundError)):
        OrderedTrialPool({}, K + "no_such_kernel", workers=2)
    with pytest.raises(ValueError):
        OrderedTrialPool({}, "not-a-reference", workers=2)


# ---------------------------------------------------------------------------
# Cancellation and cleanup
# ---------------------------------------------------------------------------


def test_cancellation_stops_workers_promptly_and_cleans_up():
    pool = OrderedTrialPool({"seconds": 30.0}, K + "sleepy", workers=3, chunk_trials=1)
    flag = {"stop": False}
    started = time.monotonic()

    def cancel():
        if time.monotonic() - started > 1.5:
            flag["stop"] = True
        return flag["stop"]

    with pytest.raises(PoolCancelled):
        with pool:
            list(pool.map(range(50), cancel_check=cancel))
    assert time.monotonic() - started < 15
    assert pool.stats.cancel_latency_seconds is not None and pool.stats.cancel_latency_seconds < 5
    assert children_alive([p.pid for p in pool._procs]) == []


def test_normal_completion_leaves_no_child_processes():
    out, pool = run_pool({"offset": 0}, "identity", list(range(8)), workers=3, chunk_trials=1)
    assert children_alive([p.pid for p in pool._procs]) == []


# ---------------------------------------------------------------------------
# Resource control inside the pool
# ---------------------------------------------------------------------------


def test_memory_pressure_limits_the_pool_to_one_chunk_in_flight():
    clock = FakeClock()
    sampler = FakeSampler(cores=32, cpu=5.0, available_gb=4.0, ram_used_pct=94.0, clock=clock)
    controller = ResourceController("balanced", sampler, clock=clock)
    pool = OrderedTrialPool({"offset": 0}, K + "identity", workers=4, controller=controller, chunk_trials=1, control_seconds=0.0)
    with pool:
        out = list(pool.map(range(10)))
    assert [t for t, _ in out] == list(range(10))
    assert pool.stats.peak_in_flight == 1 and pool.stats.workers_started == 1
    assert controller.stats.memory_pressure_events >= 1


def test_the_pool_grows_only_as_the_controller_allows():
    clock = FakeClock()
    sampler = FakeSampler(cores=32, cpu=5.0, clock=clock)
    controller = ResourceController("balanced", sampler, clock=clock)
    pool = OrderedTrialPool({"offset": 0}, K + "identity", workers=8, controller=controller, chunk_trials=1, control_seconds=0.0)
    with pool:
        list(pool.map(range(12)))
    assert pool.stats.workers_started <= 8 and pool.stats.peak_in_flight <= 8


# ---------------------------------------------------------------------------
# TrialRunner: serial / parallel decision
# ---------------------------------------------------------------------------


def settings(mode, workers=None):
    return modes.PerfSettings(mode=mode, workers=workers)


def test_reference_and_fast_modes_never_start_a_process(study):
    for mode in ("reference", "fast"):
        runner = TrialRunner(study, "src.perf.reference:reference_trial_kernel", settings=settings(mode))
        out = list(runner.run(range(3)))
        assert runner.telemetry["mode"] == "serial" and [t for t, _ in out] == [0, 1, 2]


def test_tiny_jobs_stay_in_process_even_in_parallel_mode(study):
    runner = TrialRunner(study, "src.perf.reference:fast_trial_kernel", settings=settings("parallel", 4),
                         sampler=FakeSampler(cores=32, cpu=5.0))
    out = list(runner.run(range(4)))
    assert runner.telemetry["mode"] == "serial" and "below" in runner.telemetry["reason"]
    assert out == [(t, reference_trial(study, t)) for t in range(4)]


def test_parallel_mode_uses_the_pool_for_real_work_and_matches_the_reference(study):
    runner = TrialRunner(study, "src.perf.reference:fast_trial_kernel", settings=settings("parallel", 3),
                         sampler=FakeSampler(cores=32, cpu=5.0), min_parallel_seconds=0.0, chunk_trials=1)
    out = list(runner.run(range(9)))
    assert runner.telemetry["mode"] == "parallel" and runner.telemetry["pool"]["trials"] == 8
    assert out == [(t, reference_trial(study, t)) for t in range(9)]
    assert runner.telemetry["resources"]["profile"] == "balanced"


def test_runner_cancellation_during_a_pooled_run_is_reported_as_cancelled():
    """Trial 0 is quick (so the runner decides to use workers); every later trial would sleep 30 s unless cancelled."""
    started = time.monotonic()
    runner = TrialRunner({"first": 0, "seconds": 30.0}, K + "quick_first_then_slow", settings=settings("parallel", 2),
                         sampler=FakeSampler(cores=32, cpu=5.0), min_parallel_seconds=0.0, chunk_trials=1,
                         cancel_check=lambda: time.monotonic() - started > 2.5)
    with pytest.raises(TrialsCancelled):
        list(runner.run(range(40)))
    assert time.monotonic() - started < 20
    assert runner.telemetry["mode"] == "parallel" and runner.telemetry["pool"]["cancel_latency_seconds"] < 5


def test_missing_monitoring_falls_back_to_serial_with_a_recorded_reason(study, monkeypatch):
    import src.perf.trials as trials_module
    from src.perf.resources import ResourceError

    def refuse(*a, **k):
        raise ResourceError("psutil is required")

    monkeypatch.setattr(trials_module, "ResourceController", refuse)
    runner = TrialRunner(study, "src.perf.reference:fast_trial_kernel", settings=settings("parallel", 3), min_parallel_seconds=0.0)
    out = list(runner.run(range(4)))
    assert runner.telemetry["mode"] == "serial" and "unavailable" in runner.telemetry["reason"]
    assert out == [(t, reference_trial(study, t)) for t in range(4)]


def test_two_heavy_jobs_share_one_budget_instead_of_each_taking_a_full_allocation(study):
    import threading
    from src.perf.resources import capacity
    log = []

    def job(name):
        runner = TrialRunner({"seconds": 0.05}, K + "sleepy", settings=settings("parallel", 4),
                             sampler=FakeSampler(cores=32, cpu=5.0), min_parallel_seconds=0.0, chunk_trials=1, label=name)
        before = capacity().snapshot()["workers_in_use"]
        list(runner.run(range(12)))
        log.append((name, before, runner.telemetry["lease_workers"]))

    threads = [threading.Thread(target=job, args=(n,)) for n in ("S3", "Automation")]
    [t.start() for t in threads]
    [t.join(120) for t in threads]
    assert len(log) == 2
    assert max(b for _, b, _ in log) <= 4, "the second study must wait for the first to release its workers"
    assert capacity().snapshot()["workers_in_use"] == 0
