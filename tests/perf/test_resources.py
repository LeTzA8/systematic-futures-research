"""Resource profiles, the adaptive controller, shared admission and the priority adapter (all with a scripted machine)."""

from __future__ import annotations

import threading
import time

import psutil
import pytest

from src.perf import priority
from tests.perf.os_priority import expected_description, expected_os_priority
from src.perf.resources import (
    BALANCED,
    GIB,
    MAXIMUM,
    QUIET,
    STATE_CPU_BACKOFF,
    STATE_MEMORY_PRESSURE,
    STATE_RAMPING,
    STATE_STEADY,
    STATE_USER_ACTIVE,
    AdmissionCancelled,
    CapacityManager,
    ResourceController,
    ResourceError,
    get_profile,
)
from tests.perf.fakes import FakeClock, FakeSampler


def controller(profile="balanced", **sampler_kwargs):
    clock = FakeClock()
    sampler = FakeSampler(clock=clock, **sampler_kwargs)
    return ResourceController(profile, sampler, clock=clock), sampler, clock


def run(ctrl, clock, seconds, step=1.0):
    last = None
    for _ in range(int(seconds / step)):
        clock.advance(step)
        last = ctrl.update()
    return last


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


def test_default_profile_values_are_the_documented_balanced_targets():
    assert (BALANCED.cpu_target_pct, BALANCED.cpu_ceiling_pct) == (70, 80)
    assert (BALANCED.ram_target_pct, BALANCED.ram_ceiling_pct, BALANCED.min_available_ram_gb) == (75, 80, 16)
    assert BALANCED.worker_priority == "below_normal" and BALANCED.max_heavy_jobs == 1
    assert (QUIET.cpu_target_pct, QUIET.min_available_ram_gb) == (50, 20)
    assert MAXIMUM.cpu_target_pct > BALANCED.cpu_target_pct and MAXIMUM.min_available_ram_gb > 0


def test_profile_lookup_rejects_unknown_names_instead_of_guessing():
    assert get_profile("BALANCED") is BALANCED
    with pytest.raises(ResourceError):
        get_profile("turbo")


def test_maximum_is_never_selected_by_default():
    from src.perf import modes
    assert modes.PerfSettings().profile == "balanced"


def test_worker_bounds_are_provisional_caps_not_a_function_of_logical_processors():
    ctrl, *_ = controller("balanced", cores=32)
    assert ctrl.max_workers == 8                       # not 22 (70% of 32) and not 24-26
    quiet, *_ = controller("quiet", cores=32)
    assert quiet.max_workers == 4
    maximum, *_ = controller("maximum", cores=32)
    assert maximum.max_workers == 27                   # 90% of 32, minus one for the main process
    tiny, *_ = controller("balanced", cores=2)
    assert tiny.max_workers == 1
    assert ResourceController("balanced", FakeSampler(cores=32), requested_workers=3).max_workers == 3
    assert ResourceController("balanced", FakeSampler(cores=32), requested_workers=50).max_workers == 8


# ---------------------------------------------------------------------------
# CPU behaviour
# ---------------------------------------------------------------------------


def test_starts_conservatively_then_ramps_one_worker_at_a_time_while_cpu_is_low():
    ctrl, sampler, clock = controller(cpu=20.0)
    assert ctrl.target == 2
    targets = []
    for _ in range(40):
        clock.advance(1.0)
        targets.append(ctrl.update().target_workers)
    assert targets[-1] == ctrl.max_workers == 8
    assert all(b - a in (0, 1) for a, b in zip(targets, targets[1:])), "ramp-up must be gradual"
    assert ctrl.stats.ramp_ups == 6


def test_a_short_spike_above_the_ceiling_does_not_shed_workers():
    ctrl, sampler, clock = controller(cpu=20.0)
    run(ctrl, clock, 40)
    before = ctrl.target
    sampler.cpu = 98.0
    run(ctrl, clock, 2)                               # shorter than sustain_seconds (6)
    sampler.cpu = 20.0
    run(ctrl, clock, 10)
    assert ctrl.target >= before and ctrl.stats.cpu_backoffs == 0


def test_sustained_cpu_above_the_ceiling_sheds_workers_without_oscillating():
    ctrl, sampler, clock = controller(cpu=20.0)
    run(ctrl, clock, 40)
    top = ctrl.target
    sampler.cpu = 95.0
    targets = [run(ctrl, clock, 1).target_workers for _ in range(60)]
    assert min(targets) < top and ctrl.stats.cpu_backoffs >= 1
    assert min(targets) >= 1
    # never moves up while still over the ceiling, and each step down is separated by the cooldown
    assert all(b <= a for a, b in zip(targets, targets[1:]))
    changes = [i for i in range(1, len(targets)) if targets[i] != targets[i - 1]]
    assert all(b - a >= BALANCED.cooldown_seconds for a, b in zip(changes, changes[1:]))
    assert ctrl.last.state == STATE_CPU_BACKOFF


def test_recovers_and_ramps_again_once_cpu_falls_back_below_target():
    ctrl, sampler, clock = controller(cpu=20.0)
    run(ctrl, clock, 40)
    sampler.cpu = 95.0
    run(ctrl, clock, 40)
    low = ctrl.target
    sampler.cpu = 30.0
    run(ctrl, clock, 60)
    assert ctrl.target > low


def test_cpu_at_target_is_steady_and_holds_the_worker_count():
    ctrl, sampler, clock = controller(cpu=68.0)
    run(ctrl, clock, 30)
    held = ctrl.target
    run(ctrl, clock, 30)
    assert ctrl.target == held and ctrl.last.state == STATE_STEADY


def test_the_system_wide_figure_is_what_counts_not_this_process():
    """Other applications' load pushes system CPU over the ceiling and the study backs off for them."""
    ctrl, sampler, clock = controller(cpu=15.0)
    run(ctrl, clock, 40)
    sampler.cpu = 90.0                                # a browser and a video, not the study
    run(ctrl, clock, 30)
    assert ctrl.stats.cpu_backoffs >= 1


def test_recent_user_input_lowers_the_cpu_target_on_balanced_but_not_on_maximum():
    ctrl, sampler, clock = controller(cpu=20.0, idle=2.0)
    run(ctrl, clock, 60)
    assert ctrl.target <= ctrl.max_workers
    sampler.cpu = 62.0                                # above the 55% foreground cap, below the normal 70% target
    state = run(ctrl, clock, 30).state
    assert state in (STATE_USER_ACTIVE, STATE_CPU_BACKOFF)
    maximum, msampler, mclock = controller("maximum", cpu=62.0, idle=2.0)
    run(maximum, mclock, 30)
    assert maximum.stats.cpu_backoffs == 0


def test_an_unknown_idle_time_never_changes_the_targets():
    ctrl, sampler, clock = controller(cpu=64.0, idle=None)
    run(ctrl, clock, 40)
    assert ctrl.stats.cpu_backoffs == 0


# ---------------------------------------------------------------------------
# RAM behaviour
# ---------------------------------------------------------------------------


def test_available_ram_below_the_reserve_drops_to_one_worker_immediately():
    ctrl, sampler, clock = controller(cpu=20.0)
    run(ctrl, clock, 40)
    assert ctrl.target > 1
    sampler.available_gb = 15.0                       # reserve is 16 GiB
    decision = run(ctrl, clock, 1)
    assert decision.target_workers == 1 and decision.state == STATE_MEMORY_PRESSURE
    assert "reserve" in decision.reason and ctrl.stats.memory_pressure_events == 1


def test_ram_use_at_the_emergency_ceiling_drops_to_one_worker():
    ctrl, sampler, clock = controller(cpu=20.0, total_gb=64.0)
    run(ctrl, clock, 40)
    sampler.set_memory_used(81.0)
    sampler.available_gb = 40.0                       # plenty of absolute headroom; the percentage ceiling still applies
    assert run(ctrl, clock, 1).state == STATE_MEMORY_PRESSURE


def test_ram_between_target_and_ceiling_holds_but_does_not_shed_or_grow():
    ctrl, sampler, clock = controller(cpu=20.0, total_gb=128.0)
    run(ctrl, clock, 40)
    held = ctrl.target
    sampler.set_memory_used(78.0)                     # above the 75% target, below the 80% ceiling; 28 GiB still available
    run(ctrl, clock, 30)
    assert ctrl.target == held


def test_no_new_worker_is_added_when_its_memory_would_breach_the_reserve():
    ctrl, sampler, clock = controller(cpu=10.0)
    ctrl.per_worker_bytes = 4 * GIB
    sampler.available_gb = 17.0                       # reserve 16: one more 4 GiB worker would breach it
    before = ctrl.target
    run(ctrl, clock, 30)
    assert ctrl.target == before


def test_measured_worker_memory_replaces_the_planning_allowance_with_headroom():
    ctrl, *_ = controller()
    ctrl.update_per_worker_bytes(int(2.0 * GIB))
    assert ctrl.per_worker_bytes == int(2.5 * GIB)
    ctrl.update_per_worker_bytes(int(0.1 * GIB))
    assert ctrl.per_worker_bytes == int(2.5 * GIB), "a smaller reading must not shrink the allowance"


def test_memory_pressure_clears_and_ramping_resumes():
    ctrl, sampler, clock = controller(cpu=20.0)
    run(ctrl, clock, 40)
    sampler.available_gb = 10.0
    run(ctrl, clock, 3)
    sampler.available_gb = 48.0
    states = {run(ctrl, clock, 1).state for _ in range(30)}
    assert STATE_RAMPING in states or STATE_STEADY in states
    assert ctrl.target > 1


def test_describe_documents_the_soft_nature_of_the_limit():
    ctrl, *_ = controller()
    info = ctrl.describe()
    assert info["profile"] == "balanced" and "soft" in info["enforcement"]


# ---------------------------------------------------------------------------
# Shared admission
# ---------------------------------------------------------------------------


def test_only_one_heavy_job_runs_at_a_time_under_balanced():
    manager = CapacityManager()
    first = manager.acquire("job-1", "S3", 6, profile="balanced", budget=8)
    assert first.workers == 6
    got = []

    def second():
        lease = manager.acquire("job-2", "Automation", 6, profile="balanced", budget=8)
        got.append(lease)

    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    time.sleep(0.4)
    assert got == [] and manager.snapshot()["workers_in_use"] == 6
    first.release()
    thread.join(5)
    assert got and got[0].workers == 6
    got[0].release()
    assert manager.snapshot()["workers_in_use"] == 0


def test_the_sum_of_workers_never_exceeds_the_budget_under_maximum():
    manager = CapacityManager()
    a = manager.acquire("a", "A", 5, profile="maximum", budget=8)
    b = manager.acquire("b", "B", 5, profile="maximum", budget=8)
    assert a.workers + b.workers <= 8 and b.workers == 3
    with pytest.raises(ResourceError):
        manager.acquire("c", "C", 1, profile="maximum", budget=8, timeout=0.3)
    a.release(); b.release()


def test_waiting_for_capacity_is_cancellable():
    manager = CapacityManager()
    held = manager.acquire("a", "A", 4, profile="balanced", budget=8)
    cancelled = threading.Event()
    errors = []

    def waiter():
        try:
            manager.acquire("b", "B", 4, profile="balanced", budget=8, cancel_check=cancelled.is_set)
        except AdmissionCancelled as exc:
            errors.append(exc)

    thread = threading.Thread(target=waiter, daemon=True)
    thread.start()
    time.sleep(0.3)
    cancelled.set()
    thread.join(5)
    assert errors and not thread.is_alive()
    held.release()


def test_releasing_twice_is_harmless_and_frees_the_slot():
    manager = CapacityManager()
    lease = manager.acquire("a", "A", 2, profile="balanced", budget=8)
    lease.release(); lease.release()
    assert manager.snapshot()["workers_in_use"] == 0
    with manager.acquire("b", "B", 2, profile="balanced", budget=8):
        assert manager.snapshot()["workers_in_use"] == 2


# ---------------------------------------------------------------------------
# Priority adapter (Windows branch exercised with a stand-in)
# ---------------------------------------------------------------------------


class FakePsutil:
    BELOW_NORMAL_PRIORITY_CLASS = 0x4000
    IDLE_PRIORITY_CLASS = 0x40
    calls: list = []

    class Process:
        def __init__(self, pid=None):
            self.pid = pid

        def nice(self, value):
            FakePsutil.calls.append((self.pid, value))


def test_windows_priority_classes_are_applied_by_name():
    FakePsutil.calls = []
    assert "BELOW_NORMAL" in priority.set_process_priority("below_normal", 123, psutil_module=FakePsutil, platform="win32")
    assert "IDLE" in priority.set_process_priority("idle", psutil_module=FakePsutil, platform="win32")
    assert FakePsutil.calls == [(123, FakePsutil.BELOW_NORMAL_PRIORITY_CLASS), (None, FakePsutil.IDLE_PRIORITY_CLASS)]


def test_priority_failure_is_reported_not_raised_and_normal_changes_nothing():
    class Denied(FakePsutil):
        class Process:
            def __init__(self, pid=None):
                pass

            def nice(self, value):
                raise PermissionError("denied")

    assert priority.set_process_priority("below_normal", psutil_module=Denied, platform="win32").startswith("unchanged")
    assert priority.set_process_priority("normal") == "unchanged (normal)"
    with pytest.raises(ValueError):
        priority.set_process_priority("realtime")


@pytest.mark.parametrize("level", ["below_normal", "idle"])
def test_the_operating_system_really_lowers_a_child_process_priority(level):
    """Windows: the process priority class.  POSIX: niceness.  Either way the value is read back from the OS, not from our text."""
    import json, os, subprocess, sys
    code = ("import json,sys,psutil; sys.path.insert(0, %r); from src.perf.priority import set_process_priority; "
            "r = set_process_priority(%r); print(json.dumps([r, int(psutil.Process().nice())]))" % (os.getcwd(), level))
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, (done.returncode, done.stdout, done.stderr)
    result, held = json.loads(done.stdout.strip().splitlines()[-1])
    assert result == expected_description(level), result
    assert held == int(expected_os_priority(level)), (held, result)


def test_priority_can_be_lowered_on_another_process_by_pid_and_that_process_cleaned_up():
    """The ``pid`` branch of the adapter acts on a real second process (the process doing the testing is never touched)."""
    import subprocess, sys
    own = psutil.Process().nice()
    kwargs = {"creationflags": subprocess.NORMAL_PRIORITY_CLASS} if sys.platform == "win32" else {}
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], **kwargs)
    try:
        assert psutil.Process(child.pid).nice() != expected_os_priority("below_normal"), "the child must start at a higher priority"
        assert priority.set_process_priority("below_normal", child.pid) == expected_description("below_normal")
        assert psutil.Process(child.pid).nice() == expected_os_priority("below_normal")
        assert psutil.Process().nice() == own, "lowering the child must not change this process"
    finally:
        child.kill()
        child.wait(timeout=10)
    assert not psutil.pid_exists(child.pid)
