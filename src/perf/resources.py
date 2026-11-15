"""Resource profiles, an adaptive worker-count controller and a shared admission manager for heavy studies.

What this is, and what it is not
--------------------------------
Parallel studies are a *soft*, cooperative limiter.  The controller samples whole-system CPU and memory about once a second
and moves a **target worker count**; the pool only submits new work up to that target and lets running chunks finish.  It
therefore:

* does not guarantee that system CPU stays under a percentage: a chunk already running keeps its core until it ends, a
  browser can spike on its own, and a short excursion above the ceiling is expected and tolerated -- only a *sustained*
  excursion (``sustain_seconds``) causes a back-off;
* never kills a calculation for an ordinary CPU spike.  Memory is the only hard stop: below the available-RAM reserve (or
  above the RAM ceiling) the target drops to one worker and no new batches are submitted beyond it;
* cannot make a CPU percentage out of a worker count: on a hybrid CPU (8 performance + 16 efficiency cores) one worker is not
  a fixed share of the machine, so the worker count is *adjusted from measured utilisation*, not computed from it.  Core
  indices are never assumed and CPU affinity is not touched.

Defaults are deliberately conservative (see ``worker_cap``) and are to be raised only from Windows scaling measurements.

Profiles: ``quiet`` (foreground first), ``balanced`` (default) and ``maximum`` (explicit opt-in only; never selected
automatically, still bounded by the memory reserve).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import os
import sys
import threading
import time
from typing import Callable, Protocol

GIB = 1024 ** 3


class ResourceError(RuntimeError):
    pass


@dataclass(frozen=True)
class ResourceProfile:
    name: str
    cpu_target_pct: float            # whole-system CPU the controller steers towards
    cpu_ceiling_pct: float           # sustained excursions above this shed workers
    ram_target_pct: float            # no new workers while system RAM use is above this
    ram_ceiling_pct: float           # emergency: drop to one worker
    min_available_ram_gb: float      # reserve that must remain available
    worker_cap: int                  # provisional upper bound until Windows scaling is measured (0: derived from the CPU)
    worker_priority: str             # below_normal | idle | normal
    max_heavy_jobs: int
    sustain_seconds: float
    cooldown_seconds: float
    active_user_cpu_cap_pct: float | None   # lower CPU target while the user is working (None: do not look)
    per_worker_ram_gb: float = 1.0   # planning allowance per worker process until measured RSS replaces it


QUIET = ResourceProfile(
    "quiet", cpu_target_pct=50, cpu_ceiling_pct=65, ram_target_pct=65, ram_ceiling_pct=75, min_available_ram_gb=20,
    worker_cap=4, worker_priority="idle", max_heavy_jobs=1, sustain_seconds=4, cooldown_seconds=3,
    active_user_cpu_cap_pct=35)
BALANCED = ResourceProfile(
    "balanced", cpu_target_pct=70, cpu_ceiling_pct=80, ram_target_pct=75, ram_ceiling_pct=80, min_available_ram_gb=16,
    worker_cap=8, worker_priority="below_normal", max_heavy_jobs=1, sustain_seconds=6, cooldown_seconds=4,
    active_user_cpu_cap_pct=55)
MAXIMUM = ResourceProfile(
    "maximum", cpu_target_pct=90, cpu_ceiling_pct=95, ram_target_pct=85, ram_ceiling_pct=90, min_available_ram_gb=6,
    worker_cap=0, worker_priority="below_normal", max_heavy_jobs=2, sustain_seconds=10, cooldown_seconds=5,
    active_user_cpu_cap_pct=None)
PROFILES = {p.name: p for p in (QUIET, BALANCED, MAXIMUM)}


def get_profile(name: str | ResourceProfile) -> ResourceProfile:
    if isinstance(name, ResourceProfile):
        return name
    try:
        return PROFILES[str(name).strip().lower()]
    except KeyError:
        raise ResourceError(f"unknown resource profile {name!r}; choose one of {', '.join(PROFILES)}") from None


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Snapshot:
    cpu_pct: float                    # whole-system utilisation since the previous sample
    ram_used_pct: float
    available_bytes: int
    total_bytes: int
    user_idle_seconds: float | None = None    # seconds since the last keyboard / mouse input, when known
    at: float = 0.0


class Sampler(Protocol):
    def sample(self) -> Snapshot: ...
    def logical_cores(self) -> int: ...
    def process_rss(self, pid: int) -> int | None: ...


class PsutilSampler:
    """Whole-system sampler on psutil.  ``psutil.cpu_percent(interval=None)`` is non-blocking and measures since last call."""

    def __init__(self) -> None:
        try:
            import psutil
        except ImportError as exc:                              # pragma: no cover - exercised only without psutil
            raise ResourceError("psutil is required for resource-aware parallel execution (pip install psutil)") from exc
        self._psutil = psutil
        psutil.cpu_percent(interval=None)                       # prime the delta counter

    def sample(self) -> Snapshot:
        psutil = self._psutil
        memory = psutil.virtual_memory()
        return Snapshot(
            cpu_pct=float(psutil.cpu_percent(interval=None)), ram_used_pct=float(memory.percent),
            available_bytes=int(memory.available), total_bytes=int(memory.total),
            user_idle_seconds=_user_idle_seconds(), at=time.monotonic())

    def logical_cores(self) -> int:
        return int(self._psutil.cpu_count(logical=True) or os.cpu_count() or 1)

    def process_rss(self, pid: int) -> int | None:
        try:
            return int(self._psutil.Process(pid).memory_info().rss)
        except Exception:
            return None


def _user_idle_seconds() -> float | None:
    """Seconds since the last user input on Windows (``GetLastInputInfo``); unknown elsewhere.

    This is the only foreground-activity signal used.  It is Windows-only and unverified from the development Mac.
    """
    if sys.platform != "win32":
        return None
    try:                                                         # pragma: no cover - Windows only
        import ctypes
        from ctypes import wintypes

        class LASTINPUTINFO(ctypes.Structure):
            _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]

        info = LASTINPUTINFO()
        info.cbSize = ctypes.sizeof(LASTINPUTINFO)
        if not ctypes.windll.user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return max(0.0, (ctypes.windll.kernel32.GetTickCount() - info.dwTime) / 1000.0)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

STATE_RAMPING = "ramping"
STATE_STEADY = "steady"
STATE_CPU_BACKOFF = "cpu_backoff"
STATE_MEMORY_PRESSURE = "memory_pressure"
STATE_USER_ACTIVE = "user_active"
USER_ACTIVE_WITHIN_SECONDS = 10.0
EWMA_ALPHA = 0.4


@dataclass
class Decision:
    target_workers: int
    state: str
    reason: str
    cpu_ewma: float
    snapshot: Snapshot | None = None


@dataclass
class ControllerStats:
    samples: int = 0
    cpu_backoffs: int = 0
    memory_pressure_events: int = 0
    ramp_ups: int = 0
    peak_target: int = 0
    min_available_gb_seen: float = float("inf")
    peak_cpu_pct: float = 0.0
    seconds_over_ceiling: float = 0.0
    transitions: list[tuple[float, str, int]] = field(default_factory=list)


class ResourceController:
    """Moves a target worker count from measured system load.  Pure of threads: call :meth:`update` about once a second."""

    def __init__(self, profile: str | ResourceProfile = "balanced", sampler: Sampler | None = None, *,
                 clock: Callable[[], float] = time.monotonic, requested_workers: int | None = None,
                 per_worker_gb: float | None = None) -> None:
        self.profile = get_profile(profile)
        self.sampler = sampler if sampler is not None else PsutilSampler()
        self.clock = clock
        self.cores = max(1, self.sampler.logical_cores())
        self.per_worker_bytes = int((per_worker_gb if per_worker_gb is not None else self.profile.per_worker_ram_gb) * GIB)
        self.max_workers = self._max_workers(requested_workers)
        self.target = min(self.max_workers, 2)               # begin conservatively, ramp up while there is room
        self.stats = ControllerStats(peak_target=self.target)
        self._ewma: float | None = None
        self._over_since: float | None = None
        self._last_change = clock()
        self._last_sample_at: float | None = None
        self.state = STATE_RAMPING
        self.last: Decision | None = None

    # -- bounds ---------------------------------------------------------------------------------------------------
    def _max_workers(self, requested: int | None) -> int:
        p = self.profile
        by_cpu = max(1, int(math.floor(p.cpu_target_pct / 100.0 * self.cores)) - 1)   # leave one for the main process / UI
        cap = by_cpu if p.worker_cap <= 0 else min(by_cpu, p.worker_cap)
        if requested is not None:
            cap = min(cap, max(1, int(requested)))
        return max(1, cap)

    def update_per_worker_bytes(self, measured_rss: int) -> None:
        """Replace the planning allowance with a measured worker RSS (keeps 25% headroom, never below the allowance)."""
        self.per_worker_bytes = max(self.per_worker_bytes, int(measured_rss * 1.25))

    # -- one control step ------------------------------------------------------------------------------------------
    def update(self) -> Decision:
        p = self.profile
        snap = self.sampler.sample()
        now = self.clock()
        stats = self.stats
        stats.samples += 1
        stats.peak_cpu_pct = max(stats.peak_cpu_pct, snap.cpu_pct)
        stats.min_available_gb_seen = min(stats.min_available_gb_seen, snap.available_bytes / GIB)
        self._ewma = snap.cpu_pct if self._ewma is None else EWMA_ALPHA * snap.cpu_pct + (1 - EWMA_ALPHA) * self._ewma
        ewma = self._ewma
        elapsed = 0.0 if self._last_sample_at is None else max(0.0, now - self._last_sample_at)
        self._last_sample_at = now

        reserve = p.min_available_ram_gb * GIB
        previous_target, previous_state = self.target, self.state
        reason = "within targets"

        user_active = (p.active_user_cpu_cap_pct is not None and snap.user_idle_seconds is not None
                       and snap.user_idle_seconds < USER_ACTIVE_WITHIN_SECONDS)
        cpu_target = min(p.cpu_target_pct, p.active_user_cpu_cap_pct) if user_active else p.cpu_target_pct
        cpu_ceiling = min(p.cpu_ceiling_pct, cpu_target + 10.0) if user_active else p.cpu_ceiling_pct

        if snap.available_bytes < reserve or snap.ram_used_pct >= p.ram_ceiling_pct:
            # The only hard rule: protect the memory reserve.  One worker keeps the study moving; nothing is killed.
            if self.state != STATE_MEMORY_PRESSURE:
                stats.memory_pressure_events += 1
            self.target, self.state = 1, STATE_MEMORY_PRESSURE
            reason = (f"available RAM {snap.available_bytes / GIB:.1f} GiB below the {p.min_available_ram_gb:g} GiB reserve"
                      if snap.available_bytes < reserve else f"RAM use {snap.ram_used_pct:.0f}% at the {p.ram_ceiling_pct:g}% ceiling")
            self._over_since = None
            self._last_change = now
        else:
            over = ewma > cpu_ceiling
            if over:
                stats.seconds_over_ceiling += elapsed
                self._over_since = self._over_since if self._over_since is not None else now
            else:
                self._over_since = None
            if over and now - (self._over_since or now) >= p.sustain_seconds and now - self._last_change >= p.cooldown_seconds:
                shed = max(1, int(math.ceil((ewma - cpu_target) * self.cores / 100.0 / 2.0)))   # half the excess, at least one
                self.target = max(1, self.target - shed)
                self.state, reason = STATE_CPU_BACKOFF, f"system CPU {ewma:.0f}% above the {cpu_ceiling:g}% ceiling for {p.sustain_seconds:g}s"
                stats.cpu_backoffs += 1
                self._last_change = now
                self._over_since = now                          # require another full window before the next step down
            elif over:
                reason = f"system CPU {ewma:.0f}% above the {cpu_ceiling:g}% ceiling; waiting out the sustain / cooldown window"
            elif previous_state == STATE_MEMORY_PRESSURE and self.target == 1:
                self.state, reason = STATE_RAMPING, "memory pressure cleared; ramping up again"
                self._last_change = now
            elif (ewma < cpu_target - 8.0 and snap.ram_used_pct < p.ram_target_pct and self.target < self.max_workers
                  and snap.available_bytes - self.per_worker_bytes >= reserve
                  and now - self._last_change >= p.cooldown_seconds * (1.0 if ewma < cpu_target - 25.0 else 1.5)):
                self.target += 1                                 # ramp up gradually: one worker per (longer) cooldown
                self.state, reason = STATE_RAMPING, f"system CPU {ewma:.0f}% below the {cpu_target:g}% target"
                stats.ramp_ups += 1
                self._last_change = now
            elif user_active and ewma > cpu_target and self.state != STATE_CPU_BACKOFF:
                self.state, reason = STATE_USER_ACTIVE, "user input detected; holding to the lower foreground target"
            elif self.state in (STATE_RAMPING, STATE_CPU_BACKOFF, STATE_USER_ACTIVE, STATE_MEMORY_PRESSURE) and ewma >= cpu_target - 8.0:
                self.state, reason = STATE_STEADY, "at target"
            self.target = min(self.target, self.max_workers)

        stats.peak_target = max(stats.peak_target, self.target)
        if (self.target, self.state) != (previous_target, previous_state):
            stats.transitions.append((now, self.state, self.target))
        self.last = Decision(self.target, self.state, reason, ewma, snap)
        return self.last

    def describe(self) -> dict:
        p, s = self.profile, self.stats
        return {
            "profile": p.name, "logical_cores": self.cores, "max_workers": self.max_workers, "target_workers": self.target,
            "state": self.state, "cpu_target_pct": p.cpu_target_pct, "cpu_ceiling_pct": p.cpu_ceiling_pct,
            "ram_target_pct": p.ram_target_pct, "ram_ceiling_pct": p.ram_ceiling_pct,
            "min_available_ram_gb": p.min_available_ram_gb, "worker_priority": p.worker_priority,
            "samples": s.samples, "cpu_backoffs": s.cpu_backoffs, "memory_pressure_events": s.memory_pressure_events,
            "ramp_ups": s.ramp_ups, "peak_target_workers": s.peak_target, "peak_system_cpu_pct": round(s.peak_cpu_pct, 1),
            "min_available_ram_gb_seen": None if s.min_available_gb_seen == float("inf") else round(s.min_available_gb_seen, 2),
            "seconds_over_cpu_ceiling": round(s.seconds_over_ceiling, 1),
            "enforcement": "soft: cooperative target, running chunks finish; memory reserve is the only hard stop",
        }


# ---------------------------------------------------------------------------
# Shared admission
# ---------------------------------------------------------------------------


class AdmissionCancelled(RuntimeError):
    pass


@dataclass
class Lease:
    job_id: str
    label: str
    workers: int
    granted_at: float = field(default_factory=time.monotonic)
    _manager: "CapacityManager | None" = field(default=None, repr=False)
    released: bool = False

    def release(self) -> None:
        if self._manager is not None and not self.released:
            self._manager._release(self)

    def __enter__(self) -> "Lease":
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()


class CapacityManager:
    """One shared worker budget for every heavy study in the process (Baseline, Sensitivity, S3, Automation, Research).

    A study that wants worker processes asks for a lease.  At most ``max_heavy_jobs`` (profile) hold leases at once and the
    sum of their workers never exceeds the budget, so S3 and Automation cannot each take a full allocation; a later study
    waits in the queue (cancellable).  Serial in-process studies take no lease: they use one core and no extra processes.
    """

    def __init__(self) -> None:
        self._cond = threading.Condition()
        self._leases: list[Lease] = []

    def acquire(self, job_id: str, label: str, wanted: int, *, profile: str | ResourceProfile, budget: int,
                cancel_check: Callable[[], bool] | None = None, poll_seconds: float = 0.25,
                timeout: float | None = None) -> Lease:
        p = get_profile(profile)
        started = time.monotonic()
        with self._cond:
            while True:
                if cancel_check is not None and cancel_check():
                    raise AdmissionCancelled("cancelled while waiting for shared worker capacity")
                in_use = sum(lease.workers for lease in self._leases)
                if len(self._leases) < p.max_heavy_jobs and in_use < budget:
                    granted = max(1, min(wanted, budget - in_use))
                    lease = Lease(job_id, label, granted, _manager=self)
                    self._leases.append(lease)
                    return lease
                if timeout is not None and time.monotonic() - started >= timeout:
                    raise ResourceError(f"no shared worker capacity became available within {timeout:g}s")
                self._cond.wait(poll_seconds)

    def _release(self, lease: Lease) -> None:
        with self._cond:
            if lease in self._leases:
                self._leases.remove(lease)
            lease.released = True
            self._cond.notify_all()

    def snapshot(self) -> dict:
        with self._cond:
            return {"active_jobs": [{"job_id": l.job_id, "label": l.label, "workers": l.workers} for l in self._leases],
                    "workers_in_use": sum(l.workers for l in self._leases)}


_capacity = CapacityManager()


def capacity() -> CapacityManager:
    """The process-wide manager every heavy study goes through."""
    return _capacity
