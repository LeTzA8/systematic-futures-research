"""Run independent random trials serially or on a bounded pool -- same results, same order, either way.

``TrialRunner.run`` is the one entry the Baseline / Sensitivity engines use for their paired random-trial phase.  It decides,
per call, whether worker processes are worth starting:

* not ``parallel`` mode, or fewer than two trials: run in-process (``telemetry['mode'] == 'serial'``);
* otherwise trial 0 runs in-process and is timed.  If the remaining trials would take less than ``min_parallel_seconds`` the
  rest also runs in-process (process start-up and context shipping would cost more than they save);
* otherwise the remaining trials go to an :class:`OrderedTrialPool` whose size the resource controller steers, under a lease
  from the shared capacity manager so two heavy studies cannot each take a full allocation.

The kernel is always the same function, so the in-process and pooled paths cannot disagree.  Anything that stops the pool
(cancellation, a crashed worker, a kernel error) propagates; nothing is retried or skipped.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Iterator, Sequence

from src.perf import modes
from src.perf.parallel import OrderedTrialPool, PoolCancelled, resolve
from src.perf.resources import (
    AdmissionCancelled,
    PsutilSampler,
    ResourceController,
    ResourceError,
    Sampler,
    capacity,
    get_profile,
)


# Process start-up plus shipping the context costs a few seconds on Windows; below this much remaining work it is not worth it.
DEFAULT_MIN_PARALLEL_SECONDS = 4.0


class TrialsCancelled(RuntimeError):
    """The caller's cancel check fired while trials were running."""


class TrialRunner:
    def __init__(self, ctx: Any, kernel_ref: str, *, settings: modes.PerfSettings | None = None,
                 cancel_check: Callable[[], bool] | None = None, label: str = "study", sampler: Sampler | None = None,
                 min_parallel_seconds: float | None = None, chunk_trials: int = 2, job_id: str | None = None) -> None:
        self.ctx = ctx
        self.kernel_ref = kernel_ref
        self.settings = settings if settings is not None else modes.current()
        self.cancel_check = cancel_check
        self.label = label
        self.sampler = sampler
        self.min_parallel_seconds = DEFAULT_MIN_PARALLEL_SECONDS if min_parallel_seconds is None else min_parallel_seconds
        self.chunk_trials = chunk_trials
        self.job_id = job_id or f"{label}-{id(self):x}"
        self.telemetry: dict[str, Any] = {"mode": "serial", "requested_mode": self.settings.mode}

    def run(self, trials: Sequence[int]) -> Iterator[tuple[int, Any]]:
        kernel = resolve(self.kernel_ref)
        trials = list(trials)
        started = time.perf_counter()
        cpu_started = time.process_time()
        try:
            if not self.settings.parallel or len(trials) < 2:
                yield from self._serial(kernel, trials)
                return
            first = trials[0]
            t0 = time.perf_counter()
            yield from self._serial(kernel, [first])
            per_trial = time.perf_counter() - t0
            rest = trials[1:]
            estimate = per_trial * len(rest)
            self.telemetry["first_trial_seconds"] = round(per_trial, 4)
            if estimate < self.min_parallel_seconds:
                self.telemetry["reason"] = (f"remaining work estimated at {estimate:.1f}s is below the "
                                            f"{self.min_parallel_seconds:g}s that justifies worker processes")
                yield from self._serial(kernel, rest)
                return
            try:
                controller = ResourceController(
                    get_profile(self.settings.profile), self.sampler or PsutilSampler(), requested_workers=self.settings.workers)
            except ResourceError as exc:
                self.telemetry["reason"] = f"resource monitoring unavailable ({exc}); ran serially"
                yield from self._serial(kernel, rest)
                return
            try:
                lease = capacity().acquire(self.job_id, self.label, controller.max_workers, profile=controller.profile,
                                           budget=controller.max_workers, cancel_check=self.cancel_check)
            except AdmissionCancelled as exc:
                raise TrialsCancelled(str(exc)) from exc
            with lease:
                controller.max_workers = min(controller.max_workers, lease.workers)
                controller.target = min(controller.target, controller.max_workers)
                yield from self._pooled(controller, rest, lease.workers)
        finally:
            self.telemetry["wall_seconds"] = round(time.perf_counter() - started, 3)
            self.telemetry["main_process_cpu_seconds"] = round(time.process_time() - cpu_started, 3)

    def _serial(self, kernel: Callable[[Any, int], Any], trials: Sequence[int]) -> Iterator[tuple[int, Any]]:
        for trial in trials:
            if self.cancel_check is not None and self.cancel_check():
                raise TrialsCancelled("cancelled")
            yield trial, kernel(self.ctx, trial)

    def _pooled(self, controller: ResourceController, trials: Sequence[int], workers: int) -> Iterator[tuple[int, Any]]:
        pool = OrderedTrialPool(self.ctx, self.kernel_ref, workers=workers, controller=controller,
                                chunk_trials=self.chunk_trials, priority=controller.profile.worker_priority)
        self.telemetry.update(mode="parallel", lease_workers=workers, resources=controller.describe())
        try:
            yield from pool.map(trials, cancel_check=self.cancel_check)
            pool.close()                                         # all trials delivered: let idle workers exit
        except PoolCancelled as exc:
            raise TrialsCancelled(str(exc)) from exc
        except BaseException:
            pool.close(terminate=True)                           # error, crash or an abandoned generator
            raise
        finally:
            self.telemetry["pool"] = pool.stats.to_dict()
            self.telemetry["resources"] = controller.describe()
