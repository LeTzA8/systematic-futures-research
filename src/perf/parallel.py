"""A bounded, ordered, spawn-safe process pool for independent trials.

Design rules (each one is tested):

* **Whole independent trials only.**  A task is a few consecutive trial indices; an account's chronological loop is never
  split.  A trial's result depends only on ``(context, trial)``, so *where* and *when* it ran cannot matter.
* **Order is restored, not hoped for.**  Results are yielded in trial order whatever order workers finish in; nothing is
  dropped or run twice, and a missing or duplicate result is an error.
* **Windows ``spawn`` semantics.**  Nothing relies on ``fork``: the immutable context is pickled once and handed to each
  worker, the kernel is named by ``"module:function"`` and imported inside the worker, and the pool is created from a job
  thread at run time (never at import), so the ``__main__`` re-import spawn performs is harmless.
* **Bounded everything.**  At most ``workers`` processes (spawned lazily as the controller's target grows), a bounded task
  queue, and a bounded look-ahead so an unusually slow chunk cannot make finished results pile up.
* **Explicit lifecycle.**  Cancellation terminates the workers at once; a crashed worker or a kernel error stops the pool
  and is raised with its traceback -- a failed trial is never skipped or silently recomputed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import copyreg
import importlib
import multiprocessing
import os
import pickle
import queue
import time
import traceback
import types
from typing import Any, Callable, Iterator, Sequence

from src.perf.priority import set_process_priority
from src.perf.resources import ResourceController


class PoolError(RuntimeError):
    pass


class WorkerCrashed(PoolError):
    pass


class WorkerTaskError(PoolError):
    pass


class PoolCancelled(PoolError):
    pass


def _restore_mappingproxy(data: dict) -> types.MappingProxyType:
    return types.MappingProxyType(data)


# S3's ``ImmutableOutcomeBook`` keeps its replay-quality record behind a read-only mapping proxy, which pickle cannot handle.
# Teaching pickle to rebuild a proxy from a copy of its dict changes how a book travels to a worker, not what it contains
# or how it behaves (the worker's copy is as read-only as the original).
copyreg.pickle(types.MappingProxyType, lambda proxy: (_restore_mappingproxy, (dict(proxy),)))


def resolve(ref: str) -> Callable[..., Any]:
    module, _, name = ref.partition(":")
    if not module or not name:
        raise ValueError(f"kernel reference must look like 'package.module:function', got {ref!r}")
    return getattr(importlib.import_module(module), name)


def _worker_main(worker_id: int, ctx_blob: bytes, kernel_ref: str, task_queue: Any, result_queue: Any, priority: str) -> None:
    """Child process entry point (a fresh interpreter under ``spawn``)."""
    started = time.perf_counter()
    try:
        priority_result = set_process_priority(priority)
        ctx = pickle.loads(ctx_blob)
        kernel = resolve(kernel_ref)
    except BaseException:
        result_queue.put(("fatal", worker_id, traceback.format_exc()))
        return
    result_queue.put(("ready", worker_id, os.getpid(), priority_result, time.perf_counter() - started))
    while True:
        task = task_queue.get()
        if task is None:
            return
        chunk_id, trials = task
        wall, cpu = time.perf_counter(), time.process_time()
        try:
            out = [(trial, kernel(ctx, trial)) for trial in trials]
        except BaseException:
            result_queue.put(("error", chunk_id, worker_id, traceback.format_exc()))
            return
        result_queue.put(("done", chunk_id, worker_id, out, time.perf_counter() - wall, time.process_time() - cpu))


@dataclass
class PoolStats:
    workers_max: int = 0
    workers_started: int = 0
    chunks: int = 0
    trials: int = 0
    peak_in_flight: int = 0
    wall_seconds: float = 0.0
    worker_busy_seconds: float = 0.0
    worker_cpu_seconds: float = 0.0
    worker_startup_seconds: list[float] = field(default_factory=list)
    worker_rss_peak_bytes: int = 0
    priorities: list[str] = field(default_factory=list)
    out_of_order_chunks: int = 0
    cancel_latency_seconds: float | None = None
    start_method: str = "spawn"

    def to_dict(self) -> dict[str, Any]:
        d = dict(self.__dict__)
        d["worker_busy_seconds"] = round(self.worker_busy_seconds, 3)
        d["worker_cpu_seconds"] = round(self.worker_cpu_seconds, 3)
        d["wall_seconds"] = round(self.wall_seconds, 3)
        d["worker_startup_seconds"] = [round(x, 3) for x in self.worker_startup_seconds]
        return d


class OrderedTrialPool:
    """Runs ``kernel(ctx, trial)`` for many trials on worker processes and yields ``(trial, result)`` in trial order."""

    def __init__(self, ctx: Any, kernel_ref: str, *, workers: int, controller: ResourceController | None = None,
                 chunk_trials: int = 2, priority: str = "below_normal", poll_seconds: float = 0.1,
                 control_seconds: float = 1.0, max_ahead_chunks: int | None = None, start_method: str = "spawn") -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if chunk_trials < 1:
            raise ValueError("chunk_trials must be at least 1")
        resolve(kernel_ref)                                     # fail here, not in every worker
        self._mp = multiprocessing.get_context(start_method)
        self.workers = workers
        self.controller = controller
        self.chunk_trials = chunk_trials
        self.priority = priority
        self.poll_seconds = poll_seconds
        self.control_seconds = control_seconds
        self.max_ahead = max_ahead_chunks if max_ahead_chunks is not None else workers * 4
        self.kernel_ref = kernel_ref
        self.stats = PoolStats(workers_max=workers, start_method=start_method)
        self._ctx_blob = pickle.dumps(ctx, protocol=pickle.HIGHEST_PROTOCOL)
        self._procs: list[Any] = []
        self._pids: dict[int, int] = {}
        self._ready = 0
        self._task_queue = self._mp.Queue(maxsize=workers * 2)
        self._result_queue = self._mp.Queue()
        self._closed = False
        self._expect_exit = False

    # -- lifecycle ---------------------------------------------------------------------------------------------------
    def __enter__(self) -> "OrderedTrialPool":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(terminate=exc_type is not None)

    def _spawn(self) -> None:
        worker_id = len(self._procs)
        proc = self._mp.Process(
            target=_worker_main, daemon=True, name=f"trial-worker-{worker_id}",
            args=(worker_id, self._ctx_blob, self.kernel_ref, self._task_queue, self._result_queue, self.priority))
        proc.start()
        self._procs.append(proc)
        self.stats.workers_started += 1

    def close(self, *, terminate: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        self._expect_exit = True
        alive = [p for p in self._procs if p.is_alive()]
        if not terminate:
            try:
                for _ in alive:
                    self._task_queue.put_nowait(None)
            except queue.Full:
                terminate = True
        if terminate:
            for proc in alive:
                proc.terminate()
        deadline = time.monotonic() + 5.0
        for proc in self._procs:
            proc.join(max(0.0, deadline - time.monotonic()))
        for proc in self._procs:
            if proc.is_alive():                                  # a worker stuck in native code: escalate
                proc.kill()
                proc.join(2.0)
        for q in (self._task_queue, self._result_queue):
            q.close()
            q.cancel_join_thread()

    def live_workers(self) -> int:
        return sum(1 for p in self._procs if p.is_alive())

    # -- the ordered map ---------------------------------------------------------------------------------------------
    def map(self, trials: Sequence[int], *, cancel_check: Callable[[], bool] | None = None,
            progress: Callable[[int, int], None] | None = None) -> Iterator[tuple[int, Any]]:
        trials = list(trials)
        if len(set(trials)) != len(trials):
            raise ValueError("trial indices must be unique")
        chunks = [tuple(trials[i:i + self.chunk_trials]) for i in range(0, len(trials), self.chunk_trials)]
        started = time.perf_counter()
        next_submit = next_yield = 0
        in_flight: dict[int, float] = {}
        done: dict[int, list[tuple[int, Any]]] = {}
        last_control = -1e9
        target = min(self.workers, self.controller.target if self.controller else self.workers)
        yielded = 0
        try:
            while next_yield < len(chunks):
                now = time.monotonic()
                if self.controller is not None and now - last_control >= self.control_seconds:
                    last_control = now
                    target = max(1, min(self.workers, self.controller.update().target_workers))
                    self._sample_memory()
                elif self.controller is None:
                    target = self.workers
                while len(self._procs) < target:
                    self._spawn()
                while next_submit < len(chunks) and len(in_flight) < target and next_submit - next_yield < self.max_ahead:
                    self._task_queue.put((next_submit, chunks[next_submit]))
                    in_flight[next_submit] = time.monotonic()
                    next_submit += 1
                    self.stats.peak_in_flight = max(self.stats.peak_in_flight, len(in_flight))
                try:
                    message = self._result_queue.get(timeout=self.poll_seconds)
                except queue.Empty:
                    message = None
                if message is not None:
                    self._handle(message, in_flight, done, next_yield)
                if cancel_check is not None and cancel_check():
                    asked = time.perf_counter()
                    self.close(terminate=True)
                    self.stats.cancel_latency_seconds = time.perf_counter() - asked
                    raise PoolCancelled("cancelled")
                self._check_liveness()
                while next_yield in done:
                    for trial, result in done.pop(next_yield):
                        yielded += 1
                        yield trial, result
                    next_yield += 1
                    if progress is not None:
                        progress(next_yield, len(chunks))
        finally:
            self.stats.wall_seconds += time.perf_counter() - started
        if yielded != len(trials):
            raise PoolError(f"expected {len(trials)} results, produced {yielded}")

    # -- internals ---------------------------------------------------------------------------------------------------
    def _handle(self, message: tuple, in_flight: dict[int, float], done: dict[int, list], next_yield: int) -> None:
        kind = message[0]
        if kind == "ready":
            _, worker_id, pid, priority_result, startup = message
            self._pids[worker_id] = pid
            self._ready += 1
            self.stats.worker_startup_seconds.append(startup)
            self.stats.priorities.append(priority_result)
        elif kind == "done":
            _, chunk_id, _, out, wall, cpu = message
            if chunk_id in done or chunk_id not in in_flight:
                raise PoolError(f"chunk {chunk_id} reported twice or unexpectedly")
            if chunk_id > next_yield:
                self.stats.out_of_order_chunks += 1
            del in_flight[chunk_id]
            done[chunk_id] = out
            self.stats.chunks += 1
            self.stats.trials += len(out)
            self.stats.worker_busy_seconds += wall
            self.stats.worker_cpu_seconds += cpu
        elif kind == "error":
            self.close(terminate=True)
            raise WorkerTaskError(f"trial kernel failed in worker {message[2]}:\n{message[3]}")
        elif kind == "fatal":
            self.close(terminate=True)
            raise WorkerCrashed(f"worker {message[1]} failed to start:\n{message[2]}")

    def _check_liveness(self) -> None:
        if self._expect_exit:
            return
        for index, proc in enumerate(self._procs):
            if not proc.is_alive():
                code = proc.exitcode
                self.close(terminate=True)
                raise WorkerCrashed(f"worker {index} (pid {proc.pid}) exited unexpectedly with code {code}")

    def _sample_memory(self) -> None:
        if self.controller is None:
            return
        for pid in list(self._pids.values()):
            rss = self.controller.sampler.process_rss(pid)
            if rss:
                self.stats.worker_rss_peak_bytes = max(self.stats.worker_rss_peak_bytes, rss)
                self.controller.update_per_worker_bytes(rss)
