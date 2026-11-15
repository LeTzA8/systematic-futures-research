"""Lightweight study telemetry: wall / CPU time, throughput, memory and resource state.

Collected per phase (a handful of ``perf_counter`` marks), never per account, so measuring costs nothing measurable.  The
block is attached to a study result only when a fast or parallel mode produced it; the default (reference) result is exactly
what it always was.
"""

from __future__ import annotations

import sys
import time
from typing import Any

from src.perf import modes


def process_memory_bytes() -> dict[str, int | None]:
    try:
        import psutil
        info = psutil.Process().memory_info()
        return {"rss": int(info.rss), "peak": int(getattr(info, "peak_wset", 0) or 0) or None}
    except Exception:
        pass
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return {"rss": None, "peak": int(peak if sys.platform == "darwin" else peak * 1024)}
    except Exception:
        return {"rss": None, "peak": None}


class StudyTelemetry:
    def __init__(self, settings: modes.PerfSettings | None = None) -> None:
        self.settings = settings or modes.current()
        self._wall = time.perf_counter()
        self._cpu = time.process_time()
        self._marks: dict[str, float] = {}
        self._last = self._wall

    def phase(self, name: str) -> None:
        """Close the phase that has been running since the previous mark."""
        now = time.perf_counter()
        self._marks[name] = self._marks.get(name, 0.0) + (now - self._last)
        self._last = now

    def skip(self) -> None:
        """Start the next phase now without crediting the time since the previous mark to any phase."""
        self._last = time.perf_counter()

    def block(self, *, evaluations: int, runner: Any = None, evaluator: Any = None) -> dict[str, Any]:
        wall = time.perf_counter() - self._wall
        cpu = time.process_time() - self._cpu
        memory = process_memory_bytes()
        out: dict[str, Any] = {
            "mode": self.settings.mode,
            "resource_profile": self.settings.profile if self.settings.parallel else None,
            "account_evaluations": int(evaluations),
            "wall_seconds": round(wall, 3),
            "main_process_cpu_seconds": round(cpu, 3),
            "evaluations_per_second": round(evaluations / wall, 1) if wall > 0 else None,
            "phase_seconds": {k: round(v, 3) for k, v in self._marks.items()},
            "main_process_memory_bytes": memory,
            "accelerated_account_evaluations": getattr(evaluator, "fast_calls", None),
        }
        if runner is not None:
            out["trials"] = runner.telemetry
            pool = runner.telemetry.get("pool")
            if pool:
                total_cpu = cpu + pool.get("worker_cpu_seconds", 0.0)
                out["total_cpu_seconds_including_workers"] = round(total_cpu, 3)
                out["evaluations_per_cpu_second"] = round(evaluations / total_cpu, 1) if total_cpu > 0 else None
        return out
