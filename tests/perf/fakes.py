"""A scripted sampler and clock for exercising the resource controller without a real machine."""

from __future__ import annotations

from src.perf.resources import GIB, Snapshot


class FakeClock:
    def __init__(self) -> None:
        self.now = 1_000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


class FakeSampler:
    """Returns whatever ``cpu`` / ``ram_used_pct`` / ``available_gb`` / ``idle`` currently say."""

    def __init__(self, cores: int = 32, total_gb: float = 64.0, cpu: float = 10.0, ram_used_pct: float = 40.0,
                 available_gb: float | None = None, idle: float | None = None, clock: FakeClock | None = None) -> None:
        self.cores = cores
        self.total_gb = total_gb
        self.cpu = cpu
        self.ram_used_pct = ram_used_pct
        self.available_gb = available_gb if available_gb is not None else total_gb * (1 - ram_used_pct / 100)
        self.idle = idle
        self.clock = clock
        self.rss: dict[int, int] = {}

    def sample(self) -> Snapshot:
        return Snapshot(cpu_pct=self.cpu, ram_used_pct=self.ram_used_pct, available_bytes=int(self.available_gb * GIB),
                        total_bytes=int(self.total_gb * GIB), user_idle_seconds=self.idle,
                        at=self.clock() if self.clock else 0.0)

    def logical_cores(self) -> int:
        return self.cores

    def process_rss(self, pid: int):
        return self.rss.get(pid)

    def set_memory_used(self, pct: float) -> None:
        self.ram_used_pct = pct
        self.available_gb = self.total_gb * (1 - pct / 100)
