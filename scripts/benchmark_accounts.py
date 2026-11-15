"""Reproducible synthetic benchmark of the random-trial account workload (no database, no market data).

    python scripts/benchmark_accounts.py --preset baseline --trials 40 --workers 1 2 4
    python scripts/benchmark_accounts.py --preset sensitivity --trials 20 --workers 2 --json out.json

For a fixed ``(preset, seed)`` the study is identical on every machine.  Each configuration runs the *same* trials and its
output is compared with the serial reference trial by trial: the ``mismatches`` column must be 0 -- a speedup that comes
from doing less scientific work would show up there, not hide.

Configurations
  reference      serial, the authoritative simulator
  fast           serial, the exact-parity account kernel
  parallel-N     N spawned worker processes (fixed count, no controller) over whole trials
  balanced       parallel steered by the BALANCED resource controller on this machine's real load

Timings from one machine say nothing about another (a Mac is not the Windows desktop); read the ratios, and re-run on the
machine you care about.  Peak memory of the workers is sampled from the OS every 0.2 s.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class ChildSampler(threading.Thread):
    """Samples the process tree under this process: peak process count and peak total RSS."""

    def __init__(self) -> None:
        super().__init__(daemon=True)
        import psutil
        self._me = psutil.Process()
        self._halt = threading.Event()
        self.peak_children = 0
        self.peak_rss = 0
        self.peak_total_rss = 0

    def run(self) -> None:
        while not self._halt.is_set():
            try:
                kids = self._me.children(recursive=True)
                rss = [k.memory_info().rss for k in kids if k.is_running()]
                self.peak_children = max(self.peak_children, len(kids))
                self.peak_rss = max(self.peak_rss, max(rss, default=0))
                self.peak_total_rss = max(self.peak_total_rss, sum(rss) + self._me.memory_info().rss)
            except Exception:
                pass
            self._halt.wait(0.2)

    def finish(self) -> None:
        self._halt.set()
        self.join(2)


def measure(label, fn, evals, reference=None):
    sampler = ChildSampler()
    sampler.start()
    wall0, cpu0 = time.perf_counter(), time.process_time()
    result, extra = fn()
    wall, cpu = time.perf_counter() - wall0, time.process_time() - cpu0
    sampler.finish()
    worker_cpu = extra.get("worker_cpu_seconds", 0.0)
    mismatches = None if reference is None else sum(1 for a, b in zip(reference, result) if a != b) + abs(len(reference) - len(result))
    return {
        "config": label, "evaluations": evals, "wall_s": round(wall, 2), "evals_per_s": round(evals / wall),
        "cpu_s_main": round(cpu, 2), "cpu_s_workers": round(worker_cpu, 2),
        "cpu_s_total": round(cpu + worker_cpu, 2), "evals_per_cpu_s": round(evals / (cpu + worker_cpu)),
        "processes_peak": 1 + sampler.peak_children, "peak_worker_rss_mib": round(sampler.peak_rss / 2**20),
        "peak_total_rss_mib": round(sampler.peak_total_rss / 2**20), "mismatches": mismatches, **{k: v for k, v in extra.items() if k not in ("worker_cpu_seconds",)},
    }, result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--preset", default="baseline", choices=["tiny", "small", "baseline", "sensitivity"])
    parser.add_argument("--trials", type=int, default=40)
    parser.add_argument("--seed", type=int, default=20260101)
    parser.add_argument("--workers", type=int, nargs="*", default=[1, 2, 4])
    parser.add_argument("--chunk", type=int, default=2, help="trials per task")
    parser.add_argument("--skip-reference", action="store_true", help="skip the slow serial reference (no parity column then)")
    parser.add_argument("--balanced", action="store_true", help="also run the resource-controlled configuration (see --profile)")
    parser.add_argument("--profile", default="balanced", choices=["quiet", "balanced", "maximum"])
    parser.add_argument("--reserve-gb", type=float, default=None,
                        help="BENCHMARK ONLY: replace the profile's available-RAM reserve (a 16 GB laptop can never satisfy BALANCED's 16 GiB)")
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    from src.perf import modes
    from src.perf.parallel import OrderedTrialPool
    from src.perf.reference import fast_trial_kernel, reference_trial
    from src.perf.synthetic import build_synthetic_study
    from src.perf.trials import TrialRunner

    build0 = time.perf_counter()
    study = build_synthetic_study(args.preset, args.seed)
    build_s = time.perf_counter() - build0
    trials = list(range(args.trials))
    evals = study.evaluations_per_trial * len(trials)
    print(f"preset={args.preset} seed={args.seed} trials={len(trials)} evaluations={evals:,} (per trial {study.evaluations_per_trial:,}) "
          f"| {platform.platform()} | cpus={os.cpu_count()} | study build {build_s:.2f}s")

    rows, reference = [], None
    if not args.skip_reference:
        row, reference = measure("reference (serial)", lambda: ([reference_trial(study, t) for t in trials], {}), evals)
        rows.append(row)
    row, _ = measure("fast (serial)", lambda: ([fast_trial_kernel(study, t) for t in trials], {}), evals, reference)
    rows.append(row)

    def pooled(workers):
        def run():
            with OrderedTrialPool(study, "src.perf.reference:fast_trial_kernel", workers=workers, chunk_trials=args.chunk) as pool:
                out = [r for _, r in pool.map(trials)]
            return out, {"worker_cpu_seconds": pool.stats.worker_cpu_seconds,
                         "worker_startup_s": round(max(pool.stats.worker_startup_seconds, default=0.0), 2)}
        return run

    for workers in args.workers:
        row, _ = measure(f"parallel-{workers}", pooled(workers), evals, reference)
        rows.append(row)

    if args.balanced:
        from dataclasses import replace
        from src.perf.resources import get_profile
        profile = get_profile(args.profile)
        if args.reserve_gb is not None:
            profile = replace(profile, min_available_ram_gb=args.reserve_gb)

        def balanced():
            runner = TrialRunner(study, "src.perf.reference:fast_trial_kernel", settings=modes.PerfSettings(mode="parallel", profile=profile),
                                 min_parallel_seconds=0.0, chunk_trials=args.chunk)
            out = [r for _, r in runner.run(trials)]
            pool = runner.telemetry.get("pool", {})
            res = runner.telemetry.get("resources", {})
            return out, {"worker_cpu_seconds": pool.get("worker_cpu_seconds", 0.0), "controller": {
                k: res.get(k) for k in ("max_workers", "peak_target_workers", "cpu_backoffs", "memory_pressure_events",
                                        "peak_system_cpu_pct", "min_available_ram_gb_seen", "state")}}
        row, _ = measure(f"{args.profile} (controller" + (f", reserve {args.reserve_gb:g} GiB)" if args.reserve_gb is not None else ")"), balanced, evals, reference)
        rows.append(row)

    base = next((r for r in rows if r["config"].startswith("reference")), rows[0])
    header = ["config", "evals/s", "wall s", "cpu s (all)", "evals/cpu-s", "procs", "peak worker MiB", "peak total MiB", "speedup", "mismatches"]
    print("\n| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|")
    for r in rows:
        print(f"| {r['config']} | {r['evals_per_s']:,} | {r['wall_s']} | {r['cpu_s_total']} | {r['evals_per_cpu_s']:,} | {r['processes_peak']} | "
              f"{r['peak_worker_rss_mib']} | {r['peak_total_rss_mib']} | {base['wall_s'] / r['wall_s']:.2f}x | {r['mismatches']} |")
    if args.json:
        args.json.write_text(json.dumps({"preset": args.preset, "seed": args.seed, "trials": len(trials), "platform": platform.platform(),
                                         "cpus": os.cpu_count(), "rows": rows}, indent=2))
    for r in rows:
        if r.get("controller"):
            print(f"\ncontroller [{r['config']}]: {r['controller']}")
    bad = [r for r in rows if r["mismatches"]]
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
