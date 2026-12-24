"""Synthetic Numba CSR trailing-stop grid scan throughput benchmark.

Run from the repository root:

    python scripts/benchmark_csr_scan.py --events 2000 --configs 500 --bars 30
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np

_ROOT = str(Path(__file__).resolve().parents[1])
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from src.bounds import TNONE, generate_synthetic_tick_bars, scan_csr_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--events", type=int, default=2000)
    parser.add_argument("--bars", type=int, default=30)
    parser.add_argument("--configs", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    store, _, _ = generate_synthetic_tick_bars(
        n_events=args.events, n_bars=args.bars, ticks_per_bar=10, risk_ticks=20, seed=args.seed
    )
    rng = np.random.default_rng(args.seed)
    stop_arr = np.full(args.configs, -20, dtype=np.int64)
    act_arr = rng.integers(4, 30, size=args.configs, dtype=np.int64)
    trail_arr = rng.integers(2, 20, size=args.configs, dtype=np.int64)
    target_arr = np.where(rng.random(args.configs) < 0.5, TNONE, rng.integers(20, 60, size=args.configs))

    # Warm up JIT compilation separately from timed throughput measurement.
    t_jit0 = time.perf_counter()
    _ = scan_csr_grid(store, stop_arr[:4], act_arr[:4], trail_arr[:4], target_arr[:4], slip_ticks=1)
    jit_s = time.perf_counter() - t_jit0

    t0 = time.perf_counter()
    res = scan_csr_grid(store, stop_arr, act_arr, trail_arr, target_arr, slip_ticks=1)
    wall_s = time.perf_counter() - t0
    total_sims = res.n_events * res.n_configs
    rate = total_sims / max(wall_s, 1e-9)

    print(f"JIT warmup        : {jit_s:.2f} s")
    print(f"Events x Configs  : {res.n_events:,} x {res.n_configs:,} = {total_sims:,} config-event simulations")
    print(f"Bars per event    : {args.bars}  ({store.n_bars:,} bars in CSR store)")
    print(f"Wall time         : {wall_s:.3f} s")
    print(f"Throughput        : {rate:,.0f} config-event sims/s (2 bound kernels per pair)")
    print(f"Sample adm range  : [{res.mean_adm_lo_r.mean():+.4f}, {res.mean_adm_hi_r.mean():+.4f}] R (zero-edge random walk)")


if __name__ == "__main__":
    main()
