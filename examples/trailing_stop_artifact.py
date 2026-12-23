"""Demonstrate why canonical OHLC bounds fail for continuous trailing stops and how artifacts arise.

Run from the repository root:

    python -m examples.trailing_stop_artifact

Uses purely synthetic random-walk tick paths aggregated into OHLC bars (zero true edge).
"""

from __future__ import annotations

import numpy as np

from src.bounds import (
    NOLOCK,
    TNONE,
    bounds_admissible,
    bounds_continuous,
    generate_synthetic_tick_bars,
    stages_arrays,
    walk_prices,
)


def main() -> None:
    print("=== 1. Constructive Single-Bar Counterexample ===")
    # O=0, H=5, L=-2, C=0; trailing activates at +2, distance 2, stop0=-4, slip=1.
    # Valid micro-path peaks at +3 (stop -> +1), exits at +1 (net=0), then visits -2.
    stages = [(2, 2, NOLOCK)]
    st_a, st_d, st_l, nst = stages_arrays(stages)
    o = np.array([0], dtype=np.int64)
    h = np.array([5], dtype=np.int64)
    l = np.array([-2], dtype=np.int64)
    c = np.array([0], dtype=np.int64)
    micro_path = np.array([0, 1, 2, 3, 2, 1, 0, -1, -2, -1, 0], dtype=np.int64)

    truth_net, *_ = walk_prices(micro_path, len(micro_path), 0, 4, -4, st_a, st_d, st_l, nst, TNONE, 1)
    clo, _, _, chi, _, _, _, _, _, _ = bounds_continuous(o, h, l, c, 1, 0, 4, -4, st_a, st_d, st_l, nst, TNONE, 1)
    alo, _, ahi, _ = bounds_admissible(o, h, l, c, 1, 0, 4, -4, st_a, st_d, st_l, nst, TNONE, 1)
    print(f"Bar OHLC=(0, 5, -2, 0), true tick-path exit : {truth_net:+.1f} ticks")
    print(f"Canonical [LF, HF] OHLC interval            : [{clo:+.1f}, {chi:+.1f}]  (covers truth? {clo <= truth_net <= chi})")
    print(f"Admissible-path exact OHLC interval         : [{alo:+.1f}, {ahi:+.1f}]  (covers truth? {alo <= truth_net <= ahi})\n")

    print("=== 2. Tight Continuous Trailing Stop on Zero-Edge Random-Walk Ticks vs OHLC Bars ===")
    n_events, risk, slip = 1000, 20, 1
    store, ticks, toff = generate_synthetic_tick_bars(
        n_events=n_events, n_bars=30, ticks_per_bar=25, risk_ticks=risk, seed=2026
    )
    sa, sd, sl, ns = stages_arrays([(2, 2, NOLOCK)])
    truth_r = np.empty(n_events)
    canon_lo_r = np.empty(n_events)
    canon_hi_r = np.empty(n_events)
    canon_exp_r = np.empty(n_events)
    adm_lo_r = np.empty(n_events)
    adm_hi_r = np.empty(n_events)

    for ei in range(n_events):
        t0, t1 = int(toff[ei]), int(toff[ei + 1])
        b0, b1 = int(store.offsets[ei]), int(store.offsets[ei + 1])
        ep = int(store.end_px[ei])
        ek = int(store.end_kind[ei])
        inv_r = 1.0 / store.risk_ticks[ei]
        tr, *_ = walk_prices(ticks[t0:t1], t1 - t0, ep, ek, -risk, sa, sd, sl, ns, TNONE, slip)
        clo, _, _, chi, _, _, cexp, _, _, _ = bounds_continuous(
            store.o[b0:b1], store.h[b0:b1], store.l[b0:b1], store.c[b0:b1],
            b1 - b0, ep, ek, -risk, sa, sd, sl, ns, TNONE, slip,
        )
        alo, _, ahi, _ = bounds_admissible(
            store.o[b0:b1], store.h[b0:b1], store.l[b0:b1], store.c[b0:b1],
            b1 - b0, ep, ek, -risk, sa, sd, sl, ns, TNONE, slip,
        )
        truth_r[ei] = tr * inv_r
        canon_lo_r[ei] = clo * inv_r
        canon_hi_r[ei] = chi * inv_r
        canon_exp_r[ei] = cexp * inv_r
        adm_lo_r[ei] = alo * inv_r
        adm_hi_r[ei] = ahi * inv_r

    canon_cov = np.mean((truth_r >= canon_lo_r) & (truth_r <= canon_hi_r))
    adm_cov = np.mean((truth_r >= adm_lo_r) & (truth_r <= adm_hi_r))
    print(f"Events: {n_events} symmetric random walks (risk={risk} ticks, activate=+2, trail=2, slip={slip})")
    print(f"True tick-sequence mean R       : {truth_r.mean():+.4f} R  (expected negative from slip)")
    print(f"Canonical OHLC band [LF, HF]    : [{canon_lo_r.mean():+.4f}, {canon_hi_r.mean():+.4f}] R  (mid/exp={canon_exp_r.mean():+.4f} R)")
    print(f"Canonical band coverage of truth: {100.0 * canon_cov:.1f}%  (FAILS to bound true micro-paths)")
    print(f"Admissible-path exact band      : [{adm_lo_r.mean():+.4f}, {adm_hi_r.mean():+.4f}] R")
    print(f"Admissible band coverage        : {100.0 * adm_cov:.1f}%  (exact over all unit-tick paths)")


if __name__ == "__main__":
    main()
