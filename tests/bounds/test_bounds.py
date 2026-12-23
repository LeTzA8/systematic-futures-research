"""Differential, oracle, and constructive verification tests for intrabar bounds."""

from __future__ import annotations

import numpy as np

from src.bounds import (
    K_TIME,
    NOLOCK,
    TNONE,
    bounds_admissible,
    bounds_completed_bar,
    bounds_continuous,
    bounds_fixed,
    generate_synthetic_tick_bars,
    ref_admissible_bounds,
    ref_bounds,
    ref_expectation,
    scan_csr_grid,
    stages_arrays,
    walk_prices,
)


def _random_bars(rng: np.random.Generator, n_bars: int, max_range: int = 4) -> list[tuple[int, int, int, int]]:
    bars = []
    p = 0
    for _ in range(n_bars):
        pts = [p]
        cur = p
        for _ in range(max_range):
            cur += int(rng.choice([-1, 1]))
            pts.append(cur)
        o, c = pts[0], pts[-1]
        bars.append((o, max(pts), min(pts), c))
        p = c
    return bars


def test_bounds_continuous_matches_brute_force_oracle() -> None:
    rng = np.random.default_rng(123)
    stages = [(3, 2, 0), (6, 2, 3)]
    st_a, st_d, st_l, nst = stages_arrays(stages)
    for _ in range(40):
        bars = _random_bars(rng, n_bars=5, max_range=5)
        arr = np.array(bars, dtype=np.int64)
        end_px = int(arr[-1, 3])
        rlo, rhi = ref_bounds(bars, end_px, K_TIME, -4, stages, 10, 1)
        rexp = ref_expectation(bars, end_px, K_TIME, -4, stages, 10, 1)
        lo, _, _, hi, _, _, expv, _, _, _ = bounds_continuous(
            arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], len(bars), end_px, K_TIME, -4, st_a, st_d, st_l, nst, 10, 1
        )
        assert lo == rlo
        assert hi == rhi
        assert abs(expv - rexp) < 1e-12


def test_bounds_admissible_matches_brute_force_micro_paths() -> None:
    rng = np.random.default_rng(456)
    stages = [(2, 1, NOLOCK)]
    st_a, st_d, st_l, nst = stages_arrays(stages)
    for _ in range(25):
        bars = _random_bars(rng, n_bars=2, max_range=3)
        arr = np.array(bars, dtype=np.int64)
        end_px = int(arr[-1, 3])
        rlo, rhi = ref_admissible_bounds(bars, end_px, K_TIME, -3, stages, 8, 1, maxlen=9)
        lo, _, hi, _ = bounds_admissible(
            arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3], len(bars), end_px, K_TIME, -3, st_a, st_d, st_l, nst, 8, 1
        )
        assert lo == rlo
        assert hi == rhi


def test_canonical_bounds_can_miss_valid_tick_path_while_admissible_holds() -> None:
    # Single bar: O=0, H=5, L=-2, C=0. Trailing activates at +2, distance 2.
    # Valid micro-path: 0 -> 1 -> 2 -> 3 -> 1 (stopped at 1, net=0 after slip=1).
    # Canonical HF visits 0->5->-2->0 (stops at 5-2=3, net=2).
    # Canonical LF visits 0->-2->5->0 (hits stop0=-3? No, stop0=-4 so survives to 5->0, stops at 3, net=2).
    # So canonical [LF, HF] = [2, 2] misses net=0 completely!
    stages = [(2, 2, NOLOCK)]
    st_a, st_d, st_l, nst = stages_arrays(stages)
    o = np.array([0], dtype=np.int64)
    h = np.array([5], dtype=np.int64)
    l = np.array([-2], dtype=np.int64)
    c = np.array([0], dtype=np.int64)
    path = np.array([0, 1, 2, 3, 2, 1, 0, -1, -2, -1, 0], dtype=np.int64)

    truth_net, *_ = walk_prices(path, len(path), 0, K_TIME, -4, st_a, st_d, st_l, nst, TNONE, 1)
    clo, _, _, chi, _, _, _, _, _, _ = bounds_continuous(o, h, l, c, 1, 0, K_TIME, -4, st_a, st_d, st_l, nst, TNONE, 1)
    alo, _, ahi, _ = bounds_admissible(o, h, l, c, 1, 0, K_TIME, -4, st_a, st_d, st_l, nst, TNONE, 1)

    assert not (clo <= truth_net <= chi), f"Expected canonical [{clo}, {chi}] to miss truth {truth_net}"
    assert alo <= truth_net <= ahi


def test_fixed_and_completed_bar_and_csr_grid_parity() -> None:
    o = np.array([0, 2, 4, 3], dtype=np.int64)
    h = np.array([3, 5, 6, 4], dtype=np.int64)
    l = np.array([-1, 1, 2, -2], dtype=np.int64)
    c = np.array([2, 4, 3, -1], dtype=np.int64)
    tm = np.array([0, 1, 2, 3], dtype=np.int64)
    tarr = np.zeros(4, dtype=np.int64)
    st_a, st_d, st_l, nst = stages_arrays([(3, 2, NOLOCK)])

    # Fixed stop/target
    flo, _, _, fhi, _, _, _, _, _, _ = bounds_fixed(o, h, l, c, 4, -1, K_TIME, -2, 5, 1)
    assert flo == 5 and fhi == 5

    # Completed-bar trailing updates only after bar finishes: bar 0 high=3 >= act=3 sets stop=1 for bar 1;
    # bar 1 low=1 hits live stop=1, minus slip=1 -> net 0.0.
    clo, _, _, chi, _, _, _, _, act, _ = bounds_completed_bar(
        o, h, l, c, tm, 4, -1, K_TIME, -4, st_a, st_d, st_l, nst, 10, 1,
        grp=1, basis=0, lag=0, step=0, method=0, par=1, tarr=tarr, use_tarr=0, close_exit=0,
    )
    assert act and clo == chi == 0.0

    # CSR parallel grid scan matches serial calls exactly
    store, ticks, toff = generate_synthetic_tick_bars(n_events=40, n_bars=12, ticks_per_bar=10, risk_ticks=15, seed=9)
    res = scan_csr_grid(store, [-15, -15], [3, 6], [2, 4], [TNONE, 30], slip_ticks=1)
    assert res.n_events == 40 and res.n_configs == 2
    for ci in range(2):
        st = int(res.configs[ci, 0])
        sa, sd, sl, ns = stages_arrays([(int(res.configs[ci, 1]), int(res.configs[ci, 2]), NOLOCK)])
        tg = int(res.configs[ci, 3])
        alo_vals, cexp_vals = [], []
        for ei in range(store.n_events):
            i0, i1 = int(store.offsets[ei]), int(store.offsets[ei + 1])
            alo, _, _, _ = bounds_admissible(
                store.o[i0:i1], store.h[i0:i1], store.l[i0:i1], store.c[i0:i1],
                i1 - i0, int(store.end_px[ei]), int(store.end_kind[ei]), st, sa, sd, sl, ns, tg, 1,
            )
            _, _, _, _, _, _, cexp, _, _, _ = bounds_continuous(
                store.o[i0:i1], store.h[i0:i1], store.l[i0:i1], store.c[i0:i1],
                i1 - i0, int(store.end_px[ei]), int(store.end_kind[ei]), st, sa, sd, sl, ns, tg, 1,
            )
            alo_vals.append(alo / store.risk_ticks[ei])
            cexp_vals.append(cexp / store.risk_ticks[ei])
        assert abs(res.mean_adm_lo_r[ci] - np.mean(alo_vals)) < 1e-12
        assert abs(res.mean_canon_exp_r[ci] - np.mean(cexp_vals)) < 1e-12
    assert len(ticks) == 40 * 12 * 10 and len(toff) == 41
