"""Numba-accelerated trailing-stop bounds, tick-print walkers, and brute-force oracles.

Conventions:
    Prices are integer ticks relative to entry fill in long coordinates (favourable = up).
    Short paths are mirrored by the caller: ``(o, h, l, c) -> (-o, -l, -h, -c)``.
    The entry fill is ``0`` and the initial stop is ``-risk_ticks``.

    Stop triggers are evaluated against the active stop *before* a price observation can
    ratchet the stop upward (stops never loosen). Opening through a stop fills at the
    open (gap); stop-type exits pay ``slip`` adverse ticks while limit target exits pay 0.

    For continuous trailing stops, neither canonical OHLC ordering (``HF``: open-high-low-close
    nor ``LF``: open-low-high-close) is a universal lower/upper bound because after activation
    hitting the high *first* raises the stop and allows a subsequent low to trigger it.
    :func:`bounds_admissible` computes the exact range across all unit-tick micro-paths
    consistent with each bar's OHLC values.
"""

from __future__ import annotations

import itertools

import numpy as np
from numba import njit

NOLOCK = -1_000_000
DNONE = 1_000_000
TNONE = 1_000_000_000
BIGF = 1.0e18

K_NONE, K_STOP, K_TRAIL, K_TARGET, K_TIME, K_CUTOFF, K_DATA = 0, 1, 2, 3, 4, 5, 6
KIND_NAMES = {
    0: "none",
    1: "initial_stop",
    2: "trailing_stop",
    3: "target",
    4: "time",
    5: "cutoff",
    6: "data_end",
}

HF, LF = True, False
SCEN_LF, SCEN_HF, SCEN_RANDOM = 0, 1, 2
M_HW, M_SWING, M_PIVOT, M_CHANDELIER = 0, 1, 2, 3


def stages_arrays(stages: list[tuple[int, int, int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Convert a list of ``(activation, distance, lock)`` tuples to Numba int64 arrays."""
    st_a = np.array([s[0] for s in stages], dtype=np.int64)
    st_d = np.array([s[1] for s in stages], dtype=np.int64)
    st_l = np.array([s[2] for s in stages], dtype=np.int64)
    return st_a, st_d, st_l, len(stages)


@njit(cache=True, inline="always")
def _update(hw, stop, p, st_a, st_d, st_l, nst):
    if p > hw:
        hw = p
    for s in range(nst):
        if hw >= st_a[s]:
            cand = hw - st_d[s]
            if cand < st_l[s]:
                cand = st_l[s]
            if cand > stop:
                stop = cand
    return hw, stop


@njit(cache=True, inline="always")
def _slip_for(kind, slip):
    return 0 if kind == K_TARGET else slip


@njit(cache=True)
def _bar_cont(o, h, l, c, hf, hw, stop, stop0, st_a, st_d, st_l, nst, target):
    if o <= stop:
        return True, o, (K_STOP if stop == stop0 else K_TRAIL), hw, stop
    if o >= target:
        return True, target, K_TARGET, hw, stop
    hw, stop = _update(hw, stop, o, st_a, st_d, st_l, nst)
    prev = o
    for leg in range(3):
        if hf:
            v = h if leg == 0 else (l if leg == 1 else c)
        else:
            v = l if leg == 0 else (h if leg == 1 else c)
        if v > prev:
            if v >= target:
                return True, target, K_TARGET, hw, stop
            hw, stop = _update(hw, stop, v, st_a, st_d, st_l, nst)
        elif v < prev:
            if v <= stop:
                return True, stop, (K_STOP if stop == stop0 else K_TRAIL), hw, stop
        prev = v
    return False, 0, K_NONE, hw, stop


@njit(cache=True)
def bounds_continuous(o, h, l, c, n, end_px, end_kind, stop0, st_a, st_d, st_l, nst, target, slip):
    """Exact trade-level bounds over the two canonical per-bar orderings (HF / LF).

    Returns ``(lo_net, lo_bar, lo_kind, hi_net, hi_bar, hi_kind, exp_net, hw_end, activated, exit_bar_exp)``.
    """
    hw = 0
    stop = stop0
    lo, hi = BIGF, -BIGF
    lo_bar = hi_bar = -1
    lo_kind = hi_kind = K_NONE
    expv = 0.0
    palive = 1.0
    ebar = 0.0
    activated = False
    finished = False
    for k in range(n):
        e1, p1, k1, hw1, st1 = _bar_cont(o[k], h[k], l[k], c[k], True, hw, stop, stop0, st_a, st_d, st_l, nst, target)
        e2, p2, k2, hw2, st2 = _bar_cont(o[k], h[k], l[k], c[k], False, hw, stop, stop0, st_a, st_d, st_l, nst, target)
        if e1:
            v = p1 - _slip_for(k1, slip)
            if v < lo:
                lo, lo_bar, lo_kind = v, k, k1
            if v > hi:
                hi, hi_bar, hi_kind = v, k, k1
        if e2:
            v = p2 - _slip_for(k2, slip)
            if v < lo:
                lo, lo_bar, lo_kind = v, k, k2
            if v > hi:
                hi, hi_bar, hi_kind = v, k, k2
        if e1 and e2:
            expv += palive * 0.5 * ((p1 - _slip_for(k1, slip)) + (p2 - _slip_for(k2, slip)))
            ebar += palive * k
            palive = 0.0
            finished = True
            if max(hw1, hw2) >= st_a[0]:
                activated = True
            hw = max(hw1, hw2)
            break
        if e1:
            expv += palive * 0.5 * (p1 - _slip_for(k1, slip))
            ebar += palive * 0.5 * k
            palive *= 0.5
            hw, stop = hw2, st2
        elif e2:
            expv += palive * 0.5 * (p2 - _slip_for(k2, slip))
            ebar += palive * 0.5 * k
            palive *= 0.5
            hw, stop = hw1, st1
        else:
            hw, stop = hw1, st1
        if hw >= st_a[0]:
            activated = True
    if not finished:
        v = end_px - _slip_for(end_kind, slip)
        if v < lo:
            lo, lo_bar, lo_kind = v, n, end_kind
        if v > hi:
            hi, hi_bar, hi_kind = v, n, end_kind
        expv += palive * v
        ebar += palive * n
    return lo, lo_bar, lo_kind, hi, hi_bar, hi_kind, expv, hw, activated, ebar


@njit(cache=True)
def _next_rand(state):
    x = state
    x ^= x >> np.uint64(12)
    x ^= x << np.uint64(25)
    x ^= x >> np.uint64(27)
    return x, x * np.uint64(2685821657736338717)


@njit(cache=True)
def scenario_continuous(o, h, l, c, n, end_px, end_kind, stop0, st_a, st_d, st_l, nst, target, slip, mode, seed):
    """Simulate a single ordering scenario (``SCEN_LF``, ``SCEN_HF``, or ``SCEN_RANDOM``)."""
    hw = 0
    stop = stop0
    state = np.uint64(seed) * np.uint64(0x9E3779B97F4A7C15) + np.uint64(88172645463325252)
    mae = 0
    activated = False
    for k in range(n):
        if mode == SCEN_LF:
            hf = False
        elif mode == SCEN_HF:
            hf = True
        else:
            state, r = _next_rand(state)
            hf = (r >> np.uint64(33)) & np.uint64(1) == np.uint64(1)
        ex, px, kind, hw, stop = _bar_cont(o[k], h[k], l[k], c[k], hf, hw, stop, stop0, st_a, st_d, st_l, nst, target)
        if l[k] < mae:
            mae = l[k]
        if hw >= st_a[0]:
            activated = True
        if ex:
            return px - _slip_for(kind, slip), k, kind, hw, min(mae, 0), activated
    return end_px - _slip_for(end_kind, slip), n, end_kind, hw, min(mae, 0), activated


@njit(cache=True)
def walk_prices(p, n, end_px, end_kind, stop0, st_a, st_d, st_l, nst, target, slip):
    """Walk an ordered sequence of tick prices with no intrabar ambiguity."""
    hw = 0
    stop = stop0
    mae = 0
    activated = False
    for i in range(n):
        v = p[i]
        if v <= stop:
            kind = K_STOP if stop == stop0 else K_TRAIL
            return (v - slip if v < stop else stop - slip), i, kind, hw, min(mae, 0), activated
        if v >= target:
            return target, i, K_TARGET, hw, min(mae, 0), activated
        if v < mae:
            mae = v
        hw, stop = _update(hw, stop, v, st_a, st_d, st_l, nst)
        if hw >= st_a[0]:
            activated = True
    return end_px - _slip_for(end_kind, slip), n, end_kind, hw, min(mae, 0), activated


@njit(cache=True)
def bounds_completed_bar(
    o, h, l, c, tm, n, end_px, end_kind, stop0, st_a, st_d, st_l, nst, target, slip,
    grp, basis, lag, step, method, par, tarr, use_tarr, close_exit,
):
    """Executable trailing stop updated only when a bar group of length ``grp`` completes."""
    hwc = 0
    stop = stop0
    gh = -DNONE
    q0 = NOLOCK
    q1 = NOLOCK
    q2 = NOLOCK
    activated = False
    last_pivot = NOLOCK
    for k in range(n):
        mental = close_exit != 0 and stop > stop0
        live = stop0 if mental else stop
        live_kind = K_STOP if live == stop0 else K_TRAIL
        xa = xb = 0.0
        ka = kb = 0
        nex = 0
        xbar = k
        if o[k] <= live:
            xa, ka, nex = o[k] - slip, live_kind, 1
        elif o[k] >= target:
            xa, ka, nex = float(target), K_TARGET, 1
        else:
            sh = l[k] <= live
            th = h[k] >= target
            if sh and th:
                xa, ka, xb, kb, nex = live - slip, live_kind, float(target), K_TARGET, 2
            elif sh:
                xa, ka, nex = live - slip, live_kind, 1
            elif th:
                xa, ka, nex = float(target), K_TARGET, 1
            elif mental and c[k] <= stop:
                px = o[k + 1] if k + 1 < n else end_px
                xa, ka, nex, xbar = px - slip, K_TRAIL, 1, k + 1
        if nex == 1:
            return xa, xbar, ka, xa, xbar, ka, xa, hwc, activated, float(xbar)
        if nex == 2:
            if xa <= xb:
                return xa, k, ka, xb, k, kb, 0.5 * (xa + xb), hwc, activated, float(k)
            return xb, k, kb, xa, k, ka, 0.5 * (xa + xb), hwc, activated, float(k)
        val = h[k] if basis == 0 else c[k]
        if val > gh:
            gh = val
        cand = NOLOCK
        if (tm[k] % grp) == (grp - 1) or k == n - 1:
            if gh > hwc:
                hwc = gh
            gh = -DNONE
            for s in range(nst):
                if hwc >= st_a[s]:
                    activated = True
                    cs = NOLOCK
                    if method == M_HW:
                        cs = hwc - st_d[s]
                    elif method == M_CHANDELIER:
                        cs = hwc - (tarr[k] if use_tarr != 0 else st_d[s])
                    elif method == M_SWING:
                        m = DNONE
                        for j in range(max(0, k - par + 1), k + 1):
                            if l[j] < m:
                                m = l[j]
                        cs = m - 1
                    else:
                        j = k - par
                        if j - par >= 0:
                            mm = DNONE
                            for qq in range(j - par, k + 1):
                                if l[qq] < mm:
                                    mm = l[qq]
                            if l[j] == mm:
                                last_pivot = l[j] - 1
                        cs = last_pivot
                    if st_l[s] > cs:
                        cs = st_l[s]
                    if cs > cand:
                        cand = cs
            if cand != NOLOCK and step > 0:
                cand = (cand // step) * step
        q2, q1, q0 = q1, q0, cand
        eff = q0 if lag == 0 else (q1 if lag == 1 else q2)
        if eff > stop:
            stop = eff
    v = end_px - _slip_for(end_kind, slip)
    return v, n, end_kind, v, n, end_kind, float(v), hwc, activated, float(n)


@njit(cache=True)
def bounds_fixed(o, h, l, c, n, end_px, end_kind, stop0, target, slip):
    """Fixed stop/target exit bounds (no trailing)."""
    for k in range(n):
        if o[k] <= stop0:
            v = o[k] - slip
            return v, k, K_STOP, v, k, K_STOP, float(v), 0, False, float(k)
        if o[k] >= target:
            return target, k, K_TARGET, target, k, K_TARGET, float(target), 0, False, float(k)
        sh = l[k] <= stop0
        th = h[k] >= target
        if sh and th:
            vs = stop0 - slip
            return vs, k, K_STOP, target, k, K_TARGET, 0.5 * (vs + target), 0, False, float(k)
        if sh:
            v = stop0 - slip
            return v, k, K_STOP, v, k, K_STOP, float(v), 0, False, float(k)
        if th:
            return target, k, K_TARGET, target, k, K_TARGET, float(target), 0, False, float(k)
    v = end_px - _slip_for(end_kind, slip)
    return v, n, end_kind, v, n, end_kind, float(v), 0, False, float(n)


@njit(cache=True)
def _stop_at(x, stop, st_a, st_d, st_l, nst):
    s = stop
    for k in range(nst):
        if x >= st_a[k]:
            cand = x - st_d[k]
            if cand < st_l[k]:
                cand = st_l[k]
            if cand > s:
                s = cand
    return s


@njit(cache=True)
def bounds_admissible(o, h, l, c, n, end_px, end_kind, stop0, st_a, st_d, st_l, nst, target, slip):
    """Exact ``(lo, lo_bar, hi, hi_bar)`` over *all* unit-tick micro-paths consistent with OHLC bars."""
    hw = 0
    stop = stop0
    lo, hi = BIGF, -BIGF
    lo_bar = hi_bar = -1
    for k in range(n):
        ok_, hk, lk, ck = o[k], h[k], l[k], c[k]
        if ok_ <= stop:
            v = ok_ - slip
            return (v if v < lo else lo), (k if v < lo else lo_bar), (v if v > hi else hi), (k if v > hi else hi_bar)
        if ok_ >= target:
            v = float(target)
            return (v if v < lo else lo), (k if v < lo else lo_bar), (v if v > hi else hi), (k if v > hi else hi_bar)
        hw0 = hw if hw > ok_ else ok_
        stop1 = _stop_at(hw0, stop, st_a, st_d, st_l, nst)
        hmax = hw0 if hw0 > hk else hk
        s_top = _stop_at(hmax, stop1, st_a, st_d, st_l, nst)
        e_lo = BIGF
        e_hi = -BIGF
        if lk <= stop1 and (stop1 < ok_ or (stop1 == ok_ and (hk > ok_ or lk < ok_))):
            e_lo = float(stop1)
            e_hi = float(stop1)
        if hk > hw0:
            for x in range(hw0 + 1, hk + 1):
                if x >= target:
                    break
                sx = _stop_at(x, stop1, st_a, st_d, st_l, nst)
                if sx >= lk and sx < x:
                    if sx < e_lo:
                        e_lo = float(sx)
                    if sx > e_hi:
                        e_hi = float(sx)
        t_hit = hk >= target
        survive = (lk == ok_ or lk > stop1) and (ck > s_top) and not t_hit
        if e_lo < BIGF:
            v1 = e_lo - slip
            v2 = e_hi - slip
            if v1 < lo:
                lo, lo_bar = v1, k
            if v2 > hi:
                hi, hi_bar = v2, k
            if v2 < lo:
                lo, lo_bar = v2, k
            if v1 > hi:
                hi, hi_bar = v1, k
        if t_hit:
            v = float(target)
            if v < lo:
                lo, lo_bar = v, k
            if v > hi:
                hi, hi_bar = v, k
        if not survive:
            if e_lo >= BIGF and not t_hit:
                v = float(ck) - slip
                if v < lo:
                    lo, lo_bar = v, k
                if v > hi:
                    hi, hi_bar = v, k
            return lo, lo_bar, hi, hi_bar
        hw = hmax
        stop = s_top
    v = end_px - _slip_for(end_kind, slip)
    if v < lo:
        lo, lo_bar = v, n
    if v > hi:
        hi, hi_bar = v, n
    return lo, lo_bar, hi, hi_bar


# ----------------------------------------------------------------------------------------------------------------------
# Pure-Python brute-force reference oracles (used by tests)
# ----------------------------------------------------------------------------------------------------------------------
def ref_tick_path(o: int, h: int, l: int, c: int, hf: bool) -> list[int]:
    """Unit-tick vertex path ``o -> (h,l | l,h) -> c``."""
    verts = [o, h, l, c] if hf else [o, l, h, c]
    path = [verts[0]]
    for a, b in zip(verts[:-1], verts[1:]):
        if a == b:
            continue
        step = 1 if b > a else -1
        p = a
        while p != b:
            p += step
            path.append(p)
    return path


def ref_walk(bars, orderings, end_px, end_kind, stop0, stages, target, slip):
    """Literal tick-by-tick reference for one explicit ordering per bar."""
    hw = 0
    stop = stop0
    for k, ((o, h, l, c), hf) in enumerate(zip(bars, orderings)):
        for i, p in enumerate(ref_tick_path(o, h, l, c, hf)):
            if p <= stop:
                px = p if i == 0 else stop
                kind = K_STOP if stop == stop0 else K_TRAIL
                return px - slip, k, kind, hw
            if p >= target:
                return target, k, K_TARGET, hw
            if p > hw:
                hw = p
            for a, d, lock in stages:
                if hw >= a:
                    cand = max(hw - d, lock)
                    if cand > stop:
                        stop = cand
    return end_px - (0 if end_kind == K_TARGET else slip), len(bars), end_kind, hw


def ref_bounds(bars, end_px, end_kind, stop0, stages, target, slip) -> tuple[float, float]:
    """Brute-force min/max over all ``2**len(bars)`` canonical HF/LF combinations."""
    best_lo, best_hi = float("inf"), float("-inf")
    for ords in itertools.product([True, False], repeat=len(bars)):
        net, *_ = ref_walk(bars, ords, end_px, end_kind, stop0, stages, target, slip)
        best_lo = min(best_lo, net)
        best_hi = max(best_hi, net)
    return best_lo, best_hi


def ref_expectation(bars, end_px, end_kind, stop0, stages, target, slip) -> float:
    """Exact mean across all ``2**len(bars)`` equally likely canonical orderings."""
    total = 0.0
    for ords in itertools.product([True, False], repeat=len(bars)):
        net, *_ = ref_walk(bars, ords, end_px, end_kind, stop0, stages, target, slip)
        total += net
    return total / (2 ** len(bars))


def ref_admissible_bounds(bars, end_px, end_kind, stop0, stages, target, slip, maxlen: int = 16) -> tuple[float, float]:
    """Brute-force min/max over every unit-tick micro-path up to ``maxlen`` steps per bar."""

    def _bar_paths(o: int, h: int, l: int, c: int) -> list[tuple[int, ...]]:
        out: list[tuple[int, ...]] = []

        def rec(p: int, path: list[int], touched_h: bool, touched_l: bool) -> None:
            th = touched_h or p == h
            tl = touched_l or p == l
            if len(path) > maxlen:
                return
            if p == c and th and tl:
                out.append(tuple(path))
            for d in (1, -1):
                q = p + d
                if l <= q <= h:
                    rec(q, path + [q], th, tl)

        rec(o, [o], o == h, o == l)
        return out

    per_bar = [_bar_paths(*b) for b in bars]
    best_lo, best_hi = float("inf"), float("-inf")
    for combo in itertools.product(*per_bar):
        hw = 0
        stop = stop0
        res = None
        for path in combo:
            for i, p in enumerate(path):
                if p <= stop:
                    res = (p if i == 0 else stop) - slip
                    break
                if p >= target:
                    res = target
                    break
                if p > hw:
                    hw = p
                for a, d, lock in stages:
                    if hw >= a:
                        stop = max(stop, hw - d, lock)
            if res is not None:
                break
        if res is None:
            res = end_px - (0 if end_kind == K_TARGET else slip)
        best_lo = min(best_lo, res)
        best_hi = max(best_hi, res)
    return best_lo, best_hi
