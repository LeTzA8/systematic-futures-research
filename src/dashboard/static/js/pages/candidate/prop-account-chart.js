import { el, formatNumber } from './shared.js';
import { OUTCOMES as OUTCOME_ORDER, OUTCOME_LABEL, money, pct } from './prop-format.js';

// Prop Evaluation: EVERY simulated account path on one canvas, with the ending-balance histogram on the right
// sharing the balance (y) scale.  The simulator is the only author of the paths: this module decodes the compact
// payload (``account_paths``, step points in CSR form) and draws it; it never re-derives an account curve.
//
//  * Paths are raw and primary.  They are drawn faint and one stroke each, so overlap accumulates into density.
//    Nothing is sampled: the canvas receives all N paths and draws all N.
//  * Percentile bands, the fitted-normal reference and colour-by-outcome are optional overlays.
//  * The histogram is the backend's (deterministic Freedman-Diaconis bins, per-outcome counts); the fitted normal is
//    a reference curve built from the sample's own mean and standard deviation, not a claim about the data.

const SVG_NS = 'http://www.w3.org/2000/svg';
// Minority outcomes are drawn last so they stay visible over the dense majority.
const DRAW_ORDER = ['EXPIRED', 'FAILED', 'PASSED'];
// The same hues as the outcome cards and badges.  Red/green are not CVD-separable by hue alone (validator: deutan
// dE 6.5), so identity is carried again by an icon + text label in the legend and tooltips, and by position
// (passes finish above the target, failures at the failure threshold).
const COLORS = { PASSED: '#34d399', FAILED: '#f87171', EXPIRED: '#94a3b8', ALL: '#cbd5e1' };
const ICONS = { PASSED: '✓', FAILED: '✕', EXPIRED: '○' };
const OVERLAY = { median: '#f8fafc', band: '#38bdf8', normal: '#fbbf24', emphasis: '#f8fafc', hover: '#e2e8f0' };
const PAD = { left: 64, right: 10, top: 12, bottom: 34 };
const HIST_PAD = { left: 8, right: 10, top: PAD.top, bottom: PAD.bottom };
const HIT_RADIUS = 12; // px: a nearest-path layer, so the pointer only has to be close
const MONO = '10px ui-monospace, SFMono-Regular, Consolas, monospace';

const cssVar = (name, fallback) => (getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback);
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));

function rgba(hex, alpha) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
}

function svgEl(tag, attrs = {}, parent = null) {
    const node = document.createElementNS(SVG_NS, tag);
    Object.entries(attrs).forEach(([key, value]) => node.setAttribute(key, String(value)));
    if (parent) parent.append(node);
    return node;
}

/** Round tick values inside [lo, hi] at 1 / 2 / 2.5 / 5 x 10^k steps, about ``count`` of them. */
export function niceTicks(lo, hi, count = 5) {
    const span = hi - lo;
    if (!(span > 0)) return [lo];
    const raw = span / count;
    const magnitude = 10 ** Math.floor(Math.log10(raw));
    const step = [1, 2, 2.5, 5, 10].map((f) => f * magnitude).find((s) => s >= raw) || 10 * magnitude;
    const ticks = [];
    for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) ticks.push(Math.round(v * 1e6) / 1e6);
    return ticks;
}

/** One selected evaluation as label/value rows: the path inspector's summary (also used by the selection bar). */
export function pathSummaryRows(row) {
    if (!row) return [];
    const ended = row.outcome === 'PASSED' ? 'Pass date' : row.outcome === 'FAILED' ? 'Failure date' : 'Window end';
    return [
        ['Start date', row.start_date],
        ['Outcome', `${OUTCOME_LABEL[row.outcome] || row.outcome}${row.failure_reason ? ` · ${row.failure_reason}` : ''}`],
        [ended, row.outcome_date ? `${row.outcome_date} (day ${row.outcome_day})` : row.end_date],
        ['Terminal balance', `${money(row.terminal_balance)} (${money(row.terminal_pnl, { sign: true })})`],
        ['Max drawdown', money(row.max_drawdown_usd)],
        ['Trades taken', row.trades_taken === 0 ? '0 (zero-trade)' : String(row.trades_taken)],
        ['DLL lockouts', String(row.dll_lockouts ?? 0)],
    ];
}

export function createAccountPathsChart({ onInspect }) {
    const byId = (id) => document.getElementById(id);
    const host = byId('prop-curves');
    const controls = {
        outcome: byId('prop-opt-outcome'), percentiles: byId('prop-opt-percentiles'),
        tails: byId('prop-opt-tails'), normal: byId('prop-opt-normal'),
    };
    const st = { data: null, model: null, geom: null, hover: -1, selected: -1, frame: 0, redraw: 0 };

    const plot = el('div', 'prop-paths-plot');
    const base = el('canvas', 'prop-paths-base');
    const overlay = el('canvas', 'prop-paths-overlay');
    overlay.tabIndex = 0;
    overlay.setAttribute('role', 'img');
    plot.append(base, overlay);
    const hist = el('div', 'prop-hist');
    const tip = el('div', 'prop-chart-tip');
    tip.hidden = true;
    host.replaceChildren(plot, hist, tip);

    // ---- model ---------------------------------------------------------------------------------------------

    function buildModel(data) {
        const ap = data.account_paths;
        const rows = data.paths || [];
        const n = ap.path_count;
        const days = ap.window_days;
        const aligned = rows.length === n && rows.every((row, i) => row.path_id === ap.path_ids[i]);
        const offsets = Int32Array.from(ap.row_offsets);
        const x = Float64Array.from(ap.x);
        const y = Float64Array.from(ap.y);
        const endX = Float64Array.from(ap.end_x);
        const outcome = new Int8Array(n);
        const byStart = new Map();
        rows.forEach((row, i) => { outcome[i] = OUTCOME_ORDER.indexOf(row.outcome); byStart.set(row.start_date, i); });
        let lo = Infinity;
        let hi = -Infinity;
        for (let k = 0; k < y.length; k += 1) { if (y[k] < lo) lo = y[k]; if (y[k] > hi) hi = y[k]; }
        const ref = ap.reference_lines;
        [ref.starting_balance_usd, ref.profit_target_balance_usd, ref.initial_failure_threshold_usd].forEach((v) => {
            lo = Math.min(lo, v);
            hi = Math.max(hi, v);
        });
        const span = Math.max(1, hi - lo);
        return { n, days, aligned, offsets, x, y, endX, outcome, byStart, rows, ref,
            yMin: lo - span * 0.04, yMax: hi + span * 0.04, bands: ap.percentile_bands };
    }

    function geometry() {
        const rect = plot.getBoundingClientRect();
        const width = Math.floor(rect.width);
        const height = Math.floor(rect.height);
        if (width < 120 || height < 120 || !st.model) return null;
        const { yMin, yMax, days } = st.model;
        const left = PAD.left;
        const right = width - PAD.right;
        const top = PAD.top;
        const bottom = height - PAD.bottom;
        const g = {
            width, height, left, right, top, bottom,
            X: (day) => left + (day / days) * (right - left),
            Y: (value) => top + ((yMax - value) / (yMax - yMin)) * (bottom - top),
            invY: (py) => yMax - ((py - top) / (bottom - top)) * (yMax - yMin),
        };
        g.ticks = niceTicks(yMin, yMax, height < 360 ? 4 : 6);
        return g;
    }

    function prepare(canvas, g) {
        const dpr = window.devicePixelRatio || 1;
        canvas.width = Math.round(g.width * dpr);
        canvas.height = Math.round(g.height * dpr);
        const ctx = canvas.getContext('2d');
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.clearRect(0, 0, g.width, g.height);
        return ctx;
    }

    // ---- base layer: axes, reference lines, every path -------------------------------------------------------

    function drawAxes(ctx, g) {
        const m = st.model;
        const surface = cssVar('--bg-surface', '#131a29');
        const muted = cssVar('--text-muted', '#64748b');
        ctx.font = MONO;
        ctx.lineWidth = 1;
        ctx.textBaseline = 'middle';
        g.ticks.forEach((value) => {
            const py = Math.round(g.Y(value)) + 0.5;
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
            ctx.beginPath();
            ctx.moveTo(g.left, py);
            ctx.lineTo(g.right, py);
            ctx.stroke();
            ctx.fillStyle = muted;
            ctx.textAlign = 'right';
            ctx.fillText(money(value), g.left - 8, py);
        });
        ctx.textBaseline = 'alphabetic';
        ctx.textAlign = 'center';
        const step = g.width < 520 ? 10 : 5;
        const labelled = [];
        for (let d = 0; d < m.days; d += step) labelled.push(d);       // "day N" labels the START of day N (x = N - 1)
        labelled.forEach((d) => {
            const px = Math.round(g.X(d)) + 0.5;
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.14)';
            ctx.beginPath();
            ctx.moveTo(px, g.top);
            ctx.lineTo(px, g.bottom);
            ctx.stroke();
            ctx.fillStyle = muted;
            ctx.fillText(`day ${d + 1}`, px, g.bottom + 15);
        });
        ctx.fillText('Evaluation day (calendar days from the start date)', (g.left + g.right) / 2, g.height - 5);
        ctx.save();
        ctx.translate(11, (g.top + g.bottom) / 2);
        ctx.rotate(-Math.PI / 2);
        ctx.fillText('Account balance', 0, 0);
        ctx.restore();

        // Reference lines: dashed, they are thresholds.  Labels sit on a surface halo so they stay readable over paths.
        const refs = [
            [m.ref.profit_target_balance_usd, '#34d399', 'Profit target', 'above'],
            [m.ref.starting_balance_usd, '#e2e8f0', 'Starting balance', 'above'],
            [m.ref.initial_failure_threshold_usd, '#f87171', 'Initial failure threshold', 'below'],
        ];
        ctx.setLineDash([5, 4]);
        ctx.lineWidth = 1.25;
        refs.forEach(([value, color, label, side]) => {
            const py = Math.round(g.Y(value)) + 0.5;
            ctx.strokeStyle = rgba(color, 0.85);
            ctx.beginPath();
            ctx.moveTo(g.left, py);
            ctx.lineTo(g.right, py);
            ctx.stroke();
            ctx.setLineDash([]);
            ctx.textAlign = 'left';
            ctx.font = MONO;
            const text = `${label} ${money(value)}`;
            const ty = side === 'above' ? py - 6 : py + 12;
            ctx.lineWidth = 3;
            ctx.strokeStyle = surface;
            ctx.strokeText(text, g.left + 6, ty);
            ctx.fillStyle = cssVar('--text-secondary', '#94a3b8');
            ctx.fillText(text, g.left + 6, ty);
            ctx.lineWidth = 1.25;
            ctx.setLineDash([5, 4]);
        });
        ctx.setLineDash([]);
    }

    function drawPaths(ctx, g) {
        const m = st.model;
        const byOutcome = controls.outcome.checked;
        const alpha = clamp(9 / (m.n ** 0.6), 0.05, 0.55);
        const xEnd = g.X(m.days);
        const groups = byOutcome ? DRAW_ORDER.map((name) => [name, OUTCOME_ORDER.indexOf(name), COLORS[name]]) : [['ALL', -2, COLORS.ALL]];
        ctx.lineWidth = 1;
        ctx.lineJoin = 'round';
        const trace = (i, withExtension) => {
            const s = m.offsets[i];
            const e = m.offsets[i + 1];
            let py = g.Y(m.y[s]);
            ctx.moveTo(g.X(m.x[s]), py);
            for (let k = s + 1; k < e; k += 1) {
                const px = g.X(m.x[k]);
                ctx.lineTo(px, py);                  // the balance holds until the next settlement...
                py = g.Y(m.y[k]);
                ctx.lineTo(px, py);                  // ...then steps
            }
            if (withExtension) ctx.lineTo(xEnd, py);
        };
        // Pass 1: the evaluation itself.  Every path is its own stroke, so overlapping paths add up into density.
        groups.forEach(([, code, color]) => {
            ctx.strokeStyle = rgba(color, alpha);
            for (let i = 0; i < m.n; i += 1) {
                if (code !== -2 && m.outcome[i] !== code) continue;
                ctx.beginPath();
                trace(i, false);
                ctx.stroke();
            }
        });
        // Pass 2: the balance held flat after the evaluation ended, fainter, up to the window's last day.
        groups.forEach(([, code, color]) => {
            ctx.strokeStyle = rgba(color, alpha * 0.55);
            for (let i = 0; i < m.n; i += 1) {
                if ((code !== -2 && m.outcome[i] !== code) || m.endX[i] >= m.days) continue;
                const last = m.offsets[i + 1] - 1;
                ctx.beginPath();
                const py = g.Y(m.y[last]);
                ctx.moveTo(g.X(m.x[last]), py);
                ctx.lineTo(xEnd, py);
                ctx.stroke();
            }
        });
    }

    function drawBase() {
        const g = st.geom;
        const ctx = prepare(base, g);
        drawAxes(ctx, g);
        const t0 = performance.now();
        drawPaths(ctx, g);
        const ms = performance.now() - t0;
        host.dataset.renderMs = ms.toFixed(1);
        host.dataset.pathsDrawn = String(st.model.n);
    }

    // ---- overlay layer: percentile bands, selected and hovered path -----------------------------------------

    // Cross-sectional percentiles sampled at each day boundary (x = 0 .. days): a straight line between samples.
    function bandLine(ctx, g, xs, values) {
        ctx.beginPath();
        values.forEach((value, k) => (k ? ctx.lineTo(g.X(xs[k]), g.Y(value)) : ctx.moveTo(g.X(xs[k]), g.Y(value))));
        ctx.stroke();
    }

    function drawBands(ctx, g) {
        const { x: bx, values: v } = st.model.bands;
        if (!v.p50) return;
        ctx.lineJoin = 'round';
        if (controls.tails.checked) {
            ctx.setLineDash([3, 3]);
            ctx.lineWidth = 1;
            ctx.strokeStyle = rgba(OVERLAY.band, 0.85);
            ['p10', 'p90'].forEach((key) => bandLine(ctx, g, bx, v[key]));
            ctx.setLineDash([]);
        }
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = OVERLAY.band;
        ['p25', 'p75'].forEach((key) => bandLine(ctx, g, bx, v[key]));
        ctx.lineWidth = 2;
        ctx.strokeStyle = OVERLAY.median;
        bandLine(ctx, g, bx, v.p50);
    }

    function emphasise(ctx, g, i, color) {
        const m = st.model;
        const s = m.offsets[i];
        const e = m.offsets[i + 1];
        const trace = () => {
            let py = g.Y(m.y[s]);
            ctx.beginPath();
            ctx.moveTo(g.X(m.x[s]), py);
            for (let k = s + 1; k < e; k += 1) {
                const px = g.X(m.x[k]);
                ctx.lineTo(px, py);
                py = g.Y(m.y[k]);
                ctx.lineTo(px, py);
            }
            ctx.lineTo(g.X(m.days), py);
            ctx.stroke();
        };
        ctx.lineJoin = 'round';
        ctx.lineWidth = 5;                         // a surface-coloured halo keeps the line legible over dense paths
        ctx.strokeStyle = cssVar('--bg-surface', '#131a29');
        trace();
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        trace();
        const ex = g.X(m.x[e - 1]);
        const ey = g.Y(m.y[e - 1]);
        ctx.beginPath();
        ctx.arc(ex, ey, 6, 0, Math.PI * 2);
        ctx.fillStyle = cssVar('--bg-surface', '#131a29');
        ctx.fill();
        ctx.beginPath();
        ctx.arc(ex, ey, 4, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
    }

    function drawOverlay() {
        const g = st.geom;
        if (!g) return;
        const ctx = prepare(overlay, g);
        if (controls.percentiles.checked) drawBands(ctx, g);
        if (st.hover >= 0 && st.hover !== st.selected) emphasise(ctx, g, st.hover, OVERLAY.hover);
        if (st.selected >= 0) emphasise(ctx, g, st.selected, OVERLAY.emphasis);
    }

    // ---- histogram (right, sharing the balance scale) ---------------------------------------------------------

    function normalPdf(value, mean, std) {
        const z = (value - mean) / std;
        return Math.exp(-0.5 * z * z) / (std * Math.sqrt(2 * Math.PI));
    }

    function drawHistogram() {
        const g = st.geom;
        const dist = st.data.summary.terminal_balance_distribution;
        const h = dist.histogram;
        const width = Math.floor(hist.getBoundingClientRect().width);
        hist.replaceChildren();
        if (!g || width < 60) return;
        const svg = svgEl('svg', {
            viewBox: `0 0 ${width} ${g.height}`, width, height: g.height, role: 'img', class: 'prop-hist-svg',
            'aria-label': `Ending balance histogram of ${formatNumber(h.n)} simulated evaluations on the same balance scale as the paths`,
        }, hist);
        const inner = width - HIST_PAD.left - HIST_PAD.right;
        const byOutcome = controls.outcome.checked;
        const showNormal = controls.normal.checked && h.fitted_normal;
        const maxCount = Math.max(1, ...h.bins.map((b) => b.count));
        const normalPeak = showNormal ? h.n * h.bin_width * normalPdf(h.fitted_normal.mean, h.fitted_normal.mean, h.fitted_normal.std) : 0;
        const scale = Math.max(maxCount, normalPeak);
        const sx = (count) => (count / scale) * inner;

        g.ticks.forEach((value) => {                                        // the same hairlines as the path chart
            const py = Math.round(g.Y(value)) + 0.5;
            svgEl('line', { x1: 0, x2: width - HIST_PAD.right, y1: py, y2: py, class: 'prop-hist-grid' }, svg);
        });
        h.bins.forEach((bin, index) => {
            const yTop = g.Y(bin.hi);
            const yBottom = g.Y(bin.lo);
            const group = svgEl('g', {
                class: 'prop-hist-bin', 'data-bin': index, 'data-count': bin.count, 'data-lo': bin.lo, 'data-hi': bin.hi,
            }, svg);
            const barTop = yTop + 0.5;
            const barHeight = Math.max(1, yBottom - yTop - 1);
            // Hit area: the whole bin row, so a thin or empty bar can still be hovered.
            svgEl('rect', { x: 0, y: yTop, width, height: Math.max(2, yBottom - yTop), fill: 'transparent' }, group);
            if (!bin.count) return;
            if (byOutcome && bin.groups) {
                let x = HIST_PAD.left;
                OUTCOME_ORDER.forEach((name) => {
                    const count = bin.groups[name] || 0;
                    if (!count) return;
                    const w = sx(count);
                    const gap = w > 3 ? 1.5 : 0;                              // a surface gap between segments, not a border
                    svgEl('rect', {
                        x, y: barTop, width: Math.max(0.75, w - gap), height: barHeight, fill: COLORS[name],
                        class: 'prop-hist-seg', 'data-outcome': name, 'data-count': count,
                    }, group);
                    x += w;
                });
            } else {
                svgEl('rect', {
                    x: HIST_PAD.left, y: barTop, width: Math.max(0.75, sx(bin.count)), height: barHeight, fill: COLORS.ALL,
                    class: 'prop-hist-seg', 'data-outcome': 'ALL', 'data-count': bin.count,
                }, group);
            }
        });
        if (showNormal) {
            const { mean, std } = h.fitted_normal;
            const lo = Math.max(g.invY(g.bottom), mean - 4 * std);
            const hi = Math.min(g.invY(g.top), mean + 4 * std);
            const pts = [];
            for (let py = g.Y(hi); py <= g.Y(lo) + 0.5; py += 2) {
                const density = h.n * h.bin_width * normalPdf(g.invY(py), mean, std);
                pts.push(`${(HIST_PAD.left + sx(density)).toFixed(1)},${py.toFixed(1)}`);
            }
            svgEl('polyline', { points: pts.join(' '), class: 'prop-hist-normal', fill: 'none', stroke: OVERLAY.normal }, svg);
        }
        // Count axis (bottom). The balance axis is the path chart's.
        const axisY = g.bottom;
        svgEl('line', { x1: HIST_PAD.left, x2: HIST_PAD.left, y1: g.top, y2: axisY, class: 'prop-hist-axis' }, svg);
        niceTicks(0, scale, 3).forEach((count) => {
            const x = HIST_PAD.left + sx(count);
            const label = svgEl('text', { x, y: axisY + 15, class: 'prop-hist-tick', 'text-anchor': count === 0 ? 'start' : 'middle' }, svg);
            label.textContent = formatNumber(count);
        });
        const title = svgEl('text', { x: HIST_PAD.left + inner / 2, y: g.height - 5, class: 'prop-hist-tick', 'text-anchor': 'middle' }, svg);
        title.textContent = 'Evaluations ending at this balance';
    }

    // ---- tooltip, hit-testing ----------------------------------------------------------------------------------

    function showTip(lines, clientX, clientY) {
        tip.replaceChildren(...lines.map(([text, strong]) => el(strong ? 'strong' : 'span', '', text)));
        tip.hidden = false;
        const box = host.getBoundingClientRect();
        const w = tip.offsetWidth;
        const h = tip.offsetHeight;
        let left = clientX - box.left + 14;
        if (left + w > box.width - 4) left = clientX - box.left - w - 14;
        tip.style.left = `${clamp(left, 4, Math.max(4, box.width - w - 4))}px`;
        tip.style.top = `${clamp(clientY - box.top + 14, 4, Math.max(4, box.height - h - 4))}px`;
    }

    const hideTip = () => { tip.hidden = true; };

    function pathTip(i) {
        const row = st.model.rows[i];
        const label = OUTCOME_LABEL[row.outcome] || row.outcome;
        const lockouts = row.dll_lockouts ? ` · ${row.dll_lockouts} DLL lockout${row.dll_lockouts === 1 ? '' : 's'}` : '';
        return [
            [`${money(row.terminal_balance)} terminal`, true],
            [`${ICONS[row.outcome] || ''} ${label} · start ${row.start_date}${row.outcome_day ? ` · day ${row.outcome_day}` : ''}`, false],
            [`Max drawdown ${money(row.max_drawdown_usd)} · ${row.trades_taken} trade${row.trades_taken === 1 ? '' : 's'}${lockouts}`, false],
            ['Click to inspect', false],
        ];
    }

    /** Squared distance from (px, py) to the axis-aligned segment between (ax, ay) and (bx, by). */
    function segmentDistance2(px, py, ax, ay, bx, by) {
        const cx = px < Math.min(ax, bx) ? Math.min(ax, bx) : px > Math.max(ax, bx) ? Math.max(ax, bx) : px;
        const cy = py < Math.min(ay, by) ? Math.min(ay, by) : py > Math.max(ay, by) ? Math.max(ay, by) : py;
        return (px - cx) ** 2 + (py - cy) ** 2;
    }

    /** The path nearest the pointer (px), or -1 when none is within HIT_RADIUS: exact distance to every step polyline. */
    function nearestPath(mx, my) {
        const { geom: g, model: m } = st;
        if (!g || mx < g.left - 4 || mx > g.right + 4 || my < g.top - 8 || my > g.bottom + 8) return -1;
        const reach = HIT_RADIUS ** 2;
        const xEnd = g.X(m.days);
        let best = -1;
        let bestDist = reach;
        for (let i = 0; i < m.n; i += 1) {
            const s = m.offsets[i];
            const e = m.offsets[i + 1];
            let px = g.X(m.x[s]);
            let py = g.Y(m.y[s]);
            let dist = Infinity;
            for (let k = s + 1; k < e; k += 1) {
                const nx = g.X(m.x[k]);
                const ny = g.Y(m.y[k]);
                // the balance holds (horizontal) until the settlement, then steps (vertical)
                dist = Math.min(dist, segmentDistance2(mx, my, px, py, nx, py), segmentDistance2(mx, my, nx, py, nx, ny));
                px = nx;
                py = ny;
            }
            dist = Math.min(dist, segmentDistance2(mx, my, px, py, xEnd, py));          // held flat to the right edge
            if (dist < bestDist) { bestDist = dist; best = i; }
        }
        return best;
    }

    function onPointerMove(event) {
        if (!st.model || !st.geom) return;
        const { clientX, clientY } = event;
        if (st.frame) return;
        st.frame = requestAnimationFrame(() => {
            st.frame = 0;
            const rect = overlay.getBoundingClientRect();
            const found = nearestPath(clientX - rect.left, clientY - rect.top);
            if (found !== st.hover) { st.hover = found; drawOverlay(); }
            overlay.style.cursor = found >= 0 ? 'pointer' : 'default';
            if (found >= 0) showTip(pathTip(found), clientX, clientY); else hideTip();
        });
    }

    function onPointerLeave() {
        if (st.frame) { cancelAnimationFrame(st.frame); st.frame = 0; }
        if (st.hover !== -1) { st.hover = -1; drawOverlay(); }
        hideTip();
    }

    function onClick(event) {
        if (!st.model || !st.geom) return;
        const rect = overlay.getBoundingClientRect();
        const found = nearestPath(event.clientX - rect.left, event.clientY - rect.top);
        if (found < 0) return;
        select(st.model.rows[found].start_date);
        onInspect?.(st.model.rows[found].start_date);
    }

    function onHistPointer(event) {
        const bin = event.target.closest?.('.prop-hist-bin');
        if (!bin || !st.data) { hideTip(); return; }
        const dist = st.data.summary.terminal_balance_distribution.histogram;
        const b = dist.bins[Number(bin.dataset.bin)];
        const lines = [
            [`${formatNumber(b.count)} evaluation${b.count === 1 ? '' : 's'} (${pct((b.count / dist.n) * 100)})`, true],
            [`${money(b.lo)} to ${money(b.hi)}`, false],
        ];
        if (b.groups) lines.push([OUTCOME_ORDER.map((name) => `${ICONS[name]} ${OUTCOME_LABEL[name]} ${formatNumber(b.groups[name] || 0)}`).join(' · '), false]);
        showTip(lines, event.clientX, event.clientY);
    }

    // ---- selection bar + representative-path chips --------------------------------------------------------------

    function renderFocus() {
        const box = byId('prop-focus');
        if (!box || !st.model) return;
        const chips = (st.data.representative_paths || []).map((p) => {
            const chip = el('button', 'btn btn-secondary btn-sm prop-chip', `${p.label} · ${p.start_date}`);
            chip.type = 'button';
            chip.title = p.selection_rule;
            chip.dataset.start = p.start_date;
            chip.addEventListener('click', () => select(p.start_date));
            return chip;
        });
        const bar = el('div', 'prop-selected');
        bar.id = 'prop-selected';
        bar.hidden = true;
        box.replaceChildren(
            el('span', 'prop-focus-label', 'Highlight a path (optional)'),
            el('div', 'prop-chip-row'),
            bar,
        );
        box.querySelector('.prop-chip-row').append(...chips);
        renderSelected();
    }

    function renderSelected() {
        const bar = byId('prop-selected');
        if (!bar) return;
        if (st.selected < 0) {
            bar.hidden = true;
            bar.replaceChildren();
        } else {
            const row = st.model.rows[st.selected];
            const facts = el('div', 'prop-selected-facts');
            pathSummaryRows(row).forEach(([label, value]) => {
                const item = el('span', 'prop-selected-fact');
                item.append(el('span', 'prop-selected-key', label), el('strong', '', value));
                facts.append(item);
            });
            const inspect = el('button', 'btn btn-secondary btn-sm', 'Inspect trades');
            inspect.type = 'button';
            inspect.addEventListener('click', () => onInspect?.(row.start_date));
            const clear = el('button', 'btn btn-secondary btn-sm', 'Clear');
            clear.type = 'button';
            clear.addEventListener('click', () => select(null));
            bar.replaceChildren(facts, inspect, clear);
            bar.hidden = false;
        }
        document.querySelectorAll('#prop-focus .prop-chip').forEach((chip) => {
            const active = st.selected >= 0 && chip.dataset.start === st.model.rows[st.selected].start_date;
            chip.classList.toggle('prop-chip-active', active);
            chip.setAttribute('aria-pressed', String(active));
        });
    }

    /** Select (emphasise) the path starting on ``startDate``; ``null`` clears the selection. */
    function select(startDate) {
        if (!st.model) return;
        const index = startDate == null ? -1 : (st.model.byStart.get(startDate) ?? -1);
        st.selected = index;
        drawOverlay();
        renderSelected();
    }

    // ---- legend + sizing + public API ----------------------------------------------------------------------------

    function renderLegend() {
        const legend = byId('prop-curves-legend');
        if (!legend || !st.model) return;
        const items = [];
        const item = (swatchStyle, text, title = '') => {
            const node = el('div', 'candidate-legend-item prop-legend-item');
            const dot = el('span', 'prop-legend-dot');
            Object.assign(dot.style, swatchStyle);
            if (title) node.title = title;
            node.append(dot, el('span', '', text));
            return node;
        };
        if (controls.outcome.checked) {
            const counts = { PASSED: 0, FAILED: 0, EXPIRED: 0 };
            st.model.rows.forEach((row) => { counts[row.outcome] += 1; });
            OUTCOME_ORDER.forEach((name) => {
                const node = item({ background: COLORS[name] }, `${ICONS[name]} ${OUTCOME_LABEL[name]} (${formatNumber(counts[name])})`);
                node.dataset.outcome = name;
                items.push(node);
            });
        } else {
            items.push(item({ background: COLORS.ALL }, `All simulated paths (${formatNumber(st.model.n)})`));
        }
        if (controls.percentiles.checked) {
            items.push(item({ background: OVERLAY.median }, 'Median'));
            items.push(item({ background: OVERLAY.band }, '25th – 75th percentile'));
            if (controls.tails.checked) items.push(item({ background: 'repeating-linear-gradient(90deg, #38bdf8 0 3px, transparent 3px 6px)' }, '10th – 90th percentile'));
        }
        if (controls.normal.checked && st.data.summary.terminal_balance_distribution.histogram.fitted_normal) {
            items.push(item({ background: 'repeating-linear-gradient(90deg, #fbbf24 0 4px, transparent 4px 7px)' }, 'Fitted normal reference (observed mean and standard deviation)'));
        }
        items.push(el('div', 'prop-legend-note', 'Faint lines: each is one evaluation, drawn flat after it ends. Bars: how many ended at each balance.'));
        legend.replaceChildren(...items);
    }

    function drawAll() {
        if (!st.model) return;
        st.geom = geometry();
        if (!st.geom) return;                       // hidden (zero size): the ResizeObserver redraws when it becomes visible
        overlay.setAttribute('aria-label', `Account balance of ${formatNumber(st.model.n)} simulated evaluations, one line each, `
            + 'with the ending-balance histogram to the right. The All Evaluations table below lists every path.');
        drawBase();
        drawHistogram();
        drawOverlay();
    }

    function scheduleDraw() {
        cancelAnimationFrame(st.redraw);
        st.redraw = requestAnimationFrame(drawAll);
    }

    function refreshOptions() {
        controls.tails.disabled = !controls.percentiles.checked;
        if (!st.model) return;
        renderLegend();
        drawAll();
    }

    function wire() {
        overlay.addEventListener('pointermove', onPointerMove);
        overlay.addEventListener('pointerleave', onPointerLeave);
        overlay.addEventListener('click', onClick);
        hist.addEventListener('pointermove', onHistPointer);
        hist.addEventListener('pointerleave', hideTip);
        Object.values(controls).forEach((input) => input?.addEventListener('change', refreshOptions));
        if (typeof ResizeObserver === 'function') new ResizeObserver(scheduleDraw).observe(host);
        window.addEventListener('resize', scheduleDraw);
    }
    wire();

    return {
        /** Draw every path of a prop payload (``paths`` rows + ``account_paths`` + the terminal-balance distribution). */
        render(data) {
            st.data = data;
            st.hover = -1;
            st.selected = -1;
            hideTip();
            if (!data.account_paths || !data.summary?.terminal_balance_distribution) {
                st.model = null;
                host.replaceChildren(el('p', 'research-note', 'Account paths are not included in this result.'));
                return;
            }
            const model = buildModel(data);
            if (!model.aligned) {
                st.model = null;
                host.replaceChildren(el('p', 'research-note', 'The account-path data does not line up with the evaluation table, so it is not drawn.'));
                return;
            }
            st.model = model;
            if (!host.contains(plot)) host.replaceChildren(plot, hist, tip);
            controls.tails.disabled = !controls.percentiles.checked;
            renderLegend();
            renderFocus();
            drawAll();
        },
        select,
        redraw: drawAll,
    };
}
