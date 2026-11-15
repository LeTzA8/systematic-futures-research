import { readQuery, writeQuery } from '../../core/url.js';
import { ApiError } from '../../core/api.js';
import {
    clearState, el, fetchJson, formatNumber, lensBadges, renderState, startCandidateWorkspace,
} from './shared.js';

// Stored Mode A audits only: this page never launches an audit. Audits evaluate the
// original direction with unmanaged outcomes, whatever the workspace lens is.

const root = document.getElementById('candidate-stability');
const stateBox = document.getElementById('stability-state');
const content = document.getElementById('stability-content');
const TERMINAL = new Set(['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED']);
const state = { view: readQuery().view === 'rolling' ? 'rolling' : 'annual' };

function escapeText(value) {
    const holder = document.createElement('span');
    holder.textContent = value ?? '';
    return holder.innerHTML;
}

function fmtExp(value) {
    return value === null || value === undefined ? '—' : `${value > 0 ? '+' : ''}${Number(value).toFixed(3)}R`;
}

function fmtRate(value) {
    return value === null || value === undefined ? '—' : `${(Number(value) * 100).toFixed(1)}%`;
}

function fmtCi(low, high) {
    return low === null || low === undefined ? '—' : `${(Number(low) * 100).toFixed(1)}–${(Number(high) * 100).toFixed(1)}%`;
}

function fmtPct(value) {
    return value === null || value === undefined ? '—' : `${Number(value).toFixed(1)}%`;
}

function tone(value) {
    return value > 0 ? 'combo-pos' : value < 0 ? 'combo-neg' : '';
}

function flagClass(flag) {
    if (['Broad', 'Mostly Positive', 'Large', 'OK'].includes(flag)) return 'flag-badge-ok';
    if (['Moderate', 'Mixed', 'LOW_SAMPLE'].includes(flag)) return 'flag-badge-low';
    if (['Limited', 'Mostly Negative', 'Small', 'VERY_LOW_SAMPLE'].includes(flag)) return 'flag-badge-very-low';
    return 'flag-badge-neutral';
}

function flagBadge(label, flag) {
    return el('span', `flag-badge ${flagClass(flag)}`, label ? `${label}: ${flag}` : flag);
}

function card(title, main, mainClass, subLines) {
    const node = el('div', 'stability-card');
    const sub = el('div', 'stability-card-sub');
    subLines.forEach((line, index) => {
        if (index) sub.append(document.createElement('br'));
        sub.append(document.createTextNode(line));
    });
    node.append(el('div', 'stability-card-title', title), el('div', `stability-card-main ${mainClass || ''}`, main), sub);
    return node;
}

function contextItem(label, value) {
    const item = el('div', 'research-context-item');
    item.append(el('span', '', label), el('strong', '', value));
    return item;
}

function row(values) {
    const tr = el('tr');
    values.forEach((entry) => {
        const td = el('td', entry.className || '');
        if (entry.node) td.append(entry.node);
        else td.textContent = entry.text ?? entry;
        tr.append(td);
    });
    return tr;
}

function renderCards(ctx, summary) {
    const s = summary;
    const confStart = String(ctx.run.confirmation_start || '').slice(0, 4);
    const confEnd = String(ctx.run.confirmation_end || '').slice(0, 4);
    document.getElementById('stability-cards').replaceChildren(
        card('Annual Expectancy', fmtExp(s.median_yearly_expectancy), s.median_yearly_expectancy > 0 ? 'combo-pos' : 'combo-neg', [
            `Mean: ${fmtExp(s.mean_yearly_expectancy)}`,
            `Min: ${fmtExp(s.min_yearly_expectancy)} · Max: ${fmtExp(s.max_yearly_expectancy)}`,
            `Std Dev: ${s.std_yearly_expectancy != null ? `${Number(s.std_yearly_expectancy).toFixed(3)}R` : '—'}`,
        ]),
        card('Annual Sample & Win Rate', fmtRate(s.median_yearly_win_rate), '', [
            `${s.positive_expectancy_years} / ${s.years_with_decided_trades} positive years (${Number(s.positive_year_pct || 0).toFixed(0)}%)`,
            `Best: ${s.best_year || '—'} (${fmtExp(s.best_year_expectancy)}, N=${s.best_year_decided || 0})`,
            `Worst: ${s.worst_year || '—'} (${fmtExp(s.worst_year_expectancy)}, N=${s.worst_year_decided || 0})`,
        ]),
        card(`Confirmation Stability (${confStart}–${confEnd})`, fmtExp(s.confirmation_median_expectancy), s.confirmation_median_expectancy > 0 ? 'combo-pos' : 'combo-neg', [
            `${s.confirmation_positive_years} / ${s.confirmation_years_available} positive confirmation years (${Number(s.confirmation_positive_year_pct || 0).toFixed(0)}%)`,
            `Range: ${fmtExp(s.confirmation_min_expectancy)} to ${fmtExp(s.confirmation_max_expectancy)}`,
            '(Inspected historical out-of-sample period)',
        ]),
    );
}

function chartSvg(yearly) {
    if (!yearly.length) return '<div class="research-note">No annual data</div>';
    const width = 960;
    const height = 220;
    const padLeft = 55;
    const padRight = 30;
    const padTop = 25;
    const padBottom = 35;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;
    const values = [0.0];
    yearly.forEach((r) => {
        ['expectancy_r', 'parent_expectancy_r', 'baseline_expectancy_r'].forEach((key) => { if (r[key] != null) values.push(r[key]); });
    });
    const minY = Math.min(-0.25, Math.min(...values) - 0.08);
    const maxY = Math.max(0.40, Math.max(...values) + 0.12);
    const getY = (value) => padTop + (maxY - value) / (maxY - minY) * plotH;
    const getX = (index) => padLeft + (yearly.length > 1 ? index / (yearly.length - 1) : 0.5) * plotW;
    const path = (key) => {
        const points = yearly.map((r, index) => (r[key] != null ? `${getX(index).toFixed(1)},${getY(r[key]).toFixed(1)}` : null)).filter(Boolean);
        return points.length ? `M ${points.join(' L ')}` : '';
    };
    const step = (maxY - minY) > 1.2 ? 0.4 : 0.2;
    const ticks = [];
    for (let v = Math.ceil(minY / step) * step; v <= maxY; v += step) ticks.push(Number(v.toFixed(2)));
    const grid = ticks.map((v) => `<line x1="${padLeft}" y1="${getY(v).toFixed(1)}" x2="${width - padRight}" y2="${getY(v).toFixed(1)}" stroke="rgba(255,255,255,0.06)" stroke-width="1" /><text x="${padLeft - 8}" y="${(getY(v) + 3).toFixed(1)}" fill="rgba(255,255,255,0.4)" font-size="9" text-anchor="end" font-family="monospace">${v > 0 ? '+' : ''}${v.toFixed(1)}R</text>`).join('');
    const xTicks = yearly.map((r, index) => `<line x1="${getX(index).toFixed(1)}" y1="${padTop + plotH}" x2="${getX(index).toFixed(1)}" y2="${padTop + plotH + 5}" stroke="rgba(255,255,255,0.15)" stroke-width="1" /><text x="${getX(index).toFixed(1)}" y="${padTop + plotH + 18}" fill="${r.period_type === 'DISCOVERY' ? '#93c5fd' : '#fde047'}" font-size="10" text-anchor="middle" font-family="monospace">${Number(r.year)}</text>`).join('');
    const dots = yearly.map((r, index) => {
        if (r.expectancy_r == null) return '';
        const cx = getX(index).toFixed(1);
        const cy = getY(r.expectancy_r).toFixed(1);
        const tip = `${Number(r.year)} (${r.period_type === 'DISCOVERY' ? 'DISCOVERY' : 'CONFIRMATION'})\nExp: ${fmtExp(r.expectancy_r)}\nDecided: ${Number(r.decided)} trades\nWR: ${fmtRate(r.win_rate)}\nSample: ${escapeText(r.sample_flag)}`;
        return `<circle cx="${cx}" cy="${cy}" r="4.5" fill="${r.expectancy_r > 0 ? '#38bdf8' : '#f87171'}" stroke="#0f172a" stroke-width="1.5"><title>${tip}</title></circle><text x="${cx}" y="${cy - 8}" fill="rgba(255,255,255,0.75)" font-size="8.5" text-anchor="middle" font-family="monospace">${r.decided > 0 ? `N=${Number(r.decided)}` : '0'}</text>`;
    }).join('');
    const zeroY = getY(0).toFixed(1);
    const base = path('baseline_expectancy_r');
    const parent = path('parent_expectancy_r');
    const candidate = path('expectancy_r');
    return `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Year-by-year expectancy" style="width: 100%; height: auto; display: block; overflow: visible;">${grid}<line x1="${padLeft}" y1="${zeroY}" x2="${width - padRight}" y2="${zeroY}" stroke="#e2e8f0" stroke-width="1.5" stroke-dasharray="4 3" opacity="0.6" /><text x="${width - padRight + 5}" y="${Number(zeroY) + 3}" fill="#e2e8f0" font-size="9" font-family="monospace">0.0R</text>${base ? `<path d="${base}" fill="none" stroke="#64748b" stroke-width="1.5" stroke-dasharray="2 2" opacity="0.75" />` : ''}${parent ? `<path d="${parent}" fill="none" stroke="#f59e0b" stroke-width="1.8" stroke-dasharray="4 4" opacity="0.85" />` : ''}${candidate ? `<path d="${candidate}" fill="none" stroke="#38bdf8" stroke-width="2.5" />` : ''}${dots}${xTicks}</svg>`;
}

function legendItem(className, label) {
    const item = el('span', 'legend-item');
    item.append(el('span', `legend-dot ${className}`), document.createTextNode(` ${label}`));
    return item;
}

function renderTables(yearly, rolling) {
    document.getElementById('stability-annual-body').replaceChildren(...yearly.map((r) => {
        const period = el('span', `period-badge ${r.period_type === 'DISCOVERY' ? 'period-discovery' : 'period-confirmation'}`, r.period_type);
        return row([
            { node: el('strong', '', String(r.year)) },
            { node: period },
            String(r.total), String(r.decided), fmtRate(r.win_rate),
            { text: fmtCi(r.wilson_low, r.wilson_high), className: 'combo-ci' },
            { text: fmtExp(r.expectancy_r), className: tone(r.expectancy_r) },
            fmtPct(r.coverage_pct_of_year),
            { node: flagBadge('', r.sample_flag) },
            fmtExp(r.baseline_expectancy_r),
            { text: fmtExp(r.delta_vs_year_baseline_expectancy), className: tone(r.delta_vs_year_baseline_expectancy) },
            fmtExp(r.parent_expectancy_r),
            { text: fmtExp(r.child_expectancy_r), className: tone(r.child_expectancy_r) },
            { text: fmtExp(r.delta_expectancy_r), className: tone(r.delta_expectancy_r) },
            fmtPct(r.retained_of_parent_pct),
        ]);
    }));
    document.getElementById('stability-rolling-body').replaceChildren(...rolling.map((r) => row([
        { node: el('strong', '', r.label) },
        { node: el('span', 'candidate-window-type', String(r.window_type)) },
        String(r.decided), fmtRate(r.win_rate),
        { text: fmtCi(r.wilson_low, r.wilson_high), className: 'combo-ci' },
        { text: fmtExp(r.expectancy_r), className: tone(r.expectancy_r) },
        fmtPct(r.coverage_pct_of_window),
        { node: flagBadge('', r.sample_flag) },
        fmtExp(r.baseline_expectancy_r),
        { text: fmtExp(r.delta_vs_window_baseline_expectancy), className: tone(r.delta_vs_window_baseline_expectancy) },
        fmtExp(r.parent_expectancy_r),
        { text: fmtExp(r.delta_expectancy_r), className: tone(r.delta_expectancy_r) },
        fmtPct(r.retained_of_parent_pct),
    ])));
    document.getElementById('stability-tab-annual').textContent = `Annual Decomposition (${yearly.length} years)`;
    document.getElementById('stability-tab-rolling').textContent = `Rolling Windows & Eras (${rolling.length} slices)`;
}

function applyView() {
    ['annual', 'rolling'].forEach((view) => {
        const active = view === state.view;
        const button = document.getElementById(`stability-tab-${view}`);
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
        document.getElementById(`stability-panel-${view}`).hidden = !active;
    });
}

function render(ctx, audit, details) {
    const s = details.summary || {};
    const yearly = details.yearly || [];
    const rolling = details.rolling || [];
    document.getElementById('stability-semantics').replaceChildren(el('span', '', 'Showing'), ...lensBadges({ direction: 'original', breakEven: null }));
    document.getElementById('stability-scope-text').textContent = `Stored ${audit.scope} audit of run ${ctx.runId}. Evaluates the frozen rule across calendar years, rolling windows and coarse eras.`;
    document.getElementById('stability-audit').replaceChildren(
        contextItem('Audit ID', audit.stability_run_id),
        contextItem('Scope', `${audit.scope} candidates`),
        contextItem('Candidates audited', formatNumber(audit.candidate_count)),
        contextItem('Created', audit.created_at ? new Date(audit.created_at).toLocaleString() : '—'),
        contextItem('Outcomes', 'Original direction · unmanaged'),
    );
    document.getElementById('stability-flags').replaceChildren(
        flagBadge('Coverage', s.temporal_coverage_flag),
        flagBadge('Annual', s.annual_sign_flag),
        flagBadge('Confirmation', s.confirmation_sign_flag),
        flagBadge('Sample', s.sample_flag),
    );
    const warning = document.getElementById('stability-warning');
    warning.replaceChildren(
        el('strong', '', 'Multiple Testing & Confirmation Diagnostic Notice: '),
        document.createTextNode(`The original research evaluated ${formatNumber(ctx.run.candidates_evaluated)} candidate rules. Discovery expectancy is selection-biased, and confirmation history has already been inspected across many candidates. Temporal stability metrics are diagnostic evidence; none of these statistics alone prove a persistent edge.`),
    );
    renderCards(ctx, s);
    document.getElementById('stability-chart').innerHTML = chartSvg(yearly);
    const legend = [legendItem('legend-cand', 'Candidate Rule')];
    if (s.has_parent) legend.push(legendItem('legend-parent', 'Parent Rule'));
    legend.push(legendItem('legend-baseline', 'Baseline'));
    document.getElementById('stability-legend').replaceChildren(...legend);
    renderTables(yearly, rolling);
    applyView();
    clearState(stateBox);
    content.hidden = false;
}

async function load(ctx) {
    content.hidden = true;
    renderState(stateBox, 'loading', 'Loading stored stability audits…');
    const runHref = `/research/runs/${encodeURIComponent(ctx.runId)}#research-stability`;
    try {
        const [runs, status] = await Promise.all([
            fetchJson('/api/research/stability/runs'),
            fetchJson('/api/research/stability/status').catch(() => null),
        ]);
        const audits = (runs || []).filter((audit) => audit.source_run_id === ctx.runId);
        const running = status && status.source_run_id === ctx.runId && !TERMINAL.has(String(status.status).toUpperCase());
        const runningNote = running ? ` An audit for this run is currently running (${status.status}).` : '';
        if (!audits.length) {
            renderState(stateBox, 'no-data', 'No stability audit available for this candidate/run.', `Stability audits are launched from the run page and are never started from the candidate workspace.${runningNote}`, { label: 'Go to Run Stability', href: runHref });
            return;
        }
        for (const audit of audits) {
            try {
                const details = await fetchJson(`/api/research/stability/runs/${encodeURIComponent(audit.stability_run_id)}/candidate/${encodeURIComponent(ctx.candidateId)}`);
                render(ctx, audit, details);
                return;
            } catch (error) {
                if (!(error instanceof ApiError) || error.response?.status !== 404) throw error;
            }
        }
        const scopes = audits.map((audit) => `${audit.stability_run_id} (${audit.scope})`).join(', ');
        renderState(stateBox, 'no-data', 'No stability audit available for this candidate/run.', `The stored audit(s) for this run do not include this candidate: ${scopes}.${runningNote}`, { label: 'Go to Run Stability', href: runHref });
    } catch (error) {
        renderState(stateBox, 'error', 'Stability results could not be loaded', error.message);
    }
}

document.querySelectorAll('.stability-tab-btn[data-view]').forEach((button) => button.addEventListener('click', () => {
    state.view = button.dataset.view;
    writeQuery({ view: state.view === 'annual' ? null : state.view });
    applyView();
}));
applyView();

startCandidateWorkspace({
    onLoading() {
        renderState(stateBox, 'loading', 'Loading candidate context…');
    },
    onContext(ctx) {
        load(ctx);
    },
    onContextError(ctx, failure) {
        const box = el('div');
        renderState(box, failure.kind, failure.title, failure.message, failure.action);
        root.replaceChildren(box);
    },
});
