import { readQuery, writeQuery } from '../../core/url.js';
import {
    clearState, el, explorerHref, fetchJson, formatDirectPercent, formatNumber, formatPercent,
    formatR, lensBadges, parsePeriod, periodLabel, renderRule, renderState, signedClass,
    setupsHref, startCandidateWorkspace,
} from './shared.js';

const root = document.getElementById('candidate-population');
const stateBox = document.getElementById('population-state');
const results = document.getElementById('population-results');
const periodButtons = [...document.querySelectorAll('#population-period button')];
const state = {
    period: parsePeriod(readQuery().period, 'confirmation'),
    direction: null,
    version: 0,
    controller: null,
    ctx: null,
    data: null,
};

function cell(content, className = '', title = '') {
    const node = el('td', className);
    if (content instanceof Node) node.append(content);
    else node.textContent = content ?? '—';
    if (title) node.title = title;
    return node;
}

function signedPp(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return `${Number(value) > 0 ? '+' : ''}${Number(value).toFixed(2)}pp`;
}

function ci(stats) {
    const interval = stats?.win_rate_ci_95;
    return interval && interval.low != null && interval.high != null ? `${Number(interval.low).toFixed(2)}%–${Number(interval.high).toFixed(2)}%` : '—';
}

function periodText(filters) {
    const filter = (filters || [])[0];
    if (!filter) return 'All stored history';
    if (filter.operator === 'between') return `Session date ${filter.value[0]} → ${filter.value[1]}`;
    return `Session date ${filter.operator} ${filter.value}`;
}

function updatePeriodButtons() {
    periodButtons.forEach((button) => {
        const active = button.dataset.period === state.period;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
}

function renderUntestedNotice(ctx) {
    const notice = document.getElementById('population-untested-notice');
    const show = ctx.candidate && !ctx.candidate.confirmation_evaluated && state.period !== 'discovery';
    notice.hidden = !show;
    if (show) {
        notice.replaceChildren(
            el('strong', '', 'Not confirmation-tested at search time'),
            el('p', '', 'This candidate was not selected for confirmation. Confirmation-period statistics shown here are post-hoc diagnostics, not part of the frozen selection.'),
        );
    }
}

function renderFilters(ctx, data) {
    const container = document.getElementById('population-filters');
    const rule = el('span');
    renderRule(rule, ctx.candidate.filter_description);
    container.replaceChildren(rule, el('span', 'research-rule-and', ' AND '), el('span', '', periodText(data?.period_filters)));
}

function renderLinks(ctx, data) {
    const population = {
        targetR: data.target_r,
        filters: data.filters,
        direction: data.direction_mode,
        sourceCandidate: data.candidate_id || ctx.candidateId,
        sourceRun: data.run_id || ctx.runId,
        period: data.period,
        sourceBreakEven: ctx.lens.breakEven,
        unmanagedWarning: Boolean(ctx.lens.breakEven),
    };
    const browseLink = document.getElementById('population-browse');
    const explorerLink = document.getElementById('population-explorer');
    if (browseLink) {
        browseLink.href = setupsHref(population);
        browseLink.removeAttribute('aria-disabled');
        browseLink.removeAttribute('tabindex');
        browseLink.style.pointerEvents = '';
        browseLink.style.opacity = '';
    }
    if (explorerLink) {
        explorerLink.href = explorerHref(population);
        explorerLink.removeAttribute('aria-disabled');
        explorerLink.removeAttribute('tabindex');
        explorerLink.style.pointerEvents = '';
        explorerLink.style.opacity = '';
    }
}

function render(ctx, data) {
    state.data = data;
    clearState(stateBox);
    renderFilters(ctx, data);
    renderLinks(ctx, data);
    document.getElementById('population-semantics').replaceChildren(
        el('span', '', 'Showing'),
        ...lensBadges({ direction: data.direction_mode, breakEven: data.break_even_trigger_r }),
    );
    document.getElementById('population-period-badge').textContent = `${periodLabel(data.period)} · ${periodText(data.period_filters)}`;
    const warning = document.getElementById('population-features-warning');
    warning.textContent = data.features_warning || '';
    warning.hidden = !data.features_warning;

    if (!data.available || !data.matched || !data.baseline) {
        results.hidden = true;
        renderState(stateBox, 'no-data', 'No stored outcomes for this population', data.message || 'The slice returned no stored replay rows.');
        return;
    }
    const m = data.matched;
    const b = data.baseline;
    const comparison = data.comparison || {};
    const count = (key) => [formatNumber(m[key]), formatNumber(b[key])];
    const rows = [
        ['Matched setups', [formatNumber(m.total), formatNumber(b.total)], ''],
        ['Decided trades', [`${formatNumber(m.decided)} (${formatDirectPercent(m.decided_pct)})`, `${formatNumber(b.decided)} (${formatDirectPercent(b.decided_pct)})`], ''],
        ['Wins', count('wins'), ''],
        ['Losses', count('losses'), ''],
        ['Ambiguous', count('ambiguous'), ''],
        ['No exit', count('no_exit'), ''],
        ['Invalid at entry', count('invalid_at_entry'), ''],
        ['No data', count('no_data'), ''],
        ['Win rate', [formatPercent(m.win_rate, 2), formatPercent(b.win_rate, 2)], signedPp(comparison.win_rate_delta_pp), comparison.win_rate_delta_pp],
        ['Wilson 95% CI', [ci(m), ci(b)], ''],
        ['Net R', [formatR(m.net_r, 2), formatR(b.net_r, 2)], ''],
        ['Expectancy', [formatR(m.expectancy_r), formatR(b.expectancy_r)], formatR(comparison.expectancy_delta_r), comparison.expectancy_delta_r, true],
        ['Retained % of period', [formatDirectPercent(comparison.retained_pct, 2), '100.00%'], ''],
    ];
    document.getElementById('population-body').replaceChildren(...rows.map(([label, values, diff, raw, strong]) => {
        const tr = el('tr', strong ? 'candidate-row-strong' : '');
        tr.append(cell(label), ...values.map((value) => cell(value)), cell(diff || '', signedClass(raw)));
        return tr;
    }));
    document.getElementById('population-title').textContent = `${periodLabel(data.period)} population vs baseline`;
    document.getElementById('population-subtitle').textContent = `Stored +${Number(data.target_r).toFixed(2)}R replay outcomes (target locked to the run); no replay is run. Baseline = every stored setup in the same period.`;
    results.hidden = false;
}

async function load(ctx) {
    const version = ++state.version;
    state.controller?.abort();
    const controller = new AbortController();
    state.controller = controller;
    state.direction = ctx.displayed.direction;
    results.hidden = true;

    const browseLink = document.getElementById('population-browse');
    const explorerLink = document.getElementById('population-explorer');
    if (browseLink) {
        browseLink.removeAttribute('href');
        browseLink.setAttribute('aria-disabled', 'true');
        browseLink.tabIndex = -1;
        browseLink.style.pointerEvents = 'none';
        browseLink.style.opacity = '0.6';
    }
    if (explorerLink) {
        explorerLink.removeAttribute('href');
        explorerLink.setAttribute('aria-disabled', 'true');
        explorerLink.tabIndex = -1;
        explorerLink.style.pointerEvents = 'none';
        explorerLink.style.opacity = '0.6';
    }

    renderState(stateBox, 'loading', `Slicing the ${periodLabel(state.period).toLowerCase()} population…`, `Direction: ${state.direction === 'reverse' ? 'Reverse' : 'Original'} · unmanaged outcomes`);
    const params = new URLSearchParams({ period: state.period, direction_mode: state.direction });
    try {
        const data = await fetchJson(ctx.candidateApi(`/population?${params}`), { signal: controller.signal });
        if (version !== state.version || controller.signal.aborted) return;
        render(ctx, data);
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.version) return;
        results.hidden = true;
        renderState(stateBox, 'error', 'The population slice could not be loaded', error.message);
    }
}

function setPeriod(period) {
    if (period === state.period) return;
    state.period = period;
    writeQuery({ period });
    updatePeriodButtons();
    if (state.ctx?.candidate) {
        renderUntestedNotice(state.ctx);
        load(state.ctx);
    }
}

periodButtons.forEach((button) => button.addEventListener('click', () => setPeriod(button.dataset.period)));
updatePeriodButtons();

startCandidateWorkspace({
    onLoading() {
        renderState(stateBox, 'loading', 'Loading candidate context…');
    },
    onContext(ctx) {
        state.ctx = ctx;
        writeQuery({ period: state.period });
        renderFilters(ctx, null);
        renderUntestedNotice(ctx);
    },
    onLens(ctx) {
        // Break-even does not change the slice (unsupported and announced by the lens notice).
        if (state.direction !== ctx.displayed.direction) load(ctx);
        else if (state.data) renderLinks(ctx, state.data);
    },
    onContextError(ctx, failure) {
        const box = el('div');
        renderState(box, failure.kind, failure.title, failure.message, failure.action);
        root.replaceChildren(box);
    },
});
