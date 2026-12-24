import { parseDashboardContext } from '../core/context.js';
import { buildExplorerHref } from '../core/population.js';
import {
    clearManagedResults, isManagedResultsMissing, showManagedResultsUnavailable,
} from '../core/managed-results.js';
import { writeQuery } from '../core/url.js';
import {
    breakEvenOptions, candidateWorkspaceHref, fetchJson, formatDirectPercent, formatDuration,
    formatNumber, formatPercent, formatR, metric, setStatus,
} from './research-common.js';

const page = document.querySelector('[data-research-page="run"]');
const runId = page.dataset.runId;
const context = parseDashboardContext();
const status = document.getElementById('research-run-status');
const managedState = document.getElementById('research-managed-state');
const tbody = document.getElementById('research-candidate-body');
const PAGE_SIZE = 100;
const MATCH_MODES = ['contains', 'exact'];
const PICKER_LIMIT = 10;

function readFilterParams(search = window.location.search) {
    const params = new URLSearchParams(search);
    const ids = [...params.getAll('predicate'), ...params.getAll('predicate_ids')]
        .flatMap((value) => value.split(','))
        .map((value) => value.trim())
        .filter(Boolean);
    const count = Number(params.get('condition_count'));
    return {
        predicates: [...new Set(ids)],
        conditionCount: Number.isInteger(count) && count >= 1 ? count : null,
        match: MATCH_MODES.includes(params.get('predicate_match')) ? params.get('predicate_match') : 'contains',
    };
}

const initialFilters = readFilterParams();
const state = {
    run: null,
    q: context.q || '',
    view: ['confirmation', 'pareto', 'eligible'].includes(context.view) ? context.view : 'confirmation',
    direction: context.direction === 'reverse' ? 'reverse' : 'original',
    breakEven: context.break_even || null,
    sort: context.sort || 'discovery_expectancy_r',
    order: context.order === 'asc' ? 'asc' : 'desc',
    offset: Math.max(0, Number(context.offset) || 0),
    conditionCount: initialFilters.conditionCount,
    predicates: initialFilters.predicates,
    match: initialFilters.match,
    conflict: null,
    notice: '',
    picker: { open: false, active: -1, options: [] },
    requestVersion: 0,
    controller: null,
    stabilityTimer: null,
    searchDebounceTimer: null,
};

function td(value, className = '', title = '') {
    const cell = document.createElement('td');
    cell.textContent = value ?? '—';
    if (className) cell.className = className;
    if (title) cell.title = title;
    return cell;
}

function signedClass(value) {
    return Number(value) > 0 ? 'research-value-positive' : Number(value) < 0 ? 'research-value-negative' : '';
}

function periodCells(row, period, withWilson) {
    const get = (key) => row[`${period}_${key}`];
    if (get('total') === null || get('total') === undefined) {
        return Array.from({ length: withWilson ? 6 : 5 }, () => td('—', '', 'Not evaluated on confirmation'));
    }
    const decidedTitle = `${formatNumber(get('total'))} setups · ${formatNumber(get('wins'))} W / ${formatNumber(get('losses'))} L · ${formatNumber(get('ambiguous'))} ambiguous`;
    const cells = [
        td(formatNumber(get('decided')), '', decidedTitle),
        td(formatPercent(get('win_rate')), '', get('win_rate_delta_pp') == null ? '' : `${formatDirectPercent(get('win_rate_delta_pp'), 2)} vs baseline`),
        td(`${formatPercent(get('wilson_low'))}–${formatPercent(get('wilson_high'))}`),
    ];
    if (withWilson) cells.push(td(formatPercent(get('wilson_low'))));
    cells.push(
        td(formatR(get('expectancy_r')), signedClass(get('expectancy_r')), `Net ${formatR(get('net_r'), 2)} · ${formatR(get('expectancy_delta_r'))} vs baseline`),
        td(formatDirectPercent(get('retained_pct'))),
    );
    return cells;
}

function baselineRow(run, data) {
    const row = document.createElement('tr');
    row.className = 'combo-baseline-row';
    const asPeriod = (period, values) => Object.fromEntries(Object.entries(values || {}).map(([key, value]) => [`${period}_${key}`, value]));
    const baseline = {
        ...asPeriod('discovery', data.discovery_baseline || run.discovery_baseline),
        ...asPeriod('confirmation', data.confirmation_baseline || run.confirmation_baseline),
    };
    row.append(td('Baseline: all setups in the period', 'research-rule'), td(''), ...periodCells(baseline, 'discovery', true), ...periodCells(baseline, 'confirmation', false), td(''), td(''), td(''), td(''));
    return row;
}

function ruleCell(candidate) {
    const cell = document.createElement('td');
    cell.className = 'research-rule';
    const main = document.createElement('div');
    main.className = 'research-rule-main';
    String(candidate.filter_description || '').split(' AND ').forEach((part, index) => {
        if (index) main.append(document.createTextNode(' AND '));
        const predicate = document.createElement('span');
        predicate.textContent = part.trim();
        main.appendChild(predicate);
    });
    const meta = document.createElement('div');
    meta.className = 'research-rule-meta';
    const lens = `${state.direction === 'reverse' ? ' · reversed' : ''}${state.breakEven ? ` · BE +${state.breakEven}R` : ''}`;
    const parent = candidate.parent_candidate_id ? ` · parent ${candidate.parent_candidate_id}` : '';
    const idLink = document.createElement('a');
    idLink.className = 'research-candidate-id';
    idLink.href = workspaceHref(candidate, 'summary');
    idLink.textContent = candidate.candidate_id;
    meta.append(idLink, document.createTextNode(` · filter ${candidate.filter_id}${parent}${lens}`));

    // Render search status badges if search active or relevant
    const badgesWrap = document.createElement('div');
    badgesWrap.className = 'candidate-badges-wrap';
    badgesWrap.style.marginTop = '4px';
    badgesWrap.style.display = 'flex';
    badgesWrap.style.gap = '4px';
    badgesWrap.style.flexWrap = 'wrap';

    if (candidate.is_pareto) {
        const b = document.createElement('span');
        b.className = 'badge badge-sm badge-pareto';
        b.style.fontSize = '10px';
        b.style.padding = '1px 5px';
        b.style.borderRadius = '3px';
        b.style.background = 'rgba(100, 200, 100, 0.15)';
        b.style.color = 'var(--text-accent, #4ade80)';
        b.textContent = '◆ Pareto';
        badgesWrap.appendChild(b);
    }
    const confBadge = document.createElement('span');
    confBadge.style.fontSize = '10px';
    confBadge.style.padding = '1px 5px';
    confBadge.style.borderRadius = '3px';
    if (candidate.confirmation_evaluated) {
        confBadge.style.background = 'rgba(99, 102, 241, 0.15)';
        confBadge.style.color = '#818cf8';
        confBadge.textContent = 'Confirmed';
    } else {
        confBadge.style.background = 'rgba(150, 150, 150, 0.15)';
        confBadge.style.color = '#9ca3af';
        confBadge.textContent = 'Untested';
    }
    badgesWrap.appendChild(confBadge);

    if (!candidate.eligible) {
        const exclBadge = document.createElement('span');
        exclBadge.style.fontSize = '10px';
        exclBadge.style.padding = '1px 5px';
        exclBadge.style.borderRadius = '3px';
        exclBadge.style.background = 'rgba(239, 68, 68, 0.15)';
        exclBadge.style.color = '#f87171';
        exclBadge.textContent = 'Excluded';
        badgesWrap.appendChild(exclBadge);
    }
    meta.appendChild(badgesWrap);

    cell.title = [
        `Predicates: ${candidate.predicate_ids}`,
        candidate.selection_reasons ? `Selection: ${candidate.selection_reasons.replaceAll(',', ', ')}` : 'Not selected for confirmation',
        candidate.parent_filter_description ? `Parent: ${candidate.parent_filter_description}` : '',
        `Ranks: expectancy #${candidate.rank_expectancy}, Wilson #${candidate.rank_wilson_low}, win rate #${candidate.rank_win_rate}, decided #${candidate.rank_decided}`,
    ].filter(Boolean).join('\n');
    cell.append(main, meta);
    return cell;
}

function explorerHref(candidate) {
    return buildExplorerHref({
        target: Number(state.run.target_r),
        filters: candidate.filters || [],
        direction_mode: state.direction,
        source_candidate: candidate.candidate_id,
        source_run: runId,
        source_break_even: state.breakEven,
        unmanaged_warning: Boolean(state.breakEven),
    });
}

function workspaceHref(candidate, tab) {
    return candidateWorkspaceHref(runId, candidate.candidate_id, tab, { direction: state.direction, breakEven: state.breakEven });
}

function actionsCell(candidate) {
    const cell = document.createElement('td');
    cell.className = 'research-actions-cell';
    const links = [
        ['Open Candidate', workspaceHref(candidate, 'summary'), 'btn btn-primary btn-sm', 'Open the Candidate Workspace'],
        ['Stability', workspaceHref(candidate, 'stability'), 'btn btn-secondary btn-sm', 'Candidate Workspace › Stability'],
        ['Paths', workspaceHref(candidate, 'paths'), 'btn btn-secondary btn-sm', 'Candidate Workspace › Paths'],
        ['Execution', workspaceHref(candidate, 'execution'), 'btn btn-secondary btn-sm', 'Candidate Workspace › Execution'],
        ['Explorer', explorerHref(candidate), 'btn btn-secondary btn-sm',
            state.breakEven
                ? 'Editable copy of the rule in Results Explorer; Explorer uses unmanaged outcomes'
                : 'Editable copy of the rule in Results Explorer'],
    ];
    links.forEach(([label, href, className, title]) => {
        const link = document.createElement('a');
        link.className = className;
        link.textContent = label;
        link.href = href;
        link.title = title;
        if (label === 'Open Candidate') link.dataset.openCandidate = candidate.candidate_id;
        cell.appendChild(link);
    });
    return cell;
}

function candidateRow(candidate) {
    const row = document.createElement('tr');
    row.dataset.candidateId = candidate.candidate_id;
    const delta = candidate.confirmation_minus_discovery_expectancy_r;
    row.append(
        ruleCell(candidate),
        td(String(candidate.depth)),
        ...periodCells(candidate, 'discovery', true),
        ...periodCells(candidate, 'confirmation', false),
        td(formatR(delta), signedClass(delta)),
        td(candidate.is_pareto ? '◆' : '', '', candidate.is_pareto ? 'Original-direction discovery Pareto frontier' : ''),
        td(candidate.selection_reasons ? candidate.selection_reasons.replaceAll(',', ', ') : '—'),
        actionsCell(candidate),
    );
    return row;
}

function searchActive() {
    return Boolean(state.q.trim() || state.predicates.length || state.conditionCount);
}

function filtersActive() {
    return searchActive() || state.match !== 'contains';
}

function predicateById(id) {
    return (state.run?.predicates || []).find((predicate) => predicate.predicate_id === id);
}

function plural(count, word) {
    return `${formatNumber(count)} ${word}${count === 1 ? '' : 's'}`;
}

// Active-search summary: what is being asked, then how many candidates answer it.
function renderSearchSummary(total) {
    const summary = document.getElementById('research-search-summary');
    const countEl = document.getElementById('research-candidate-count');
    const active = searchActive();
    summary.hidden = !active;
    countEl.hidden = active;
    if (!active) { summary.replaceChildren(); return; }
    const parts = [];
    if (state.predicates.length) parts.push(state.predicates.map((id) => predicateById(id)?.label || id).join(' AND '));
    if (state.predicates.length && state.match === 'exact') parts.push('Exact conjunction');
    const count = effectiveCount();
    if (count) parts.push(`Exactly ${plural(count, 'condition')}`);
    if (state.q.trim()) parts.push(`text “${state.q.trim()}”`);
    const lead = document.createElement('span');
    lead.textContent = `${parts.join(' · ')} — `;
    const result = document.createElement('strong');
    result.textContent = plural(total, 'candidate');
    summary.replaceChildren(lead, result, document.createTextNode(' in this run'));
}

function renderCandidates(data) {
    const countEl = document.getElementById('research-candidate-count');
    renderSearchSummary(Number(data.matching || 0));
    if (searchActive()) {
        countEl.textContent = data.matching > data.rows.length
            ? `Search: showing ${formatNumber(data.rows.length)} of ${formatNumber(data.matching)} matches`
            : `${formatNumber(data.matching)} matching candidate${data.matching === 1 ? '' : 's'}`;
    } else {
        countEl.textContent = data.matching > data.rows.length
            ? `Showing ${formatNumber(data.rows.length)} of ${formatNumber(data.matching)}`
            : `${formatNumber(data.matching)} candidates`;
    }

    // Exact match banner
    const banner = document.getElementById('research-exact-match-banner');
    if (banner) {
        const trimmedQ = state.q.trim().toLowerCase();
        const exactMatch = trimmedQ && (data.rows || []).find((c) => c.candidate_id.toLowerCase() === trimmedQ);
        if (exactMatch) {
            banner.hidden = false;
            banner.style.padding = '8px 12px';
            banner.style.marginBottom = '12px';
            banner.style.background = 'rgba(59, 130, 246, 0.1)';
            banner.style.border = '1px solid rgba(59, 130, 246, 0.3)';
            banner.style.borderRadius = '4px';
            banner.style.display = 'flex';
            banner.style.alignItems = 'center';
            banner.style.justifyContent = 'space-between';
            const info = document.createElement('div');
            const heading = document.createElement('strong');
            heading.textContent = 'Exact candidate match: ';
            const code = document.createElement('span');
            code.className = 'font-mono';
            code.textContent = exactMatch.candidate_id;
            info.append(heading, code, ` (${exactMatch.filter_description})`);
            banner.replaceChildren(info);
            const openBtn = document.createElement('a');
            openBtn.className = 'btn btn-primary btn-sm';
            openBtn.textContent = 'Open Candidate';
            openBtn.href = workspaceHref(exactMatch, 'summary');
            banner.appendChild(openBtn);
        } else {
            banner.hidden = true;
            banner.replaceChildren();
        }
    }

    const rows = searchActive() ? (data.rows || []).map(candidateRow) : [baselineRow(state.run, data), ...(data.rows || []).map(candidateRow)];
    if (!data.rows?.length) {
        const empty = document.createElement('tr');
        const emptyMessage = state.conflict
            ? state.conflict
            : searchActive()
                ? 'No candidates in this run match the active search.'
                : 'No candidates in this view.';
        const cell = td(emptyMessage);
        cell.colSpan = 17;
        cell.style.textAlign = 'center';
        cell.style.padding = '24px';
        empty.appendChild(cell);
        rows.push(empty);
    }
    tbody.replaceChildren(...rows);
    document.querySelectorAll('#research-candidate-table th[data-sort]').forEach((header) => {
        header.classList.toggle('combo-sorted', header.dataset.sort === state.sort);
        header.dataset.dir = header.dataset.sort === state.sort ? state.order : '';
    });
    const previous = document.getElementById('research-candidate-previous');
    const next = document.getElementById('research-candidate-next');
    const pageLabel = document.getElementById('research-candidate-page-label');
    const total = Number(data.matching || 0);
    const shown = Number(data.rows?.length || 0);
    const start = total ? state.offset + 1 : 0;
    const end = Math.min(state.offset + shown, total);
    previous.disabled = state.offset <= 0;
    next.disabled = state.offset + shown >= total;
    pageLabel.textContent = `${formatNumber(start)}–${formatNumber(end)} of ${formatNumber(total)}`;
}

function syncUrl({ replace = true } = {}) {
    writeQuery({
        run_id: runId,
        q: state.q || null,
        condition_count: state.conditionCount || null,
        predicate: state.predicates,
        predicate_ids: null,
        predicate_match: state.predicates.length && state.match !== 'contains' ? state.match : null,
        view: state.view,
        direction: state.direction,
        break_even: state.breakEven || null,
        sort: state.sort,
        order: state.order,
        offset: state.offset || null,
    }, { replace });
}

// Exact conjunction fixes the condition count, so the count is derived rather than stored.
function effectiveCount() {
    return state.match === 'exact' && state.predicates.length ? state.predicates.length : state.conditionCount;
}

function maxConditions() {
    return Math.max(1, Number(state.run?.max_depth) || 3);
}

// Reconcile filter state with the run's registry and with itself.
function normalizeFilters() {
    if (state.run) {
        const known = new Set((state.run.predicates || []).map((predicate) => predicate.predicate_id));
        state.predicates = [...new Set(state.predicates)].filter((id) => known.has(id)).slice(0, maxConditions());
        if (state.conditionCount && state.conditionCount > maxConditions()) state.conditionCount = null;
    }
    if (state.match === 'exact' && state.predicates.length) state.conditionCount = null;
    const count = effectiveCount();
    state.conflict = state.match === 'contains' && count && state.predicates.length > count
        ? `No candidate can have ${plural(count, 'total condition')} while requiring ${state.predicates.length} different predicates.`
        : null;
}

function renderStructuredControls() {
    const count = document.getElementById('research-condition-count');
    const derived = state.match === 'exact' && state.predicates.length > 0;
    count.value = String(effectiveCount() || '');
    count.disabled = derived;
    count.title = derived ? 'Fixed by the exact conjunction: one condition per selected predicate' : '';
    [...count.options].forEach((option) => {
        // A contains-search cannot be narrower than the conditions it requires.
        option.disabled = Boolean(option.value) && state.match === 'contains' && Number(option.value) < state.predicates.length;
    });
    const match = document.getElementById('research-predicate-match');
    match.value = state.match;
    match.disabled = !state.predicates.length;
    match.title = state.predicates.length ? '' : 'Select at least one rule condition to choose how it must match';

    const input = document.getElementById('research-condition-input');
    const full = state.predicates.length >= maxConditions();
    input.disabled = full;
    input.placeholder = full ? `Up to ${maxConditions()} conditions` : 'Search/add condition...';

    const chips = document.getElementById('research-condition-chips');
    chips.hidden = !state.predicates.length;
    chips.replaceChildren(...state.predicates.map((id) => {
        const predicate = predicateById(id);
        const label = predicate?.label || id;
        const chip = document.createElement('span');
        chip.className = 'research-chip';
        chip.dataset.predicateId = id;
        const text = document.createElement('span');
        text.textContent = label;
        const small = document.createElement('small');
        small.textContent = id;
        const remove = document.createElement('button');
        remove.type = 'button';
        remove.textContent = '×';
        remove.setAttribute('aria-label', `Remove condition ${label}`);
        remove.addEventListener('click', () => {
            state.predicates = state.predicates.filter((value) => value !== id);
            commitFilters();
        });
        chip.append(text, small, remove);
        return chip;
    }));

    const conflict = document.getElementById('research-search-conflict');
    conflict.hidden = !state.conflict;
    conflict.textContent = state.conflict || '';
    document.getElementById('research-clear-search').hidden = !filtersActive();
}

// A discrete filter change: new history entry (Back/Forward walks filter states), then load.
function commitFilters() {
    state.offset = 0;
    normalizeFilters();
    renderStructuredControls();
    syncUrl({ replace: false });
    loadCandidates();
}

async function loadCandidates() {
    const version = ++state.requestVersion;
    state.controller?.abort();
    const controller = new AbortController();
    state.controller = controller;
    syncUrl();
    if (state.conflict) {
        // Unsatisfiable filters: answer immediately; the version bump above already invalidates any in-flight request.
        state.controller = null;
        renderCandidates({ matching: 0, rows: [] });
        clearManagedResults(managedState);
        setStatus(status, state.conflict, 'error');
        return;
    }
    setStatus(status, searchActive() ? 'Searching candidates…' : 'Loading candidate metrics…', 'loading');
    const params = new URLSearchParams({
        view: state.view,
        direction_mode: state.direction,
        sort: state.sort,
        order: state.order,
        limit: String(PAGE_SIZE),
        offset: String(state.offset),
    });
    if (state.q) params.set('q', state.q);
    if (state.conditionCount && !(state.match === 'exact' && state.predicates.length)) params.set('condition_count', String(state.conditionCount));
    state.predicates.forEach((id) => params.append('predicate', id));
    if (state.predicates.length) params.set('predicate_match', state.match);
    if (state.breakEven) params.set('break_even_trigger_r', state.breakEven);
    try {
        const data = await fetchJson(`/api/research/combinations/runs/${encodeURIComponent(runId)}/candidates?${params}`, { signal: controller.signal });
        if (version !== state.requestVersion || controller.signal.aborted) return;
        clearManagedResults(managedState);
        renderCandidates(data);
        syncUrl();
        const lens = `${state.direction}${state.breakEven ? ` · BE +${state.breakEven}R` : ''}`;
        const notice = state.notice ? ` · ${state.notice}` : '';
        state.notice = '';
        setStatus(status, searchActive()
            ? `${plural(Number(data.matching || 0), 'matching candidate')} across the run · ${lens}${notice}`
            : `${formatNumber(data.matching)} ${state.view} candidates · ${lens}${notice}`, 'success');
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.requestVersion) return;
        if (isManagedResultsMissing(error)) {
            const row = document.createElement('tr');
            const cell = td('Break-even results are not generated for this configuration.');
            cell.colSpan = 17; row.append(cell); tbody.replaceChildren(row);
            showManagedResultsUnavailable(managedState, error.payload, { onComplete: loadCandidates });
            setStatus(status, 'Managed results are required for this break-even lens.', 'error');
            return;
        }
        setStatus(status, error.message || 'Candidates could not be loaded.', 'error');
    }
}

function contextItem(label, value) {
    const item = document.createElement('div'); item.className = 'research-context-item';
    const name = document.createElement('span'); name.textContent = label;
    const content = document.createElement('strong'); content.textContent = value;
    item.append(name, content); return item;
}

function renderRun(run) {
    document.getElementById('research-run-title').textContent = run.run_label || run.run_id;
    const subid = document.getElementById('research-run-subid');
    if (subid) subid.textContent = run.run_id;
    document.getElementById('research-run-context').replaceChildren(
        contextItem('Run ID', run.run_id),
        contextItem('Target', `${Number(run.target_r).toFixed(2)}R · locked`),
        contextItem('Dataset', run.dataset_label || 'Canonical Setup Dataset'),
        contextItem('Discovery', `${run.discovery_start} → ${run.discovery_end} · ${formatNumber(run.discovery_setups)}`),
        contextItem('Confirmation', `${run.confirmation_start} → ${run.confirmation_end} · ${formatNumber(run.confirmation_setups)}`),
        contextItem('Depth / minimums', `${run.max_depth} · decided ${run.min_decided} · retained ${run.min_retained_pct}%`),
        contextItem('Engine / features', `${run.engine_version} / ${run.feature_version}`),
        contextItem('Runtime', formatDuration(run.runtime_seconds)),
    );
    const conditionCount = document.getElementById('research-condition-count');
    conditionCount.replaceChildren(conditionCount.options[0]);
    for (let depth = 1; depth <= (Number(run.max_depth) || 3); depth += 1) {
        const option = document.createElement('option');
        option.value = String(depth);
        option.textContent = `Exactly ${depth}`;
        conditionCount.appendChild(option);
    }
    const breakEven = document.getElementById('research-break-even');
    const values = breakEvenOptions(run.target_r);
    values.forEach((value) => {
        const option = document.createElement('option'); option.value = value; option.textContent = `+${value}R`; breakEven.appendChild(option);
    });
    if (state.breakEven && values.includes(Number(state.breakEven))) breakEven.value = String(state.breakEven);
    else state.breakEven = null;

    const details = {
        dataset_id: run.dataset_id,
        target_r: run.target_r,
        execution_model_version: run.execution_model_version,
        resolution: run.resolution,
        predicate_count: run.predicate_count,
        search_space: run.search_space,
        dropped_predicates: run.dropped_predicates,
        timings: run.timings,
        config: run.config,
        data_fingerprint: run.data_fingerprint,
        predicate_config_hash: run.predicate_config_hash,
    };
    const pre = document.createElement('pre'); pre.textContent = JSON.stringify(details, null, 2);
    document.getElementById('research-run-details').replaceChildren(pre);
    const predicateBody = document.getElementById('research-predicate-body');
    predicateBody.replaceChildren(...(run.predicates || []).map((predicate) => {
        const row = document.createElement('tr');
        row.append(td(predicate.label), td(predicate.dimension_group), td(predicate.source), td(`${formatNumber(predicate.discovery_support)} (${formatDirectPercent(predicate.discovery_support_pct)})`));
        return row;
    }));
}

// ---- Condition picker: searches the run's frozen predicate registry, never renders it whole ----

function predicateCategory(predicate) {
    return String(predicate.dimension_group || predicate.rule_source || '').replaceAll('_', ' ');
}

function pickerMatches(query) {
    const tokens = query.trim().toLowerCase().split(/\s+/).filter(Boolean);
    const taken = new Set(state.predicates);
    const haystack = (predicate) => [predicate.label, predicate.predicate_id, predicate.dimension_group, predicate.source, predicate.timeframe, predicate.rule_source]
        .filter(Boolean).join(' ').toLowerCase();
    const all = (state.run?.predicates || []).filter((predicate) => !taken.has(predicate.predicate_id) && tokens.every((token) => haystack(predicate).includes(token)));
    return { options: all.slice(0, PICKER_LIMIT), total: all.length };
}

function renderPicker() {
    const input = document.getElementById('research-condition-input');
    const list = document.getElementById('research-condition-listbox');
    const { options, total } = pickerMatches(input.value);
    state.picker.options = options;
    state.picker.active = options.length ? Math.min(Math.max(state.picker.active, 0), options.length - 1) : -1;
    const items = options.map((predicate, index) => {
        const item = document.createElement('li');
        item.id = `research-condition-option-${index}`;
        item.setAttribute('role', 'option');
        item.setAttribute('aria-selected', String(index === state.picker.active));
        item.dataset.predicateId = predicate.predicate_id;
        const label = document.createElement('span');
        label.textContent = predicate.label;
        const meta = document.createElement('small');
        meta.textContent = `${predicateCategory(predicate)} · ${predicate.predicate_id}`;
        item.append(label, meta);
        // mousedown, not click: the input must not lose focus (and close the list) first.
        item.addEventListener('mousedown', (event) => { event.preventDefault(); addCondition(predicate.predicate_id); });
        return item;
    });
    if (!options.length) {
        const none = document.createElement('li');
        none.className = 'research-picker-note';
        none.textContent = input.value.trim() ? 'No matching conditions' : 'No conditions left to add';
        items.push(none);
    } else if (total > options.length) {
        const more = document.createElement('li');
        more.className = 'research-picker-note';
        more.textContent = `${formatNumber(total - options.length)} more — keep typing to narrow`;
        items.push(more);
    }
    list.replaceChildren(...items);
    list.hidden = !state.picker.open;
    input.setAttribute('aria-expanded', String(state.picker.open));
    if (state.picker.open && state.picker.active >= 0) input.setAttribute('aria-activedescendant', `research-condition-option-${state.picker.active}`);
    else input.removeAttribute('aria-activedescendant');
}

function setPickerOpen(open) {
    state.picker.open = open;
    if (open) state.picker.active = 0;
    renderPicker();
}

function addCondition(predicateId) {
    if (!state.predicates.includes(predicateId) && state.predicates.length < maxConditions()) {
        state.predicates = [...state.predicates, predicateId];
        const input = document.getElementById('research-condition-input');
        input.value = '';
        commitFilters();
        state.picker.active = 0;
        renderPicker();
    }
}

function wirePicker() {
    const input = document.getElementById('research-condition-input');
    input.addEventListener('focus', () => setPickerOpen(true));
    input.addEventListener('click', () => { if (!state.picker.open) setPickerOpen(true); });
    input.addEventListener('blur', () => { state.picker.open = false; renderPicker(); });
    input.addEventListener('input', () => { state.picker.open = true; state.picker.active = 0; renderPicker(); });
    input.addEventListener('keydown', (event) => {
        const count = state.picker.options.length;
        if (event.key === 'ArrowDown' || event.key === 'ArrowUp') {
            event.preventDefault();
            if (!state.picker.open) { setPickerOpen(true); return; }
            if (count) state.picker.active = (state.picker.active + (event.key === 'ArrowDown' ? 1 : count - 1)) % count;
            renderPicker();
        } else if (event.key === 'Enter') {
            event.preventDefault();
            const chosen = state.picker.options[state.picker.active];
            if (state.picker.open && chosen) addCondition(chosen.predicate_id);
        } else if (event.key === 'Escape') {
            if (state.picker.open) { event.preventDefault(); setPickerOpen(false); }
        } else if (event.key === 'Backspace' && !input.value && state.predicates.length) {
            state.predicates = state.predicates.slice(0, -1);
            commitFilters();
        }
    });
}

// Rebuild every URL-backed control from the address bar (initial load and Back/Forward).
function restoreFromUrl() {
    const next = parseDashboardContext();
    const filters = readFilterParams();
    state.q = next.q || '';
    state.view = ['confirmation', 'pareto', 'eligible'].includes(next.view) ? next.view : 'confirmation';
    state.direction = next.direction === 'reverse' ? 'reverse' : 'original';
    state.breakEven = next.break_even || null;
    state.sort = next.sort || 'discovery_expectancy_r';
    state.order = next.order === 'asc' ? 'asc' : 'desc';
    state.offset = Math.max(0, Number(next.offset) || 0);
    state.conditionCount = filters.conditionCount;
    state.predicates = filters.predicates;
    state.match = filters.match;
    if (state.run) {
        const values = breakEvenOptions(state.run.target_r);
        if (state.breakEven && !values.includes(Number(state.breakEven))) state.breakEven = null;
        document.getElementById('research-break-even').value = state.breakEven ? String(state.breakEven) : 'off';
    }
    const searchInput = document.getElementById('research-candidate-search-input');
    if (searchInput) searchInput.value = state.q;
    normalizeFilters();
    renderStructuredControls();
    updateControls();
}

function clearSearch() {
    state.q = '';
    state.predicates = [];
    state.conditionCount = null;
    state.match = 'contains';
    const searchInput = document.getElementById('research-candidate-search-input');
    if (searchInput) searchInput.value = '';
    document.getElementById('research-condition-input').value = '';
    if (state.searchDebounceTimer) clearTimeout(state.searchDebounceTimer);
    commitFilters();
}

function updateControls() {
    document.querySelectorAll('#research-view-buttons button').forEach((button) => button.classList.toggle('active', button.dataset.view === state.view));
    document.querySelectorAll('#research-direction-buttons button').forEach((button) => button.classList.toggle('active', button.dataset.direction === state.direction));
}

async function refreshStability() {
    const summary = document.getElementById('research-stability-summary');
    try {
        const [runs, active] = await Promise.all([fetchJson('/api/research/stability/runs'), fetchJson('/api/research/stability/status')]);
        const matching = (runs || []).filter((run) => run.source_run_id === runId);
        const activeForRun = active.source_run_id === runId && !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(active.status);
        document.getElementById('research-stability-run').disabled = activeForRun;
        document.getElementById('research-stability-cancel').hidden = !activeForRun;
        summary.replaceChildren(...matching.map((run) => metric(run.stability_run_id, `${run.scope} · ${formatNumber(run.candidate_count)} candidates · ${run.status || 'stored'}`)));
        if (!matching.length) summary.textContent = activeForRun ? `${active.status}: ${active.message}` : 'No stability audit has been stored for this run.';
        if (activeForRun) state.stabilityTimer = window.setTimeout(refreshStability, 1000);
    } catch (error) { summary.textContent = error.message || 'Stability status unavailable.'; }
}

async function launchStability() {
    const button = document.getElementById('research-stability-run'); button.disabled = true;
    try {
        await fetchJson('/api/research/stability/run', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ source_run_id: runId, scope: 'confirmation', annual: true, rolling_2y: true, rolling_3y: true, parent_comparison: true }),
        });
        await refreshStability();
    } catch (error) { document.getElementById('research-stability-summary').textContent = error.message; button.disabled = false; }
}

function wireEvents() {
    const searchInput = document.getElementById('research-candidate-search-input');
    if (searchInput) {
        searchInput.value = state.q;
        searchInput.addEventListener('input', (event) => {
            state.q = event.target.value;
            state.offset = 0;
            renderStructuredControls();
            if (state.searchDebounceTimer) clearTimeout(state.searchDebounceTimer);
            state.searchDebounceTimer = setTimeout(() => {
                loadCandidates();
            }, 250);
        });
    }
    wirePicker();
    document.getElementById('research-condition-count').addEventListener('change', (event) => {
        state.conditionCount = event.target.value ? Number(event.target.value) : null;
        commitFilters();
    });
    document.getElementById('research-predicate-match').addEventListener('change', (event) => {
        state.match = MATCH_MODES.includes(event.target.value) ? event.target.value : 'contains';
        commitFilters();
    });
    document.getElementById('research-clear-search').addEventListener('click', clearSearch);
    window.addEventListener('popstate', () => {
        if (!state.run) return;
        if (state.searchDebounceTimer) clearTimeout(state.searchDebounceTimer);
        restoreFromUrl();
        loadCandidates();
    });
    document.querySelectorAll('#research-view-buttons button').forEach((button) => button.addEventListener('click', () => { state.view = button.dataset.view; state.offset = 0; updateControls(); loadCandidates(); }));
    document.querySelectorAll('#research-direction-buttons button').forEach((button) => button.addEventListener('click', () => { state.direction = button.dataset.direction; state.offset = 0; updateControls(); loadCandidates(); }));
    document.getElementById('research-break-even').addEventListener('change', (event) => { state.breakEven = event.target.value === 'off' ? null : Number(event.target.value); state.offset = 0; loadCandidates(); });
    document.querySelectorAll('#research-candidate-table th[data-sort]').forEach((header) => header.addEventListener('click', () => {
        const key = header.dataset.sort;
        state.order = state.sort === key && state.order === 'desc' ? 'asc' : 'desc';
        state.sort = key;
        state.offset = 0;
        loadCandidates();
    }));
    document.getElementById('research-candidate-previous').addEventListener('click', () => {
        state.offset = Math.max(0, state.offset - PAGE_SIZE);
        loadCandidates();
    });
    document.getElementById('research-candidate-next').addEventListener('click', () => {
        state.offset += PAGE_SIZE;
        loadCandidates();
    });
    document.getElementById('research-stability-run').addEventListener('click', launchStability);
    document.getElementById('research-stability-cancel').addEventListener('click', async () => { await fetchJson('/api/research/stability/cancel', { method: 'POST' }); await refreshStability(); });
}

async function init() {
    wireEvents(); updateControls();
    try {
        state.run = await fetchJson(`/api/research/combinations/runs/${encodeURIComponent(runId)}`);
        renderRun(state.run);
        const requested = state.predicates.length;
        normalizeFilters();
        renderStructuredControls();
        if (state.predicates.length < requested) state.notice = 'Ignored conditions that are not part of this run.';
        await Promise.all([loadCandidates(), refreshStability()]);
    } catch (error) { setStatus(status, error.message || `Run ${runId} could not be loaded.`, 'error'); }
}

window.addEventListener('beforeunload', () => { state.controller?.abort(); if (state.stabilityTimer) clearTimeout(state.stabilityTimer); });
init();
