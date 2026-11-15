import { readQuery, writeQuery } from '../../core/url.js';
import {
    buildExplorerHref, buildSetupHref, buildSetupsHref,
} from '../../core/population.js';
import {
    clearManagedResults, isManagedResultsMissing, showManagedResultsUnavailable,
} from '../../core/managed-results.js';
import {
    breakEvenOptions, candidateWorkspaceHref, fetchJson, formatBreakEven, formatDirectPercent,
    formatNumber, formatPercent, formatR,
} from '../research-common.js';

export { fetchJson, formatBreakEven, formatDirectPercent, formatNumber, formatPercent, formatR };

// Candidate Workspace shell shared by every tab. The frozen candidate (run_id and
// candidate_id from the path) is loaded once per page; the lens (direction, be) lives
// in the query string and changes outcome evaluation only, never membership.

const page = document.querySelector('[data-candidate-page]');

const SELECTION_LABELS = Object.freeze({
    pareto: 'Pareto frontier',
    top_expectancy: 'Top expectancy',
    top_wilson_low: 'Top Wilson low',
    top_win_rate: 'Top win rate',
    top_decided_positive: 'Top decided (positive expectancy)',
});

// What each tab says when the active lens is not applied to its results. Tabs whose
// backends support the full lens never show a notice.
const UNSUPPORTED_COPY = Object.freeze({
    population: {
        breakEven: 'Break-even management is not supported by the population slice. Population statistics below use unmanaged outcomes.',
    },
    stability: {
        any: 'This Stability analysis currently supports Original direction / unmanaged outcomes only. Results below are canonical stability results.',
    },
    execution: {
        any: 'Execution analysis currently uses Original / unmanaged candidate outcomes. Fees and execution penalties below are not applied to Reverse or break-even trades.',
    },
});

export function el(tag, className = '', text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = text;
    return node;
}

export function signedClass(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '';
    return Number(value) > 0 ? 'research-value-positive' : Number(value) < 0 ? 'research-value-negative' : '';
}

export function directionLabel(direction) {
    return direction === 'reverse' ? 'Reverse' : 'Original';
}

export function managementLabel(breakEven) {
    return breakEven ? `BE @ +${formatBreakEven(breakEven)}R` : 'Unmanaged';
}

export function lensLabel(lens) {
    return lens.breakEven
        ? `${directionLabel(lens.direction)} + ${managementLabel(lens.breakEven)}`
        : `${directionLabel(lens.direction)} · ${managementLabel(null)}`;
}

export function isDefaultLens(lens) {
    return lens.direction === 'original' && !lens.breakEven;
}

export function displayedLens(lens, support) {
    return {
        direction: support.direction ? lens.direction : 'original',
        breakEven: support.breakEven ? lens.breakEven : null,
    };
}

export function badge(text, tone = '', title = '') {
    const node = el('span', 'candidate-badge', text);
    if (tone) node.dataset.tone = tone;
    if (title) node.title = title;
    return node;
}

export function lensBadges(lens) {
    return [
        badge(directionLabel(lens.direction), lens.direction === 'reverse' ? 'lens' : ''),
        badge(managementLabel(lens.breakEven), lens.breakEven ? 'lens' : ''),
    ];
}

export function renderRule(container, description) {
    const parts = String(description || '').split(' AND ').filter((part) => part.trim());
    const nodes = [];
    parts.forEach((part, index) => {
        if (index) nodes.push(el('span', 'research-rule-and', ' AND '));
        const text = part.trim();
        nodes.push(el('span', '', text));
    });
    container.replaceChildren(...(nodes.length ? nodes : [document.createTextNode('—')]));
}

export function renderState(container, state, title, message = '', action = null) {
    if (!container) return;
    const box = el('div', 'candidate-state');
    box.dataset.state = state;
    box.setAttribute('role', state === 'loading' ? 'status' : 'alert');
    box.append(el('strong', '', title));
    if (message) box.append(el('span', '', message));
    if (action) {
        const link = el('a', 'btn btn-secondary', action.label);
        link.href = action.href;
        box.append(document.createElement('br'), link);
    }
    container.replaceChildren(box);
    container.hidden = false;
}

export function clearState(container) {
    if (!container) return;
    container.replaceChildren();
    container.hidden = true;
}

export function metricItem(label, value, className = '', title = '') {
    const item = el('div', 'research-metric');
    const content = el('strong', className, value);
    if (title) item.title = title;
    item.append(el('span', '', label), content);
    return item;
}

export function selectionLabel(reasons) {
    if (!reasons) return 'Not selected for confirmation';
    return String(reasons).split(',').map((reason) => SELECTION_LABELS[reason.trim()] || reason.trim()).join(', ');
}

function populationState({
    targetR,
    filters,
    direction = 'original',
    sourceCandidate = null,
    sourceRun = null,
    period = null,
    sourceBreakEven = null,
    unmanagedWarning = false,
}) {
    return {
        target: Number(targetR),
        filters: filters || [],
        direction_mode: direction,
        source_candidate: sourceCandidate,
        source_run: sourceRun,
        period,
        source_break_even: sourceBreakEven,
        unmanaged_warning: unmanagedWarning,
    };
}

export function explorerHref(population) {
    return buildExplorerHref(populationState(population));
}

export function setupsHref(population) {
    return buildSetupsHref(populationState(population));
}

// Open the canonical setup route with a reload-safe population for its navigator.
export function setupHref(setupId, population = null) {
    return buildSetupHref(setupId, population ? populationState(population) : null);
}

// Explorer filters for the run's persisted period bounds, as served by the run detail API.
export function periodFilters(run, period) {
    return (run.exact_period_filters && run.exact_period_filters[period]) || [];
}

export const PERIODS = Object.freeze(['all', 'discovery', 'confirmation']);

export function periodLabel(period) {
    return { all: 'All history', discovery: 'Discovery', confirmation: 'Confirmation', full: 'the full available period', custom: 'the selected period' }[period] || period;
}

export function parsePeriod(value, fallback = 'confirmation') {
    return PERIODS.includes(value) ? value : fallback;
}

function contextItem(label, value, title = '') {
    const item = el('div', 'research-context-item');
    if (title) item.title = title;
    item.append(el('span', '', label), el('strong', '', value));
    return item;
}

function provenanceRow(label, value, title = '') {
    const row = el('div');
    if (title) row.title = title;
    const content = el('strong');
    if (value instanceof Node) content.append(value);
    else content.textContent = value ?? '—';
    row.append(el('span', '', label), content);
    return row;
}

function createWorkspace(handlers) {
    const query = readQuery();
    const ctx = {
        runId: page.dataset.runId,
        candidateId: page.dataset.candidateId,
        tab: page.dataset.tab,
        tabLabel: page.dataset.tabLabel,
        support: {
            direction: page.dataset.lensDirection === 'supported',
            breakEven: page.dataset.lensBreakEven === 'supported',
        },
        run: null,
        candidate: null,
        setupLink: null,
        lensCandidate: null,
        lens: { direction: 'original', breakEven: null },
        breakEvenChoices: [],
        get displayed() { return displayedLens(this.lens, this.support); },
        candidateApi(path = '') {
            return `/api/research/combinations/runs/${encodeURIComponent(this.runId)}/candidates/${encodeURIComponent(this.candidateId)}${path}`;
        },
        tabHref(tab, candidateId = this.candidateId) {
            const href = candidateWorkspaceHref(this.runId, candidateId, tab, this.lens);
            if (!['execution', 'paths'].includes(tab)) return href;
            const current = readQuery();
            const url = new URL(href, window.location.origin);
            for (const key of ['period', 'risk_budget_usd', 'fee_profile', 'penalty_profile']) {
                if (current[key]) url.searchParams.set(key, current[key]);
            }
            return `${url.pathname}${url.search}`;
        },
    };
    const internal = { lensVersion: 0, lensController: null, warnings: [] };
    const directionButtons = [...document.querySelectorAll('#candidate-direction button')];
    const breakEvenSelect = document.getElementById('candidate-break-even');
    const managedState = document.getElementById('candidate-managed-state');

    function handleManagedResultsMissing(error) {
        if (!isManagedResultsMissing(error)) return false;
        showManagedResultsUnavailable(managedState, error.payload, {
            onComplete: async () => {
                handlers.onLens?.(ctx, { initial: false, generated: true });
                await loadLensCandidate();
            },
        });
        return true;
    }
    ctx.handleManagedResultsMissing = handleManagedResultsMissing;

    const rawDirection = (query.direction || 'original').toLowerCase();
    if (rawDirection === 'reverse' || rawDirection === 'original') ctx.lens.direction = rawDirection;
    else internal.warnings.push(`Unknown direction '${query.direction}' was not applied. Direction is Original.`);
    const rawBreakEven = (query.be || 'off').toLowerCase();

    function setLensControlsEnabled(enabled) {
        directionButtons.forEach((button) => { button.disabled = !enabled; });
        breakEvenSelect.disabled = !enabled;
    }

    function updateLensControls() {
        directionButtons.forEach((button) => {
            const active = button.dataset.direction === ctx.lens.direction;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
        breakEvenSelect.value = ctx.lens.breakEven ? formatBreakEven(ctx.lens.breakEven) : 'off';
        document.getElementById('candidate-lens-summary').replaceChildren(el('span', '', 'Active lens'), ...lensBadges(ctx.lens));
        const warning = document.getElementById('candidate-lens-warning');
        warning.textContent = internal.warnings.join(' ');
        warning.hidden = internal.warnings.length === 0;
    }

    function updateLinks() {
        document.querySelectorAll('[data-candidate-tab-link]').forEach((link) => {
            link.href = ctx.tabHref(link.dataset.candidateTabLink);
        });
        if (ctx.setupLink?.saved) renderSetupActions();
        const runLink = document.getElementById('candidate-breadcrumb-run');
        if (runLink) {
            const params = new URLSearchParams();
            if (ctx.lens.direction === 'reverse') params.set('direction', 'reverse');
            if (ctx.lens.breakEven) params.set('break_even', String(ctx.lens.breakEven));
            const path = `/research/runs/${encodeURIComponent(ctx.runId)}`;
            runLink.href = params.toString() ? `${path}?${params}` : path;
            if (ctx.run) {
                runLink.textContent = ctx.run.run_label || ctx.run.run_id;
                runLink.title = ctx.run.run_id;
            }
        }
    }
    ctx.refreshLinks = updateLinks;

    function syncLensUrl() {
        writeQuery({
            direction: ctx.lens.direction === 'reverse' ? 'reverse' : null,
            be: ctx.lens.breakEven ? formatBreakEven(ctx.lens.breakEven) : null,
        });
    }

    // ---- the candidate as a SetupDefinition (save / open / simulate through the generic setup pages) ----

    const setupActions = document.getElementById('candidate-setup-actions');

    function simulateHref(setupId) {
        const params = new URLSearchParams({ setup: setupId });
        const { run } = ctx;
        if (run?.confirmation_start) params.set('period', `${run.confirmation_start}..${run.confirmation_end || ''}`);
        if (run?.target_r != null) params.set('target_r', String(Number(run.target_r)));
        if (ctx.lens.direction === 'reverse') params.set('direction', 'reverse');
        if (ctx.lens.breakEven) params.set('break_even', formatBreakEven(ctx.lens.breakEven));
        return `/simulate?${params}`;
    }

    function setSetupNote(message = '', tone = '') {
        const note = document.getElementById('candidate-setup-note');
        note.textContent = message;
        note.dataset.tone = tone;
    }

    async function promoteCandidate() {
        const name = document.getElementById('candidate-setup-name').value.trim() || `Candidate ${ctx.candidateId}`;
        setSetupNote('Saving…');
        // The route's candidate ID is the authoritative one; the server rejects anything but an exact ID.
        const saved = await fetchJson(ctx.candidateApi('/promote'), {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }),
        });
        ctx.setupLink = {
            ...saved.setup_definition, saved: true, saved_name: saved.setup_definition.name,
            detail_url: saved.detail_url, simulate_url: saved.simulate_url,
        };
        renderSetupActions();
        return ctx.setupLink;
    }

    function renderSetupActions() {
        const link = ctx.setupLink;
        if (!setupActions || !link) return;
        setupActions.hidden = false;
        const saved = Boolean(link.saved);
        const status = document.getElementById('candidate-setup-status');
        status.textContent = saved
            ? `Saved as setup “${link.saved_name}” (${link.id}). Simulation runs on the saved setup, not on this candidate.`
            : `Not saved yet. Saving expands this candidate into a full setup (${link.predicates.length} conditions including the origin gates).`;
        document.getElementById('candidate-setup-name-wrap').hidden = saved;
        const nameInput = document.getElementById('candidate-setup-name');
        if (!nameInput.value) nameInput.value = `Candidate ${ctx.candidateId}`;
        const open = document.getElementById('candidate-open-setup');
        const simulate = document.getElementById('candidate-simulate');
        const save = document.getElementById('candidate-save-setup');
        save.hidden = saved;
        open.textContent = saved ? 'Open Setup' : 'Open as Setup';
        open.href = saved ? link.detail_url : '#';
        simulate.href = saved ? simulateHref(link.id) : '#';
        open.onclick = saved ? null : async (event) => {
            event.preventDefault();
            try {
                const next = await promoteCandidate();
                window.location.assign(next.detail_url);
            } catch (error) {
                setSetupNote(error.message, 'error');
            }
        };
        simulate.onclick = saved ? null : async (event) => {
            event.preventDefault();
            try {
                const next = await promoteCandidate();
                window.location.assign(simulateHref(next.id));
            } catch (error) {
                setSetupNote(error.message, 'error');
            }
        };
        save.onclick = async () => {
            try {
                await promoteCandidate();
                setSetupNote('Saved. The setup is immutable; clone it to change conditions.');
            } catch (error) {
                setSetupNote(error.message, 'error');
            }
        };
    }

    async function loadSetupLink() {
        if (!setupActions) return;
        try {
            ctx.setupLink = await fetchJson(ctx.candidateApi('/setup-definition'));
            renderSetupActions();
        } catch (error) {
            setupActions.hidden = true;
        }
    }

    function renderLensNotice() {
        const notice = document.getElementById('candidate-lens-notice');
        const shown = ctx.displayed;
        const directionDropped = shown.direction !== ctx.lens.direction;
        const breakEvenDropped = shown.breakEven !== ctx.lens.breakEven;
        if (!directionDropped && !breakEvenDropped) {
            notice.hidden = true;
            notice.replaceChildren();
            return;
        }
        const copy = UNSUPPORTED_COPY[ctx.tab] || {};
        let message = copy.any;
        if (!message && breakEvenDropped && copy.breakEven) message = copy.breakEven;
        if (!message) {
            const supported = ctx.support.direction ? 'the direction lens but not break-even management' : 'Original direction / unmanaged outcomes only';
            message = `This ${ctx.tabLabel} analysis currently supports ${supported}.`;
        }
        const shownLine = el('p');
        shownLine.append(document.createTextNode('Results below use: '), ...lensBadges(shown));
        notice.replaceChildren(el('strong', '', `Current candidate lens: ${lensLabel(ctx.lens)}`), el('p', '', message), shownLine);
        notice.dataset.unsupported = [directionDropped ? 'direction' : '', breakEvenDropped ? 'break-even' : ''].filter(Boolean).join(' ');
        notice.hidden = false;
    }

    function headlineValue(id, value, className = '', title = '') {
        const node = document.getElementById(id);
        if (!node) return;
        node.textContent = value;
        node.className = className;
        node.title = title;
    }

    function renderHeadline(state = 'ready', message = '') {
        const caption = document.getElementById('candidate-headline-caption');
        caption.replaceChildren(el('span', '', 'Headline metrics under the active lens'), ...lensBadges(ctx.lens));
        const ids = ['candidate-headline-discovery-exp', 'candidate-headline-confirmation-exp', 'candidate-headline-delta-exp', 'candidate-headline-discovery-n', 'candidate-headline-confirmation-n'];
        if (state !== 'ready' || !ctx.lensCandidate) {
            ids.forEach((id) => headlineValue(id, state === 'error' ? 'Error' : '…', state === 'error' ? 'research-value-negative' : '', message));
            return;
        }
        const row = ctx.lensCandidate;
        const confirmed = Boolean(row.confirmation_evaluated);
        const untested = confirmed ? '' : 'Not confirmation-tested at search time';
        headlineValue(ids[0], formatR(row.discovery_expectancy_r), signedClass(row.discovery_expectancy_r));
        headlineValue(ids[1], confirmed ? formatR(row.confirmation_expectancy_r) : '—', confirmed ? signedClass(row.confirmation_expectancy_r) : '', untested);
        headlineValue(ids[2], confirmed ? formatR(row.confirmation_minus_discovery_expectancy_r) : '—', confirmed ? signedClass(row.confirmation_minus_discovery_expectancy_r) : '', untested || 'Confirmation minus discovery expectancy');
        headlineValue(ids[3], formatNumber(row.discovery_decided), '', 'Decided discovery trades');
        headlineValue(ids[4], confirmed ? formatNumber(row.confirmation_decided) : '—', '', untested || 'Decided confirmation trades');
    }

    function renderHeader() {
        const { run, candidate } = ctx;
        renderRule(document.getElementById('candidate-rule'), candidate.filter_description);
        const meta = document.getElementById('candidate-identity-meta');
        const parts = [
            el('span', '', `filter ${candidate.filter_id}`),
            document.createTextNode(` · depth ${candidate.depth} · ${String(candidate.predicate_ids || '').split(',').filter(Boolean).length} frozen predicates`),
        ];
        if (candidate.parent_candidate_id) {
            parts.push(document.createTextNode(' · parent '));
            if (candidate.parent_candidate_id === 'BASELINE') {
                parts.push(el('span', '', 'baseline (unfiltered)'));
            } else {
                const parent = el('a', 'candidate-mono', candidate.parent_candidate_id);
                parent.href = ctx.tabHref('summary', candidate.parent_candidate_id);
                parent.dataset.candidateParentLink = '';
                parts.push(parent);
            }
        }
        meta.replaceChildren(...parts);

        const badges = [
            candidate.is_pareto
                ? badge('◆ Pareto · original discovery', 'pareto', 'On the original-direction discovery Pareto frontier')
                : badge('Not on Pareto frontier', 'muted', 'Original-direction discovery selection'),
            candidate.confirmation_evaluated ? badge('Confirmation-tested') : badge('Not confirmation-tested', 'warn'),
            candidate.eligible ? badge('Eligible') : badge('Excluded', 'warn', candidate.exclusion_reason || ''),
        ];
        document.getElementById('candidate-identity-badges').replaceChildren(...badges);

        document.getElementById('candidate-run-context').replaceChildren(
            contextItem('Run', run.run_label ? `${run.run_label} (${run.run_id})` : run.run_id),
            contextItem('Target', `${Number(run.target_r).toFixed(2)}R · locked to run`),
            contextItem('Dataset / population', run.dataset_label || 'Canonical Setup Dataset'),
            contextItem('Discovery', `${run.discovery_start || '…'} → ${run.discovery_end}`, `${formatNumber(run.discovery_setups)} setups in the run's discovery period`),
            contextItem('Confirmation', `${run.confirmation_start} → ${run.confirmation_end || '…'}`, `${formatNumber(run.confirmation_setups)} setups in the run's confirmation period`),
            contextItem('Discovery N (as searched)', `${formatNumber(candidate.discovery_decided)} decided · ${formatNumber(candidate.discovery_total)} setups`, 'Stored at search time (Original · Unmanaged)'),
            contextItem('Confirmation N (as searched)', candidate.confirmation_evaluated ? `${formatNumber(candidate.confirmation_decided)} decided · ${formatNumber(candidate.confirmation_total)} setups` : 'Not evaluated', 'Stored at search time (Original · Unmanaged)'),
            contextItem('Engine version', run.engine_version || '—'),
            contextItem('Feature version', run.feature_version || '—'),
        );

        const ranks = candidate.rank_expectancy == null
            ? '—'
            : `#${formatNumber(candidate.rank_expectancy)} exp · #${formatNumber(candidate.rank_wilson_low)} Wilson · #${formatNumber(candidate.rank_win_rate)} WR · #${formatNumber(candidate.rank_decided)} N`;
        const redundancy = candidate.redundant_with
            ? `Redundant with ${candidate.redundant_with}`
            : 'No redundancy recorded';
        document.getElementById('candidate-provenance').replaceChildren(
            provenanceRow('Pareto (original discovery)', candidate.is_pareto ? 'On frontier' : 'Not on frontier'),
            provenanceRow('Confirmation-tested', candidate.confirmation_evaluated ? 'Yes' : 'No'),
            provenanceRow('Selection reasons', selectionLabel(candidate.selection_reasons)),
            provenanceRow('Eligibility', candidate.eligible ? 'Eligible' : `Excluded · ${String(candidate.exclusion_reason || 'unspecified').replaceAll('_', ' ')}`),
            provenanceRow('Redundancy', redundancy),
            provenanceRow('Discovery ranks (eligible)', ranks),
        );
        const size = document.getElementById('candidate-search-size');
        if (size) size.textContent = formatNumber(run.candidates_evaluated);
    }

    function renderContextFailure(kind, message) {
        const titles = {
            'invalid-run': `Run ${ctx.runId} was not found`,
            'invalid-candidate': `Candidate ${ctx.candidateId} was not found in run ${ctx.runId}`,
            error: 'The candidate context could not be loaded',
        };
        const action = kind === 'invalid-run'
            ? { label: 'Back to Research Runs', href: '/research/legacy' }
            : { label: `Open run ${ctx.runId}`, href: `/research/runs/${encodeURIComponent(ctx.runId)}` };
        renderState(document.getElementById('candidate-context-state'), kind, titles[kind] || titles.error, message, action);
        document.getElementById('candidate-rule').textContent = '—';
        document.querySelector('.candidate-header-grid').hidden = true;
        setLensControlsEnabled(false);
        renderHeadline('error', message);
        handlers.onContextError?.(ctx, { kind, title: titles[kind] || titles.error, message, action });
    }

    async function loadLensCandidate() {
        const version = ++internal.lensVersion;
        internal.lensController?.abort();
        internal.lensController = null;
        ctx.lensCandidate = null;
        if (isDefaultLens(ctx.lens)) {
            clearManagedResults(managedState);
            ctx.lensCandidate = ctx.candidate;
            renderHeadline();
            handlers.onLensCandidate?.(ctx);
            return;
        }
        const controller = new AbortController();
        internal.lensController = controller;
        renderHeadline('loading');
        const params = new URLSearchParams({ direction_mode: ctx.lens.direction });
        if (ctx.lens.breakEven) params.set('break_even_trigger_r', String(ctx.lens.breakEven));
        try {
            const row = await fetchJson(`${ctx.candidateApi()}?${params}`, { signal: controller.signal });
            if (version !== internal.lensVersion || controller.signal.aborted) return;
            clearManagedResults(managedState);
            ctx.lensCandidate = row;
            renderHeadline();
            handlers.onLensCandidate?.(ctx);
        } catch (error) {
            if (error.name === 'AbortError' || version !== internal.lensVersion) return;
            if (handleManagedResultsMissing(error)) {
                renderHeadline('loading');
                handlers.onLensCandidateUnavailable?.(ctx, error.payload);
                return;
            }
            renderHeadline('error', error.message);
            handlers.onLensCandidateError?.(ctx, error);
        }
    }

    function applyLens(next) {
        clearManagedResults(managedState);
        ctx.lens = next;
        internal.warnings = [];
        updateLensControls();
        syncLensUrl();
        updateLinks();
        renderLensNotice();
        handlers.onLens?.(ctx, { initial: false });
        loadLensCandidate();
    }

    function wireLensControls() {
        directionButtons.forEach((button) => button.addEventListener('click', () => {
            if (button.dataset.direction === ctx.lens.direction) return;
            applyLens({ ...ctx.lens, direction: button.dataset.direction });
        }));
        breakEvenSelect.addEventListener('change', () => {
            const value = breakEvenSelect.value === 'off' ? null : Number(breakEvenSelect.value);
            applyLens({ ...ctx.lens, breakEven: value });
        });
    }

    function resolveBreakEven() {
        ctx.breakEvenChoices = breakEvenOptions(ctx.run.target_r);
        breakEvenSelect.replaceChildren(el('option', '', 'Off'));
        breakEvenSelect.firstChild.value = 'off';
        ctx.breakEvenChoices.forEach((value) => {
            const option = el('option', '', `BE @ +${formatBreakEven(value)}R`);
            option.value = formatBreakEven(value);
            breakEvenSelect.appendChild(option);
        });
        if (['off', 'none', ''].includes(rawBreakEven)) return;
        const requested = Number(rawBreakEven);
        if (Number.isFinite(requested) && ctx.breakEvenChoices.includes(requested)) {
            ctx.lens.breakEven = requested;
            return;
        }
        const valid = ctx.breakEvenChoices.map((value) => `+${formatBreakEven(value)}R`).join(', ') || 'none';
        internal.warnings.push(`Break-even '${query.be}' is not a valid threshold for this +${Number(ctx.run.target_r).toFixed(2)}R run (valid thresholds are strictly below the target: ${valid}). Break-even is Off.`);
    }

    async function init() {
        wireLensControls();
        setLensControlsEnabled(false);
        updateLensControls();
        renderHeadline('loading');
        handlers.onLoading?.(ctx);
        const [runResult, candidateResult] = await Promise.allSettled([
            fetchJson(`/api/research/combinations/runs/${encodeURIComponent(ctx.runId)}`),
            fetchJson(ctx.candidateApi()),
        ]);
        if (runResult.status === 'rejected') {
            const status = runResult.reason?.response?.status;
            renderContextFailure(status === 404 ? 'invalid-run' : 'error', runResult.reason?.message || 'Run request failed.');
            return;
        }
        if (candidateResult.status === 'rejected') {
            const status = candidateResult.reason?.response?.status;
            renderContextFailure(status === 404 ? 'invalid-candidate' : 'error', candidateResult.reason?.message || 'Candidate request failed.');
            return;
        }
        ctx.run = runResult.value;
        ctx.candidate = candidateResult.value;
        clearState(document.getElementById('candidate-context-state'));
        resolveBreakEven();
        renderHeader();
        updateLensControls();
        syncLensUrl();
        updateLinks();
        renderLensNotice();
        setLensControlsEnabled(true);
        handlers.onContext?.(ctx);
        handlers.onLens?.(ctx, { initial: true });
        loadSetupLink();
        await loadLensCandidate();
    }

    window.addEventListener('beforeunload', () => internal.lensController?.abort());
    return { ctx, init };
}

export function startCandidateWorkspace(handlers = {}) {
    if (!page) return null;
    const workspace = createWorkspace(handlers);
    workspace.init().catch((error) => {
        console.warn('Candidate workspace failed to initialize', error);
    });
    return workspace.ctx;
}
