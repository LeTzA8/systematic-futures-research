import { fetchJson } from '../core/api.js';
import { parseDashboardContext } from '../core/context.js';
import { writeQuery } from '../core/url.js';
import {
    appendCells, emptyRow, number, percentValue, renderAnalysis, rValue, text, usd,
} from './execution-render.js';

const $ = (id) => document.getElementById(id);
const context = parseDashboardContext();
const hasExecutionQuery = new URLSearchParams(window.location.search).toString().length > 0;

const controls = {
    scope: $('exec-scope'),
    target: $('exec-target'),
    budget: $('exec-budget'),
    fee: $('exec-fee-profile'),
    penalty: $('exec-slippage-profile'),
    run: $('exec-candidate-run'),
    candidateView: $('exec-candidate-view'),
    candidate: $('exec-candidate-id'),
    period: $('exec-period-scope'),
};

const state = {
    runs: [],
    feeProfiles: [],
    penaltyProfiles: [],
    candidates: [],
    batchRows: [],
    sort: { key: 'gross_exp', descending: true },
    desiredCandidateId: context.candidate_id || '',
    analysisVersion: 0,
    candidateVersion: 0,
    batchVersion: 0,
    analysisController: null,
    candidateController: null,
    batchController: null,
};

function setStatus(message, tone = '') {
    const status = $('execution-status');
    status.textContent = message;
    status.dataset.tone = tone;
}

function option(value, label) {
    const element = document.createElement('option');
    element.value = String(value);
    element.textContent = label;
    return element;
}

function selectedRun() {
    return state.runs.find((run) => run.run_id === controls.run.value) || null;
}

function ensureTargetOption(target) {
    const targetValue = String(Number(target));
    if (![...controls.target.options].some((item) => Number(item.value) === Number(target))) {
        controls.target.appendChild(option(targetValue, `${number(target, 2)} R`));
    }
    controls.target.value = targetValue;
}

function applyRunTarget() {
    if (controls.scope.value !== 'candidate') return;
    const run = selectedRun();
    if (!run) return;
    ensureTargetOption(run.target_r);
    controls.target.disabled = true;
    text('exec-target-lock', `Locked to research run ${run.run_id}.`);
}

function profileDescription() {
    const fee = state.feeProfiles.find((profile) => profile.name === controls.fee.value);
    const penalty = state.penaltyProfiles.find((profile) => profile.name === controls.penalty.value);
    text('exec-fee-description', fee?.description || '');
    text('exec-penalty-description', penalty?.description || '');
}

function syncContext() {
    const candidateScope = controls.scope.value === 'candidate';
    const run = selectedRun();
    writeQuery({
        scope: controls.scope.value,
        target: controls.target.value,
        risk_budget_usd: controls.budget.value,
        fee_profile: controls.fee.value,
        penalty_profile: controls.penalty.value,
        run_id: candidateScope ? controls.run.value : null,
        candidate_id: candidateScope ? controls.candidate.value : null,
        candidate_view: candidateScope ? controls.candidateView.value : null,
        period: candidateScope ? controls.period.value : null,
    });

    localStorage.setItem('bt_risk_budget_usd', controls.budget.value);
    localStorage.setItem('bt_fee_profile', controls.fee.value);
    localStorage.setItem('bt_slippage_profile', controls.penalty.value);
    if (candidateScope && controls.run.value) sessionStorage.setItem('bt_execution_run_id', controls.run.value);

    text('exec-context-scope', candidateScope ? 'Candidate' : 'All setups');
    text('exec-context-target', `${number(controls.target.value, 2)} R${candidateScope ? ' · locked' : ''}`);
    text('exec-context-budget', usd(controls.budget.value));
    text('exec-context-fee', controls.fee.selectedOptions[0]?.textContent || '—');
    text('exec-context-penalty', controls.penalty.selectedOptions[0]?.textContent || '—');
    $('exec-context-candidate-wrap').hidden = !candidateScope;
    text('exec-context-candidate', candidateScope ? `${run?.run_id || '—'} / ${controls.candidate.value || '—'}` : '—');
    profileDescription();
}

function invalidateResults() {
    state.analysisVersion += 1;
    state.batchVersion += 1;
    state.analysisController?.abort();
    state.batchController?.abort();
    $('btn-run-exec-analysis').disabled = false;
    $('btn-load-batch-candidates').disabled = false;
}

function handleAbort(error) {
    return error?.name === 'AbortError';
}

function analysisParams() {
    const candidateScope = controls.scope.value === 'candidate';
    const params = new URLSearchParams({
        scope: controls.scope.value,
        risk_budget_usd: controls.budget.value,
        fee_profile: controls.fee.value,
        slippage_profile: controls.penalty.value,
    });
    if (candidateScope) {
        params.set('run_id', controls.run.value);
        params.set('candidate_id', controls.candidate.value);
        params.set('period_scope', controls.period.value);
    } else {
        params.set('target_r', controls.target.value);
    }
    return params;
}

async function runAnalysis() {
    const candidateScope = controls.scope.value === 'candidate';
    if (candidateScope && (!controls.run.value || !controls.candidate.value)) {
        setStatus('Select a valid research run and candidate before analyzing.', 'error');
        return;
    }
    if (!Number.isFinite(Number(controls.budget.value)) || Number(controls.budget.value) <= 0) {
        setStatus('Risk budget must be a positive number.', 'error');
        return;
    }

    const version = ++state.analysisVersion;
    state.analysisController?.abort();
    const controller = new AbortController();
    state.analysisController = controller;
    $('btn-run-exec-analysis').disabled = true;
    setStatus('Computing execution costs…', 'loading');
    syncContext();
    try {
        const payload = await fetchJson(`/api/execution-cost-analysis?${analysisParams()}`, { signal: controller.signal });
        if (version !== state.analysisVersion || controller.signal.aborted) return;
        renderAnalysis(payload);
        setStatus(`Analysis ready for ${candidateScope ? controls.candidate.value : `${controls.target.value}R population`}.`, 'success');
    } catch (error) {
        if (version !== state.analysisVersion || handleAbort(error)) return;
        setStatus(error.message || 'Execution analysis failed.', 'error');
        emptyRow($('exec-scenarios-tbody'), 13, error.message || 'Execution analysis failed.');
    } finally {
        if (version === state.analysisVersion) $('btn-run-exec-analysis').disabled = false;
    }
}

async function loadCandidates({ preserveDesired = false } = {}) {
    const runId = controls.run.value;
    if (!runId) {
        controls.candidate.replaceChildren();
        return;
    }
    const version = ++state.candidateVersion;
    state.candidateController?.abort();
    const controller = new AbortController();
    state.candidateController = controller;
    controls.candidate.disabled = true;
    try {
        const view = controls.candidateView.value;
        const payload = await fetchJson(`/api/research/combinations/runs/${encodeURIComponent(runId)}/candidates?view=${encodeURIComponent(view)}&limit=5000`, { signal: controller.signal });
        if (version !== state.candidateVersion || controller.signal.aborted) return;
        state.candidates = payload.rows || [];
        controls.candidate.replaceChildren(...state.candidates.map((candidate) => option(candidate.candidate_id, `${candidate.candidate_id} · ${candidate.filter_description || 'No rule description'}`)));
        const desired = preserveDesired ? state.desiredCandidateId : '';
        if (desired && state.candidates.some((candidate) => candidate.candidate_id === desired)) controls.candidate.value = desired;
        state.desiredCandidateId = '';
        if (!state.candidates.length) setStatus('The selected run and candidate view contain no candidates.', 'error');
    } catch (error) {
        if (!handleAbort(error) && version === state.candidateVersion) setStatus(error.message || 'Candidates could not be loaded.', 'error');
    } finally {
        if (version === state.candidateVersion) {
            controls.candidate.disabled = false;
            syncContext();
        }
    }
}

function updateScope() {
    invalidateResults();
    const candidateScope = controls.scope.value === 'candidate';
    $('exec-candidate-selectors').hidden = !candidateScope;
    $('exec-batch-container').hidden = !candidateScope;
    $('btn-load-batch-candidates').hidden = !candidateScope;
    $('exec-candidate-card').hidden = !candidateScope;
    controls.target.disabled = candidateScope;
    if (candidateScope) applyRunTarget();
    else text('exec-target-lock', 'Editable for population analysis.');
    syncContext();
}

function batchValue(value) {
    return value === null || value === undefined ? -Infinity : value;
}

function renderBatchTable() {
    const tbody = $('exec-batch-tbody');
    if (!state.batchRows.length) return emptyRow(tbody, 16, 'No candidates found for this selection.');
    const { key, descending } = state.sort;
    const rows = [...state.batchRows].sort((a, b) => {
        const left = batchValue(a[key]);
        const right = batchValue(b[key]);
        if (typeof left === 'string' && typeof right === 'string') return descending ? right.localeCompare(left) : left.localeCompare(right);
        return descending ? right - left : left - right;
    });
    tbody.replaceChildren();
    rows.forEach((candidate) => {
        const link = document.createElement('button');
        link.type = 'button';
        link.className = 'execution-candidate-link';
        link.textContent = candidate.candidate_id;
        link.addEventListener('click', async () => {
            if (![...controls.candidate.options].some((item) => item.value === candidate.candidate_id)) return;
            controls.candidate.value = candidate.candidate_id;
            syncContext();
            await runAnalysis();
            window.scrollTo({ top: 0, behavior: 'smooth' });
        });
        const row = document.createElement('tr');
        appendCells(row, [link, candidate.rule_summary || '—', number(candidate.gross_n), number(candidate.tradeable_n), percentValue(candidate.tradeability_pct), rValue(candidate.gross_exp), rValue(candidate.fees_only_exp), rValue(candidate.exp_1t), rValue(candidate.exp_2t), rValue(candidate.exp_4t), rValue(candidate.exp_8t), `${number(candidate.avg_risk_ticks, 2)}t`, percentValue(candidate.outcome_shift_2t), rValue(candidate.conf_gross_exp), rValue(candidate.conf_exp_1t), rValue(candidate.conf_exp_2t)]);
        tbody.appendChild(row);
    });
}

async function loadBatchCandidates() {
    if (!controls.run.value) return setStatus('Select a research run before loading candidates.', 'error');
    const version = ++state.batchVersion;
    state.batchController?.abort();
    const controller = new AbortController();
    state.batchController = controller;
    $('btn-load-batch-candidates').disabled = true;
    emptyRow($('exec-batch-tbody'), 16, 'Computing candidate execution sensitivity…');
    setStatus('Computing batch candidate execution sensitivity…', 'loading');
    syncContext();
    const params = new URLSearchParams({
        run_id: controls.run.value,
        risk_budget_usd: controls.budget.value,
        fee_profile: controls.fee.value,
        candidate_view: controls.candidateView.value,
        period_scope: controls.period.value,
    });
    try {
        const payload = await fetchJson(`/api/execution-cost-analysis/candidates?${params}`, { signal: controller.signal });
        if (version !== state.batchVersion || controller.signal.aborted) return;
        state.batchRows = payload.candidates || [];
        text('exec-batch-run-label', `${payload.run_id} · ${payload.candidate_view} · ${payload.period_scope}`);
        text('exec-batch-count-label', `${number(payload.count)} candidates evaluated`);
        renderBatchTable();
        setStatus(`Batch comparison ready for ${number(payload.count)} candidates.`, 'success');
    } catch (error) {
        if (version !== state.batchVersion || handleAbort(error)) return;
        emptyRow($('exec-batch-tbody'), 16, error.message || 'Batch candidate analysis failed.');
        setStatus(error.message || 'Batch candidate analysis failed.', 'error');
    } finally {
        if (version === state.batchVersion) $('btn-load-batch-candidates').disabled = false;
    }
}

function selectKnown(control, requested, fallback) {
    const value = requested ?? fallback;
    if (value !== null && value !== undefined && [...control.options].some((item) => item.value === String(value))) control.value = String(value);
}

async function initializeCatalogues() {
    setStatus('Loading execution catalogues…', 'loading');
    const [fees, penalties, research] = await Promise.all([
        fetchJson('/api/replay/fee-profiles'),
        fetchJson('/api/replay/slippage-profiles'),
        fetchJson('/api/research/combinations'),
    ]);
    state.feeProfiles = fees.profiles || [];
    state.penaltyProfiles = penalties.profiles || [];
    state.runs = research.runs || [];

    controls.fee.replaceChildren(...state.feeProfiles.map((profile) => option(profile.name, profile.name.replaceAll('_', ' '))));
    controls.penalty.replaceChildren(...state.penaltyProfiles.map((profile) => option(profile.name, profile.label || `${profile.name.replaceAll('_', ' ')} (${profile.entry_slippage_ticks}t entry)`)));
    controls.target.replaceChildren(...(research.available_targets || []).map((item) => option(item.target_r, `${number(item.target_r, 2)} R · ${number(item.setups)} setups`)));
    if (!controls.target.options.length) controls.target.appendChild(option(2, '2.00 R'));
    controls.run.replaceChildren(...state.runs.map((run) => option(run.run_id, `${run.run_id} · ${number(run.target_r, 2)}R · ${number(run.pareto_candidates || 0)} Pareto`)));

    controls.scope.value = context.scope === 'candidate' ? 'candidate' : 'all';
    selectKnown(controls.target, context.target, 2);
    controls.budget.value = String(context.risk_budget_usd ?? localStorage.getItem('bt_risk_budget_usd') ?? 300);
    selectKnown(controls.fee, context.fee_profile, localStorage.getItem('bt_fee_profile') || 'prop_firm_standard');
    selectKnown(controls.penalty, context.penalty_profile, localStorage.getItem('bt_slippage_profile') || 'moderate');
    selectKnown(controls.candidateView, context.candidate_view, 'pareto');
    selectKnown(controls.period, context.period, 'all');

    const requestedRun = context.run_id || sessionStorage.getItem('bt_execution_run_id');
    selectKnown(controls.run, requestedRun, state.runs[0]?.run_id);
    if (controls.scope.value === 'candidate' && controls.run.value) {
        applyRunTarget();
        await loadCandidates({ preserveDesired: true });
    }
    updateScope();
    setStatus(state.runs.length ? 'Ready to analyze execution costs.' : 'Ready for population analysis. No research runs are available for candidate scope.');
}

function wireEvents() {
    controls.scope.addEventListener('change', async () => {
        updateScope();
        if (controls.scope.value === 'candidate' && controls.run.value && !controls.candidate.options.length) await loadCandidates();
    });
    controls.run.addEventListener('change', async () => {
        invalidateResults();
        applyRunTarget();
        await loadCandidates();
        syncContext();
    });
    controls.candidateView.addEventListener('change', async () => {
        invalidateResults();
        await loadCandidates();
        syncContext();
    });
    [controls.target, controls.budget, controls.fee, controls.penalty, controls.candidate, controls.period].forEach((control) => {
        control.addEventListener('change', () => {
            invalidateResults();
            syncContext();
        });
    });
    $('btn-run-exec-analysis').addEventListener('click', runAnalysis);
    $('btn-load-batch-candidates').addEventListener('click', loadBatchCandidates);
    document.querySelectorAll('#exec-batch-table th.sortable').forEach((header) => {
        header.addEventListener('click', () => {
            const key = header.dataset.sort;
            state.sort = state.sort.key === key ? { key, descending: !state.sort.descending } : { key, descending: true };
            renderBatchTable();
        });
    });
}

async function init() {
    wireEvents();
    try {
        await initializeCatalogues();
        if (hasExecutionQuery && (controls.scope.value !== 'candidate' || controls.candidate.value)) await runAnalysis();
    } catch (error) {
        setStatus(error.message || 'Execution controls could not be initialized.', 'error');
    }
}

init();
