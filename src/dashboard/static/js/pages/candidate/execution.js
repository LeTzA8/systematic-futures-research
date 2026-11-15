import { readQuery, writeQuery } from '../../core/url.js';
import { renderAnalysis } from '../execution-render.js';
import {
    clearState, el, fetchJson, lensBadges, parsePeriod, periodLabel, renderState, startCandidateWorkspace,
} from './shared.js';

// Candidate context comes from the path; the target is locked to the run by the API
// (no target_r is sent). Outcomes are the canonical original, unmanaged ones.

const $ = (id) => document.getElementById(id);
const query = readQuery();
const root = $('candidate-execution');
const stateBox = $('cand-exec-state');
const results = $('cand-exec-results');
const controls = {
    period: $('cand-exec-period'),
    target: $('cand-exec-target'),
    budget: $('cand-exec-budget'),
    fee: $('cand-exec-fee-profile'),
    penalty: $('cand-exec-penalty-profile'),
};
const state = {
    ctx: null,
    feeProfiles: [],
    penaltyProfiles: [],
    catalogues: null,
    version: 0,
    controller: null,
};

function option(value, label) {
    const node = el('option', '', label);
    node.value = String(value);
    return node;
}

function selectKnown(control, requested, fallback) {
    const values = [...control.options].map((item) => item.value);
    const value = [requested, fallback].find((candidate) => candidate != null && values.includes(String(candidate)));
    if (value != null) control.value = String(value);
}

function describeProfiles() {
    const fee = state.feeProfiles.find((profile) => profile.name === controls.fee.value);
    const penalty = state.penaltyProfiles.find((profile) => profile.name === controls.penalty.value);
    $('cand-exec-fee-description').textContent = fee?.description || '';
    $('cand-exec-penalty-description').textContent = penalty?.description || '';
}

async function loadCatalogues() {
    const [fees, penalties] = await Promise.all([
        fetchJson('/api/replay/fee-profiles'),
        fetchJson('/api/replay/slippage-profiles'),
    ]);
    state.feeProfiles = fees.profiles || [];
    state.penaltyProfiles = penalties.profiles || [];
    controls.fee.replaceChildren(...state.feeProfiles.map((profile) => option(profile.name, profile.name.replaceAll('_', ' '))));
    controls.penalty.replaceChildren(...state.penaltyProfiles.map((profile) => option(profile.name, profile.label || `${profile.name.replaceAll('_', ' ')} (${profile.entry_slippage_ticks}t entry)`)));
    controls.period.value = parsePeriod(query.period, 'confirmation');
    const budget = Number(query.risk_budget_usd ?? localStorage.getItem('bt_risk_budget_usd') ?? 300);
    controls.budget.value = String(Number.isFinite(budget) && budget > 0 ? budget : 300);
    selectKnown(controls.fee, query.fee_profile, localStorage.getItem('bt_fee_profile') || 'prop_firm_standard');
    selectKnown(controls.penalty, query.penalty_profile, localStorage.getItem('bt_slippage_profile') || 'moderate');
    describeProfiles();
}

function syncUrl() {
    writeQuery({
        period: controls.period.value,
        risk_budget_usd: controls.budget.value,
        fee_profile: controls.fee.value,
        penalty_profile: controls.penalty.value,
    });
    localStorage.setItem('bt_risk_budget_usd', controls.budget.value);
    localStorage.setItem('bt_fee_profile', controls.fee.value);
    localStorage.setItem('bt_slippage_profile', controls.penalty.value);
    state.ctx?.refreshLinks?.();
}

function renderUntestedNotice(ctx) {
    const notice = $('cand-exec-untested-notice');
    const show = ctx.candidate && !ctx.candidate.confirmation_evaluated && controls.period.value !== 'discovery';
    notice.hidden = !show;
    if (show) {
        notice.replaceChildren(
            el('strong', '', 'Not confirmation-tested at search time'),
            el('p', '', 'This candidate was not selected for confirmation. Confirmation-period cost results are post-hoc diagnostics, not part of the frozen selection.'),
        );
    }
}

async function runAnalysis() {
    const ctx = state.ctx;
    if (!ctx?.candidate || state.catalogues !== true) return;
    const version = ++state.version;
    state.controller?.abort();
    state.controller = null;
    renderUntestedNotice(ctx);
    const budget = Number(controls.budget.value);
    if (!Number.isFinite(budget) || budget <= 0) {
        results.hidden = true;
        renderState(stateBox, 'error', 'Risk budget must be a positive number', 'Enter a USD risk budget greater than zero.');
        return;
    }
    syncUrl();
    const controller = new AbortController();
    state.controller = controller;
    results.hidden = true;
    renderState(stateBox, 'loading', 'Computing execution costs…', `${periodLabel(controls.period.value)} · $${budget.toLocaleString()} risk · ${controls.fee.value} · ${controls.penalty.value}`);
    const params = new URLSearchParams({
        scope: 'candidate',
        run_id: ctx.runId,
        candidate_id: ctx.candidateId,
        period_scope: controls.period.value,
        risk_budget_usd: controls.budget.value,
        fee_profile: controls.fee.value,
        slippage_profile: controls.penalty.value,
    });
    try {
        const payload = await fetchJson(`/api/execution-cost-analysis?${params}`, { signal: controller.signal });
        if (version !== state.version || controller.signal.aborted) return;
        if (!payload?.available || !payload.analysis) {
            renderState(stateBox, 'no-data', 'Execution data is not available for this candidate', payload?.error || 'The execution analysis returned no result.');
            return;
        }
        renderAnalysis(payload);
        clearState(stateBox);
        results.hidden = false;
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.version) return;
        results.hidden = true;
        renderState(stateBox, 'error', 'Execution analysis failed', error.message);
    }
}

function wireControls() {
    [controls.period, controls.budget, controls.fee, controls.penalty].forEach((control) => {
        control.addEventListener('change', () => {
            describeProfiles();
            runAnalysis();
        });
    });
}

state.catalogues = loadCatalogues().then(() => true).catch((error) => {
    state.catalogueError = error;
    return false;
});
wireControls();

startCandidateWorkspace({
    onLoading() {
        renderState(stateBox, 'loading', 'Loading candidate context…');
    },
    async onContext(ctx) {
        state.ctx = ctx;
        controls.target.value = `${Number(ctx.run.target_r).toFixed(2)} R · locked to ${ctx.runId}`;
        $('cand-exec-semantics').replaceChildren(el('span', '', 'Showing'), ...lensBadges(ctx.displayed));
        state.catalogues = await state.catalogues;
        if (state.catalogues !== true) {
            renderState(stateBox, 'error', 'Execution catalogues could not be loaded', state.catalogueError?.message || 'Fee or penalty profiles are unavailable.');
            return;
        }
        runAnalysis();
    },
    onContextError(ctx, failure) {
        const box = el('div');
        renderState(box, failure.kind, failure.title, failure.message, failure.action);
        root.replaceChildren(box);
    },
});
