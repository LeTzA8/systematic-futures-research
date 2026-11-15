import {
    fetchJson, formatDuration, formatNumber, isCombinationRunning,
    metric, renderJobProgress, setStatus,
} from './research-common.js';
import {
    clearFixedRResults,
    isFixedRResultsMissing,
    showFixedRResultsUnavailable,
} from '../core/fixed-r-results.js';

const status = document.getElementById('research-new-status');
const form = document.getElementById('research-experiment-form');
const estimatePanel = document.getElementById('research-estimate-panel');
const progressPanel = document.getElementById('research-progress-panel');
const progressRoot = progressPanel.querySelector('[data-job-progress]');
const cancelButton = document.getElementById('research-cancel');
const targetGenPanel = document.getElementById('research-target-generate-panel');
const fixedRCard = document.getElementById('research-fixed-r-card');
let pollTimer = null;
let lastRunId = null;

function value(id) { return document.getElementById(id).value; }

function configuration() {
    return {
        dataset_id: value('research-dataset'),
        target_r: Number(value('research-target')),
        discovery_end: value('research-discovery-end'),
        max_depth: Number(value('research-max-depth')),
        min_total: Number(value('research-min-total')),
        min_decided: Number(value('research-min-decided')),
        min_retained_pct: Number(value('research-min-retained')),
        top_k: Number(value('research-top-k')),
        backend: value('research-backend'),
        force: document.getElementById('research-force').checked,
    };
}

function renderEstimate(plan) {
    estimatePanel.hidden = false;
    document.getElementById('research-estimate-total').textContent = `${formatNumber(plan.total_candidates)} combinations`;
    document.getElementById('research-estimate-metrics').replaceChildren(
        metric('Dataset', plan.dataset?.label || 'Canonical Setup Dataset'),
        metric('All setups', formatNumber(plan.loaded_setups)),
        metric('Discovery setups', formatNumber(plan.split.discovery_setups)),
        metric('Confirmation setups', formatNumber(plan.split.confirmation_setups)),
        metric('Predicates', formatNumber(plan.predicate_count)),
        metric('Dropped predicates', formatNumber(plan.dropped_predicates?.length || 0)),
    );
    document.getElementById('research-period-preview').textContent = `Discovery: ${plan.split.discovery_start} → ${plan.split.discovery_end} (${formatNumber(plan.split.discovery_setups)}) · Confirmation: ${plan.split.confirmation_start} → ${plan.split.confirmation_end} (${formatNumber(plan.split.confirmation_setups)})`;
    document.getElementById('research-depth-estimate').replaceChildren(...(plan.search_space || []).map((depth) => {
        const card = document.createElement('div');
        card.className = 'research-depth-card';
        card.textContent = `Depth ${depth.depth}: ${formatNumber(depth.after_pruning)} after pruning · ${formatNumber(depth.theoretical)} theoretical`;
        return card;
    }));
    const warnings = document.getElementById('research-estimate-warnings');
    warnings.replaceChildren(...(plan.warnings || []).map((warning) => {
        const item = document.createElement('p');
        item.className = 'research-warning';
        item.textContent = warning;
        return item;
    }));
}

function stopPolling() {
    if (pollTimer) window.clearTimeout(pollTimer);
    pollTimer = null;
}

function renderCompletion(state) {
    const completion = document.getElementById('research-completion');
    completion.hidden = false;
    const result = state.result || state;
    const title = document.createElement('h3');
    title.textContent = 'Research Complete';
    const summary = document.createElement('p');
    summary.textContent = `${formatDuration(state.runtime_seconds ?? result.runtime_seconds)} · ${formatNumber(result.candidates_evaluated)} evaluated · ${formatNumber(result.eligible_candidates)} eligible · ${formatNumber(result.pareto_candidates)} Pareto · ${formatNumber(result.confirmation_candidates)} confirmation-tested`;
    const link = document.createElement('a');
    link.className = 'btn btn-primary';
    link.textContent = 'View Run Results';
    link.href = `/research/runs/${encodeURIComponent(state.run_id || result.run_id)}`;
    completion.replaceChildren(title, summary, link);
}

async function handleJobState(state) {
    progressPanel.hidden = false;
    renderJobProgress(progressRoot, state);
    lastRunId = state.run_id || state.result?.run_id || lastRunId;
    const running = isCombinationRunning(state);
    document.getElementById('research-run').disabled = running;
    document.getElementById('research-estimate').disabled = running;
    cancelButton.hidden = !running;
    if (running) {
        setStatus(status, `${state.stage_label || state.status}: ${state.message || ''}`, 'loading');
        stopPolling();
        pollTimer = window.setTimeout(pollStatus, 700);
    } else if (state.status === 'COMPLETE' || (state.run_id && !state.status)) {
        setStatus(status, `Research complete: ${state.run_id || state.result?.run_id}`, 'success');
        renderCompletion(state);
    } else if (state.status === 'CANCELLED') {
        setStatus(status, 'Research job cancelled.', 'error');
    } else if (state.status === 'FAILED') {
        setStatus(status, state.error || state.message || 'Research job failed.', 'error');
    }
}

async function pollStatus() {
    try { await handleJobState(await fetchJson('/api/research/combinations/status')); }
    catch (error) { setStatus(status, error.message || 'Could not reconnect to the active job.', 'error'); }
}

async function estimate() {
    setStatus(status, 'Planning search space…', 'loading');
    try {
        const plan = await fetchJson('/api/research/combinations/estimate', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(configuration()),
        });
        renderEstimate(plan);
        setStatus(status, `Estimate ready: ${formatNumber(plan.total_candidates)} candidate combinations.`, 'success');
    } catch (error) { setStatus(status, error.message || 'Estimate failed.', 'error'); }
}

async function launch(event) {
    event.preventDefault();
    if (!form.reportValidity()) return;
    document.getElementById('research-completion').hidden = true;
    setStatus(status, 'Launching combination research…', 'loading');
    document.getElementById('research-run').disabled = true;
    try {
        const state = await fetchJson('/api/research/combinations/run', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(configuration()),
        });
        if (state.already_existed || (state.run_id && !state.status)) state.status = 'COMPLETE';
        await handleJobState(state);
    } catch (error) {
        const active = error.payload?.active_status;
        if (active) await handleJobState(active);
        else setStatus(status, error.message || 'Research launch failed.', 'error');
        document.getElementById('research-run').disabled = false;
    }
}

async function cancel() {
    cancelButton.disabled = true;
    setStatus(status, 'Cancelling… waiting for the worker to confirm.', 'loading');
    try {
        await fetchJson('/api/research/combinations/cancel', { method: 'POST' });
        await pollStatus();
    } catch (error) { setStatus(status, error.message || 'Cancellation failed.', 'error'); }
    finally { cancelButton.disabled = false; }
}

function populate(data) {
    const dataset = document.getElementById('research-dataset');
    dataset.replaceChildren(...(data.datasets || []).map((entry) => {
        const option = document.createElement('option'); option.value = entry.id; option.textContent = entry.label; return option;
    }));
    const target = document.getElementById('research-target');
    target.replaceChildren(...(data.available_targets || []).map((entry) => {
        const option = document.createElement('option'); option.value = entry.target_r; option.textContent = `${entry.target_r}R · ${formatNumber(entry.setups)} setups`; return option;
    }));
    if ([...target.options].some((entry) => Number(entry.value) === 2)) target.value = '2';
    const defaults = data.defaults;
    document.getElementById('research-discovery-end').value = defaults.discovery_end;
    const depth = document.getElementById('research-max-depth');
    depth.replaceChildren(...Array.from({ length: defaults.max_supported_depth }, (_, index) => {
        const option = document.createElement('option'); option.value = index + 1; option.textContent = index + 1; return option;
    }));
    depth.value = defaults.max_depth;
    document.getElementById('research-min-total').value = defaults.min_total;
    document.getElementById('research-min-decided').value = defaults.min_decided;
    document.getElementById('research-min-retained').value = defaults.min_retained_pct;
    document.getElementById('research-top-k').value = defaults.top_k;
    document.getElementById('research-backend').value = defaults.backend;
}

async function init() {
    document.getElementById('research-estimate').addEventListener('click', estimate);
    form.addEventListener('submit', launch);
    cancelButton.addEventListener('click', cancel);

    const newTargetBtn = document.getElementById('research-target-new-btn');
    const customTargetInput = document.getElementById('research-custom-target-input');
    const customTargetCheck = document.getElementById('research-custom-target-check');
    const customTargetCancel = document.getElementById('research-custom-target-cancel');

    if (newTargetBtn && targetGenPanel) {
        newTargetBtn.addEventListener('click', () => {
            targetGenPanel.hidden = false;
            customTargetInput.focus();
        });
        customTargetCancel?.addEventListener('click', () => {
            targetGenPanel.hidden = true;
            clearFixedRResults(fixedRCard);
        });
        customTargetCheck?.addEventListener('click', async () => {
            const targetVal = Number(customTargetInput.value);
            if (!Number.isFinite(targetVal) || targetVal <= 0) {
                setStatus(status, 'Please enter a valid positive target R (e.g. 2.5).', 'error');
                return;
            }
            showFixedRResultsUnavailable(fixedRCard, { target_r: targetVal, reason: 'fixed_r_missing' }, {
                onComplete: async () => {
                    const refreshed = await fetchJson('/api/research/combinations');
                    populate(refreshed);
                    const targetSelect = document.getElementById('research-target');
                    if (targetSelect) targetSelect.value = String(targetVal);
                    targetGenPanel.hidden = true;
                    setStatus(status, `Target +${targetVal}R results generated and selected.`, 'success');
                },
            });
        });
    }

    try {
        const data = await fetchJson('/api/research/combinations');
        populate(data);
        if (isCombinationRunning(data.active_status)) await handleJobState(data.active_status);
        else setStatus(status, 'Configuration ready. Estimate the search before launching.', 'success');
    } catch (error) { setStatus(status, error.message || 'Configuration could not be loaded.', 'error'); }
}

window.addEventListener('beforeunload', stopPolling);
init();
