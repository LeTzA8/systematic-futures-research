import {
    fetchJson, formatDuration, formatNumber, formatPercent,
    formatR, formatTimestamp, metric, renderJobProgress, setStatus,
} from './research-common.js';

const status = document.getElementById('walkforward-status');
const form = document.getElementById('walkforward-form');
const progress = document.getElementById('wf-progress');
const cancelButton = document.getElementById('wf-cancel');
let timer = null;

function isRunning(state) {
    const value = String(state?.status || '').toUpperCase();
    return value && !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(value);
}

function config() {
    return {
        target_r: Number(document.getElementById('wf-target').value),
        start_test_year: Number(document.getElementById('wf-start-year').value),
        end_test_year: Number(document.getElementById('wf-end-year').value),
        max_depth: Number(document.getElementById('wf-max-depth').value),
        min_total: Number(document.getElementById('wf-min-total').value),
        min_decided: Number(document.getElementById('wf-min-decided').value),
        min_retained_pct: Number(document.getElementById('wf-min-retained').value),
        top_k: Number(document.getElementById('wf-top-k').value),
    };
}

async function renderState(state) {
    progress.hidden = false;
    renderJobProgress(progress, state);
    const running = isRunning(state);
    document.getElementById('wf-run').disabled = running;
    cancelButton.hidden = !running;
    if (running) {
        setStatus(status, `${state.status}: ${state.message}`, 'loading');
        timer = window.setTimeout(pollStatus, 900);
    } else if (state.status === 'COMPLETE' || (state.wf_run_id && !state.status)) {
        setStatus(status, `Walk-forward run ${state.wf_run_id || state.result?.wf_run_id} complete.`, 'success');
        await loadRuns(state.wf_run_id || state.result?.wf_run_id);
    } else if (state.status === 'FAILED' || state.status === 'CANCELLED') {
        setStatus(status, state.error || state.message, 'error');
    }
}

async function pollStatus() {
    try { await renderState(await fetchJson('/api/research/walkforward/status')); }
    catch (error) { setStatus(status, error.message || 'Walk-forward status unavailable.', 'error'); }
}

function cell(row, value) { const item = document.createElement('td'); item.textContent = value ?? '—'; row.appendChild(item); }

async function loadDetail(runId) {
    const panel = document.getElementById('wf-detail-panel');
    panel.hidden = false;
    document.getElementById('wf-detail-title').textContent = `Walk-Forward ${runId}`;
    try {
        const run = await fetchJson(`/api/research/walkforward/runs/${encodeURIComponent(runId)}`);
        const aggregate = run.aggregate_oos || {};
        document.getElementById('wf-detail-summary').replaceChildren(
            metric('Folds', formatNumber(run.total_folds)),
            metric('Years', `${run.start_test_year}–${run.end_test_year}`),
            metric('Runtime', formatDuration(run.runtime_seconds)),
            metric('Aggregate OOS N', formatNumber(aggregate.decided ?? aggregate.total_decided)),
            metric('Aggregate OOS WR', formatPercent(aggregate.win_rate)),
            metric('Aggregate OOS Exp', formatR(aggregate.expectancy_r)),
            metric('Recurring structures', formatNumber(run.recurrence ? Object.keys(run.recurrence).length : 0)),
            metric('Threshold summaries', formatNumber(run.threshold_stability ? Object.keys(run.threshold_stability).length : 0)),
        );
        const body = document.getElementById('wf-results-body');
        body.replaceChildren(...(run.results || []).map((result) => {
            const row = document.createElement('tr');
            [result.fold_idx, result.train_end_year, result.test_year, result.candidate_id, result.filter_description, formatR(result.train_expectancy_r), formatNumber(result.test_decided), formatPercent(result.test_win_rate), formatR(result.test_expectancy_r)].forEach((value) => cell(row, value));
            return row;
        }));
        panel.scrollIntoView({ behavior: 'smooth', block: 'start' });
    } catch (error) { setStatus(status, error.message || `Could not load ${runId}.`, 'error'); }
}

async function loadRuns(openRunId = null) {
    const runs = await fetchJson('/api/research/walkforward/runs');
    const body = document.getElementById('wf-runs-body');
    body.replaceChildren();
    if (!runs.length) {
        const row = body.insertRow(); const item = row.insertCell(); item.colSpan = 5; item.textContent = 'No stored walk-forward runs.';
    }
    runs.forEach((run) => {
        const row = document.createElement('tr');
        const first = document.createElement('td');
        const button = document.createElement('button');
        button.type = 'button'; button.className = 'research-run-link'; button.textContent = run.wf_run_id; button.addEventListener('click', () => loadDetail(run.wf_run_id));
        first.appendChild(button); row.appendChild(first);
        cell(row, `${run.start_test_year}–${run.end_test_year}`); cell(row, formatNumber(run.total_folds)); cell(row, formatDuration(run.runtime_seconds)); cell(row, formatTimestamp(run.created_at));
        body.appendChild(row);
    });
    if (openRunId) await loadDetail(openRunId);
    return runs;
}

async function launch(event) {
    event.preventDefault();
    if (!form.reportValidity()) return;
    setStatus(status, 'Launching walk-forward research…', 'loading');
    try {
        const state = await fetchJson('/api/research/walkforward/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(config()) });
        if (state.wf_run_id && !state.status) state.status = 'COMPLETE';
        await renderState(state);
    } catch (error) {
        if (error.payload?.active_status) await renderState(error.payload.active_status);
        else setStatus(status, error.message || 'Walk-forward launch failed.', 'error');
    }
}

async function cancel() {
    cancelButton.disabled = true;
    setStatus(status, 'Cancelling walk-forward run…', 'loading');
    try { await fetchJson('/api/research/walkforward/cancel', { method: 'POST' }); await pollStatus(); }
    catch (error) { setStatus(status, error.message || 'Cancellation failed.', 'error'); }
    finally { cancelButton.disabled = false; }
}

async function init() {
    form.addEventListener('submit', launch);
    cancelButton.addEventListener('click', cancel);
    try {
        const [, active] = await Promise.all([loadRuns(), fetchJson('/api/research/walkforward/status')]);
        if (isRunning(active)) await renderState(active);
        else setStatus(status, 'Walk-forward workspace ready.', 'success');
    } catch (error) { setStatus(status, error.message || 'Walk-forward workspace unavailable.', 'error'); }
}

window.addEventListener('beforeunload', () => { if (timer) clearTimeout(timer); });
init();
