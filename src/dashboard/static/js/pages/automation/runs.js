import { fetchJson } from '../../core/api.js';

const byId = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

let pollTimer = null;

function renderActiveJob(state) {
    const jobBox = byId('auto-active-job');
    if (!state || state.job_state !== 'running') {
        jobBox.hidden = true;
        return;
    }

    jobBox.hidden = false;
    byId('auto-job-title').textContent = `Running Automation: ${state.run_id || 'Deployment search'}`;
    byId('auto-job-sub').textContent = state.message || 'Evaluating configurations…';
    byId('auto-job-progress-fill').style.width = `${state.progress_pct || 0}%`;
    byId('auto-job-stage').textContent = `Stage: ${state.stage_label || state.stage}`;
    byId('auto-job-pct').textContent = `${(state.progress_pct || 0).toFixed(1)}%`;
    const elapsed = state.elapsed_seconds != null ? `${Math.round(state.elapsed_seconds)}s` : '—';
    byId('auto-job-elapsed').textContent = `Elapsed: ${elapsed}`;
}

async function cancelActiveJob() {
    const btn = byId('auto-job-cancel');
    btn.disabled = true;
    btn.textContent = 'Cancelling…';
    try {
        await fetchJson('/api/automation/cancel', { method: 'POST', body: JSON.stringify({}) });
    } catch (err) {
        alert(`Failed to cancel: ${err.message}`);
    } finally {
        setTimeout(pollStatus, 1000);
    }
}

async function pollStatus() {
    try {
        const state = await fetchJson('/api/automation/status');
        renderActiveJob(state);
        if (state.job_state === 'running') {
            if (!pollTimer) {
                pollTimer = setInterval(pollStatus, 2000);
            }
        } else {
            if (pollTimer) {
                clearInterval(pollTimer);
                pollTimer = null;
                loadRuns();
            }
        }
    } catch (err) {
        // silent fail on poll
    }
}

function renderRuns(runs) {
    const statusBox = byId('auto-runs-status');
    const table = byId('auto-runs-table');
    const empty = byId('auto-runs-empty');
    const tbody = byId('auto-runs-body');

    statusBox.hidden = true;
    if (!runs || runs.length === 0) {
        table.hidden = true;
        empty.hidden = false;
        return;
    }

    empty.hidden = true;
    table.hidden = false;
    tbody.replaceChildren();

    runs.forEach((run) => {
        const tr = document.createElement('tr');
        const created = run.created_at ? new Date(run.created_at).toLocaleString() : '—';
        const totalConfigs = run.total_configurations != null ? run.total_configurations.toLocaleString() : '—';
        const runtime = run.runtime_seconds != null ? `${Math.round(run.runtime_seconds)}s` : '—';
        const legacy = Number(run.automation_version || 1) < 2;
        const source = run.config?.source || {};
        let candidates;
        let sourceText;
        if (legacy) {
            const setupId = run.config?.setup_definition_id || run.setup_definition_id || '—';
            const setupName = run.metadata?.setup_name;
            candidates = setupName ? `<strong>${esc(setupName)}</strong><br>${esc(setupId)}` : `<strong>${esc(setupId)}</strong>`;
            sourceText = 'Earlier run: one setup, Direction and Risk searched';
        } else {
            const n = run.candidate_count ?? run.metadata?.candidate_count ?? 0;
            candidates = `<strong>${Number(n).toLocaleString()}</strong> fixed Research candidate${n === 1 ? '' : 's'}`;
            if (source.mode === 'research_run') {
                const label = { pareto: 'Pareto', all_retained: 'All retained', selected: 'Selected' }[source.selection] || source.selection;
                sourceText = `Research run <a href='/research/v2/runs/${encodeURIComponent(source.research_run_id)}'>${esc(source.research_run_id)}</a> · ${esc(label)}`;
            } else if (source.mode === 'research_result') {
                sourceText = `Research result in <a href='/research/v2/runs/${encodeURIComponent(source.research_run_id)}'>${esc(source.research_run_id)}</a>`;
            } else {
                sourceText = 'Chosen manually';
            }
        }

        tr.innerHTML = `
            <td>${esc(created)}</td>
            <td>${candidates}</td>
            <td>${sourceText}</td>
            <td>${esc(totalConfigs)}</td>
            <td><span class='badge badge-success'>${esc(run.status)}</span></td>
            <td>${esc(runtime)}</td>
            <td><a class='btn btn-secondary btn-sm' href='/automation/runs/${encodeURIComponent(run.run_id)}'>Open</a></td>
        `;
        tbody.append(tr);
    });
}

async function loadRuns() {
    try {
        const data = await fetchJson('/api/automation/runs');
        renderRuns(data.runs || []);
    } catch (err) {
        const statusBox = byId('auto-runs-status');
        statusBox.textContent = `Failed to load runs: ${err.message}`;
        statusBox.dataset.tone = 'error';
    }
}

async function init() {
    byId('auto-job-cancel').addEventListener('click', cancelActiveJob);
    await pollStatus();
    await loadRuns();
}

init();
