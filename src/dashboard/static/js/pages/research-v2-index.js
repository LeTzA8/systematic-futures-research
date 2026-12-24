import { fetchJson } from '../core/api.js';
import { escapeHtml } from '../core/format.js';

const byId = (id) => document.getElementById(id);
const text = (value) => value == null ? '—' : String(value);
const num = (value) => Number(value || 0).toLocaleString();

let pollTimer = null;

function renderJob(job) {
    const node = byId('research-v2-active');
    const running = job && !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(job.status);
    node.hidden = !running;
    if (!running) return;
    const cancelling = job.job_state === 'cancelling';
    node.innerHTML = `<div class='research-section-heading'><div><p class='research-kicker'>Research running</p><h2>${escapeHtml(text(job.stage_label))}</h2></div><strong>${escapeHtml(text(job.progress_pct))}%</strong></div>
        <div class='research-progress-track'><div class='research-progress-bar' style='width:${Math.min(100, Math.max(0, Number(job.progress_pct) || 0))}%'></div></div>
        <p>${escapeHtml(text(job.message))}</p><p class='research-note'>Elapsed ${Math.round(job.elapsed_seconds || 0)}s${job.estimated_remaining_seconds ? ` · estimated ${Math.round(job.estimated_remaining_seconds)}s remaining` : ''}</p>
        <div class='research-actions'><button id='research-v2-cancel' class='btn btn-secondary btn-sm' type='button' ${cancelling ? 'disabled' : ''}>${cancelling ? 'Cancelling…' : 'Cancel run'}</button></div>`;
    byId('research-v2-cancel').addEventListener('click', async () => {
        try { await fetchJson('/api/research/v2/cancel', { method: 'POST' }); } catch (_) { /* the next poll shows the real state */ }
        poll();
    });
}

async function poll() {
    window.clearTimeout(pollTimer);
    try {
        const job = await fetchJson('/api/research/v2/status');
        const wasRunning = !byId('research-v2-active').hidden;
        renderJob(job);
        const running = !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(job.status);
        if (running) pollTimer = window.setTimeout(poll, 2000);
        else if (wasRunning) load();                            // it just finished: show the new run
    } catch (_) { pollTimer = window.setTimeout(poll, 5000); }
}

function renderRuns(runs) {
    byId('research-v2-count').textContent = `${num(runs.length)} run${runs.length === 1 ? '' : 's'}`;
    const body = byId('research-v2-runs');
    if (!runs.length) {
        body.innerHTML = `<tr><td colspan='9'>No research runs yet. <a href='/research/v2/new'>Start the first one</a>.</td></tr>`;
        return;
    }
    body.replaceChildren(...runs.map((run) => {
        const s = run.summary;
        const row = document.createElement('tr');
        row.innerHTML = `<td><a href='/research/v2/runs/${encodeURIComponent(run.run_id)}'>${escapeHtml(run.run_id)}</a></td>
            <td>+${escapeHtml(text(s.target_r))}R · ${escapeHtml(text(s.penalty_profile))}</td><td>${escapeHtml(num(s.risk_policies))}</td>
            <td>${escapeHtml((s.directions || []).join(' / '))}</td><td>${escapeHtml(num(s.unique_setups))}</td><td>${escapeHtml(num(s.frozen))}</td>
            <td>${escapeHtml(text(s.discovery.start))} → ${escapeHtml(text(s.discovery.end))}</td><td>${escapeHtml(text(s.confirmation.start))} → ${escapeHtml(text(s.confirmation.end))}</td>
            <td>${run.runtime_seconds == null ? '—' : `${Math.round(run.runtime_seconds)}s`}</td>`;
        return row;
    }));
}

async function load() {
    const status = byId('research-v2-status');
    try {
        const data = await fetchJson('/api/research/v2');
        renderJob(data.active_status);
        renderRuns(data.runs || []);
        status.hidden = true;
        if (data.active_status && !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(data.active_status.status)) pollTimer = window.setTimeout(poll, 2000);
    } catch (error) {
        status.textContent = error.message || 'Unable to load research runs.';
        status.dataset.tone = 'error';
    }
}

load();
