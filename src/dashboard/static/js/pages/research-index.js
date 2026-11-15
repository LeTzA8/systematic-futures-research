import {
    fetchJson, formatDuration, formatNumber, formatRunLabel, formatTimestamp,
    isCombinationRunning, renderJobProgress, setStatus,
} from './research-common.js';

const status = document.getElementById('research-landing-status');
const body = document.getElementById('research-runs-body');
const activePanel = document.getElementById('research-active-job');

function cell(row, value) {
    const td = document.createElement('td');
    td.textContent = value;
    row.appendChild(td);
}

function renderRuns(runs) {
    body.replaceChildren();
    document.getElementById('research-run-count').textContent = `${formatNumber(runs.length)} runs`;
    if (!runs.length) {
        const row = body.insertRow();
        const td = row.insertCell();
        td.colSpan = 10;
        td.textContent = 'No saved research runs yet.';
        return;
    }
    runs.forEach((run) => {
        const row = document.createElement('tr');
        const runCell = document.createElement('td');
        const link = document.createElement('a');
        link.className = 'research-run-link';
        link.href = `/research/runs/${encodeURIComponent(run.run_id)}`;
        link.textContent = run.run_label || formatRunLabel(run) || run.run_id;
        const idSpan = document.createElement('div');
        idSpan.className = 'research-run-subid text-muted';
        idSpan.style.fontSize = '0.75rem';
        idSpan.style.fontFamily = 'monospace';
        idSpan.textContent = run.run_id;
        runCell.append(link, idSpan);
        row.appendChild(runCell);
        cell(row, `${Number(run.target_r).toFixed(2)}R`);
        cell(row, `${run.discovery_start || 'start'} → ${run.discovery_end} (${formatNumber(run.discovery_setups)})`);
        cell(row, `${run.confirmation_start} → ${run.confirmation_end || 'end'} (${formatNumber(run.confirmation_setups)})`);
        cell(row, formatNumber(run.candidates_evaluated));
        cell(row, formatNumber(run.eligible_candidates));
        cell(row, formatNumber(run.pareto_candidates));
        cell(row, formatNumber(run.confirmation_candidates));
        cell(row, formatDuration(run.runtime_seconds));
        cell(row, formatTimestamp(run.created_at));
        body.appendChild(row);
    });
}

async function refresh() {
    try {
        const data = await fetchJson('/api/research/combinations');
        renderRuns(data.runs || []);
        if (isCombinationRunning(data.active_status)) {
            activePanel.hidden = false;
            renderJobProgress(activePanel.querySelector('[data-job-progress]'), data.active_status);
            setStatus(status, 'A research job is active. This list refreshes when it completes.', 'loading');
            window.setTimeout(refresh, 1000);
        } else {
            activePanel.hidden = true;
            setStatus(status, `${formatNumber((data.runs || []).length)} saved runs · ${data.dataset?.label || 'Canonical Setup Dataset'}`, 'success');
        }
    } catch (error) {
        setStatus(status, error.message || 'Research runs could not be loaded.', 'error');
    }
}

refresh();
