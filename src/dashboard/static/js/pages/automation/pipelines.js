import { fetchJson } from '../../core/api.js';
import { automationRunHref, esc, pipelineHref, pipelineStatusLabel, researchRunHref } from './shared.js';

// Research → Automation pipelines: a history of the orchestrations. A row links to its Research run and its Automation run; the
// results themselves live in Research and Automation and are never copied here.

const byId = (id) => document.getElementById(id);
let timer = null;

const stageText = (status) => ({ pending: 'Pending', running: 'Running', complete: 'Complete', failed: 'Failed', cancelled: 'Cancelled' }[status] || status);

function row(p) {
    const tr = document.createElement('tr');
    tr.dataset.pipeline = p.pipeline_id;
    const researchLink = p.research_run_id ? `<br><small><a href='${researchRunHref(p.research_run_id)}'>${esc(p.research_run_id)}</a></small>` : '';
    const automationLink = p.automation_href ? `<br><small><a href='${p.automation_href}'>${esc(p.automation_run_id)}</a></small>` : '';
    tr.innerHTML = `
        <td>${esc(p.created_at ? new Date(p.created_at).toLocaleString() : '—')}</td>
        <td><a href='${pipelineHref(p.pipeline_id)}'>${esc(p.pipeline_id)}</a><br><small>${p.selection === 'pareto' ? 'Pareto' : 'All retained'}${p.auto_build_coverage ? ' · auto-build replay' : ''}</small></td>
        <td data-col='research'>${esc(stageText(p.research_status))}${researchLink}</td>
        <td data-col='candidates'>${p.candidate_count != null ? `${Number(p.candidate_count).toLocaleString()} unique candidates<br><small>${esc(p.candidate_text || '')}</small>` : '—'}</td>
        <td data-col='automation'>${esc(stageText(p.automation_status))}${automationLink}</td>
        <td data-col='final'><span class='pipeline-status-badge' data-state='${esc(p.job_status)}'>${esc(pipelineStatusLabel(p.status))}</span></td>
        <td><a class='btn btn-secondary btn-sm' href='${pipelineHref(p.pipeline_id)}'>Open</a></td>`;
    return tr;
}

async function load() {
    const status = byId('pipe-list-status');
    try {
        const data = await fetchJson('/api/automation/pipelines');
        const list = data.pipelines || [];
        status.hidden = true;
        byId('pipe-table').hidden = list.length === 0;
        byId('pipe-empty').hidden = list.length > 0;
        byId('pipe-body').replaceChildren(...list.map(row));
        const busy = list.some((p) => ['RUNNING', 'WAITING'].includes(p.job_status));
        if (busy && !timer) timer = setInterval(load, 3000);
        if (!busy && timer) {
            clearInterval(timer);
            timer = null;
        }
    } catch (err) {
        status.hidden = false;
        status.dataset.tone = 'error';
        status.textContent = `Failed to load pipelines: ${err.message}`;
    }
}

load();
