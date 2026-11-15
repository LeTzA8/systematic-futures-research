import { fetchJson } from '../../core/api.js';
import { automationRunHref, esc, pipelineStatusLabel, researchRunHref } from './shared.js';

// One Research → Automation pipeline: a stage timeline built from what the server persisted and from the live jobs. The page decides
// nothing: every button posts one named action and the pipeline's state machine accepts or refuses it.

const root = document.querySelector('[data-automation-page="pipeline"]');
const pipelineId = root.dataset.pipelineId;
const byId = (id) => document.getElementById(id);
const fmt = (n) => Number(n ?? 0).toLocaleString();
let timer = null;
let current = null;

const MARKS = { complete: '✓', running: '●', waiting: '!', failed: '✗', cancelled: '–', pending: '' };
const ACTION_LABELS = {
    cancel: 'Cancel pipeline', retry_research: 'Retry Research', retry_automation: 'Retry Automation', restart: 'Restart pipeline',
};

function bar(pct) {
    if (pct == null) return '';
    return `<div class='pipeline-bar' role='progressbar' aria-valuemin='0' aria-valuemax='100' aria-valuenow='${pct}'><span style='width:${Math.max(0, Math.min(100, pct))}%'></span></div>`;
}

function researchBody(stage, view) {
    const lines = [];
    if (stage.run_id) lines.push(`<span>Research run <a href='${stage.href}'>${esc(stage.run_id)}</a>${stage.existing ? ' <small>(an identical run already existed and was reused)</small>' : ''}</span>`);
    if (stage.status === 'running') lines.push(bar(stage.progress_pct), `<small>${esc(stage.message || 'Running…')}${stage.progress_pct != null ? ` · ${stage.progress_pct}%` : ''}</small>`);
    return lines.join('');
}

function candidatesBody(stage, view) {
    const s = stage.summary;
    if (!s) return '';
    const link = `/automation/new?source=research_runs&research_runs=${encodeURIComponent(view.research_run_id)}&selection=${encodeURIComponent(s.selection)}`;
    return `<span data-candidates>${esc(s.text)}</span>
        <small>${esc(s.selection_label)} · pool ${esc(s.pool_id)} · ${fmt(s.duplicate_count)} semantic duplicate${s.duplicate_count === 1 ? '' : 's'}</small>
        <small><a href='${link}'>Open this candidate pool in the Automation planner</a></small>`;
}

function planTable(plan) {
    const steps = plan?.steps || [];
    if (!steps.length) return '';
    return `<div class='research-table-wrap'><table id='pipe-coverage-plan'><thead><tr><th>Replay layer</th><th>Role</th><th>Opportunities</th><th>Stored</th><th>Missing</th></tr></thead><tbody>
        ${steps.map((s) => `<tr data-step='${esc(s.key)}'><td>${esc(s.label)}</td><td>${s.role === 'prerequisite' ? 'Prerequisite' : 'Requested'}</td>
            <td>${fmt(s.matched)}</td><td>${fmt(s.covered)}</td><td>${fmt(s.missing)}</td></tr>`).join('')}</tbody></table></div>`;
}

function coverageBody(stage, view) {
    const lines = [];
    if (stage.status === 'running' && stage.build) {
        const b = stage.build;
        lines.push(`<strong>Building replay</strong>`, bar(b.progress_pct), `<small>${esc(b.message || '')} · layers ${fmt(b.completed_work)} / ${fmt(b.total_work)}</small>`);
        return lines.join('');
    }
    if (view.status === 'COVERAGE_REQUIRED') {
        lines.push(`<strong id='pipe-coverage-title'>Review Missing Replay Coverage</strong>`);
        if (stage.message) lines.push(`<span>${esc(stage.message)}</span>`);
        lines.push(planTable(stage.plan));
        (stage.blockers || []).forEach((b) => lines.push(`<small class='pipeline-blocker'>Cannot be built here: ${esc(b.label)}: ${esc(b.reason)}</small>`));
        if (stage.last_error) lines.push(`<small class='pipeline-blocker'>${esc(stage.last_error)}</small>`);
        if (stage.check_error) lines.push(`<small class='pipeline-blocker'>${esc(stage.check_error)}</small>`);
        if (stage.waiting_on) lines.push(`<small>Waiting: ${esc(stage.waiting_on)}</small>`);
        lines.push(`<small>Nothing is built until you confirm it. ${stage.auto_build ? 'Automatic building was selected, but it only ever builds once and never what is shown as not buildable.' : 'Automation starts by itself once the replay is complete.'}</small>`);
        if (stage.buildable) lines.push(`<div><button type='button' id='pipe-build-coverage' class='btn btn-primary btn-sm'>Build Missing Coverage</button></div>`);
        else if (!(stage.blockers || []).length) lines.push(`<div><button type='button' id='pipe-build-coverage' class='btn btn-secondary btn-sm'>Re-check coverage</button></div>`);
        return lines.join('');
    }
    return stage.complete ? '<span>Replay coverage is complete (verified by the coverage preflight).</span>' : '';
}

function automationBody(stage, view) {
    const lines = [];
    if (stage.status === 'running') {
        lines.push(bar(stage.progress_pct), `<small id='pipe-automation-progress'>${fmt(stage.completed)} / ${fmt(stage.total)} configurations${stage.progress_pct != null ? ` · ${stage.progress_pct}%` : ''}${stage.message ? ` · ${esc(stage.message)}` : ''}</small>`);
    } else if (stage.status === 'pending' && stage.message) {
        lines.push(`<small>${esc(stage.message)}</small>`);
    }
    if (stage.run_id) lines.push(stage.href ? `<span>Automation run <a id='pipe-automation-run' href='${stage.href}'>${esc(stage.run_id)}</a></span>` : `<small>Automation run ${esc(stage.run_id)} (saved when it completes)</small>`);
    return lines.join('');
}

function finalBody(stage) {
    return stage.href ? `<a class='btn btn-primary btn-sm' id='pipe-open-results' href='${stage.href}'>Open the Automation results</a>` : '';
}

const BODIES = { research: researchBody, candidates: candidatesBody, coverage: coverageBody, automation: automationBody, final: finalBody };

function render(view) {
    current = view;
    byId('pipe-title').textContent = view.pipeline_id;
    byId('pipe-sub').textContent = `${pipelineStatusLabel(view.status)} · ${view.selection_label}${view.auto_build_coverage ? ' · automatic replay build ON' : ''}`;
    const badge = byId('pipe-badge');
    badge.textContent = view.cancelling ? 'Cancelling…' : pipelineStatusLabel(view.status);
    badge.dataset.state = view.job_status;
    root.dataset.status = view.status;

    const links = byId('pipe-links');
    links.replaceChildren();
    if (view.links.research_run) links.insertAdjacentHTML('beforeend', `<a class='btn btn-secondary btn-sm' href='${view.links.research_run}'>Research run</a>`);
    if (view.links.automation_run) links.insertAdjacentHTML('beforeend', `<a class='btn btn-secondary btn-sm' href='${view.links.automation_run}'>Automation results</a>`);

    const error = byId('pipe-error');
    error.hidden = !view.error;
    error.textContent = view.error ? view.error.message : '';

    byId('pipe-stages').replaceChildren(...view.stages.map((stage) => {
        const li = document.createElement('li');
        li.className = 'pipeline-stage';
        li.dataset.stage = stage.key;
        li.dataset.status = stage.status;
        li.innerHTML = `<span class='stage-mark' aria-hidden='true'>${MARKS[stage.status] ?? ''}</span>
            <div><h3>${esc(stage.label)}</h3><span class='stage-text' data-stage-text>${esc(stage.status === 'pending' && !stage.text ? 'Pending' : stage.text || '')}</span></div>
            <div class='stage-body'>${BODIES[stage.key](stage, view)}</div>`;
        return li;
    }));

    const actions = byId('pipe-actions');
    actions.replaceChildren(...view.actions.filter((a) => ACTION_LABELS[a]).map((action) => {
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `btn btn-${action === 'cancel' ? 'secondary' : 'primary'} btn-sm`;
        button.dataset.action = action;
        button.textContent = ACTION_LABELS[action];
        return button;
    }));
    if (view.cancelling) actions.insertAdjacentHTML('beforeend', `<span class='research-note'>Cancellation requested: waiting for the running job to stop.</span>`);

    byId('pipe-history').innerHTML = view.history.map((h) => `<li data-event='${esc(h.event)}'><strong>${esc(h.event.replaceAll('_', ' '))}</strong>: ${esc(pipelineStatusLabel(h.from))} → ${esc(pipelineStatusLabel(h.to))}${h.note ? ` <small>· ${esc(h.note)}</small>` : ''} <small>${esc(new Date(h.at).toLocaleTimeString())}</small></li>`).join('');
}

function schedule(view) {
    const wanted = view.job_status === 'RUNNING' ? 2000 : view.job_status === 'WAITING' ? 5000 : 0;
    if (timer) clearInterval(timer);
    timer = wanted ? setInterval(load, wanted) : null;
}

async function load() {
    try {
        const view = await fetchJson(`/api/automation/pipelines/${encodeURIComponent(pipelineId)}`);
        byId('pipe-load-error').hidden = true;
        render(view);
        schedule(view);
    } catch (err) {
        byId('pipe-load-error').hidden = false;
        byId('pipe-load-error').textContent = `Could not load the pipeline: ${err.message}`;
    }
}

async function act(action) {
    const error = byId('pipe-action-error');
    error.hidden = true;
    const base = `/api/automation/pipelines/${encodeURIComponent(pipelineId)}`;
    const requests = {
        cancel: [`${base}/cancel`, {}],
        retry_research: [`${base}/retry`, { stage: 'research' }],
        retry_automation: [`${base}/retry`, { stage: 'automation' }],
        restart: [`${base}/restart`, {}],
        build_coverage: [`${base}/coverage/build`, { confirmed_steps: current?.stages.find((s) => s.key === 'coverage')?.step_keys || [] }],
    };
    try {
        const view = await fetchJson(requests[action][0], { method: 'POST', body: JSON.stringify(requests[action][1]) });
        render(view);
        schedule(view);
    } catch (err) {
        error.textContent = err.message;
        error.hidden = false;
        load();
    }
}

byId('pipe-actions').addEventListener('click', (event) => {
    const action = event.target.dataset?.action;
    if (action) act(action);
});
byId('pipe-stages').addEventListener('click', (event) => {
    if (event.target.id === 'pipe-build-coverage') act('build_coverage');
});

load();
