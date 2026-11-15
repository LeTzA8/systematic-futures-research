import { fetchJson } from '../../core/api.js';
import { createDeploymentForm } from '../../core/deployment-form.js';
import { createResearchForm } from '../../core/research-form.js';
import { esc, pipelineHref } from './shared.js';

// New Research → Automation pipeline. Both halves are the engines' OWN forms (the Research configuration and the Automation
// deployment search); this page only adds the hand-off and the replay-coverage option, then sends ONE request that the server
// validates with the engines' own parsers. It never starts anything until Run is pressed.

const byId = (id) => document.getElementById(id);
const fmt = (n) => Number(n).toLocaleString();
const research = createResearchForm({ byId });
let deployment = null;
let planSeq = 0;

function setStatus(message, tone = '') {
    const node = byId('pipe-new-status');
    node.textContent = message;
    node.dataset.tone = tone;
}

function showError(text) {
    const node = byId('pipe-error');
    node.textContent = text || '';
    node.hidden = !text;
}

function handoff() {
    return document.querySelector('input[name="pipe-handoff"]:checked').value;
}

function buildPayload() {
    const automation = deployment.deployment();
    if (byId('pipe-explicit-periods').checked && byId('pipe-discovery-end').value) {
        automation.periods = { discovery_end: byId('pipe-discovery-end').value };
    }
    return {
        research: research.payload(),
        handoff: { selection: handoff() },
        automation,
        coverage: { auto_build: byId('pipe-auto-build').checked },
    };
}

function renderPlan(plan) {
    const box = byId('pipe-plan');
    box.hidden = false;
    const dep = plan.deployment;
    const r = plan.research;
    const selection = plan.selection === 'pareto' ? 'Pareto candidates' : 'All retained candidates';
    box.innerHTML = `
        <div class='size-line'><span>Pipeline</span> <strong id='pipe-plan-id'>${esc(plan.pipeline_id)}</strong></div>
        <div class='size-line'><span>Research</span> <strong>${fmt(r.setup_risk_direction_pairs)} Setup × Risk × Direction pairs</strong></div>
        <div class='size-line'><span>Candidate hand-off</span> <strong>${esc(selection)}</strong></div>
        <div class='size-line'><span>Candidates handed over</span> <strong id='pipe-plan-candidates'>known when Research completes (at most ${fmt(plan.candidates.at_most)})</strong></div>
        <div class='size-line'><span>Exit configurations per candidate</span> <strong id='pipe-plan-exits'>${fmt(dep.exit_configurations_per_candidate)}</strong></div>
        <div class='size-line'><span>Account configurations per candidate</span> <strong id='pipe-plan-accounts'>${fmt(dep.account_configurations)}</strong></div>
        <div class='size-line'><span>Deployment configurations per candidate</span> <strong id='pipe-plan-per-candidate'>${fmt(dep.configurations_per_candidate)}</strong></div>
        <hr>
        <div class='size-total'><span>Automation configurations, at most</span> <strong id='pipe-plan-total'>${fmt(plan.candidates.at_most)} × ${fmt(dep.configurations_per_candidate)} = ${fmt(plan.total_configurations_at_most)}</strong></div>
        <p class='research-note'>${esc(plan.candidates.note)} ${esc(plan.notice)}</p>`;
    const existing = byId('pipe-existing');
    existing.hidden = !plan.existing;
    existing.textContent = plan.existing ? `An identical pipeline already exists (${plan.existing_status}); running this opens it instead of starting a second one.` : '';
}

async function plan() {
    const seq = ++planSeq;
    const problem = research.problem();
    if (problem) {
        showError(`Check the rulebook: ${problem}`);
        return null;
    }
    showError('');
    try {
        setStatus('Planning without writing anything…');
        const result = await fetchJson('/api/automation/pipelines/plan', { method: 'POST', body: JSON.stringify(buildPayload()) });
        if (seq !== planSeq) return null;
        renderPlan(result);
        setStatus('Plan ready. Nothing has started.', 'success');
        return result;
    } catch (err) {
        if (seq !== planSeq) return null;
        byId('pipe-plan').hidden = true;
        showError(err.message);
        setStatus('This pipeline cannot run as configured.', 'error');
        return null;
    }
}

async function run(event) {
    event.preventDefault();
    const problem = research.problem();
    if (problem) {
        showError(`Check the rulebook: ${problem}`);
        return;
    }
    const button = byId('pipe-run');
    button.disabled = true;
    showError('');
    try {
        setStatus('Starting Research…');
        const result = await fetchJson('/api/automation/pipelines', { method: 'POST', body: JSON.stringify(buildPayload()) });
        window.location.assign(pipelineHref(result.pipeline_id));
    } catch (err) {
        showError(err.message);
        setStatus('The pipeline did not start.', 'error');
        button.disabled = false;
    }
}

async function init() {
    try {
        const [researchData, options] = await Promise.all([fetchJson('/api/research/v2'), fetchJson('/api/automation/options')]);
        const notice = research.fill(researchData.options, { rulebookFromUrl: new URLSearchParams(window.location.search).get('rulebook') });
        deployment = createDeploymentForm({ byId, onChange: () => { byId('pipe-plan').hidden = true; } });
        deployment.init(options);
        byId('pipe-explicit-periods').addEventListener('change', (event) => { byId('pipe-periods').hidden = !event.target.checked; });
        byId('pipe-estimate').addEventListener('click', plan);
        byId('pipe-form').addEventListener('submit', run);
        setStatus(notice || 'Ready. Plan the pipeline to see its size; nothing starts until you run it.', notice ? 'error' : 'success');
    } catch (err) {
        setStatus(`Unable to load the configuration: ${err.message}`, 'error');
    }
}

init();
