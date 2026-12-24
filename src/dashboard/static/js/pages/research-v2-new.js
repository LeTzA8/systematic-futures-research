import { fetchJson } from '../core/api.js';
import { escapeHtml } from '../core/format.js';
import { createResearchForm } from '../core/research-form.js';
import { CUSTOM, describeRulebookValues, rulebookFields } from '../core/rulebook.js';

const byId = (id) => document.getElementById(id);
const state = { poll: null };
const form = createResearchForm({ byId });

function setStatus(message, tone = '') {
    const node = byId('research-v2-new-status');
    node.textContent = message;
    node.dataset.tone = tone;
}

const payload = () => form.payload();

function renderPlan(plan) {
    const node = byId('v2-plan');
    node.hidden = false;
    const search = plan.search;
    node.innerHTML = `<strong>${escapeHtml(plan.setup_risk_direction_pairs.toLocaleString())} Setup × Risk × Direction pairs</strong><br>
        ${escapeHtml(search.predicate_count)} allowed predicates · ${escapeHtml(search.unique_masks.toLocaleString())} unique setup masks · ${escapeHtml(search.identical_mask_collapses.toLocaleString())} identical-mask collapses<br>
        ${escapeHtml(plan.risk_policies)} risk policies · ${escapeHtml(plan.directions.join(' / '))} · ${escapeHtml(plan.screening_simulations.toLocaleString())} screening simulations<br>
        Discovery ${escapeHtml(plan.period.discovery.eligible_starts.toLocaleString())} eligible starts; confirmation ${escapeHtml(plan.period.confirmation.eligible_starts.toLocaleString())} eligible starts.<br>
        <span data-plan-rulebook>Frozen rulebook: ${escapeHtml(describeRulebookValues(rulebookFields({ ...plan.config.rulebook, rulebook_id: CUSTOM }), plan.config.rulebook_display_name))}</span>`;
}

function rulebookProblem() {
    const problem = form.problem();
    if (problem) setStatus(`Check the rulebook: ${problem}`, 'error');
    return Boolean(problem);
}

async function estimate() {
    if (rulebookProblem()) return;
    try {
        setStatus('Building a no-write plan…');
        const plan = await fetchJson('/api/research/v2/estimate', { method: 'POST', body: JSON.stringify(payload()) });
        renderPlan(plan);
        setStatus('Estimate ready.', 'success');
    } catch (error) {
        setStatus(error.message || 'Unable to estimate this run.', 'error');
    }
}

async function poll() {
    const job = byId('v2-job');
    try {
        const data = await fetchJson('/api/research/v2/status');
        const terminal = ['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(data.status);
        job.hidden = terminal && data.status === 'IDLE';
        job.textContent = `${data.stage_label || data.status}: ${data.message || ''} (${data.progress_pct || 0}%)`;
        if (data.status === 'COMPLETE' && data.run_id) {
            window.clearInterval(state.poll);
            window.location.assign(`/research/v2/runs/${encodeURIComponent(data.run_id)}`);
        } else if (terminal) window.clearInterval(state.poll);
    } catch (_) { /* A later poll can recover a transient request error. */ }
}

async function run(event) {
    event.preventDefault();
    if (rulebookProblem()) return;
    try {
        setStatus('Launching Research…');
        const result = await fetchJson('/api/research/v2/run', { method: 'POST', body: JSON.stringify(payload()) });
        if (result.status === 'COMPLETE' && result.run_id) {
            window.location.assign(`/research/v2/runs/${encodeURIComponent(result.run_id)}`);
            return;
        }
        byId('v2-job').hidden = false;
        state.poll = window.setInterval(poll, 1000);
        poll();
    } catch (error) {
        setStatus(error.message || 'Unable to launch Research.', 'error');
    }
}

async function init() {
    try {
        const notice = form.fill((await fetchJson('/api/research/v2')).options, { rulebookFromUrl: new URLSearchParams(window.location.search).get('rulebook') });
        if (notice) setStatus(notice, 'error');
        else setStatus('Ready. Estimate before running to inspect coverage and search size.', 'success');
        byId('v2-estimate').addEventListener('click', estimate);
        byId('research-v2-form').addEventListener('submit', run);
    } catch (error) { setStatus(error.message || 'Unable to load the Research configuration.', 'error'); }
}

init();
