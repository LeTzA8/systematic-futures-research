import { fetchJson } from '../core/api.js';
import { escapeHtml } from '../core/format.js';

const root = document.querySelector('[data-research-v2-page="result"]');
const runId = root.dataset.runId;
const resultId = root.dataset.resultId;
const byId = (id) => document.getElementById(id);
const show = (value, suffix = '') => value == null ? '—' : `${value}${suffix}`;

function metricCard(title, metrics) {
    return `<article class='research-panel'><h3>${escapeHtml(title)}</h3><dl class='candidate-summary-list'>
        <div><dt>Pass / Fail / Expire</dt><dd>${escapeHtml(show(metrics.pass_pct, '%'))} / ${escapeHtml(show(metrics.fail_pct, '%'))} / ${escapeHtml(show(metrics.expire_pct, '%'))}</dd></div>
        <div><dt>Support / evaluations</dt><dd>${escapeHtml(show(metrics.support))} / ${escapeHtml(show(metrics.evaluations))}</dd></div>
        <div><dt>Pass/Fail ratio</dt><dd>${escapeHtml(show(metrics.pass_fail_ratio))}</dd></div>
        <div><dt>Median days to pass</dt><dd>${escapeHtml(show(metrics.median_days_to_pass))}</dd></div>
        <div><dt>Median drawdown</dt><dd>${metrics.median_max_drawdown_usd == null ? '—' : `$${escapeHtml(metrics.median_max_drawdown_usd)}`}</dd></div>
        <div><dt>DLL lockouts</dt><dd>${escapeHtml(show(metrics.dll_total_lockouts))}</dd></div>
        <div><dt>Zero-contract rate</dt><dd>${escapeHtml(show(metrics.zero_contract_rate_pct, '%'))}</dd></div>
    </dl></article>`;
}

/** This candidate's own stored RiskPolicy (not the run's searched grid, which is on the run page). */
function renderRiskPolicy(policy) {
    const node = byId('v2-risk-policy');
    const make = (tag, className, text) => {
        const child = document.createElement(tag);
        child.className = className;
        child.textContent = text;
        return child;
    };
    node.replaceChildren(make('p', 'run-policy-title', policy.title), ...policy.details.map((text) => make('p', 'run-policy-detail', text)));
    if (policy.formula) node.append(make('p', 'run-policy-formula', policy.formula));
}

function render(row) {
    byId('v2-result-title').textContent = row.setup_label;
    byId('v2-result-subtitle').textContent = `${row.risk_policy.label} · ${row.direction} · ${row.pareto_discovery ? 'Pareto candidate' : 'Frozen candidate'}`;
    renderRiskPolicy(row.risk_policy_summary);
    byId('v2-conditions').innerHTML = `<p><strong>Required origin conditions</strong></p><ul>${row.setup_conditions.required.map((item) => `<li>${escapeHtml(item.label)}</li>`).join('')}</ul>
        <p><strong>Additional searched conditions</strong></p><ul>${row.setup_conditions.research.length ? row.setup_conditions.research.map((item) => `<li>${escapeHtml(item.display_text)}</li>`).join('') : '<li>Origin conditions only</li>'}</ul>`;
    byId('v2-period-metrics').innerHTML = metricCard('Discovery (selection period)', row.discovery) + metricCard('Confirmation (frozen-candidate measurement)', row.confirmation);
    const actions = byId('v2-actions');
    actions.replaceChildren();
    const saveSetup = document.createElement('button');
    saveSetup.className = 'btn btn-secondary';
    saveSetup.textContent = row.setup_saved ? 'Setup Saved' : 'Save Setup';
    saveSetup.disabled = row.setup_saved;
    saveSetup.addEventListener('click', async () => {
        await fetchJson(row.save_setup_url, { method: 'POST', body: JSON.stringify({}) });
        window.location.reload();
    });
    const saveRisk = document.createElement('button');
    saveRisk.className = 'btn btn-secondary';
    saveRisk.textContent = 'Save Risk Policy';
    saveRisk.addEventListener('click', async () => {
        await fetchJson(row.save_risk_policy_url, { method: 'POST', body: JSON.stringify({}) });
        saveRisk.textContent = 'Risk Policy Saved'; saveRisk.disabled = true;
    });
    actions.append(saveSetup, saveRisk);
    if (row.setup_saved) {
        ['discovery', 'confirmation'].forEach((period) => {
            const link = document.createElement('a');
            link.className = 'btn btn-primary';
            link.href = row.simulator_urls[period];
            link.textContent = `Open ${period} in Simulate`;
            actions.append(link);
        });
    }
    // Automation takes the exact frozen candidate (its setup, risk policy and direction) and tests how to deploy it.
    const autoLink = document.createElement('a');
    autoLink.id = 'v2-automate-candidate';
    autoLink.className = 'btn btn-primary';
    autoLink.href = `/automation/new?source=research_result&research_run=${encodeURIComponent(runId)}&research_result=${encodeURIComponent(resultId)}`;
    autoLink.textContent = 'Automate This Candidate';
    actions.append(autoLink);
}

async function init() {
    try {
        const row = await fetchJson(`/api/research/v2/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}`);
        render(row);
        byId('v2-result-status').hidden = true;
    } catch (error) { byId('v2-result-status').textContent = error.message || 'Unable to load this result.'; byId('v2-result-status').dataset.tone = 'error'; }
}

init();
