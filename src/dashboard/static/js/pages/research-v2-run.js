import { fetchJson } from '../core/api.js';
import { escapeHtml } from '../core/format.js';

const root = document.querySelector('[data-research-v2-page="run"]');
const runId = root.dataset.runId;
const byId = (id) => document.getElementById(id);
const pct = (value) => value == null ? '—' : `${Number(value).toFixed(2)}%`;
const n = (value) => value == null ? '—' : Number(value).toLocaleString();

const el = (tag, className, text) => {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text != null) node.textContent = text;
    return node;
};
const joined = (items) => items.length ? items.join(' · ') : 'Not searched';

/** The frozen risk space and run conditions, exactly as the API read them from this run's own record. */
function renderFrozen(summary) {
    if (!summary) return;
    const search = summary.risk_search;
    const risk = byId('v2-risk-search');
    const line = (key, label, text) => {
        const node = el('p', 'run-risk-line');
        node.dataset.risk = key;
        if (label) node.append(el('span', 'run-frozen-label', `${label} `));
        node.append(text);
        return node;
    };
    risk.replaceChildren(el('h3', null, 'Risk Search'));
    if (!search.recorded) risk.append(el('p', 'run-frozen-empty', 'The risk grid was not recorded for this run.'));
    else risk.append(
        el('h4', null, 'Fixed Dollar'), line('fixed', '', joined(search.fixed_usd)),
        el('h4', null, 'Remaining Buffer'), line('divisors', 'Divisors:', joined(search.divisors)), line('floors', 'Floors:', joined(search.floors_usd)),
        line('count', 'Total Risk Policies:', String(search.policy_count)),
    );
    byId('v2-run-conditions').replaceChildren(...summary.conditions.map(({ label, value }) => {
        const item = el('div');
        item.dataset.condition = label;
        item.append(el('dt', null, label), el('dd', null, value));
        return item;
    }));
    byId('v2-frozen').hidden = false;
}

function triple(metrics) { return `${pct(metrics.pass_pct)} / ${pct(metrics.fail_pct)} / ${pct(metrics.expire_pct)}`; }

function renderRun(run) {
    byId('v2-run-title').textContent = run.run_id;
    const meta = run.metadata;
    byId('v2-run-summary').textContent = `${meta.search.unique_masks.toLocaleString()} unique setup masks · ${meta.risk_policies} risk policies · ${meta.directions.join(' / ')} · ${meta.freeze.candidates.toLocaleString()} frozen candidates. ${meta.notice}`;
    renderFrozen(run.frozen_summary);
}

async function loadResults() {
    const query = new URLSearchParams({ limit: '500', period: byId('v2-period').value, sort: byId('v2-sort').value, view: byId('v2-view').value });
    if (byId('v2-direction').value) query.set('direction', byId('v2-direction').value);
    const status = byId('v2-run-status');
    try {
        const data = await fetchJson(`/api/research/v2/runs/${encodeURIComponent(runId)}/results?${query}`);
        const body = byId('v2-results');
        if (!data.rows.length) { body.innerHTML = `<tr><td colspan='12'>No frozen candidates match this view.</td></tr>`; return; }
        body.replaceChildren(...data.rows.map((row) => {
            const tr = document.createElement('tr');
            tr.innerHTML = `<td><strong>${escapeHtml(row.setup_label)}</strong>${row.pareto_discovery ? '<br><small>Pareto candidate</small>' : ''}</td>
                <td>${escapeHtml(row.risk_policy.label)}</td><td>${escapeHtml(row.direction)}</td><td>D ${escapeHtml(n(row.discovery_support))}<br>C ${escapeHtml(n(row.confirmation_support))}</td>
                <td>${escapeHtml(triple(row.discovery))}</td><td>${escapeHtml(triple(row.confirmation))}</td>
                <td>${row.discovery.pass_fail_ratio == null ? '—' : escapeHtml(row.discovery.pass_fail_ratio)}</td>
                <td>${row.discovery.median_days_to_pass == null ? '—' : escapeHtml(row.discovery.median_days_to_pass)}</td>
                <td>${row.discovery.median_max_drawdown_usd == null ? '—' : `$${escapeHtml(row.discovery.median_max_drawdown_usd)}`}</td>
                <td>D ${escapeHtml(n(row.discovery.dll_total_lockouts))}<br>C ${escapeHtml(n(row.confirmation.dll_total_lockouts))}</td>
                <td>D ${escapeHtml(pct(row.discovery.zero_contract_rate_pct))}<br>C ${escapeHtml(pct(row.confirmation.zero_contract_rate_pct))}</td>
                <td><a class='btn btn-secondary btn-sm' href='/research/v2/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(row.result_id)}'>Detail</a></td>`;
            return tr;
        }));
        status.textContent = `${n(data.total)} frozen candidates. ${data.notice}`;
        status.dataset.tone = '';
    } catch (error) { status.textContent = error.message || 'Unable to load the results.'; status.dataset.tone = 'error'; }
}

async function init() {
    try { renderRun(await fetchJson(`/api/research/v2/runs/${encodeURIComponent(runId)}`)); }
    catch (error) { byId('v2-run-status').textContent = error.message || 'Unable to load this run.'; return; }
    ['v2-view', 'v2-period', 'v2-sort', 'v2-direction'].forEach((id) => byId(id).addEventListener('change', loadResults));
    loadResults();
}

init();
