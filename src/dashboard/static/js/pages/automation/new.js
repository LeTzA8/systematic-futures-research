import { fetchJson } from '../../core/api.js';
import { createDeploymentForm, fmtFraction, fmtUsd } from '../../core/deployment-form.js';
import { createFillController, renderCoverageSummary } from './coverage-fill.js';
import { createPoolPlanner } from './pool-planner.js';
import { researchResultHref } from './shared.js';

// New Automation: choose FIXED Research candidates, then the deployment space to test around each of them.
// The server is the single authority for configuration counts (the exit grid is conditional and lives in one place):
// this page sends the request to /api/automation/estimate and renders what comes back.

const byId = (id) => document.getElementById(id);
const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const queryParams = new URLSearchParams(window.location.search);

const state = {
    options: null,
    source: 'research_run',
    researchRuns: [],
    runCandidates: [],
    picked: new Set(),
    manual: [],
    estimate: null,
    estimateSeq: 0,
    coverageSeq: 0,
};

let fill = null;      // Fill Missing Coverage (coverage-fill.js): created once the page is initialised
let form = null;      // the deployment-search form (core/deployment-form.js), shared with the Research → Automation planner
let pool = null;      // the multi-run Candidate Pool planner (pool-planner.js)

// ---------------------------------------------------------------------------
// Candidate source
// ---------------------------------------------------------------------------

function selectedRunId() {
    return byId('auto-research-run').value;
}

function candidateSource() {
    if (state.source === 'research_runs') return pool.source();
    if (state.source === 'research_run') {
        const run = selectedRunId();
        if (!run) return null;
        const selection = document.querySelector('input[name="auto-selection"]:checked').value;
        if (selection === 'selected') {
            if (!state.picked.size) return null;
            return { mode: 'research_run', research_run_id: run, selection, research_result_ids: Array.from(state.picked).sort() };
        }
        return { mode: 'research_run', research_run_id: run, selection };
    }
    if (state.source === 'research_result') {
        const run = byId('auto-result-run').value;
        const result = byId('auto-result-id').value;
        return run && result ? { mode: 'research_result', research_run_id: run, research_result_id: result } : null;
    }
    if (!state.manual.length) return null;
    return {
        mode: 'manual',
        candidates: state.manual.map((c) => ({ setup_definition_id: c.setup_definition_id, risk_policy: c.risk_policy, direction: c.direction })),
    };
}

function setSource(mode) {
    state.source = mode;
    document.querySelectorAll('#auto-source-mode button').forEach((button) => {
        const active = button.dataset.source === mode;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    document.querySelectorAll('.auto-source-panel').forEach((panel) => {
        panel.hidden = panel.dataset.sourcePanel !== mode;
    });
    if (mode === 'research_runs') pool.refresh().then(onChange);
    else {
        pool.renderSummary(null);
        byId('auto-period-policy').hidden = true;
        byId('auto-period-note').hidden = true;
        byId('auto-discovery-end').disabled = false;
        onChange();
    }
}

function runLabel(run) {
    return `${run.run_id} · ${run.retained_count.toLocaleString()} retained · ${run.pareto_count.toLocaleString()} Pareto`;
}

function populateRunSelects() {
    for (const id of ['auto-research-run', 'auto-result-run']) {
        const select = byId(id);
        const keep = select.value;
        select.replaceChildren();
        const first = document.createElement('option');
        first.value = '';
        first.textContent = state.researchRuns.length ? 'Select a Research run…' : 'No Research runs yet';
        select.append(first);
        state.researchRuns.forEach((run) => {
            const option = document.createElement('option');
            option.value = run.run_id;
            option.textContent = runLabel(run);
            select.append(option);
        });
        if (keep) select.value = keep;
    }
}

function updateRunCounts() {
    const run = state.researchRuns.find((r) => r.run_id === selectedRunId());
    byId('auto-count-pareto').textContent = run ? `(${run.pareto_count.toLocaleString()})` : '';
    byId('auto-count-all').textContent = run ? `(${run.retained_count.toLocaleString()})` : '';
}

async function loadRunCandidates(runId) {
    if (!runId) return [];
    const data = await fetchJson(`/api/automation/research-runs/${encodeURIComponent(runId)}/candidates?view=all&limit=1000`);
    return data.rows || [];
}

function renderPickTable() {
    const filter = byId('auto-pick-filter').value.trim().toLowerCase();
    const body = byId('auto-pick-body');
    body.replaceChildren();
    state.runCandidates
        .filter((row) => !filter || `${row.setup_label} ${row.direction} ${row.risk_policy_label}`.toLowerCase().includes(filter))
        .forEach((row) => {
            const tr = document.createElement('tr');
            const pct = row.discovery_pass_pct == null ? '—' : `${Number(row.discovery_pass_pct).toFixed(2)}%`;
            tr.innerHTML = `<td><input type='checkbox' data-result='${esc(row.result_id)}' ${state.picked.has(row.result_id) ? 'checked' : ''} aria-label='Select ${esc(row.setup_label)}'></td>
                <td>${esc(row.setup_label)}</td><td>${esc(row.direction)}</td><td>${esc(row.risk_policy_label)}</td>
                <td>${row.pareto_discovery ? 'Pareto' : ''}</td><td>${pct}</td>`;
            body.append(tr);
        });
}

async function onRunChanged() {
    updateRunCounts();
    state.picked = new Set();
    state.runCandidates = [];
    if (document.querySelector('input[name="auto-selection"]:checked').value === 'selected') await showPicker();
    onChange();
}

async function showPicker() {
    byId('auto-pick-wrap').hidden = false;
    if (!state.runCandidates.length && selectedRunId()) {
        try {
            state.runCandidates = await loadRunCandidates(selectedRunId());
        } catch (err) {
            showError('auto-candidates-error', `Could not load the Research candidates: ${err.message}`);
        }
    }
    renderPickTable();
}

async function onSelectionChanged() {
    const selection = document.querySelector('input[name="auto-selection"]:checked').value;
    if (selection === 'selected') await showPicker();
    else byId('auto-pick-wrap').hidden = true;
    onChange();
}

async function onResultRunChanged() {
    const select = byId('auto-result-id');
    select.replaceChildren(new Option('Loading…', ''));
    try {
        const rows = await loadRunCandidates(byId('auto-result-run').value);
        select.replaceChildren(new Option(rows.length ? 'Select a Research result…' : 'Choose a Research run first', ''));
        rows.forEach((row) => select.append(new Option(
            `${row.setup_label} · ${row.direction} · ${row.risk_policy_label}${row.pareto_discovery ? ' · Pareto' : ''}`, row.result_id)));
    } catch (err) {
        select.replaceChildren(new Option(`Could not load: ${err.message}`, ''));
    }
    onChange();
}

function renderManualList() {
    const list = byId('auto-manual-list');
    list.replaceChildren();
    state.manual.forEach((candidate, index) => {
        const li = document.createElement('li');
        li.innerHTML = `<span>${esc(candidate.setup_name)} · ${esc(candidate.direction)} · ${esc(candidate.risk_label)}</span>
            <button type='button' class='btn btn-secondary btn-sm' data-remove='${index}'>Remove</button>`;
        list.append(li);
    });
}

function addManualCandidate() {
    const setup = byId('auto-manual-setup');
    const risk = byId('auto-manual-risk');
    const direction = byId('auto-manual-direction');
    if (!setup.value || !risk.value || !direction.value) {
        showError('auto-candidates-error', 'Choose a Setup, a Risk Policy and a Direction: Automation does not search them.');
        return;
    }
    byId('auto-candidates-error').hidden = true;
    state.manual.push({
        setup_definition_id: setup.value,
        setup_name: setup.selectedOptions[0].textContent.replace(/\s*\(.*matches\)\s*$/, ''),
        risk_policy: risk.value,
        risk_label: risk.selectedOptions[0].textContent,
        direction: direction.value,
    });
    renderManualList();
    onChange();
}

/** The evaluation period part of the request. A pool of several runs says WHICH policy; nothing is picked silently. */
function periodPart() {
    if (state.source === 'research_runs') return pool.periodRequest();
    return { periods: { discovery_end: byId('auto-discovery-end').value || undefined } };
}

function buildPayload() {
    const source = candidateSource();
    return { ...(source ? { candidate_source: source } : {}), ...form.deployment(), ...periodPart() };
}

// ---------------------------------------------------------------------------
// Size estimate (server-side)
// ---------------------------------------------------------------------------

function showError(id, text) {
    const node = byId(id);
    node.textContent = text;
    node.hidden = !text;
}

function setSizeBlank(message) {
    for (const id of ['size-candidates', 'size-per-candidate', 'size-exits', 'size-accounts', 'size-total-configs']) byId(id).textContent = '—';
    byId('size-breakdown-table').hidden = true;
    byId('auto-evals-preview').hidden = true;
    byId('size-warning').hidden = true;
    byId('size-managed-note').hidden = true;
    byId('size-periods-note').hidden = true;
    byId('auto-candidates-wrap').hidden = true;
    byId('auto-candidate-count').textContent = 'Research candidates selected: 0';
    byId('auto-candidate-note').textContent = '';
    byId('auto-run-btn').disabled = true;
    showError('auto-size-error', message || '');
}

function renderEstimate(plan) {
    const size = plan.size;
    byId('size-candidates').textContent = size.candidate_count.toLocaleString();
    byId('size-per-candidate').textContent = size.configurations_per_candidate.toLocaleString();
    byId('size-exits').textContent = size.exit_configurations_per_candidate.toLocaleString();
    byId('size-accounts').textContent = size.account_configurations.toLocaleString();
    byId('size-total-configs').textContent = size.total_configurations.toLocaleString();
    byId('size-breakdown').innerHTML = size.exit_breakdown.map((row) =>
        `<tr data-strategy='${esc(row.strategy)}'><td>${esc(row.label)}</td><td>${row.configurations.toLocaleString()}</td><td>${row.excluded.toLocaleString()}</td></tr>`).join('');
    byId('size-breakdown-table').hidden = false;
    byId('size-disc-starts').textContent = plan.discovery.eligible_starts.toLocaleString();
    byId('size-disc-evals').textContent = plan.discovery.evaluations.toLocaleString();
    byId('size-conf-starts').textContent = plan.confirmation.eligible_starts.toLocaleString();
    byId('size-conf-evals').textContent = plan.confirmation.evaluations.toLocaleString();
    byId('auto-evals-preview').hidden = false;

    const note = byId('size-managed-note');
    note.hidden = !size.managed_replays;
    note.textContent = size.managed_replays
        ? `${size.managed_replays.toLocaleString()} managed replays (${size.replay_groups.toLocaleString()} setup/direction group${size.replay_groups === 1 ? '' : 's'}) are generated from the canonical one-minute bars at run time; trade books are shared by every candidate and account rule of a group.`
        : '';
    const empty = [];
    if (!plan.discovery.eligible_starts) empty.push('Discovery');
    if (!plan.confirmation.eligible_starts) empty.push('Confirmation');
    const periods = byId('size-periods-note');
    periods.hidden = !empty.length;
    periods.textContent = empty.length
        ? `No eligible 30-day account starts in the ${empty.join(' and ')} period with the available market data: that period would have nothing to evaluate. Adjust the Discovery end date.`
        : '';
    const warning = byId('size-warning');
    warning.hidden = !size.warning;
    warning.dataset.tone = size.warning || '';
    warning.textContent = size.warning_message || '';
    showError('auto-size-error', '');

    byId('auto-candidate-count').textContent = `Research candidates selected: ${size.candidate_count.toLocaleString()}`;
    const dup = (plan.source.duplicates || []).length;
    const notes = [];
    if (dup) notes.push(`${dup} duplicate${dup === 1 ? '' : 's'} (the same Setup + Risk Policy + Direction) collapsed; every Research run and result they came from is kept as provenance.`);
    if (plan.candidates_truncated) notes.push(`Showing the first ${plan.candidates.length.toLocaleString()} of ${plan.candidates_total.toLocaleString()} candidates; the run page lists them all, page by page.`);
    byId('auto-candidate-note').textContent = notes.join(' ');
    const body = byId('auto-candidates-body');
    body.replaceChildren();
    plan.candidates.forEach((candidate) => {
        const tr = document.createElement('tr');
        const sources = candidate.provenance || [];
        const more = sources.length > 1 ? ` <small class='auto-source-count' title='${esc(sources.map((s) => `${s.research_run_id} / ${s.research_result_id}`).join('\n'))}'>(+${sources.length - 1} more source${sources.length === 2 ? '' : 's'})</small>` : '';
        const href = researchResultHref(candidate.source_research_run_id, candidate.source_research_result_id);
        const first = candidate.source_research_result_id ? (href ? `<a href='${href}'>${esc(candidate.source_research_result_id)}</a>` : esc(candidate.source_research_result_id)) : '—';
        tr.innerHTML = `<td>${esc(candidate.setup_label || candidate.setup_name || candidate.setup_definition_id)}</td><td>${esc(candidate.direction_label)}</td>
            <td>${esc(candidate.risk_policy.label)}</td><td>${Number(candidate.matching_count).toLocaleString()}</td>
            <td>${first}${more}</td>`;
        body.append(tr);
    });
    byId('auto-candidates-wrap').hidden = false;
    pool.renderSummary(plan.pool, plan.pool?.deployment);

    const resolved = plan.search_space.account_space.dll_resolution || [];
    byId('auto-dll-resolved').textContent = resolved.length
        ? `Resolved now and frozen: ${resolved.map((r) => `${fmtFraction(r.fraction_of_mll)} of ${fmtUsd(r.mll_usd)} = ${fmtUsd(r.usd)}`).join(' · ')}`
        : '';
    byId('auto-run-btn').disabled = false;
}

let estimateTimer = null;
function scheduleEstimate() {
    clearTimeout(estimateTimer);
    estimateTimer = setTimeout(refreshEstimate, 250);
}

async function refreshEstimate() {
    const seq = ++state.estimateSeq;
    const payload = buildPayload();
    showError('auto-candidates-error', '');
    if (!payload.candidate_source) {
        state.estimate = null;
        setSizeBlank('Choose the Research candidates to size this run.');
        return;
    }
    try {
        const plan = await fetchJson('/api/automation/estimate', { method: 'POST', body: JSON.stringify(payload) });
        if (seq !== state.estimateSeq) return;
        state.estimate = plan;
        renderEstimate(plan);
    } catch (err) {
        if (seq !== state.estimateSeq) return;
        state.estimate = null;
        setSizeBlank(`Could not size this run: ${err.message}`);
    }
}

function onChange() {
    state.coverageSeq += 1;
    byId('auto-coverage-status').textContent = 'Not checked yet for these settings. Coverage is checked exactly for every candidate and configuration; nothing is substituted.';
    byId('auto-coverage-status').dataset.tone = '';
    byId('auto-coverage-list').replaceChildren();
    byId('auto-coverage-summary').replaceChildren();
    if (fill) {
        fill.setAvailable(false);          // a coverage result belongs to the settings it was checked for
        fill.reset();
    }
    byId('auto-form-error').hidden = true;
    scheduleEstimate();
}

// ---------------------------------------------------------------------------
// Coverage
// ---------------------------------------------------------------------------

function renderCoverage(coverage) {
    const status = byId('auto-coverage-status');
    const list = byId('auto-coverage-list');
    list.replaceChildren();
    byId('auto-coverage-summary').innerHTML = renderCoverageSummary(coverage);
    if (fill) fill.setAvailable(Boolean(coverage.fill_available));
    const byCandidate = new Map();
    coverage.checks.forEach((check) => {
        if (!byCandidate.has(check.candidate_key)) byCandidate.set(check.candidate_key, { label: check.candidate_label, checks: [] });
        byCandidate.get(check.candidate_key).checks.push(check);
    });
    byCandidate.forEach((entry, key) => {
        const worst = entry.checks.some((c) => c.status === 'missing') ? 'missing' : entry.checks.some((c) => c.status === 'partial') ? 'partial' : 'complete';
        const details = document.createElement('details');
        details.className = `coverage-candidate coverage-${worst}`;
        details.dataset.candidate = key;
        details.open = worst !== 'complete';
        details.innerHTML = `<summary><strong>${esc(entry.label)}</strong> <span class='coverage-badge'>${worst === 'complete' ? '✓ Covered' : worst === 'partial' ? '◐ Partial' : '✗ Missing'}</span></summary>
            <ul>${entry.checks.map((c) => `<li class='coverage-item-${c.status === 'complete' ? 'ok' : c.status}' data-status='${esc(c.status)}'>
                <strong>${esc(c.label)}</strong>: ${c.status === 'complete' ? '✓ Covered' : c.status === 'partial' ? '◐ Partial' : '✗ Missing'}
                (${Number(c.covered).toLocaleString()}/${Number(c.matched).toLocaleString()} setups)${c.reason ? ` — ${esc(c.reason)}` : ''}</li>`).join('')}</ul>`;
        list.append(details);
    });
    if (coverage.all_covered) {
        const notices = coverage.notices.length;
        status.textContent = notices
            ? `Every requested configuration can run. ${notices} check${notices === 1 ? '' : 's'} partial: setups without bars replay as NO_DATA and are never traded.`
            : 'Every requested candidate and configuration has complete replay coverage.';
        status.dataset.tone = 'success';
    } else {
        status.textContent = `${coverage.missing_checks} check${coverage.missing_checks === 1 ? '' : 's'} lack replay coverage. Automation cannot run without exact coverage and will never substitute another configuration.`
            + (coverage.fill_available ? ' Fill Missing Coverage builds exactly the missing stored replay, after you confirm it.' : '');
        status.dataset.tone = 'error';
    }
}

async function checkCoverage() {
    const payload = buildPayload();
    if (!payload.candidate_source) {
        showError('auto-form-error', 'Choose the Research candidates first.');
        return null;
    }
    const status = byId('auto-coverage-status');
    status.textContent = 'Checking replay coverage…';
    status.dataset.tone = '';
    const seq = state.coverageSeq;
    try {
        const coverage = await fetchJson('/api/automation/preflight', { method: 'POST', body: JSON.stringify(payload) });
        if (seq !== state.coverageSeq) return null;
        renderCoverage(coverage);
        return coverage;
    } catch (err) {
        status.textContent = `Coverage check failed: ${err.message}`;
        status.dataset.tone = 'error';
        return null;
    }
}

// ---------------------------------------------------------------------------
// Submit
// ---------------------------------------------------------------------------

async function onSubmit(event) {
    event.preventDefault();
    showError('auto-form-error', '');
    const runBtn = byId('auto-run-btn');
    runBtn.disabled = true;
    runBtn.textContent = 'Checking replay coverage…';
    try {
        const coverage = await checkCoverage();
        if (!coverage) {
            showError('auto-form-error', 'Cannot run: replay coverage could not be verified.');
            return;
        }
        if (!coverage.all_covered) {
            showError('auto-form-error', 'Cannot run: some requested configurations lack replay coverage (listed above).');
            return;
        }
        runBtn.textContent = 'Starting Automation run…';
        const res = await fetchJson('/api/automation/run', { method: 'POST', body: JSON.stringify(buildPayload()) });
        window.location.href = res.already_existed || res.status === 'COMPLETE'
            ? `/automation/runs/${encodeURIComponent(res.run_id)}` : '/automation/runs';
    } catch (err) {
        showError('auto-form-error', `Failed to start run: ${err.message}`);
    } finally {
        runBtn.textContent = 'Run Automation';
        runBtn.disabled = !state.estimate;
    }
}

// ---------------------------------------------------------------------------
// Init
// ---------------------------------------------------------------------------

function populateSelect(select, items, placeholder) {
    select.replaceChildren();
    if (placeholder != null) select.append(new Option(placeholder, ''));
    items.forEach(([value, label]) => select.append(new Option(label, value)));
}

async function applyUrlPreselection() {
    const source = queryParams.get('source') || (queryParams.get('setup') ? 'manual' : 'research_run');
    const run = queryParams.get('research_run');
    if (source === 'research_result' && run) {
        byId('auto-result-run').value = run;
        await onResultRunChanged();
        const result = queryParams.get('research_result');
        if (result) byId('auto-result-id').value = result;
        setSource('research_result');
    } else if (source === 'manual') {
        const setup = queryParams.get('setup');
        if (setup) byId('auto-manual-setup').value = setup;
        const direction = queryParams.get('direction');
        if (direction) byId('auto-manual-direction').value = direction;
        setSource('manual');
    } else if (source === 'research_runs') {
        const wanted = (queryParams.get('research_runs') || '').split(',').map((r) => r.trim()).filter(Boolean);
        pool.setRunsChecked(wanted.filter((id) => state.researchRuns.some((r) => r.run_id === id)));
        const selection = queryParams.get('selection');
        if (['pareto', 'all_retained'].includes(selection)) pool.setSelection(selection);
        setSource('research_runs');
    } else {
        if (run) {
            byId('auto-research-run').value = run;
            updateRunCounts();
        } else if (state.researchRuns.length) {
            byId('auto-research-run').value = state.researchRuns[0].run_id;
            updateRunCounts();
        }
        setSource('research_run');
    }
}

async function init() {
    try {
        const [options, runs] = await Promise.all([fetchJson('/api/automation/options'), fetchJson('/api/automation/research-runs')]);
        state.options = options;
        state.researchRuns = runs.runs || [];
    } catch (err) {
        showError('auto-form-error', `Failed to load Automation options: ${err.message}`);
        return;
    }
    const { options } = state;
    form = createDeploymentForm({ byId, onChange });
    pool = createPoolPlanner({ byId, onSourceChange: onChange });
    pool.init();
    pool.loadRuns(state.researchRuns);
    populateRunSelects();
    populateSelect(byId('auto-manual-setup'), options.setups.map((s) => [s.id, `${s.name} (${s.matches_count != null ? s.matches_count.toLocaleString() : '—'} matches)`]), 'Select a setup…');
    populateSelect(byId('auto-manual-risk'), options.risk_policies.map((p) => [p.id, p.label || p.name]), 'Select a risk policy…');
    populateSelect(byId('auto-manual-direction'), options.directions.map((d) => [d.id, d.label]), 'Select a direction…');
    form.init(options);                                 // fee / penalty selects, target / DLL / minimum-days pickers, exit strategies
    byId('auto-discovery-end').value = options.defaults.discovery_end;

    document.querySelectorAll('#auto-source-mode button').forEach((button) => button.addEventListener('click', () => setSource(button.dataset.source)));
    byId('auto-research-run').addEventListener('change', onRunChanged);
    document.querySelectorAll('input[name="auto-selection"]').forEach((radio) => radio.addEventListener('change', onSelectionChanged));
    byId('auto-pick-body').addEventListener('change', (event) => {
        const id = event.target.dataset.result;
        if (!id) return;
        if (event.target.checked) state.picked.add(id);
        else state.picked.delete(id);
        onChange();
    });
    byId('auto-pick-filter').addEventListener('input', renderPickTable);
    byId('auto-pick-all').addEventListener('click', () => {
        byId('auto-pick-body').querySelectorAll('input[data-result]').forEach((box) => state.picked.add(box.dataset.result));
        renderPickTable();
        onChange();
    });
    byId('auto-pick-none').addEventListener('click', () => {
        state.picked.clear();
        renderPickTable();
        onChange();
    });
    byId('auto-result-run').addEventListener('change', onResultRunChanged);
    byId('auto-result-id').addEventListener('change', onChange);
    byId('auto-manual-add').addEventListener('click', addManualCandidate);
    byId('auto-manual-list').addEventListener('click', (event) => {
        const index = event.target.dataset?.remove;
        if (index === undefined) return;
        state.manual.splice(Number(index), 1);
        renderManualList();
        onChange();
    });
    byId('auto-discovery-end').addEventListener('change', onChange);
    byId('auto-coverage-btn').addEventListener('click', checkCoverage);
    byId('auto-form').addEventListener('submit', onSubmit);
    // A finished build is only trusted after the SAME preflight is read again; Automation itself is never started from here.
    fill = createFillController({ byId, buildPayload, onBuilt: () => checkCoverage() });

    await applyUrlPreselection();
    setSizeBlank('Choose the Research candidates to size this run.');
    onChange();
    fill.attachIfRunning();
}

init();
