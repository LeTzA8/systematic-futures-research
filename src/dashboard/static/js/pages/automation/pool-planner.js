import { fetchJson } from '../../core/api.js';
import { directionLabel, esc } from './shared.js';

// The Candidate Pool planner: take candidates from SEVERAL Research runs into one Automation run.
//
// A pool is the UNION of what each selected run froze (its own Pareto set by default), followed by a semantic de-duplication on
// Setup + Risk + Direction. It is not a new global Pareto frontier and is never called one. The server resolves and freezes the pool
// (this module only sends the choice) and reports every count: raw references, duplicates, unique candidates, the deployment
// configurations per candidate and the total. Manual selection is paged on the server, never a thousands-row table.

const PAGE = 100;
const fmt = (n) => Number(n).toLocaleString();
const when = (iso) => (iso ? new Date(iso).toLocaleString() : '—');

export function createPoolPlanner({ byId, onSourceChange }) {
    const state = {
        runs: [],
        checked: new Set(),
        selection: 'pareto',
        pickers: new Map(),          // run id -> { rows, total, loaded }
        picked: new Map(),           // `${run}\u0000${result}` -> { research_run_id, research_result_id }
        info: null,                  // the pool summary the server last returned for this choice
        seq: 0,
        periodTouched: false,
    };
    const selectionValue = () => document.querySelector('input[name="auto-pool-selection"]:checked').value;

    // -- the Research runs ------------------------------------------------------------------------------------------------

    function runRow(run) {
        const tr = document.createElement('tr');
        tr.dataset.run = run.run_id;
        const context = run.context || {};
        const pareto = Number(run.pareto_count || 0);
        tr.innerHTML = `
            <td><input type='checkbox' data-run-check='${esc(run.run_id)}' ${state.checked.has(run.run_id) ? 'checked' : ''} aria-label='Select Research run ${esc(run.run_id)}'></td>
            <td><strong>${esc(run.run_id)}</strong><br><a href='/research/v2/runs/${encodeURIComponent(run.run_id)}'>open</a></td>
            <td>${esc(when(run.created_at))}</td>
            <td class='auto-run-desc'>${esc(run.description || 'Not recorded')}</td>
            <td>${fmt(run.retained_count)}</td>
            <td>${fmt(pareto)}</td>
            <td>${esc(run.discovery_period || 'Not recorded')}</td>
            <td>${esc(run.confirmation_period || 'Not recorded')}</td>
            <td class='auto-run-desc'>${esc(run.rulebook_text || 'Not recorded')}<br><small>DLL ${esc(run.dll_text || '—')} · min days ${esc(run.minimum_trading_days_text || '—')} · one trade ${esc(run.one_trade_text || '—')}</small></td>
            <td class='auto-run-desc'>${esc(run.execution_text || (context.target_r != null ? `${context.target_r}R` : 'Not recorded'))}</td>`;
        return tr;
    }

    function loadRuns(runs) {
        state.runs = runs;
        const body = byId('auto-runs-body');
        body.replaceChildren(...runs.map(runRow));
        byId('auto-runs-empty').hidden = runs.length > 0;
        byId('auto-runs-table').hidden = runs.length === 0;
    }

    function selectedRunIds() {
        return state.runs.map((r) => r.run_id).filter((id) => state.checked.has(id)).sort();
    }

    function setRunsChecked(ids) {
        state.checked = new Set(ids);
        byId('auto-runs-body').querySelectorAll('input[data-run-check]').forEach((box) => { box.checked = state.checked.has(box.dataset.runCheck); });
    }

    // -- the request -------------------------------------------------------------------------------------------------------

    function source() {
        const runs = selectedRunIds();
        if (!runs.length) return null;
        const selection = selectionValue();
        if (selection === 'selected') {
            const chosen = Array.from(state.picked.values()).filter((ref) => state.checked.has(ref.research_run_id));
            if (!chosen.length) return null;
            chosen.sort((a, b) => (a.research_run_id + a.research_result_id).localeCompare(b.research_run_id + b.research_result_id));
            return { mode: 'research_runs', research_run_ids: runs, selection, selected: chosen };
        }
        return { mode: 'research_runs', research_run_ids: runs, selection };
    }

    /** The period part of the request: `common` (every source run used one period) or the user's explicit Discovery end. */
    function periodRequest() {
        const policy = document.querySelector('input[name="auto-period-policy"]:checked')?.value || 'explicit';
        if (policy === 'common') return { period_policy: 'common' };
        const end = byId('auto-discovery-end').value;
        return { period_policy: 'explicit', ...(end ? { periods: { discovery_end: end } } : {}) };
    }

    // -- the pool summary (every count, nothing hidden) --------------------------------------------------------------------

    function renderSummary(pool, deployment = null) {
        const box = byId('auto-pool-summary');
        if (!pool) {
            box.hidden = true;
            return;
        }
        box.hidden = false;
        const dep = deployment || pool.deployment || null;
        byId('auto-pool-title').textContent = pool.title || 'Candidate Pool';
        byId('pool-runs').textContent = fmt(pool.run_count);
        byId('pool-raw').textContent = fmt(pool.raw_source_count);
        byId('pool-duplicates').textContent = fmt(pool.duplicate_count);
        byId('pool-unique').textContent = fmt(pool.unique_candidate_count);
        byId('pool-per-candidate').textContent = dep ? fmt(dep.configurations_per_candidate) : '—';
        byId('pool-total').textContent = dep
            ? `${fmt(pool.unique_candidate_count)} × ${fmt(dep.configurations_per_candidate)} = ${fmt(dep.total_configurations)}`
            : '—';
        const known = new Map(state.runs.map((r) => [r.run_id, r]));
        byId('pool-per-run').querySelector('tbody').innerHTML = (pool.per_run || []).map((run) => {
            const wording = pool.selection === 'pareto' ? 'Pareto' : pool.selection === 'all_retained' ? 'Retained' : 'Selected';
            return `<tr data-run='${esc(run.run_id)}'><td>${esc(run.run_id)}</td><td>${wording}: ${fmt(run.refs)}</td>
                <td>${fmt(run.unique_candidates)}</td><td>${fmt(run.shared_with_other_runs)}</td><td>${known.get(run.run_id) ? fmt(known.get(run.run_id).retained_count) : '—'}</td></tr>`;
        }).join('');
        const note = byId('pool-note');
        note.textContent = pool.pareto_note || '';
        note.hidden = !pool.pareto_note;
        const warning = byId('pool-warning');
        warning.hidden = !pool.size_warning;
        warning.textContent = pool.size_warning || '';
        renderContext(pool);
    }

    function renderContext(pool) {
        const box = byId('pool-context');
        const groups = pool.context_differences || [];
        box.hidden = !groups.length;
        if (!groups.length) {
            box.replaceChildren();
            return;
        }
        box.innerHTML = `<strong>The source Research runs used different contexts.</strong>
            ${groups.map((group) => `<div data-context-group='${esc(group.group)}'><p>${esc(group.message)}</p>
                <ul>${group.dimensions.map((dim) => `<li data-context='${esc(dim.key)}'><strong>${esc(dim.label)}:</strong>
                    ${dim.values.map((v) => `${esc(v.value)} <small>(${v.runs.map(esc).join(', ')})</small>`).join(' · ')}</li>`).join('')}</ul></div>`).join('')}
            <p class='research-note'>${esc(pool.context_note || '')}</p>`;
    }

    // -- periods: ONE Discovery / Confirmation period per run, never chosen silently -----------------------------------------

    function applyPeriods(pool) {
        const fieldset = byId('auto-period-policy');
        const note = byId('auto-period-note');
        const input = byId('auto-discovery-end');
        if (!pool || pool.mode !== 'research_runs') {
            fieldset.hidden = true;
            note.hidden = true;
            input.disabled = false;
            return;
        }
        const periods = pool.periods || {};
        const common = periods.common;
        fieldset.hidden = false;
        const commonRadio = fieldset.querySelector('input[value="common"]');
        const explicitRadio = fieldset.querySelector('input[value="explicit"]');
        commonRadio.disabled = periods.requires_explicit;
        byId('auto-period-common').textContent = common
            ? `Discovery to ${common.discovery_end}; Confirmation from ${common.confirmation_start}`
            : 'not available: the runs do not share one period';
        if (periods.requires_explicit) {
            explicitRadio.checked = true;
            note.hidden = false;
            note.textContent = periods.match
                ? 'The selected runs did not record a period; choose the Automation Discovery end explicitly.'
                : `The selected Research runs used different periods (${periods.distinct.map((d) => `${d.runs.join(', ')}: Discovery to ${d.periods.discovery_end || '?'}`).join('; ')}). Choose the Automation Discovery end explicitly: nothing is averaged or taken from one run for you.`;
            if (!state.periodTouched) input.value = '';
            input.required = true;
        } else {
            note.hidden = true;
            input.required = false;
            // The runs agree: their common period is the default (the user may still choose explicit periods; that choice is kept).
            if (!state.periodTouched && common) commonRadio.checked = true;
        }
        const useCommon = commonRadio.checked && !commonRadio.disabled;
        input.disabled = useCommon;
        if (useCommon && common) input.value = common.discovery_end;
    }

    // -- resolving the pool (cheap, read-only): the summary exists even when the periods are not chosen yet ----------------

    async function refresh() {
        const candidateSource = source();
        const seq = ++state.seq;
        if (!candidateSource) {
            state.info = null;
            renderSummary(null);
            applyPeriods(null);
            return null;
        }
        try {
            const data = await fetchJson('/api/automation/candidates/resolve', { method: 'POST', body: JSON.stringify({ candidate_source: candidateSource }) });
            if (seq !== state.seq) return null;
            state.info = data.pool;
            applyPeriods(data.pool);
            renderSummary(data.pool);
            byId('auto-candidates-error').hidden = true;
            return data.pool;
        } catch (err) {
            if (seq !== state.seq) return null;
            state.info = null;
            renderSummary(null);
            byId('auto-candidates-error').textContent = err.message;
            byId('auto-candidates-error').hidden = false;
            return null;
        }
    }

    // -- manual selection: grouped by run, filtered and paged on the server -------------------------------------------------

    const refKey = (run, result) => `${run}\u0000${result}`;

    async function loadPickerPage(runId, reset = false) {
        const entry = state.pickers.get(runId) || { rows: [], total: 0, loaded: 0 };
        if (reset) Object.assign(entry, { rows: [], total: 0, loaded: 0 });
        state.pickers.set(runId, entry);
        const filter = byId('auto-pool-pick-filter').value.trim();
        const direction = byId('auto-pool-pick-direction').value;
        const params = new URLSearchParams({ view: 'all', limit: String(PAGE), offset: String(entry.loaded) });
        if (filter) params.set('q', filter);
        if (direction) params.set('direction', direction);
        const data = await fetchJson(`/api/automation/research-runs/${encodeURIComponent(runId)}/candidates?${params}`);
        entry.rows.push(...(data.rows || []));
        entry.total = data.total;
        entry.loaded += (data.rows || []).length;
    }

    function renderPicker() {
        const root = byId('auto-pool-pick-groups');
        root.replaceChildren();
        selectedRunIds().forEach((runId) => {
            const entry = state.pickers.get(runId) || { rows: [], total: 0, loaded: 0 };
            const details = document.createElement('details');
            details.open = true;
            details.dataset.pickRun = runId;
            details.innerHTML = `<summary><strong>${esc(runId)}</strong> <small>${fmt(entry.total)} candidates match · ${fmt(entry.loaded)} shown</small></summary>
                <div class='research-table-wrap auto-pick-table'><table><thead><tr><th></th><th>Setup</th><th>Direction</th><th>Risk policy</th><th>Pareto</th><th>Discovery pass %</th><th>Discovery fail %</th><th>Support</th></tr></thead>
                <tbody>${entry.rows.map((row) => {
                    const pct = (v) => (v == null ? '—' : `${Number(v).toFixed(2)}%`);
                    return `<tr><td><input type='checkbox' data-pool-pick data-run='${esc(runId)}' data-result='${esc(row.result_id)}' ${state.picked.has(refKey(runId, row.result_id)) ? 'checked' : ''} aria-label='Select ${esc(row.setup_label)}'></td>
                        <td>${esc(row.setup_label)}</td><td>${esc(directionLabel(row.direction))}</td><td>${esc(row.risk_policy_label)}</td>
                        <td>${row.pareto_discovery ? 'Pareto' : ''}</td><td>${pct(row.discovery_pass_pct)}</td><td>${pct(row.discovery_fail_pct)}</td><td>${fmt(row.discovery_support ?? 0)}</td></tr>`;
                }).join('')}</tbody></table></div>
                ${entry.loaded < entry.total ? `<button type='button' class='btn btn-secondary btn-sm' data-pool-more='${esc(runId)}'>Load more (${fmt(entry.total - entry.loaded)} left)</button>` : ''}`;
            root.append(details);
        });
        byId('auto-pool-picked').textContent = `${fmt(state.picked.size)} selected`;
    }

    async function showPicker(reset = false) {
        byId('auto-pool-pick-wrap').hidden = false;
        try {
            await Promise.all(selectedRunIds().map((id) => (reset || !state.pickers.has(id) ? loadPickerPage(id, true) : Promise.resolve())));
        } catch (err) {
            byId('auto-candidates-error').textContent = `Could not load the Research candidates: ${err.message}`;
            byId('auto-candidates-error').hidden = false;
        }
        renderPicker();
    }

    // -- wiring --------------------------------------------------------------------------------------------------------------

    async function changed() {
        await refresh();
        onSourceChange();
    }

    function init() {
        byId('auto-runs-body').addEventListener('change', async (event) => {
            const id = event.target.dataset?.runCheck;
            if (!id) return;
            if (event.target.checked) state.checked.add(id);
            else {
                state.checked.delete(id);
                state.pickers.delete(id);
                Array.from(state.picked.keys()).filter((key) => key.startsWith(`${id}\u0000`)).forEach((key) => state.picked.delete(key));
            }
            if (selectionValue() === 'selected') await showPicker();
            await changed();
        });
        document.querySelectorAll('input[name="auto-pool-selection"]').forEach((radio) => radio.addEventListener('change', async () => {
            if (selectionValue() === 'selected') await showPicker();
            else byId('auto-pool-pick-wrap').hidden = true;
            await changed();
        }));
        byId('auto-pool-pick-groups').addEventListener('change', async (event) => {
            const box = event.target;
            if (!('poolPick' in box.dataset)) return;
            const key = refKey(box.dataset.run, box.dataset.result);
            if (box.checked) state.picked.set(key, { research_run_id: box.dataset.run, research_result_id: box.dataset.result });
            else state.picked.delete(key);
            byId('auto-pool-picked').textContent = `${fmt(state.picked.size)} selected`;
            await changed();
        });
        byId('auto-pool-pick-groups').addEventListener('click', async (event) => {
            const run = event.target.dataset?.poolMore;
            if (!run) return;
            event.target.disabled = true;
            await loadPickerPage(run);
            renderPicker();
        });
        let timer = null;
        const reload = () => {
            clearTimeout(timer);
            timer = setTimeout(() => showPicker(true), 250);
        };
        byId('auto-pool-pick-filter').addEventListener('input', reload);
        byId('auto-pool-pick-direction').addEventListener('change', reload);
        byId('auto-pool-pick-clear').addEventListener('click', async () => {
            state.picked.clear();
            renderPicker();
            await changed();
        });
        document.querySelectorAll('input[name="auto-period-policy"]').forEach((radio) => radio.addEventListener('change', () => {
            state.periodTouched = true;
            applyPeriods(state.info);
            onSourceChange();
        }));
        byId('auto-discovery-end').addEventListener('input', () => { state.periodTouched = true; });
    }

    return { init, loadRuns, source, periodRequest, renderSummary, refresh, setRunsChecked, setSelection(value) {
        const radio = document.querySelector(`input[name="auto-pool-selection"][value="${value}"]`);
        if (radio) radio.checked = true;
    }, selectedRunIds, info: () => state.info, showPicker };
}
