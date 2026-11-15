import { fetchJson } from '../../core/api.js';
import {
    directionLabel, dllText, esc, exitText, isLegacyRun, paramText, pct, researchResultHref, researchRunHref, rText,
    strategyLabel, TRAIL_MODE_LABELS, usd,
} from './shared.js';

const root = document.querySelector('[data-automation-page="run"]');
const runId = root.dataset.runId;
const byId = (id) => document.getElementById(id);

const state = {
    run: null,
    facets: null,
    pool: null,
    candPage: 1,
    candPageCount: 1,
    view: 'results',
    sort: { col: 'discovery_pass_pct', desc: true },
    filters: {},
    page: 1,
    pageSize: 50,
    pageCount: 1,
};

// ---------------------------------------------------------------------------
// The frozen run (everything is read from what the run stored, never from today's defaults)
// ---------------------------------------------------------------------------

function sourceText(config) {
    const source = config.source || {};
    if (source.mode === 'research_run') {
        const label = { pareto: 'Pareto candidates', all_retained: 'All retained candidates', selected: 'Selected candidates' }[source.selection] || source.selection;
        return `Research run ${source.research_run_id} · ${label}`;
    }
    if (source.mode === 'research_runs') {
        const label = { pareto: 'Union of Pareto candidates', all_retained: 'All retained candidates', selected: 'Selected candidates' }[source.selection] || source.selection;
        const n = (source.research_run_ids || []).length;
        return `Candidate Pool · ${label} from ${n} Research run${n === 1 ? '' : 's'}`;
    }
    if (source.mode === 'research_result') return `Single Research result (run ${source.research_run_id})`;
    return 'Chosen manually (Setup + Risk Policy + Direction)';
}

function strategyDetail(id, params) {
    const list = (values, fmt = rText) => (values || []).map(fmt).join(' · ');
    switch (id) {
        case 'break_even': return `arm ${list(params.be_arm_rs)}`;
        case 'r_trail': return `arm ${list(params.trail_arm_rs)} · distance ${list(params.trail_distance_rs)}`;
        case 'prev_bar_trail': return `arm ${list(params.trail_arm_rs)}`;
        case 'be_then_trail': {
            const modes = (params.trail_modes || []).map((m) => TRAIL_MODE_LABELS[m] || m).join(' / ');
            const dist = params.trail_distance_rs?.length ? ` · distance ${list(params.trail_distance_rs)}` : '';
            return `BE ${list(params.be_arm_rs)} → trail arm ${list(params.trail_arm_rs)} (${modes})${dist}`;
        }
        case 'profit_lock': return `arm ${list(params.lock_arm_rs)} · lock +${list(params.lock_rs)}`;
        default: return 'hard target only';
    }
}

function card(title, body) {
    return `<div><dt>${esc(title)}</dt><dd>${body}</dd></div>`;
}

function renderFrozenV2(run) {
    const config = run.config || {};
    const meta = run.metadata || {};
    const size = meta.size || run.search_space?.size || {};
    const exit = config.exit_space || {};
    const account = config.account_space || {};
    const rb = config.base_rulebook || {};
    const execution = config.execution || {};
    const periods = config.periods || {};
    const starts = (n) => (n != null ? ` · ${Number(n).toLocaleString()} account starts` : '');
    const strategies = Object.entries(exit.strategies || {}).map(([id, params]) => `<li><strong>${esc(strategyLabel(id))}</strong>: ${esc(strategyDetail(id, params))}</li>`).join('');
    const breakdown = (size.exit_breakdown || []).map((row) => `${esc(row.label)} ${Number(row.configurations).toLocaleString()}${row.excluded ? ` (${Number(row.excluded).toLocaleString()} invalid combinations excluded)` : ''}`).join(' · ');
    const dlls = (account.dlls_resolved_usd || account.dlls_usd || []).map((d) => (d == null ? 'Off' : usd(d))).join(' · ');
    const fractions = (account.dll_resolution || []).map((r) => `${Number((r.fraction_of_mll * 100).toFixed(4))}% of ${usd(r.mll_usd)} = ${usd(r.usd)}`).join(' · ');
    const dups = (config.source?.duplicates || []).length;
    const lock = rb.trailing_lock_threshold_usd != null ? ` · lock at ${usd(rb.trailing_lock_threshold_usd)}` : '';
    const notices = (meta.coverage_notices || []);

    byId('auto-frozen-space').innerHTML = [
        card('Candidate source', `${esc(sourceText(config))}${dups ? `<br><small>${dups} accidental duplicate${dups === 1 ? '' : 's'} collapsed (their Research result ids are kept)</small>` : ''}`),
        card('Research candidates', `<strong>${Number(run.candidate_count).toLocaleString()}</strong> fixed (Setup + Risk + Direction)`),
        card('Target R', esc((exit.target_rs || []).map(rText).join(' · '))),
        card('Exit management', `<ul class='auto-frozen-list'>${strategies}</ul>`),
        card('Daily Loss Limit (DLL)', `${esc(dlls)}${fractions ? `<br><small>Frozen from fractions: ${esc(fractions)}</small>` : ''}`),
        card('One trade / session', esc((account.one_trade_per_session || []).map((o) => (o ? 'On' : 'Off')).join(' · '))),
        card('Minimum trading days', esc((account.min_trading_days || []).map((d) => `${d}d`).join(' · '))),
        card('Base account rules', `${usd(rb.starting_balance_usd)} balance · ${usd(rb.profit_target_usd)} target · ${usd(rb.max_loss_usd)} MLL (${esc(rb.trailing_mode)}${esc(lock)})`),
        card('Fee profile', esc(String(execution.fee_profile || '').replaceAll('_', ' '))),
        card('Execution penalty (fixed)', esc(String(execution.penalty_profile || '').replace(/^./, (c) => c.toUpperCase()))),
        card('Replay', `${esc(execution.resolution)} · execution model ${esc(execution.execution_model_version)} · managed exits ${esc(execution.managed_exit_version)}`),
        card('Discovery period', `${esc(periods.discovery_start || 'start of data')} → ${esc(periods.discovery_end)}${starts(meta.discovery_starts_count)}`),
        card('Confirmation period', `${esc(periods.confirmation_start)} → ${esc(periods.confirmation_end || 'end of data')}${starts(meta.confirmation_starts_count)}`),
        card('Size', `<strong>${Number(run.total_configurations).toLocaleString()}</strong> configurations = ${Number(size.candidate_count || run.candidate_count).toLocaleString()} candidates × ${Number(size.exit_configurations_per_candidate || 0).toLocaleString()} exit configs × ${Number(size.account_configurations || 0).toLocaleString()} account configs<br><small>${breakdown}</small>`),
        card('Versions', `automation ${esc(run.engine_version)} (schema ${esc(run.automation_version)}) · prop simulator ${esc(run.simulator_version)}`),
        ...(notices.length ? [card('Coverage notices', `<ul class='auto-frozen-list'>${notices.map((n) => `<li>${esc(n.label)}: ${esc(n.reason || n.status)}</li>`).join('')}</ul>`)] : []),
    ].join('');

    byId('auto-candidate-total').textContent = Number(run.candidate_count || (config.candidates || []).length).toLocaleString();
}

function sourcesCell(sources, fallbackRun, fallbackResult) {
    const list = sources && sources.length ? sources : (fallbackResult ? [{ research_run_id: fallbackRun, research_result_id: fallbackResult }] : []);
    if (!list.length) return '—';
    const one = (src) => {
        const href = researchResultHref(src.research_run_id, src.research_result_id);
        return href ? `<a href='${href}'>${esc(src.research_result_id)}</a>` : esc(src.research_result_id);
    };
    if (list.length === 1) return one(list[0]);
    return `<details class='auto-sources'><summary>${list.length} Research results</summary><ul>${list.map((src) => `<li data-source-run='${esc(src.research_run_id)}'><a href='${researchRunHref(src.research_run_id)}'>${esc(src.research_run_id)}</a> / ${one(src)}${src.pareto_discovery === true ? ' · Pareto' : ''}</li>`).join('')}</ul></details>`;
}

let candSeq = 0;      // the newest candidate request wins (the search box fires on every keystroke)

async function loadFrozenCandidates() {
    const seq = ++candSeq;
    const params = new URLSearchParams({ page: String(state.candPage), page_size: '50' });
    const q = byId('auto-cand-search').value.trim();
    const sourceRun = byId('auto-cand-source-run').value;
    if (q) params.set('q', q);
    if (sourceRun) params.set('source_run', sourceRun);
    const data = await fetchJson(`/api/automation/runs/${encodeURIComponent(runId)}/candidates?${params}`);
    if (seq !== candSeq) return;
    const body = document.querySelector('#auto-frozen-candidates tbody');
    body.replaceChildren();
    data.rows.forEach((c) => {
        const tr = document.createElement('tr');
        tr.dataset.candidate = c.candidate_key;
        tr.innerHTML = `<td>${esc(c.setup_label || c.setup_definition_id)}<br><small>${esc(c.setup_definition_id)}</small></td>
            <td>${esc(directionLabel(c.direction))}</td><td>${esc(c.risk_policy_label || '—')}</td>
            <td>${c.matching_count != null ? Number(c.matching_count).toLocaleString() : '—'}</td>
            <td>${sourcesCell(c.sources, c.source_research_run_id, c.source_research_result_id)}</td>`;
        body.append(tr);
    });
    state.candPageCount = Math.max(1, data.page_count || 1);
    byId('auto-cand-info').textContent = `Page ${data.page} of ${state.candPageCount} · ${Number(data.filtered_count).toLocaleString()} candidate${data.filtered_count === 1 ? '' : 's'}`;
    byId('auto-cand-prev').disabled = data.page <= 1;
    byId('auto-cand-next').disabled = data.page >= state.candPageCount;
}

// ---------------------------------------------------------------------------
// The Candidate Pool this run froze (provenance, never recomputed)
// ---------------------------------------------------------------------------

function renderPoolCard(pool) {
    const card = byId('auto-pool-card');
    if (!pool || pool.mode !== 'research_runs') {
        card.hidden = true;
        return;
    }
    card.hidden = false;
    byId('auto-pool-card-title').textContent = pool.title;
    const stat = (label, value) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`;
    byId('auto-pool-card-counts').innerHTML = [
        stat('Research runs', Number(pool.run_count).toLocaleString()),
        stat('Raw candidate references', Number(pool.raw_source_count).toLocaleString()),
        stat('Semantic duplicates', Number(pool.duplicate_count).toLocaleString()),
        stat('Unique candidates', Number(pool.unique_candidate_count).toLocaleString()),
        stat('Candidates found in several runs', Number(pool.multi_source_candidates).toLocaleString()),
        stat('Period policy', pool.periods?.policy === 'common' ? 'Common period of the source runs' : 'Explicit Automation periods'),
    ].join('');
    byId('auto-pool-card-runs').querySelector('tbody').innerHTML = (pool.per_run || []).map((r) => `
        <tr data-run='${esc(r.run_id)}'><td><a href='${researchRunHref(r.run_id)}'>${esc(r.run_id)}</a></td><td>${Number(r.refs).toLocaleString()}</td>
        <td>${Number(r.pareto_refs).toLocaleString()}</td><td>${Number(r.unique_candidates).toLocaleString()}</td><td>${Number(r.shared_with_other_runs).toLocaleString()}</td></tr>`).join('');
    const note = byId('auto-pool-card-note');
    note.hidden = !pool.pareto_note;
    note.textContent = pool.pareto_note || '';
    const context = byId('auto-pool-card-context');
    const groups = pool.context_differences || [];
    context.hidden = !groups.length;
    context.innerHTML = groups.length ? `<strong>The source Research runs used different contexts.</strong>${groups.map((g) => `<div><p>${esc(g.message)}</p><ul>${g.dimensions.map((d) => `<li><strong>${esc(d.label)}:</strong> ${d.values.map((v) => `${esc(v.value)} <small>(${v.runs.map(esc).join(', ')})</small>`).join(' · ')}</li>`).join('')}</ul></div>`).join('')}<p class='research-note'>${esc(pool.context_note || '')}</p>` : '';
}

function renderFrozenLegacy(run) {
    const config = run.config || {};
    const space = config.search_space || run.search_space || {};
    const risk = space.risk_sweep || {};
    const rb = config.base_rulebook || {};
    const execution = config.execution || {};
    const periods = config.periods || {};
    byId('auto-legacy-banner').hidden = false;
    byId('auto-legacy-banner').textContent = 'This run was created when Automation also searched Direction and Risk Policy for one Setup. It is shown exactly as it was stored; new runs take fixed Research candidates and search only how to deploy them.';
    byId('auto-frozen-space').innerHTML = [
        card('Setup', `${esc(run.metadata?.setup_name || run.setup_definition_id)}<br>${esc(run.setup_definition_id)}`),
        card('Target R', esc((space.target_rs || []).map(rText).join(' · '))),
        card('Directions searched', esc((space.directions || []).map(directionLabel).join(' · '))),
        card('Fixed risk searched', esc((risk.fixed_usd || []).map(usd).join(' · ') || 'None')),
        card('Buffer risk searched', esc(`/${(risk.buffer?.divisors || []).join(' · /')} with floors ${(risk.buffer?.floors_usd || []).map(usd).join(' · ')}`)),
        card('Daily Loss Limit (DLL)', esc((space.dlls_usd || []).map((d) => (d == null ? 'Off' : usd(d))).join(' · '))),
        card('One trade / session', esc((space.one_trade_per_session || []).map((o) => (o ? 'On' : 'Off')).join(' · '))),
        card('Minimum trading days', esc((space.min_trading_days || []).map((d) => `${d}d`).join(' · '))),
        card('Base account rules', `${usd(rb.starting_balance_usd)} balance · ${usd(rb.profit_target_usd)} target · ${usd(rb.max_loss_usd)} MLL (${esc(rb.trailing_mode)})`),
        card('Execution', `${esc(execution.fee_profile)} · penalty ${esc(execution.penalty_profile)} · ${esc(execution.resolution)}`),
        card('Periods', `${esc(periods.discovery_start || 'start of data')} → ${esc(periods.discovery_end)} · ${esc(periods.confirmation_start)} → ${esc(periods.confirmation_end || 'end of data')}`),
        card('Total configurations', `<strong>${Number(run.total_configurations).toLocaleString()}</strong>`),
        card('Versions', `automation ${esc(run.engine_version)} · prop simulator ${esc(run.simulator_version)}`),
    ].join('');
    byId('auto-frozen-candidates-panel').hidden = true;
}

// ---------------------------------------------------------------------------
// Filters (built from the run's own facets)
// ---------------------------------------------------------------------------

function filterSpecs(facets) {
    const candidateName = (c) => `${c.setup_label || 'Candidate'} · ${directionLabel(c.direction)} · ${c.risk_policy_label || ''}${c.source_research_result_id ? ` (${c.source_research_result_id})` : ''}`;
    const setupNames = new Map((facets.candidates || []).map((c) => [c.setup_definition_id, c.setup_label]));
    return [
        { id: 'candidate', label: 'Research candidate', options: (facets.candidates || []).map((c) => [c.candidate_key, candidateName(c)]) },
        { id: 'source_run', label: 'Source Research run', options: (facets.source_runs || []).map((r) => [r.research_run_id, `${r.research_run_id} (${r.candidates} candidates)`]) },
        { id: 'setup', label: 'Setup', options: (facets.setups || []).map((s) => [s, setupNames.get(s) || s]) },
        { id: 'direction', label: 'Direction', options: (facets.directions || []).map((d) => [d, directionLabel(d)]) },
        { id: 'risk_policy_id', label: 'Risk policy', options: (facets.risk_policies || []).map((r) => [r.risk_policy_id, r.label]) },
        { id: 'risk_type', label: 'Risk policy type', options: (facets.risk_types || []).map((t) => [t, t === 'fixed' ? 'Fixed dollar' : 'Remaining buffer']) },
        { id: 'exit_strategy', label: 'Exit strategy', options: (facets.exit_strategies || []).map((s) => [s, strategyLabel(s)]) },
        { id: 'target_r', label: 'Target R', options: (facets.target_rs || []).map((v) => [v, rText(v)]) },
        { id: 'be_arm_r', label: 'BE arm', options: (facets.be_arm_rs || []).map((v) => [v, rText(v)]) },
        { id: 'trail_arm_r', label: 'Trail arm', options: (facets.trail_arm_rs || []).map((v) => [v, rText(v)]) },
        { id: 'trail_mode', label: 'Trail type', options: (facets.trail_modes || []).map((v) => [v, TRAIL_MODE_LABELS[v] || v]) },
        { id: 'trail_distance_r', label: 'Trail distance', options: (facets.trail_distance_rs || []).map((v) => [v, rText(v)]) },
        { id: 'lock_arm_r', label: 'Lock arm', options: (facets.lock_arm_rs || []).map((v) => [v, rText(v)]) },
        { id: 'lock_r', label: 'Locked profit', options: (facets.lock_rs || []).map((v) => [v, rText(v)]) },
        { id: 'dll', label: 'DLL', options: (facets.dlls_usd || []).map((v) => [v == null ? 'off' : v, dllText(v)]) },
        { id: 'one_trade_per_session', label: '1 trade / session', options: (facets.one_trade_per_session || []).map((v) => [v ? '1' : '0', v ? 'On' : 'Off']) },
        { id: 'minimum_trading_days', label: 'Min trading days', options: (facets.min_trading_days || []).map((v) => [v, `${v} days`]) },
    ];
}

function renderFilters() {
    const bar = byId('auto-filter-bar');
    bar.replaceChildren();
    filterSpecs(state.facets).forEach((spec) => {
        // A dimension with a single value (or none) offers nothing to filter on.
        if (spec.options.length < 2) return;
        const wrap = document.createElement('div');
        wrap.className = 'filter-item';
        wrap.innerHTML = `<label for='filter-${spec.id}'>${esc(spec.label)}</label>
            <select id='filter-${spec.id}' class='form-control form-control-sm' data-filter='${spec.id}'>
                <option value=''>All</option>${spec.options.map(([value, text]) => `<option value='${esc(value)}'>${esc(text)}</option>`).join('')}
            </select>`;
        bar.append(wrap);
    });
    const sourceResult = document.createElement('div');
    sourceResult.className = 'filter-item';
    sourceResult.innerHTML = `<label for='filter-source_result'>Source Research result</label>
        <input id='filter-source_result' class='form-control form-control-sm' data-filter='source_result' type='text' placeholder='any result id'>`;
    bar.append(sourceResult);
    const min = document.createElement('div');
    min.className = 'filter-item';
    min.innerHTML = `<label for='filter-min_discovery_pass'>Min Discovery pass %</label>
        <input id='filter-min_discovery_pass' class='form-control form-control-sm' data-filter='min_discovery_pass' type='number' min='0' max='100' step='0.1' placeholder='any'>`;
    bar.append(min);
    bar.querySelectorAll('[data-filter]').forEach((control) => control.addEventListener('change', () => {
        const value = control.value;
        if (value === '') delete state.filters[control.dataset.filter];
        else state.filters[control.dataset.filter] = value;
        state.page = 1;
        load();
    }));
}

// ---------------------------------------------------------------------------
// Tables
// ---------------------------------------------------------------------------

function rowCandidate(row) {
    const label = row.setup_label || state.run.metadata?.setup_name || row.setup_definition_id || state.run.setup_definition_id;
    const source = row.source_research_result_id || (row.sources || []).length
        ? `<small class='auto-candidate-sources'>${sourcesCell(row.sources, row.source_research_run_id, row.source_research_result_id)}</small>` : '';
    return `<div class='auto-candidate-cell'><strong>${esc(label)}</strong>${source}</div>`;
}

function renderResults(results) {
    byId('auto-results-table').hidden = false;
    byId('auto-groups-table').hidden = true;
    byId('auto-source-runs-table').hidden = true;
    const tbody = byId('auto-results-body');
    tbody.replaceChildren();
    (results.rows || []).forEach((row) => {
        const tr = document.createElement('tr');
        tr.innerHTML = `
            <td>${rowCandidate(row)}</td>
            <td>${esc(directionLabel(row.direction))}</td>
            <td>${esc(row.risk_policy_label)}</td>
            <td>${esc(exitText(row))}</td>
            <td>${rText(row.target_r)}</td>
            <td>${esc(paramText(row))}</td>
            <td>${esc(dllText(row.dll_usd))}</td>
            <td>${row.one_trade_per_session ? 'On' : 'Off'}</td>
            <td>${row.minimum_trading_days}d</td>
            <td><strong>${pct(row.discovery_pass_pct)}</strong></td>
            <td class='auto-eval-col'>${pct(row.confirmation_pass_pct)}</td>
            <td>${pct(row.discovery_fail_pct)}</td>
            <td class='auto-eval-col'>${pct(row.confirmation_fail_pct)}</td>
            <td>${pct(row.discovery_expire_pct)}</td>
            <td>${row.discovery_median_pass_days != null ? `${row.discovery_median_pass_days}d` : '—'}</td>
            <td>${row.discovery_median_drawdown_usd != null ? `$${Math.round(row.discovery_median_drawdown_usd)}` : '—'}</td>
            <td>${row.ambiguous_pct != null ? pct(row.ambiguous_pct) : '—'}</td>
            <td><a class='btn btn-secondary btn-sm' href='/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(row.result_id)}'>Inspect</a></td>`;
        tbody.append(tr);
    });
    markSort();
}

function renderGroups(groups) {
    byId('auto-results-table').hidden = true;
    byId('auto-source-runs-table').hidden = true;
    byId('auto-groups-table').hidden = false;
    const tbody = byId('auto-groups-body');
    tbody.replaceChildren();
    (groups.rows || []).forEach((group) => {
        const tr = document.createElement('tr');
        tr.dataset.candidate = group.candidate_key;
        const primaryRun = (group.sources && group.sources[0] && group.sources[0].research_run_id) || state.run.source_research_run_id;
        tr.innerHTML = `
            <td><div class='auto-candidate-cell'><strong>${esc(group.setup_label || state.run.metadata?.setup_name || state.run.setup_definition_id)}</strong>${String(group.candidate_key).startsWith('CAND-') ? `<small>${esc(group.candidate_key)}</small>` : ''}</div></td>
            <td>${esc(directionLabel(group.direction))}</td>
            <td>${esc(group.risk_policy_label)}</td>
            <td>${group.source_count > 1 ? `Sources: ${group.source_count} Research results<br>` : ''}${sourcesCell(group.sources, primaryRun, group.source_research_result_id)}</td>
            <td>${Number(group.configurations).toLocaleString()}</td>
            <td><strong>${pct(group.highest_discovery_pass_pct)}</strong></td>
            <td class='auto-eval-col'>${pct(group.highest_confirmation_pass_pct)}</td>
            <td>
                <a class='btn btn-secondary btn-sm' href='/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(group.highest_result_id)}'>Inspect highest</a>
                ${String(group.candidate_key).startsWith('CAND-') ? `<button type='button' class='btn btn-secondary btn-sm' data-show-candidate='${esc(group.candidate_key)}'>Show configurations</button>` : ''}
            </td>`;
        tbody.append(tr);
    });
}

function renderSourceRuns(view) {
    byId('auto-results-table').hidden = true;
    byId('auto-groups-table').hidden = true;
    byId('auto-source-runs-table').hidden = false;
    const tbody = byId('auto-source-runs-body');
    tbody.replaceChildren();
    (view.rows || []).forEach((group) => {
        const tr = document.createElement('tr');
        tr.dataset.sourceRun = group.research_run_id;
        tr.innerHTML = `
            <td><a href='${researchRunHref(group.research_run_id)}'>${esc(group.research_run_id)}</a></td>
            <td>${Number(group.candidates).toLocaleString()}</td>
            <td>${Number(group.configurations).toLocaleString()}</td>
            <td><strong>${pct(group.highest_discovery_pass_pct)}</strong></td>
            <td class='auto-eval-col'>${pct(group.highest_confirmation_pass_pct)}</td>
            <td>${group.highest_result_id ? `<a class='btn btn-secondary btn-sm' href='/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(group.highest_result_id)}'>Inspect highest</a>` : ''}
                <button type='button' class='btn btn-secondary btn-sm' data-show-source-run='${esc(group.research_run_id)}'>Show configurations</button></td>`;
        tbody.append(tr);
    });
}

function markSort() {
    document.querySelectorAll('#auto-results-table th.sortable').forEach((th) => {
        const active = th.dataset.sort === state.sort.col;
        th.dataset.active = active ? '1' : '';
        th.dataset.arrow = state.sort.desc ? '▼' : '▲';
        th.setAttribute('aria-sort', active ? (state.sort.desc ? 'descending' : 'ascending') : 'none');
    });
}

function renderPager(envelope) {
    const total = envelope.filtered_count ?? envelope.total_count ?? 0;
    state.pageCount = Math.max(1, envelope.page_count || 1);
    byId('auto-page-info').textContent = `Page ${envelope.page} of ${state.pageCount} · ${total.toLocaleString()} ${state.view === 'groups' ? 'candidates' : state.view === 'source_runs' ? 'source runs' : 'configurations'}`;
    byId('auto-page-prev').disabled = envelope.page <= 1;
    byId('auto-page-next').disabled = envelope.page >= state.pageCount;
}

let loadSeq = 0;      // only the newest request may render: filters can overlap, and responses can arrive out of order

async function load(first = false) {
    const seq = ++loadSeq;
    const status = byId('auto-results-status');
    status.hidden = false;
    status.dataset.tone = '';
    status.textContent = 'Loading…';
    const params = new URLSearchParams({ page: String(state.page), page_size: String(state.pageSize), sort_by: state.sort.col, sort_desc: state.sort.desc ? '1' : '0' });
    Object.entries(state.filters).forEach(([key, value]) => params.set(key, value));
    if (state.view === 'groups') params.set('view', 'groups');
    if (state.view === 'source_runs') params.set('view', 'source_runs');
    if (first) params.set('facets', '1');
    try {
        const data = await fetchJson(`/api/automation/runs/${encodeURIComponent(runId)}?${params}`);
        if (seq !== loadSeq && !first) return null;                   // a newer request superseded this one
        if (first) {
            state.run = data.run;
            state.facets = data.facets || {};
            state.pool = data.pool || null;
        }
        status.hidden = true;
        if (state.view === 'source_runs') {
            byId('auto-results-count').textContent = (data.source_runs.total_count || 0).toLocaleString();
            byId('auto-results-title').textContent = 'Source Research runs';
            byId('auto-results-sub').innerHTML = 'A <strong>view over provenance</strong>: a candidate found by several Research runs is counted in each of them, so these rows overlap and do not add up to the run. The configurations underneath are never duplicated.';
            renderSourceRuns(data.source_runs);
            renderPager(data.source_runs);
        } else if (state.view === 'groups') {
            byId('auto-results-count').textContent = (data.groups.total_count || 0).toLocaleString();
            byId('auto-results-title').textContent = 'Research candidates';
            byId('auto-results-sub').innerHTML = 'Each candidate with its <strong>highest Discovery pass rate within that candidate</strong>. Its Confirmation rate is evaluation only.';
            renderGroups(data.groups);
            renderPager(data.groups);
        } else {
            byId('auto-results-count').textContent = (data.results.filtered_count || 0).toLocaleString();
            byId('auto-results-title').textContent = 'Deployment configurations';
            byId('auto-results-sub').innerHTML = 'Default order: <strong>Discovery pass rate</strong>, highest first. Confirmation is shown as evaluation and is never the default ranking.';
            renderResults(data.results);
            renderPager(data.results);
        }
        return data;
    } catch (err) {
        status.hidden = false;
        status.dataset.tone = 'error';
        status.textContent = `Failed to load results: ${err.message}`;
        return null;
    }
}

function setView(view) {
    state.view = view;
    state.page = 1;
    document.querySelectorAll('#auto-view-toggle button').forEach((button) => {
        const active = button.dataset.view === view;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    load();
}

function wire() {
    document.querySelectorAll('#auto-results-table th.sortable').forEach((th) => th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (state.sort.col === key) state.sort.desc = !state.sort.desc;
        else state.sort = { col: key, desc: true };
        state.page = 1;
        load();
    }));
    byId('filter-reset-btn').addEventListener('click', () => {
        state.filters = {};
        byId('auto-filter-bar').querySelectorAll('[data-filter]').forEach((control) => { control.value = ''; });
        state.page = 1;
        load();
    });
    document.querySelectorAll('#auto-view-toggle button').forEach((button) => button.addEventListener('click', () => setView(button.dataset.view)));
    byId('auto-page-prev').addEventListener('click', () => { if (state.page > 1) { state.page -= 1; load(); } });
    byId('auto-page-next').addEventListener('click', () => { if (state.page < state.pageCount) { state.page += 1; load(); } });
    byId('auto-page-size').addEventListener('change', (event) => { state.pageSize = Number(event.target.value); state.page = 1; load(); });
    byId('auto-source-runs-body').addEventListener('click', (event) => {
        const run = event.target.dataset?.showSourceRun;
        if (!run) return;
        state.filters.source_run = run;
        const select = byId('filter-source_run');
        if (select) select.value = run;
        setView('results');
    });
    byId('auto-cand-prev').addEventListener('click', () => { if (state.candPage > 1) { state.candPage -= 1; loadFrozenCandidates(); } });
    byId('auto-cand-next').addEventListener('click', () => { if (state.candPage < state.candPageCount) { state.candPage += 1; loadFrozenCandidates(); } });
    let candTimer = null;
    byId('auto-cand-search').addEventListener('input', () => {
        clearTimeout(candTimer);
        candTimer = setTimeout(() => { state.candPage = 1; loadFrozenCandidates(); }, 250);
    });
    byId('auto-cand-source-run').addEventListener('change', () => { state.candPage = 1; loadFrozenCandidates(); });
    byId('auto-groups-body').addEventListener('click', (event) => {
        const key = event.target.dataset?.showCandidate;
        if (!key) return;
        state.filters.candidate = key;
        const select = byId('filter-candidate');
        if (select) select.value = key;
        setView('results');
    });
}

function renderHeader(run) {
    const legacy = isLegacyRun(run);
    byId('auto-run-title').textContent = `Run ${run.run_id}`;
    const runtime = run.runtime_seconds != null ? `${Math.round(run.runtime_seconds)}s runtime` : 'Completed';
    byId('auto-run-sub').textContent = legacy
        ? `${run.metadata?.setup_name || run.setup_definition_id} · ${run.total_configurations.toLocaleString()} configurations · ${runtime}`
        : `${run.candidate_count.toLocaleString()} Research candidate${run.candidate_count === 1 ? '' : 's'} · ${run.total_configurations.toLocaleString()} configurations · ${runtime}`;
    const links = byId('auto-run-backlinks');
    links.replaceChildren();
    const source = run.config?.source || {};
    if (source.mode === 'research_runs') {
        const ids = source.research_run_ids || [];
        const details = document.createElement('details');
        details.className = 'auto-sources';
        details.id = 'auto-run-source-runs';
        details.innerHTML = `<summary>Research Sources (${ids.length} run${ids.length === 1 ? '' : 's'})</summary><ul>${ids.map((id) => `<li><a href='${researchRunHref(id)}'>${esc(id)}</a></li>`).join('')}</ul>`;
        links.append(details);
    } else if (source.research_run_id) {
        const a = document.createElement('a');
        a.className = 'btn btn-secondary btn-sm';
        a.href = researchRunHref(source.research_run_id);
        a.textContent = 'Back to Research Run';
        links.append(a);
    }
}

async function init() {
    const data = await load(true);
    if (!data) return;
    const run = state.run;
    renderHeader(run);
    if (isLegacyRun(run)) renderFrozenLegacy(run);
    else {
        renderFrozenV2(run);
        renderPoolCard(state.pool);
        const runs = state.facets.source_runs || [];
        const select = byId('auto-cand-source-run');
        select.hidden = runs.length < 2;
        runs.forEach((r) => select.append(new Option(`${r.research_run_id} (${r.candidates})`, r.research_run_id)));
        byId('auto-view-source-runs').hidden = runs.length < 2;
        try { await loadFrozenCandidates(); } catch (err) { document.querySelector('#auto-frozen-candidates tbody').innerHTML = `<tr><td colspan='5'>Could not load the candidates: ${esc(err.message)}</td></tr>`; }
    }
    renderFilters();
    wire();
    markSort();
}

init();
