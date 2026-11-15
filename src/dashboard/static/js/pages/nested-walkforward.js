// Research -> Walk-Forward Validation: the nested selection-procedure study. All data is rendered with textContent only.
import { fetchJson } from '../core/api.js';

const root = document.querySelector('[data-nested-walkforward]');
const BASE = '/api/research/nested-walkforward';
const POLICY_LABELS = { fixed_2r: 'Fixed 2R', fixed_3r: 'Fixed 3R', managed_3r: 'Managed 3R' };

function init() {
    const $ = id => document.getElementById(`wf-${id}`);
    let options = null, result = null, timer = null, defaultManifest = null, availability = 'Loading data availability…';
    const num = (v, d = 2) => Number.isFinite(v) ? v.toFixed(d) : '—';
    const money = v => Number.isFinite(v) ? `${v < 0 ? '-' : ''}$${Math.abs(v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 })}` : '—';
    const node = (tag, text, cls) => { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; if (cls) n.className = cls; return n; };
    const message = text => { $('status').textContent = text; };
    const row = (body, cells) => { const tr = node('tr'); cells.forEach(c => tr.append(c instanceof Node ? c : node('td', String(c ?? '—')))); body.append(tr); return tr; };
    const prose = text => node('td', text, 'wf-prose');
    const yearsChosen = () => [...document.querySelectorAll('#wf-years input:checked')].map(i => Number(i.value));

    function manifestFromText() {
        try { return { value: JSON.parse($('manifest').value) }; } catch (e) { return { error: `Manifest is not valid JSON: ${e.message}` }; }
    }
    function requestBody() {
        const parsed = manifestFromText();
        if (parsed.error) throw new Error(parsed.error);
        return { manifest: parsed.value, test_years: yearsChosen() };
    }
    function setBusy(running) {
        const noYears = yearsChosen().length === 0;
        $('run').disabled = running || !options || noYears;
        $('plan').disabled = running || !options || noYears;
        $('cancel').disabled = !running;
    }

    function renderManifest(manifest) {
        $('candidates').replaceChildren(); $('risks').replaceChildren();
        for (const c of manifest.candidates || []) {
            row($('candidates'), [c.key, (c.predicate_ids || []).join(' + ') || 'none (the baseline alone)' + (c.setup_definition_id ? ` · saved ${c.setup_definition_id}` : ''),
                c.provenance, prose(c.rationale)]);
        }
        for (const r of manifest.risk_policies || []) {
            row($('risks'), [r.type, Object.entries(r.parameters || {}).map(([k, v]) => `${k}=${v}`).join(', '), prose(r.rationale)]);
        }
    }

    function renderOptions() {
        defaultManifest = options.default_manifest;
        $('manifest').value = JSON.stringify(defaultManifest, null, 2);
        renderManifest(defaultManifest);
        $('ranking').textContent = options.ranking_order.join(' → ');
        const scope = $('scope'); scope.replaceChildren();
        for (const text of [
            `Level A: at most ${options.limits.max_candidates} setups, ${options.limits.max_risk_policies} risk policies, both directions (up to 24 arms), a shortlist of ${options.limits.max_shortlist}, and exactly three exit policies (${Object.values(POLICY_LABELS).join(', ')}).`,
            'Selection uses the authoritative simulator only; sensitivity scenarios are never used to choose anything.',
            `At most ${options.limits.max_folds} folds per study; a full schedule is never started implicitly.`]) scope.append(node('li', text));
        $('years').replaceChildren();
        for (const year of options.eligible_test_years) {
            const label = node('label'), box = node('input');
            box.type = 'checkbox'; box.value = String(year); box.addEventListener('change', () => setBusy(false));
            label.append(box, node('span', String(year))); $('years').append(label);
        }
        availability = options.available ? `Data available: ${options.coverage.start} → ${options.coverage.end}. Choose one or more test years.` : (options.warning || 'Canonical data unavailable.');
        message(availability);
        setBusy(false);
    }

    function showPlanError(text) { $('plan-error').hidden = !text; $('plan-error').textContent = text || ''; }

    function renderPlan(plan) {
        $('plan-panel').hidden = false;
        const s = plan.size;
        $('size').textContent = `${s.folds} fold(s) · ${s.candidate_arms} candidate arms · ${s.inner_deployments_per_fold} inner deployments per fold · ` +
            `${s.planned_account_evaluations.toLocaleString()} account evaluations (limit ${s.limit.toLocaleString()}) · at most ${s.distinct_events_replayed_at_most.toLocaleString()} distinct events replayed; ` +
            `${s.duplicate_event_work_avoided_by_cache.toLocaleString()} repeated event replays avoided by the event cache · workload: ${s.workload}. ${s.memory}. Coverage ${plan.coverage_complete ? 'complete' : 'INCOMPLETE — the study will refuse to run'}.`;
        $('folds-plan').replaceChildren();
        for (const f of plan.folds) {
            const cov = f.replay_coverage;
            row($('folds-plan'), [f.test_year, `${f.training.start} → ${f.training.end}`, `${f.inner.start} → ${f.inner.end}`, `${f.outer.start} → ${f.outer.end}`,
                `${f.starts.training.count} / ${f.starts.inner.count} / ${f.starts.outer.count}`,
                cov.available && cov.without_bars === 0 ? `complete (${f.events_needing_bars.toLocaleString()} events)` : `MISSING bars for ${cov.without_bars} of ${cov.requested}`,
                f.planned_account_evaluations.toLocaleString()]);
        }
    }

    async function plan() {
        showPlanError('');
        try { renderPlan(await fetchJson(`${BASE}/plan`, { method: 'POST', body: JSON.stringify(requestBody()) })); }
        catch (e) { $('plan-panel').hidden = true; showPlanError(e.message); }
    }

    function metricCard(label, value) {
        const card = node('div', undefined, 'research-metric'); card.append(node('span', label), node('strong', value)); return card;
    }

    function renderResult() {
        if (!result) return;
        $('results').hidden = false;
        $('result-note').textContent = `${result.study_id} · manifest ${result.manifest.manifest_id} · ${result.folds.length} fold(s) · ${fmtSeconds(result.runtime_seconds)}. Retrospective historical process validation; read the limitations below.`;
        $('fold-table').replaceChildren(); $('fold-select').replaceChildren();
        for (const f of result.folds) {
            const test = f.outer.test, ref = f.outer.reference;
            const choice = f.frozen ? `${f.frozen.setup} · ${f.frozen.risk} · ${f.frozen.direction} · ${POLICY_LABELS[f.frozen.exit_policy]}` : `NO SELECTION — ${f.no_selection_reason}`;
            row($('fold-table'), [f.test_year, f.state, prose(choice),
                test ? `${test.counts.PASSED} / ${test.counts.FAILED} / ${test.counts.EXPIRED} of ${test.evaluations}` : '—',
                test ? num(test.pass_pct) : '—', test ? money(test.mean_ending_pnl) : '—', ref ? num(ref.pass_pct) : '—']);
            const opt = node('option', `${f.test_year} · ${f.state}`); opt.value = String(f.test_year); $('fold-select').append(opt);
        }
        const a = result.aggregate, p = a.selected_pooled_outer, r = a.reference_pooled_outer;
        const cards = $('aggregate'); cards.replaceChildren();
        cards.append(metricCard('Completed folds', `${a.completed_folds} of ${a.folds}`),
            metricCard('No-selection folds', a.no_selection_folds.length ? a.no_selection_folds.join(', ') : 'none'),
            metricCard('Exit policy frequency', Object.entries(a.exit_policy_frequency).map(([k, v]) => `${POLICY_LABELS[k]} ×${v}`).join(', ') || '—'),
            metricCard('Same deployment as previous fold', String(a.same_deployment_as_previous_fold)),
            metricCard('Pooled outer pass % (selected)', p ? `${num(p.pass_pct)} (${p.counts.PASSED}/${p.evaluations})` : '—'),
            metricCard('Pooled outer pass % (reference)', r ? `${num(r.pass_pct)} (${r.counts.PASSED}/${r.evaluations})` : '—'),
            metricCard('Selected − reference (pp, folds with both)', Number.isFinite(a.selected_minus_reference_pp_on_folds_with_both) ? num(a.selected_minus_reference_pp_on_folds_with_both) : '—'));
        $('interpretation').textContent = a.interpretation;
        const lim = $('limitations'); lim.replaceChildren(); result.limitations.forEach(t => lim.append(node('li', t)));
        $('export').href = `${BASE}/export`;
        renderTrace();
    }

    function fmtSeconds(s) { return Number.isFinite(s) ? `${s.toFixed(1)} s` : '—'; }

    function table(headers, rows) {
        const wrap = node('div', undefined, 'research-table-wrap'), t = node('table', undefined, 'data-table');
        const head = node('tr'); headers.forEach(h => head.append(node('th', h))); t.append(node('thead')); t.firstChild.append(head);
        const body = node('tbody'); rows.forEach(cells => row(body, cells)); t.append(body); wrap.append(t); return wrap;
    }

    function renderTrace() {
        const fold = result.folds.find(f => String(f.test_year) === $('fold-select').value) || result.folds[0];
        const box = $('trace'); box.replaceChildren();
        box.append(node('p', `Fold ${fold.fold_id} · selection digest ${fold.selection_digest} · ${fold.state}${fold.no_selection_reason ? ' — ' + fold.no_selection_reason : ''}`));
        fold.warnings.forEach(w => box.append(node('p', w, 'research-warning')));
        const seg = fold.training.segment, inn = fold.inner.segment, out = fold.outer.segment;
        box.append(node('p', `Training ${seg.start} → ${seg.end} (${fold.starts.training.count} starts) · inner validation ${inn.start} → ${inn.end} (${fold.starts.inner.count} starts) · outer test ${out.start} → ${out.end} (${fold.starts.outer.count} starts). Selection cutoff ${fold.selection_cutoff}.`));
        box.append(node('h3', 'Training: arms ranked at Fixed 2R'));
        box.append(table(['Rank', 'Setup', 'Risk policy', 'Direction', 'Passed / failed / expired', 'Support', 'Mean ending P&L', 'Status'],
            fold.training.arms.map(a => [a.rank ?? '—', prose(a.setup), prose(a.risk), a.direction, `${a.passed} / ${a.failed} / ${a.expired} of ${a.evaluations}`, a.support, money(a.mean_ending_pnl),
                a.alias_of ? `alias of ${a.alias_of}` : a.eligible ? (fold.training.shortlist.includes(a.candidate_key) ? 'SHORTLISTED' : 'eligible') : `ineligible: ${a.ineligible_reason}`])));
        box.append(node('h3', 'Inner validation: shortlisted candidates × exit policy'));
        box.append(table(['Rank', 'Setup', 'Risk policy', 'Direction', 'Exit policy', 'Passed / failed / expired', 'Mean ending P&L', 'Status'],
            fold.inner.deployments.map(d => [d.rank ?? '—', prose(d.setup), prose(d.risk), d.direction, POLICY_LABELS[d.exit_policy], `${d.passed} / ${d.failed} / ${d.expired} of ${d.evaluations}`, money(d.mean_ending_pnl),
                d.eligible ? (fold.frozen && d.candidate_key === fold.frozen.candidate_key && d.exit_policy === fold.frozen.exit_policy ? 'SELECTED' : 'eligible') : `ineligible: ${d.ineligible_reason}`])));
        const trace = [...fold.training.tie_trace.map(t => ['training', ...t.above, ...t.below, t.separated_by ?? 'exact tie']),
            ...fold.inner.tie_trace.map(t => ['deployment', ...t.above, ...t.below, t.separated_by ?? 'exact tie'])];
        if (trace.length) box.append(table(['Stage', 'Above (candidate, exit)', '', 'Below (candidate, exit)', '', 'First component that separated them'], trace));
        box.append(node('h3', 'Frozen deployment'));
        box.append(node('pre', JSON.stringify(fold.frozen, null, 2)));
        const o = fold.outer;
        box.append(node('h3', 'Outer test (evaluated once, after the freeze)'));
        box.append(table(['Result', 'Pass / fail / expiry', 'Pass %', 'Mean ending P&L', 'Median realized drawdown', 'Trades taken'],
            [['Frozen choice', o.test, 'test'], ['Reference: baseline alone, Original, Fixed 2R', o.reference, 'reference']].filter(x => x[1]).map(([label, m]) =>
                [label, `${m.counts.PASSED} / ${m.counts.FAILED} / ${m.counts.EXPIRED} of ${m.evaluations}`, num(m.pass_pct), money(m.mean_ending_pnl), money(m.median_drawdown), m.trades_taken])));
        box.append(node('p', 'The reference is pre-registered, evaluated only on outer years and never feeds any selection. Overlapping starts are dependent; pass rates are descriptive.', 'research-note'));
        box.append(node('details')); const d = box.lastChild; d.append(node('summary', 'Selection inputs (what selection received, hashed)'), node('pre', JSON.stringify(fold.selection_inputs, null, 2)));
    }

    async function poll() {
        try {
            const state = await fetchJson(`${BASE}/status`);
            const running = !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(state.status);
            setBusy(running);
            message(state.status === 'IDLE' ? availability : `${state.status}: ${state.message || ''}${state.error ? ' — ' + state.error : ''}`);
            $('progress').value = state.progress_pct || 0;
            if (state.status === 'COMPLETE' && !result) { result = await fetchJson(`${BASE}/result`); renderResult(); }
            if (running) timer = setTimeout(poll, 500);
        } catch (e) { setBusy(false); message(e.message); }
    }

    $('reset').addEventListener('click', () => { if (defaultManifest) { $('manifest').value = JSON.stringify(defaultManifest, null, 2); renderManifest(defaultManifest); } });
    $('manifest').addEventListener('input', () => { const p = manifestFromText(); if (p.error) { showPlanError(p.error); } else { showPlanError(''); renderManifest(p.value); } });
    $('plan').addEventListener('click', plan);
    $('fold-select').addEventListener('change', renderTrace);
    $('form').addEventListener('submit', async e => {
        e.preventDefault(); showPlanError('');
        try {
            const body = requestBody();
            clearTimeout(timer); result = null; $('results').hidden = true; setBusy(true);
            await fetchJson(`${BASE}/run`, { method: 'POST', body: JSON.stringify(body) });
            await poll();
        } catch (err) { setBusy(false); showPlanError(err.message); }
    });
    $('cancel').addEventListener('click', async () => { try { await fetchJson(`${BASE}/cancel`, { method: 'POST' }); message('Cancellation requested; waiting for worker cleanup'); } catch (e) { message(e.message); } });
    window.addEventListener('pagehide', () => clearTimeout(timer));

    (async () => {
        try { options = await fetchJson(`${BASE}/options`); renderOptions(); await poll(); }
        catch (e) { message(e.message); }
    })();
}

if (root) init();
