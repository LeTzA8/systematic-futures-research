// Simulator Sensitivity: nested inside the Exit Policy Diagnostic of one Automation result.
import { fetchJson } from '../../core/api.js';
import { fmt, node, histogram } from './charts.js';

const root = document.querySelector('[data-automation-page="result"]');
const POLICY_LABELS = { fixed_2r: 'Fixed 2R', fixed_3r: 'Fixed 3R', managed_3r: 'Managed 3R' };
const POLICIES = ['fixed_2r', 'fixed_3r', 'managed_3r'];

function init(prefix = 'sensitivity', nextBarBE = false) {
    const SCENARIO_LABELS = nextBarBE ? { S0: 'S0 · Current simulator', S3: 'S3 — Documented next-bar BE' } : { S0: 'S0 · Current simulator', S1: 'S1 · Adverse plausible', S2: 'S2 · Favourable plausible' };
    const ALTERNATIVES = nextBarBE ? ['S3'] : ['S1', 'S2'];
    const base = `/api/automation/runs/${encodeURIComponent(root.dataset.runId)}/results/${encodeURIComponent(root.dataset.resultId)}/${nextBarBE ? 'next-bar-be' : 'sensitivity'}`;
    const $ = id => document.getElementById(`${prefix}-${id}`);
    let options = null, result = null, timer = null, loading = false;
    const message = text => { $('status').textContent = text; };
    const active = on => { $('start').disabled = on || !options; $('cancel').disabled = !on; };
    const row = (body, cells) => { const tr = node('tr'); cells.forEach(v => tr.append(node('td', v))); body.append(tr); };
    const range = d => `${fmt(d.median)} [${fmt(d.percentiles.p5)}, ${fmt(d.percentiles.p95)}]`;
    const signed = v => Number.isFinite(v) ? `${v > 0 ? '+' : ''}${v.toFixed(2)}` : '—';
    const percent = v => Number.isFinite(v) ? `${(100 * v).toFixed(2)}%` : '—';

    function renderManagement(data) {
        $('management').replaceChildren();
        for (const s of Object.keys(SCENARIO_LABELS)) {
            const exits = data.scenarios[s].exits, effect = data.scenarios[s].paired_policy_effects.management;
            const negative = effect.trial_differences_pp.filter(v => v < 0).length;
            row($('management'), [SCENARIO_LABELS[s],
                fmt(exits.fixed_3r.original.pass_pct), fmt(exits.managed_3r.original.pass_pct), signed(effect.original),
                fmt(exits.fixed_3r.reverse.pass_pct), fmt(exits.managed_3r.reverse.pass_pct), signed(effect.reverse),
                range(effect.random_distribution_pp), `${negative} / ${effect.trial_differences_pp.length}`]);
        }
        const r = data.robustness, items = [];
        const line = (title, pick) => `${title}: ` + Object.keys(SCENARIO_LABELS).map(s => `${s} ${pick(s)}`).join(' · ');
        for (const [key, label] of [['original', 'Original'], ['reverse', 'Reverse'], ['random_median', 'Paired Random median']]) {
            items.push(line(`${label} management difference (pp)`, s => signed(r.management_difference_pp[s][key])));
        }
        const changed = [];
        for (const s of ALTERNATIVES) for (const key of ['original', 'reverse', 'random_median']) {
            if (r.sign_changed_vs_S0[s][key]) changed.push(`${s} ${key.replace('_', ' ')}: sign differs from S0`);
            if (r.ranking_changed_vs_S0[s][key]) changed.push(`${s} ${key.replace('_', ' ')}: Fixed 3R / Managed 3R ranking differs from S0`);
        }
        items.push(changed.length ? `Conclusion movement against S0 — ${changed.join('; ')}.` : 'No sign or ranking of the management difference differs from S0 in this period (Original, Reverse or paired Random median).');
        items.push(nextBarBE ? options.qualification : 'Read as scenario sensitivity only; the scenario ordering is shown as measured and is not interpreted as optimistic or pessimistic bounds.');
        $('robustness').replaceChildren(...items.map(t => node('li', t)));
    }

    function renderEffects(data) {
        $('effects').replaceChildren();
        for (const alt of ALTERNATIVES) for (const name of POLICIES) {
            const e = data.scenario_effects[alt][name], o = e.original, v = e.reverse, rnd = e.random;
            row($('effects'), [`${alt} − S0 · ${POLICY_LABELS[name]}`,
                signed(o.pass_difference_pp),
                `${o.accounts.affected} of ${o.accounts.accounts} · ${o.accounts.status_changed} · ${o.why_affected.resolution_only} · ${o.why_affected.propagated}`,
                signed(v.pass_difference_pp), `${v.accounts.affected} of ${v.accounts.accounts} · ${v.accounts.status_changed}`,
                range(rnd.distribution_pp), percent(rnd.affected_fraction)]);
        }
        $('exposure').replaceChildren();
        for (const s of Object.keys(SCENARIO_LABELS)) for (const name of POLICIES) for (const d of ['original', 'reverse']) {
            const x = data.scenarios[s].exits[name][d].exposure;
            row($('exposure'), [`${s} · ${POLICY_LABELS[name]} · ${d}`, x.accounts, x.with_ambiguous, x.with_no_exit, x.with_either, x.passing_with_either]);
        }
    }

    function renderBars() {
        $('bars').replaceChildren();
        for (const name of POLICIES) for (const d of ['original', 'reverse']) {
            const s0 = result.trade_diagnostics.S0[name][d].slipped.outcomes.outcomes;
            const met = result.trade_diagnostics[nextBarBE ? 'S3' : 'S1'][name][d].slipped.resolution || {};
            row($('bars'), [`${POLICY_LABELS[name]} · ${d}`, s0.AMBIGUOUS || 0, s0.NO_EXIT || 0, met.bars || 0,
                nextBarBE ? met.explicit_be_timing || 0 : met.determinate || 0, nextBarBE ? '—' : met.sequence_dependent || 0, nextBarBE ? met.unresolved_stop_target || 0 : met.unresolved || 0]);
        }
    }

    function renderCharts(data) {
        $('charts').replaceChildren();
        for (const s of Object.keys(SCENARIO_LABELS)) {
            const effect = data.scenarios[s].paired_policy_effects.management;
            $('charts').append(histogram(effect.random_distribution_pp, `${SCENARIO_LABELS[s]}: paired Random management effect, Managed 3R − Fixed 3R (pp)`, [
                { label: 'Original', value: effect.original, color: '#34d399' }, { label: 'Reverse', value: effect.reverse, color: '#f87171' }], ' pp'));
        }
        for (const alt of ALTERNATIVES) for (const name of ['fixed_3r', 'managed_3r']) {
            const e = data.scenario_effects[alt][name];
            $('charts').append(histogram(e.random.distribution_pp, `${alt} − S0: ${POLICY_LABELS[name]} paired Random pass-rate change (pp)`, [
                { label: 'Original', value: e.original.pass_difference_pp, color: '#34d399' }, { label: 'Reverse', value: e.reverse.pass_difference_pp, color: '#f87171' }], ' pp'));
        }
    }

    function render() {
        if (!result) return;
        $('results').hidden = false;
        const data = result.periods[$('period').value];
        $('result-note').textContent = `${result.study_id} · ${result.opportunity_count} pre-account opportunities · ${data.evaluations_per_trial} starts per arm/trial · ${result.request.trials} paired random trials · ${result.workload.account_evaluations.toLocaleString()} account evaluations · ${fmt(result.runtime_seconds)} seconds. No historical-data parity certification; ${nextBarBE ? 'documented next-bar BE policy' : 'scenario sensitivity only'}.`;
        renderManagement(data); renderEffects(data); renderBars(); renderCharts(data);
        if (nextBarBE) {
            $('economics').replaceChildren();
            for (const scenario of Object.keys(SCENARIO_LABELS)) for (const name of POLICIES) {
                const item = data.scenarios[scenario].exits[name];
                for (const direction of ['original', 'reverse']) {
                    const c = item[direction];
                    row($('economics'), [scenario, POLICY_LABELS[name], direction, fmt(c.mean_ending_pnl), fmt(c.median_drawdown)]);
                }
                row($('economics'), [scenario, POLICY_LABELS[name], 'Random median [P5, P95]', range(item.random_distributions.mean_ending_pnl), range(item.random_distributions.median_drawdown)]);
            }
        }
        $('audit').textContent = JSON.stringify({ parity: result.parity, quality: result.quality, trade_diagnostics: result.trade_diagnostics,
            workload: result.workload, qualification: result.qualification, statistics: result.statistics, notices: result.notices }, null, 2);
        $('export').href = base + '/export';
    }

    function showOptions() {
        $('scenarios').replaceChildren();
        for (const s of options.scenarios) {
            const tr = node('tr'), prose = node('td', s.summary);
            prose.className = 'sensitivity-prose';
            tr.append(node('td', `${s.id} · ${s.label}`), prose);
            $('scenarios').append(tr);
        }
        const o = options.candidate;
        $('mapping').textContent = `Frozen candidate direction: ${o.direction.toUpperCase()}. Source parity: Managed 3R / ${o.direction} under S0 must equal the stored Automation result. Policies A/B/C and the paired Random decisions are those of the Exit Policy Diagnostic.`;
        $('source').textContent = JSON.stringify(options.contract, null, 2);
        updateWorkload();
    }

    function trialCount() { return Number($('trials').value === 'custom' ? $('custom').value : $('trials').value); }
    function updateWorkload() {
        if (!options) return;
        if (options.workload_error) { $('workload').textContent = `Workload unavailable: ${options.workload_error}`; return; }
        const trials = trialCount(), total = options.fixed_evaluations + trials * options.evaluations_per_trial, limit = options.limits.max_account_evaluations;
        const starts = options.starts, size = total > limit ? 'REFUSED: exceeds the study limit' : total > 5e6 ? 'large: benchmark smaller counts first' : 'moderate';
        $('workload').textContent = `Planned: ${total.toLocaleString()} chronological account evaluations (${starts.discovery} Discovery + ${starts.confirmation} Confirmation starts × ${nextBarBE ? '4 unique policy/scenario arms (shared fixed controls)' : '3 policies × 3 scenarios'} × (2 + ${trials} trials)); limit ${limit.toLocaleString()}; workload ${size}. Market outcomes are cached per scenario, policy and direction; accounts are recomputed.`;
    }

    async function poll() {
        try {
            const state = await fetchJson(base + '/status');
            const running = !['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED'].includes(state.status);
            active(running); message(`${state.status}: ${state.message}${state.error ? ' — ' + state.error : ''}`);
            $('progress').value = state.progress_pct || 0;
            if (state.status === 'COMPLETE') { result = await fetchJson(base + '/result'); render(); }
            if (running) timer = setTimeout(poll, 500);
        } catch (e) { active(false); message(e.message); }
    }

    $('panel').addEventListener('toggle', async () => {
        if (!$('panel').open || options || loading) return;
        loading = true;
        try { options = await fetchJson(base + '/options'); showOptions(); active(false); await poll(); }
        catch (e) { message(e.message); } finally { loading = false; }
    });
    $('trials').addEventListener('change', () => { $('custom-label').hidden = $('trials').value !== 'custom'; updateWorkload(); });
    $('custom').addEventListener('input', updateWorkload);
    $('period').addEventListener('change', render);
    $('form').addEventListener('submit', async e => {
        e.preventDefault(); if (!options) return;
        const seed = Number($('seed').value), trials = trialCount();
        if (!Number.isSafeInteger(seed) || !Number.isInteger(trials)) { message('Seed and trial count must be integers'); return; }
        clearTimeout(timer); active(true); result = null; $('results').hidden = true;
        try {
            await fetchJson(base + '/run', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ seed, trials, source_digest: options.source_digest }) });
            await poll();
        } catch (e) { active(false); message(e.message); }
    });
    $('cancel').addEventListener('click', async () => {
        try { await fetchJson(base + '/cancel', { method: 'POST' }); message('Cancellation requested; waiting for worker cleanup'); } catch (e) { message(e.message); }
    });
    window.addEventListener('pagehide', () => clearTimeout(timer));
}

if (root) { init(); init('next-bar-be', true); }
