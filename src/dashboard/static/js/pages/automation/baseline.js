import { fetchJson } from '../../core/api.js';
import { fmt, probability, node, histogram } from './charts.js';
const root = document.querySelector('[data-automation-page="result"]');
function initComparison(kind) {
const diagnostic = kind === 'exit-diagnostic';
const base = `/api/automation/runs/${encodeURIComponent(root.dataset.runId)}/results/${encodeURIComponent(root.dataset.resultId)}/${kind}`;
const $ = id => document.getElementById(`${kind}-${id}`);
let options = null, result = null, timer = null, loading = false;
function message(text) { $('status').textContent = text; }
function active(on) { $('start').disabled = on || !options; $('cancel').disabled = !on; }
function render() {
    if (!result) return;
    $('results').hidden=false;
    const period=$('period').value, data=result.periods[period];
    $('result-note').textContent=`${result.study_id} · ${result.opportunity_count} pre-account opportunities · ${data.evaluations_per_trial} starts per arm/trial · ${result.request.trials} paired random policies · ${fmt(result.runtime_seconds)} seconds. No historical-data parity certification.`;
    $('table').replaceChildren(); $('charts').replaceChildren(); $('comparisons').replaceChildren();
    for (const [name,item] of Object.entries(data.exits)) {
        const label={selected:'Selected Automation',fixed_2r:'Fixed 2R',fixed_3r:'Fixed 3R',managed_3r:'Managed 3R'}[name];
        for (const direction of ['original','reverse']) {
            const r=item[direction], tr=node('tr');
            [label+' / '+direction,fmt(r.pass_pct),fmt(r.fail_pct),fmt(r.expire_pct),`${r.counts.PASSED} passed / ${r.counts.FAILED} failed / ${r.counts.EXPIRED} expired / ${r.evaluations} starts`,fmt(r.mean_ending_pnl),r.trades_taken,...(diagnostic ? [fmt(r.median_ending_pnl),fmt(r.median_drawdown)] : [])].forEach(v=>tr.append(node('td',v)));
            $('table').append(tr);
        }
        const d=item.random_distributions;
        const totals=item.random_trials.reduce((a,t)=>({passed:a.passed+t.counts.PASSED,failed:a.failed+t.counts.FAILED,expired:a.expired+t.counts.EXPIRED}),{passed:0,failed:0,expired:0});
        const tr=node('tr');
        [label+' / Random medians',fmt(d.pass_pct.median),fmt(d.fail_pct.median),fmt(d.expire_pct.median),`${totals.passed} passed / ${totals.failed} failed / ${totals.expired} expired over ${data.evaluations_per_trial} starts × ${result.request.trials} trials`,fmt(d.mean_ending_pnl.median),fmt(d.trades_taken.median),...(diagnostic ? [fmt(d.median_ending_pnl.median),fmt(d.median_drawdown.median)] : [])].forEach(v=>tr.append(node('td',v))); $('table').append(tr);
        $('charts').append(histogram(d.pass_pct,`${label}: random pass-rate histogram (%)`,[
            {label:'Original',value:item.original.pass_pct,color:'#34d399'}, {label:'Reverse',value:item.reverse.pass_pct,color:'#f87171'}, {label:'Random median',value:d.pass_pct.median,color:'#fbbf24'}]));
        const comparisons=node('section'); comparisons.append(node('h3',label+' comparison against random'));
        for (const [dir,c] of Object.entries(item.comparisons)) comparisons.append(node('p',`${dir}: difference from random median ${fmt(c.minus_random_median_pp)} pp; midrank percentile ${fmt(c.midrank_percentile)}; random match/exceed fraction ${probability(c.fraction_matching_or_exceeding)}; upper/lower Monte Carlo tails ${probability(c.upper_tail_mc)} / ${probability(c.lower_tail_mc)}, ties=${c.ties}.`));
        $('comparisons').append(comparisons);
        $('charts').append(histogram(d.mean_ending_pnl,`${label}: random mean ending P&L ($)`));
    }
    if (diagnostic) {
        for (const [name,effect] of Object.entries(data.paired_policy_effects)) {
            const labels={target:'Fixed 3R − Fixed 2R: target effect',management:'Managed 3R − Fixed 3R: management effect',combined:'Managed 3R − Fixed 2R: combined effect'};
            $('charts').append(histogram(effect.random_distribution_pp,`Paired Random ${labels[name]} (pp)`));
            $('comparisons').append(node('p',`${labels[name]}: Original ${fmt(effect.original)} pp; Reverse ${fmt(effect.reverse)} pp; paired Random mean ${fmt(effect.random_distribution_pp.mean)} pp, median ${fmt(effect.random_distribution_pp.median)} pp.`));
        }
    } else {
        $('charts').append(histogram(data.paired_exit_effect.random_selected_minus_fixed_2r_pp,'Paired random exit effect: Selected minus Fixed 2R (pp)'));
        $('comparisons').append(node('p',`Deterministic paired exit differences: Original ${fmt(data.paired_exit_effect.original)} pp; Reverse ${fmt(data.paired_exit_effect.reverse)} pp.`));
    }
    if (diagnostic) $('comparisons').append(node('p','Inspect replay quality below: AMBIGUOUS is zero gross minus round-trip fees; NO_EXIT is zero gross minus entry-only fees. More unresolved outcomes can affect the policy comparison. Threshold-touch frequencies are unavailable; recorded BE state is not every arming touch.'));
    $('audit').textContent=JSON.stringify({parity:result.parity,quality:result.quality,...(diagnostic ? {trade_diagnostics:result.trade_diagnostics} : {}),cache:result.cache,statistics:result.statistics,notices:result.notices},null,2);
    $('export').href=base+'/export';
}
async function poll() {
    try {
        const state=await fetchJson(base+'/status');
        const running=!['IDLE','COMPLETE','FAILED','CANCELLED'].includes(state.status);
        active(running); message(`${state.status}: ${state.message}${state.error ? ' — '+state.error : ''}`);
        $('progress').value=state.progress_pct || 0;
        if(state.status==='COMPLETE') { result=await fetchJson(base+'/result'); render(); }
        if(running) timer=setTimeout(poll,500);
    } catch(e) { active(false); message(e.message); }
}
$('panel').addEventListener('toggle',async()=>{
    if(!$('panel').open || options || loading) return;
    loading=true;
    try {
        options=await fetchJson(base+'/options');
        $('mapping').textContent=diagnostic ? `Frozen candidate direction: ${options.candidate.direction.toUpperCase()}. Source parity: Managed 3R / ${options.candidate.direction}. Original follows the setup side; Reverse flips it; Random uses the same seeded Buy/Sell decisions for A, B and C.` : `Selected candidate uses canonical ${options.candidate.direction.toUpperCase()} direction. Exact parity reference is cell ${options.reference_cell}: selected exits + ${options.candidate.direction}. Bullish Original → Buy; bearish Original → Sell; Reverse flips these sides.`;
        $('source').textContent=JSON.stringify(options.contract,null,2);
        active(false); await poll();
    } catch(e) {message(e.message); } finally {loading=false;}
});
$('trials').addEventListener('change',()=>{$('custom-label').hidden=$('trials').value!=='custom';});
$('period').addEventListener('change',render);
$('form').addEventListener('submit',async e=>{
    e.preventDefault(); if(!options) return;
    const seed=Number($('seed').value), trials=Number($('trials').value==='custom'?$('custom').value:$('trials').value);
    if(!Number.isSafeInteger(seed)||!Number.isInteger(trials)) {message('Seed and trial count must be integers');return;}
    clearTimeout(timer); active(true); result=null; $('results').hidden=true;
    try {await fetchJson(base+'/run',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({seed,trials,source_digest:options.source_digest})}); await poll();}
    catch(e) {active(false);message(e.message);}
});
$('cancel').addEventListener('click',async()=>{try{await fetchJson(base+'/cancel',{method:'POST'});message('Cancellation requested; waiting for worker cleanup');}catch(e){message(e.message);}});
window.addEventListener('pagehide',()=>clearTimeout(timer));
}
initComparison('baseline');
initComparison('exit-diagnostic');
