import { fetchJson } from '../core/api.js';
import { el } from './candidate/shared.js';

const api = '/api/research/signal-validation';
const $ = (id) => document.getElementById(`sv-${id}`);
const fmt = (x) => x === null || x === undefined ? 'Unavailable' : Number(x).toLocaleString(undefined, { maximumFractionDigits: 4 });
const ci = (x) => x ? `[${fmt(x[0])}, ${fmt(x[1])}]` : 'Unavailable';
let result = null;
let polling = false;
let available = false;

function status(text, tone = '') { $('status').textContent = text; $('status').dataset.tone = tone; }
function cards(target, items) {
    target.replaceChildren(...items.map(([label, value]) => {
        const card = el('div', 'research-metric'); card.append(el('span', '', label), el('strong', '', value)); return card;
    }));
}
function table(headers, rows) {
    const wrap = el('div', 'research-table-wrap'); const t = el('table'); const head = el('tr');
    head.append(...headers.map((h) => el('th', '', h))); const thead = el('thead'); thead.append(head);
    const body = el('tbody');
    body.append(...rows.map((row) => { const tr = el('tr'); tr.append(...row.map((v) => el('td', '', v))); return tr; }));
    t.append(thead, body); wrap.append(t); return wrap;
}
function nullTable(label, payload) {
    const box = el('div'); box.append(el('h3', '', label), el('p', 'research-note', `${payload.assumption}. ${payload.warning}. Seed ${payload.seed}; B=${payload.replications}; greater tail, ties included; Monte Carlo resolution ${fmt(payload.resolution)}.`));
    box.append(table(['Statistic', 'Actual', 'One-sided p', 'Null median', 'Null range'], Object.entries(payload.statistics).map(([key, s]) => {
        const points = s.null_distribution.ecdf;
        const median = points.find((p) => p[1] >= 0.5)?.[0];
        return [{median:'Median R',mean:'Mean R',nonzero_positive_proportion:'Positive fraction among nonzero returns'}[key] || key, fmt(s.observed), fmt(s.p_greater), fmt(median), points.length ? `${fmt(points[0][0])} … ${fmt(points.at(-1)[0])}` : 'Unavailable'];
    })));
    const medianNull = payload.statistics.median;
    if (medianNull) box.append(plot(medianNull.null_distribution, 'Median R null distribution', 'R', false));
    return box;
}
function view(h) {
    const units = $('unit').value;
    return units === 'r' ? h.views.r : h.views.ticks[$('instrument').value];
}
function annual(h) { return $('unit').value === 'r' ? h.annual_r : h.annual_ticks[$('instrument').value] || []; }
function uncertainty(h) { return $('unit').value === 'r' ? h.uncertainty_r : h.uncertainty_ticks[$('instrument').value]; }
function directions() { return $('direction').value === 'comparative' ? ['original', 'reverse'] : [$('direction').value]; }
function intervalFor(h, direction) {
    const interval = uncertainty(h)?.intervals?.median;
    return direction === 'reverse' && interval ? [-interval[1], -interval[0]] : interval;
}

const NS = 'http://www.w3.org/2000/svg';
function svgNode(tag, attrs) { const n = document.createElementNS(NS, tag); for (const [k,v] of Object.entries(attrs)) n.setAttribute(k, v); return n; }
function plot(dist, title, unit, ecdf) {
    const box = el('div', 'sv-plot'); box.append(el('h3', '', title));
    if (!dist.n) { box.append(el('p', '', 'No complete observations')); return box; }
    const svg = svgNode('svg', { viewBox: '0 0 440 220', role: 'img', 'aria-label': `${title}, N=${dist.n}, ${unit}, full range` });
    const lo = dist.bins[0].lo, hi = dist.bins.at(-1).hi;
    const x = (v) => 45 + (v-lo)/Math.max(hi-lo, 1e-12)*380;
    const top = ecdf ? 1 : Math.max(...dist.bins.map((b) => b.count));
    const y = (v) => 175 - v/Math.max(top, 1)*145;
    svg.append(svgNode('path', { d: 'M45 25 V175 H425', fill: 'none', stroke: '#64748b' }));
    if (ecdf) {
        let d = `M${x(lo)} ${y(0)}`;
        for (const [v,p] of dist.ecdf) d += ` H${x(v)} V${y(p)}`;
        d += ` H${x(hi)}`;
        svg.append(svgNode('path', { d, fill: 'none', stroke: '#38bdf8', 'stroke-width': 2 }));
    } else {
        for (const b of dist.bins) {
            const rect = svgNode('rect', { x: x(b.lo), y: y(b.count), width: Math.max(.2, x(b.hi)-x(b.lo)-1), height: 175-y(b.count), fill: '#38bdf8' });
            const tooltip = svgNode('title', {}); tooltip.textContent = `${fmt(b.lo)} to ${fmt(b.hi)} ${unit}: ${b.count}`; rect.append(tooltip); svg.append(rect);
        }
    }
    for (const [label,px,py,anchor] of [[fmt(lo),45,195,'start'], [fmt(hi),425,195,'end'], [`${unit} · ${ecdf ? 'ECDF' : 'count'}`,220,215,'middle'], [fmt(top),40,30,'end'], ['0',40,175,'end']]) {
        const text = svgNode('text', { x:px, y:py, 'text-anchor':anchor }); text.textContent = label; svg.append(text);
    }
    box.append(svg, el('p', '', `N=${dist.n}; ${ecdf ? 'Exact empirical CDF, all distinct outcomes.' : `${dist.method}; ${dist.bin_count} bins; width ${fmt(dist.bin_width)}; capped=${dist.capped}. Most populated histogram interval(s): ${dist.most_populated_intervals.map((b) => `[${fmt(b.lo)}, ${fmt(b.hi)}] (${b.count})`).join(', ')}.`} Full range, no clipped tails.`));
    return box;
}
function scatter(points, unit) {
    const canvas = $('scatter'), ctx = canvas.getContext('2d'); ctx.clearRect(0,0,800,300);
    if (!points.length) { $('scatter-note').textContent = 'No complete observations'; return; }
    let maxX = 0, maxY = 0; for (const [x,y] of points) { maxX = Math.max(maxX,x); maxY = Math.max(maxY,y); }
    ctx.strokeStyle = '#64748b'; ctx.beginPath(); ctx.moveTo(55,20); ctx.lineTo(55,255); ctx.lineTo(770,255); ctx.stroke();
    ctx.fillStyle = 'rgba(56,189,248,0.35)';
    for (const [x,y] of points) { ctx.beginPath(); ctx.arc(55+x/Math.max(maxX,1)*715,255-y/Math.max(maxY,1)*235,2,0,2*Math.PI); ctx.fill(); }
    ctx.fillStyle = '#94a3b8'; ctx.font = '12px sans-serif';
    ctx.fillText(`MFE (${unit}), 0 to ${fmt(maxX)}`,290,285); ctx.fillText(`MAE (${unit}), 0 to ${fmt(maxY)}`,60,15);
    $('scatter-note').textContent = `N=${points.length}, all points; no tail clipping. Intrabar order is unknown; neither extreme is realizable profit.`;
}
function renderStatistics(v, unit) {
    const keys = ['n','mean','median','trimmed_mean','std','iqr','mad','min','max','positive_pct','zero_pct','negative_pct','positive_nonzero_pct','mean_positive','median_positive','mean_abs_negative','median_abs_negative','skewness','excess_kurtosis'];
    const rows = keys.map((key) => [key.replaceAll('_',' '), ...['return','mfe','mae'].map((m) => fmt(v.statistics[m][key]))]);
    for (const p of [5,10,25,50,75,90,95]) rows.push([`P${p}`, ...['return','mfe','mae'].map((m) => fmt(v.statistics[m].percentiles[p]))]);
    $('statistics').replaceChildren(table(['Metric', `Signed return (${unit})`, `MFE (${unit})`, `MAE (${unit})`], rows));
    for (const m of ['return','mfe','mae']) {
        const s = v.statistics[m], mode = s.mode;
        $('statistics').append(el('p', 'research-note', `${m}: ${s.shape_warning || 'Shape estimates descriptive.'} ${mode ? `Exact tick mode: ${mode.values.join(', ')}; count ${mode.count}; frequency ${mode.pct}%; tied=${mode.tied}. ${mode.weak_frequency ? 'Weak frequency: mode may be unstable.' : 'Sample mode stability is not established.'}` : 'No meaningful exact mode for normalized/continuous values.'}`));
    }
}
function summaryTable(rows, withCI = false) {
    return table(['Group','N','Days','Weeks','Median','Mean','P25','P75','Positive %','Zero %','Negative %', ...(withCI ? ['CI clusters','Median 95% CI','CI caution'] : [])], rows.map((r) => [r.label,r.n,r.days,r.weeks,fmt(r.return.median),fmt(r.return.mean),fmt(r.return.percentiles['25']),fmt(r.return.percentiles['75']),fmt(r.return.positive_pct),fmt(r.return.zero_pct),fmt(r.return.negative_pct), ...(withCI ? [r.uncertainty?.cluster_count ?? 'Unavailable',ci(r.uncertainty?.intervals?.median),r.uncertainty?.cluster_count < 10 ? 'Too few clusters' : r.uncertainty?.cluster_count < 30 ? 'Few clusters; unstable uncertainty' : 'Percentile coverage assumptions apply'] : [])]));
}
function renderViews(resetYear = false) {
    if (!result) return;
    const unit = $('unit').value === 'r' ? 'R' : `${$('instrument').value} ticks`;
    $('instrument-label').hidden = $('unit').value === 'r';
    const rows = [];
    for (const [h,data] of Object.entries(result.horizons)) {
        for (const direction of directions()) {
            const v = view(data)?.[direction]; if (!v) continue;
            const s = v.statistics.return;
            rows.push([`${h}m ${direction}`, s.n, fmt(s.median), fmt(s.mean), `${fmt(s.percentiles['25'])} / ${fmt(s.percentiles['75'])}`, fmt(s.positive_pct),fmt(s.zero_pct),fmt(s.negative_pct),fmt(v.statistics.mfe.median),fmt(v.statistics.mae.median),ci(intervalFor(data,direction))]);
        }
    }
    $('horizon-table').replaceChildren(table([`Horizon · ${unit}`,'N','Median','Mean','P25 / P75','Positive %','Zero %','Negative %','MFE median','MAE median','Median 95% CI'],rows));
    const data = result.horizons[$('chart-horizon').value], v = view(data);
    const annualRows = annual(data);
    $('annual').replaceChildren(summaryTable(annualRows,$('unit').value === 'r'));
    $('periods').replaceChildren(summaryTable(data.period_r));
    $('strata').replaceChildren(...Object.entries(data.strata_r).map(([field,groups]) => { const d = el('details'); d.append(el('summary','',field),summaryTable(groups)); return d; }));
    if (resetYear) { $('year').replaceChildren(new Option('All years','all'), ...annualRows.map((r) => new Option(r.label,r.label))); }
    const year = $('year').value;
    const chartDirection = directions()[0]; // comparative shows Original distribution and the exact reverse table above
    const chosen = v?.[chartDirection];
    $('chart-note').textContent = `${unit}; ${chartDirection} distributions${$('direction').value === 'comparative' ? ' (Reverse is the exact reflected return and swapped excursions)' : ''}. Annual selection affects signed-return histogram/ECDF; excursions and scatter use the full horizon sample.`;
    $('distributions').replaceChildren();
    if (!chosen) {
        $('distributions').append(el('p','','No observations for this instrument'));
        $('statistics').replaceChildren(el('p','','No observations for this instrument'));
        scatter([],unit);
        return;
    }
    let returnDist = chosen.distributions.return;
    if (year !== 'all') {
        const original = annualRows.find((r) => r.label === year)?.distribution;
        if (original) returnDist = chartDirection === 'reverse' ? {
            ...original,
            bins: original.bins.map((b) => ({lo:-b.hi,hi:-b.lo,count:b.count})).reverse(),
            ecdf: original.ecdf.map(([x,p],i,a) => [-x,1-(i ? a[i-1][1] : 0)]).reverse(),
            most_populated_intervals: original.most_populated_intervals.map((b) => ({lo:-b.hi,hi:-b.lo,count:b.count})),
        } : original;
    }
    for (const [label,dist] of [['Signed return',returnDist],['MFE',chosen.distributions.mfe],['MAE',chosen.distributions.mae]]) {
        $('distributions').append(plot(dist,`${label} histogram`,unit,false),plot(dist,`${label} ECDF`,unit,true));
    }
    scatter(chosen.mfe_mae,unit); renderStatistics(chosen,unit);
}
function renderResult(data) {
    result = data; $('results').hidden = false; $('export').hidden = false;
    const h = data.horizons[String(data.primary.horizon)], q = h.quality, s = h.views.r.original.statistics.return;
    cards($('quality'),[['Canonical events in scope',data.total_events],['Complete primary windows',q.complete],['Excluded',q.excluded],['Valid R',q.r_complete],['Invalid R',q.invalid_r],['Trading days',q.days],['ISO weeks',q.weeks],['Date coverage',`${q.start || 'Unavailable'} → ${q.end || 'Unavailable'}`]]);
    $('exclusions').replaceChildren(table(['Horizon','Eligible','Complete','Excluded','Invalid R','Days','Weeks','Coverage','Exclusion details'],Object.entries(data.horizons).map(([h,r]) => [h,r.quality.eligible,r.quality.complete,r.quality.excluded,r.quality.invalid_r,r.quality.days,r.quality.weeks,`${r.quality.start || "Unavailable"} → ${r.quality.end || "Unavailable"}`,JSON.stringify(r.quality.exclusions)])));
    $('hypothesis').textContent = `${data.primary.horizon} minutes: ${data.primary.hypothesis}.`;
    const intervals = h.uncertainty_r.intervals;
    cards($('primary'),[['Median signed R',fmt(s.median)],['Median 95% CI',ci(intervals?.median)],['Mean R',fmt(s.mean)],['Mean 95% CI',ci(intervals?.mean)],['10% trimmed mean R',fmt(s.trimmed_mean)],['Positive %',fmt(s.positive_pct)],['Zero %',fmt(s.zero_pct)],['Negative %',fmt(s.negative_pct)],['Positive proportion 95% CI',ci(intervals?.positive_proportion)],['IQR',fmt(s.iqr)],['MAD',fmt(s.mad)]]);
    $('interpretation').textContent = data.primary.interpretation;
    $('inference').replaceChildren(el('p','research-warning',`${h.uncertainty_r.warning}; ${h.uncertainty_r.cluster_count} ${data.request.cluster_unit} clusters, B=${h.uncertainty_r.replications}, seed=${h.uncertainty_r.seed}, method=${h.uncertainty_r.method}`),nullTable('Random 50/50 directional null · primary horizon',data.primary.random_direction),nullTable('Whole-day sign-flip sensitivity · exploratory',data.primary.day_sign_flip),table(['Cluster sensitivity','Clusters','Median 95% CI','Mean 95% CI','Positive proportion 95% CI'],Object.entries(data.primary.cluster_sensitivity).map(([key,b]) => [key,b.cluster_count,ci(b.intervals?.median),ci(b.intervals?.mean),ci(b.intervals?.positive_proportion)])));
    $('limitations').replaceChildren(...[...(data.selection_warning ? [data.selection_warning] : []),...data.limitations].map((text) => el('li','',text)));
    $('provenance').textContent = JSON.stringify({study_id:data.study_id,request:data.request,provenance:data.provenance},null,2);
    const instruments = [...new Set(Object.values(data.horizons).flatMap((h) => Object.keys(h.views.ticks)))];
    $('instrument').replaceChildren(...instruments.map((s) => new Option(s,s)));
    $('chart-horizon').replaceChildren(...Object.keys(data.horizons).map((h) => new Option(`${h} minutes`,h))); $('chart-horizon').value = String(data.primary.horizon);
    renderViews(true);
}
async function poll() {
    if (polling) return;
    polling = true;
    try {
        const state = await fetchJson(`${api}/status`);
        const running = !['IDLE','COMPLETE','FAILED','CANCELLED'].includes(state.status);
        $('run').disabled = running || !available; $('cancel').disabled = !running; $('progress').value = state.progress_pct || 0;
        status(`${state.message}${state.error ? `: ${state.error}` : ''}`,state.status === 'FAILED' ? 'error' : '');
        if (state.status === 'COMPLETE' && result?.study_id !== state.study_id) renderResult(await fetchJson(`${api}/result`));
        if (running) setTimeout(poll,700);
    } catch (error) { status(error.message,'error'); }
    finally { polling = false; }
}
$('setup').addEventListener('change',() => { $('selection').hidden = !$('setup').value; });
$('form').addEventListener('submit', async (event) => {
    event.preventDefault();
    const config = {
        setup_definition_id:$('setup').value || null, horizons:$('horizons').value.split(',').map((h) => Number(h.trim())),
        primary_horizon:Number($('primary-horizon').value),period:$('period').value,discovery_end:$('split').value,
        start:$('start').value || null,end:$('end').value || null,seed:Number($('seed').value),
        bootstrap_seed:Number($('bootstrap-seed').value),random_replications:Number($('random-reps').value),
        bootstrap_replications:Number($('bootstrap-reps').value),cluster_unit:$('cluster').value,direction_display:$('direction').value,
    };
    try { $('run').disabled = true; await fetchJson(`${api}/run`,{method:'POST',body:JSON.stringify(config)}); result = null; $('results').hidden = true; $('export').hidden = true; await poll(); }
    catch (error) { status(error.message,'error'); $('run').disabled = !available; }
});
$('cancel').addEventListener('click',async () => { try { await fetchJson(`${api}/cancel`,{method:'POST'}); await poll(); } catch(error) { status(error.message,'error'); } });
for (const id of ['unit','instrument','chart-horizon']) $(id).addEventListener('change',() => renderViews(true));
for (const id of ['direction','year']) $(id).addEventListener('change',() => renderViews());
(async () => {
    try {
        const options = await fetchJson(`${api}/options`); available = options.available;
        $('setup').append(...options.setups.map((s) => new Option(s.name,s.id)));
        $('run').disabled = !available;
        if (options.warning) status(options.warning,'error');
        else await poll();
    } catch (error) { status(error.message,'error'); $('run').disabled = true; }
})();
