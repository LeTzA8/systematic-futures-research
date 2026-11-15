// Small SVG helpers shared by the Automation result studies (Baseline Comparison, Exit Policy Diagnostic, Sensitivity).
export const fmt = v => Number.isFinite(v) ? v.toFixed(2) : '—';
export const probability = v => Number.isFinite(v) ? v.toPrecision(4) : '—';
export function node(tag, text) { const n = document.createElement(tag); if (text !== undefined) n.textContent = text; return n; }
const NS = 'http://www.w3.org/2000/svg';
export function svgNode(tag, attrs, text) { const n = document.createElementNS(NS, tag); Object.entries(attrs).forEach(([k,v]) => n.setAttribute(k,v)); if(text !== undefined) n.textContent=text; return n; }
// Matches the dashboard's existing SVG histogram convention; full support, hover counts.
export function histogram(dist, title, markers = [], unit = '%') {
    const box = node('section'); box.append(node('h3', title));
    const bins = dist.histogram.bins;
    if (!bins.length) { box.append(node('p', 'No valid observations')); return box; }
    const lo = Math.min(bins[0].lo, ...markers.map(m=>m.value));
    const hi = Math.max(bins.at(-1).hi, ...markers.map(m=>m.value));
    const x = v => 45 + 450 * (v-lo)/(hi-lo || 1);
    const max = Math.max(...bins.map(b=>b.count),1);
    const svg=svgNode('svg', {viewBox:'0 0 520 270',role:'img','aria-label':title});
    svg.append(svgNode('path',{d:'M45 20 V180 H500',fill:'none',stroke:'#64748b'}));
    bins.forEach(b=>{ const r=svgNode('rect',{x:x(b.lo),y:180-140*b.count/max,width:Math.max(.3,x(b.hi)-x(b.lo)-1),height:140*b.count/max,fill:'#38bdf8'}); r.append(svgNode('title',{},`${fmt(b.lo)} to ${fmt(b.hi)}: ${b.count} trials`)); svg.append(r); });
    [lo,(lo+hi)/2,hi].forEach((value,i)=>svg.append(svgNode('text',{x:x(value),y:195,'text-anchor':i===0?'start':i===2?'end':'middle'},fmt(value))));
    svg.append(svgNode('text',{x:38,y:28,'text-anchor':'end'},String(max)));
    markers.forEach((m,i)=>{svg.append(svgNode('line',{x1:x(m.value),x2:x(m.value),y1:20,y2:180,stroke:m.color,'stroke-width':2})); svg.append(svgNode('text',{x:45,y:218+i*14,fill:m.color},`${m.label}: ${fmt(m.value)}${unit}`));});
    box.append(svg,node('p',`N=${dist.n}; mean ${fmt(dist.mean)}, median ${fmt(dist.median)}, population SD ${fmt(dist.sd)}. P5/P25/P75/P95 ${fmt(dist.percentiles.p5)} / ${fmt(dist.percentiles.p25)} / ${fmt(dist.percentiles.p75)} / ${fmt(dist.percentiles.p95)}; full range ${fmt(dist.min)} to ${fmt(dist.max)}. Bin width ${fmt(dist.histogram.bin_width)}.`));
    return box;
}
