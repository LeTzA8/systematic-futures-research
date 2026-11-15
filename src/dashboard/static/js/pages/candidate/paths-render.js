import { el, formatNumber, periodLabel } from './shared.js';

// Strategy-mode renderers for Candidate 30-Day Paths: summary matrix, representative-path chart and
// terminal-R distribution. Pure DOM output from an API payload; the page controller is paths.js.

const STYLE = {
    p10: { grossColor: '#f87171', netColor: '#ef4444', label: '10th Percentile' },
    p50: { grossColor: '#38bdf8', netColor: '#0284c7', label: 'Median (50th)' },
    p90: { grossColor: '#34d399', netColor: '#10b981', label: '90th Percentile' },
    worst_dd: { grossColor: '#fb923c', netColor: '#ea580c', label: 'Worst Drawdown' },
};

export const signed = (value, digits = 2) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const num = Number(value);
    return `${num > 0 ? '+' : ''}${num.toFixed(digits)}R`;
};

export const pctStr = (value) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return `${Number(value).toFixed(1)}%`;
};

export const rStr = (value, digits = 2) => {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return `${Number(value).toFixed(digits)}R`;
};

export function tone(value) {
    if (value === null || value === undefined) return '';
    const num = Number(value);
    return num > 0 ? 'combo-pos' : num < 0 ? 'combo-neg' : '';
}

export function renderSummaryTable(data) {
    const s = data.summary;
    const container = document.getElementById('paths-summary-container');
    if (!s) {
        container.replaceChildren();
        return;
    }

    const netSupported = data.net_supported;
    const subEl = document.getElementById('paths-summary-sub');
    if (subEl) {
        subEl.textContent = `Analyzed ${formatNumber(s.selected_start_count)} of ${formatNumber(s.eligible_start_count)} eligible 30-day windows in ${periodLabel(data.period_scope)}.`;
    }

    // Two-column layout: Window Trade Statistics (Left) and Gross vs Net Comparison (Right)
    const wrap = el('div', 'paths-summary-layout');
    wrap.style.display = 'grid';
    wrap.style.gridTemplateColumns = 'repeat(auto-fit, minmax(320px, 1fr))';
    wrap.style.gap = '20px';

    // Left card: Evaluation Window Stats
    const leftCard = el('div', 'paths-summary-card');
    leftCard.style.background = 'var(--panel-bg, rgba(255,255,255,0.02))';
    leftCard.style.border = '1px solid var(--border-color, rgba(255,255,255,0.08))';
    leftCard.style.borderRadius = '6px';
    leftCard.style.padding = '16px';

    const leftTitle = el('h3', '', 'Trades / 30-Day Window');
    leftTitle.style.fontSize = '0.95rem';
    leftTitle.style.marginBottom = '12px';
    leftTitle.style.fontWeight = '600';

    const tradeTable = el('table', 'table table-sm');
    tradeTable.style.width = '100%';
    tradeTable.style.fontSize = '0.85rem';
    tradeTable.innerHTML = `
        <tbody>
            <tr><td>Median trades</td><td style="text-align: right; font-weight: 600;">${s.median_trades}</td></tr>
            <tr><td>10th percentile (p10)</td><td style="text-align: right; font-weight: 600;">${s.p10_trades}</td></tr>
            <tr><td>90th percentile (p90)</td><td style="text-align: right; font-weight: 600;">${s.p90_trades}</td></tr>
            <tr><td>Min trades</td><td style="text-align: right; font-weight: 600;">${s.min_trades}</td></tr>
            <tr><td>Max trades</td><td style="text-align: right; font-weight: 600;">${s.max_trades}</td></tr>
            <tr style="border-top: 1px solid rgba(255,255,255,0.1);">
                <td>Zero-trade windows</td>
                <td style="text-align: right; font-weight: 600; color: ${s.zero_trade_window_count > 0 ? '#fbbf24' : 'inherit'};">
                    ${formatNumber(s.zero_trade_window_count)} (${s.zero_trade_window_pct}%)
                </td>
            </tr>
        </tbody>
    `;
    leftCard.append(leftTitle, tradeTable);

    // Right card: Gross vs Net Performance Matrix
    const rightCard = el('div', 'paths-summary-card');
    rightCard.style.background = 'var(--panel-bg, rgba(255,255,255,0.02))';
    rightCard.style.border = '1px solid var(--border-color, rgba(255,255,255,0.08))';
    rightCard.style.borderRadius = '6px';
    rightCard.style.padding = '16px';

    const rightTitle = el('h3', '', 'Historical Path Outcomes');
    rightTitle.style.fontSize = '0.95rem';
    rightTitle.style.marginBottom = '12px';
    rightTitle.style.fontWeight = '600';

    const compTable = el('table', 'table table-sm');
    compTable.style.width = '100%';
    compTable.style.fontSize = '0.85rem';

    const netHeader = netSupported ? 'Net' : 'Net (N/A)';
    compTable.innerHTML = `
        <thead>
            <tr style="border-bottom: 1px solid rgba(255,255,255,0.1); color: var(--text-secondary);">
                <th>Metric</th>
                <th style="text-align: right;">Gross</th>
                <th style="text-align: right;">${netHeader}</th>
            </tr>
        </thead>
        <tbody>
            <tr>
                <td>Minimum terminal R</td>
                <td style="text-align: right; font-weight: 600;" class="${tone(s.min_terminal_r)}">${signed(s.min_terminal_r)}</td>
                <td style="text-align: right; font-weight: 600;" class="${netSupported ? tone(s.net_min_terminal_r) : ''}">${netSupported ? signed(s.net_min_terminal_r) : '—'}</td>
            </tr>
            <tr>
                <td>Median terminal R</td>
                <td style="text-align: right; font-weight: 600;" class="${tone(s.median_terminal_r)}">${signed(s.median_terminal_r)}</td>
                <td style="text-align: right; font-weight: 600;" class="${netSupported ? tone(s.net_median_terminal_r) : ''}">${netSupported ? signed(s.net_median_terminal_r) : '—'}</td>
            </tr>
            <tr>
                <td>10th percentile (p10)</td>
                <td style="text-align: right; font-weight: 600;" class="${tone(s.p10_terminal_r)}">${signed(s.p10_terminal_r)}</td>
                <td style="text-align: right; font-weight: 600;" class="${netSupported ? tone(s.net_p10_terminal_r) : ''}">${netSupported ? signed(s.net_p10_terminal_r) : '—'}</td>
            </tr>
            <tr>
                <td>90th percentile (p90)</td>
                <td style="text-align: right; font-weight: 600;" class="${tone(s.p90_terminal_r)}">${signed(s.p90_terminal_r)}</td>
                <td style="text-align: right; font-weight: 600;" class="${netSupported ? tone(s.net_p90_terminal_r) : ''}">${netSupported ? signed(s.net_p90_terminal_r) : '—'}</td>
            </tr>
            <tr>
                <td>Maximum terminal R</td>
                <td style="text-align: right; font-weight: 600;" class="${tone(s.max_terminal_r)}">${signed(s.max_terminal_r)}</td>
                <td style="text-align: right; font-weight: 600;" class="${netSupported ? tone(s.net_max_terminal_r) : ''}">${netSupported ? signed(s.net_max_terminal_r) : '—'}</td>
            </tr>
            <tr>
                <td>Profitable windows</td>
                <td style="text-align: right; font-weight: 600;">${pctStr(s.profitable_path_pct)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? pctStr(s.net_profitable_path_pct) : '—'}</td>
            </tr>
            <tr>
                <td>Breakeven windows</td>
                <td style="text-align: right; font-weight: 600;">${pctStr(s.breakeven_path_pct)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? pctStr(s.net_breakeven_path_pct) : '—'}</td>
            </tr>
            <tr>
                <td>Losing windows</td>
                <td style="text-align: right; font-weight: 600;">${pctStr(s.losing_path_pct)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? pctStr(s.net_losing_path_pct) : '—'}</td>
            </tr>
            <tr style="border-top: 1px solid rgba(255,255,255,0.06);">
                <td>Median max DD</td>
                <td style="text-align: right; font-weight: 600;">${rStr(s.median_max_drawdown_r)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? rStr(s.net_median_max_drawdown_r) : '—'}</td>
            </tr>
            <tr>
                <td>90th percentile max DD</td>
                <td style="text-align: right; font-weight: 600;">${rStr(s.p90_max_drawdown_r)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? rStr(s.net_p90_max_drawdown_r) : '—'}</td>
            </tr>
            <tr>
                <td>Worst max DD</td>
                <td style="text-align: right; font-weight: 600; color: #f87171;">${rStr(s.worst_max_drawdown_r)}</td>
                <td style="text-align: right; font-weight: 600; color: #f87171;">${netSupported ? rStr(s.net_worst_max_drawdown_r) : '—'}</td>
            </tr>
            <tr>
                <td>Median max runup</td>
                <td style="text-align: right; font-weight: 600;">${rStr(s.median_max_runup_r)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? rStr(s.net_median_max_runup_r) : '—'}</td>
            </tr>
            <tr>
                <td>90th percentile max runup</td>
                <td style="text-align: right; font-weight: 600;">${rStr(s.p90_max_runup_r)}</td>
                <td style="text-align: right; font-weight: 600;">${netSupported ? rStr(s.net_p90_max_runup_r) : '—'}</td>
            </tr>
        </tbody>
    `;
    rightCard.append(rightTitle, compTable);

    wrap.append(leftCard, rightCard);
    container.replaceChildren(wrap);
}

/**
 * All historical start windows as a sortable table (Strategy mode).
 * `sort` is the host's `{ key, desc }`; `setupHrefFor(setupId)` is the host's link target for a setup / opportunity ID.
 */
export function renderPathsTable(paths, netSupported, { sort, setupHrefFor }) {
    document.getElementById('paths-table-count').textContent = formatNumber(paths.length);
    const tbody = document.getElementById('paths-body');

    const sorted = [...paths].sort((a, b) => {
        const { key, desc } = sort;
        const va = a[key];
        const vb = b[key];
        if (va == null && vb == null) return 0;
        if (va == null) return desc ? -1 : 1;
        if (vb == null) return desc ? 1 : -1;
        if (typeof va === 'string') return desc ? vb.localeCompare(va) : va.localeCompare(vb);
        return desc ? vb - va : va - vb;
    });

    tbody.replaceChildren(...sorted.map((p) => {
        const tr = document.createElement('tr');

        const firstLink = p.first_setup_id ? el('a', 'candidate-mono candidate-setup-link', p.first_setup_id) : document.createTextNode('—');
        if (p.first_setup_id) firstLink.href = setupHrefFor(p.first_setup_id);

        const lastLink = p.last_setup_id ? el('a', 'candidate-mono candidate-setup-link', p.last_setup_id) : document.createTextNode('—');
        if (p.last_setup_id) lastLink.href = setupHrefFor(p.last_setup_id);

        const netTerm = netSupported ? signed(p.net_terminal_r) : '—';
        const netDd = netSupported ? rStr(p.net_max_drawdown_r) : '—';
        const netRu = netSupported ? rStr(p.net_max_runup_r) : '—';

        const tdFirst = document.createElement('td');
        tdFirst.appendChild(firstLink);
        const tdLast = document.createElement('td');
        tdLast.appendChild(lastLink);

        tr.append(
            el('td', '', `#${p.path_id}`),
            el('td', 'candidate-mono', p.start_date),
            el('td', 'candidate-mono', p.end_date),
            el('td', '', p.trade_count === 0 ? '0 (zero-trade)' : String(p.trade_count)),
            el('td', tone(p.gross_terminal_r), signed(p.gross_terminal_r)),
            el('td', netSupported ? tone(p.net_terminal_r) : '', netTerm),
            el('td', '', rStr(p.gross_max_drawdown_r)),
            el('td', '', netDd),
            el('td', '', rStr(p.gross_max_runup_r)),
            el('td', '', netRu),
            tdFirst,
            tdLast,
        );
        return tr;
    }));

    document.querySelectorAll('#paths-table th.sortable').forEach((th) => {
        const key = th.dataset.sort;
        th.classList.toggle('combo-sorted', key === sort.key);
        th.dataset.dir = key === sort.key ? (sort.desc ? 'desc' : 'asc') : '';
    });
}

export function renderChart(paths, netSupported) {
    const container = document.getElementById('paths-chart');
    const legend = document.getElementById('paths-legend');
    if (!paths?.length) {
        container.textContent = 'No representative paths';
        legend.replaceChildren();
        return;
    }

    const width = 800;
    const height = 240;
    const padLeft = 45;
    const padRight = 30;
    const padTop = 20;
    const padBottom = 30;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    // Find max trade count across representative paths
    let maxSteps = 1;
    paths.forEach((p) => {
        if (p.series?.length > maxSteps) maxSteps = p.series.length - 1;
    });

    const values = [0.0];
    paths.forEach((path) => {
        (path.series || []).forEach((point) => {
            values.push(point[1]); // gross
            if (netSupported && point[2] != null) values.push(point[2]); // net
        });
    });

    let minY = Math.min(-4.0, Math.floor(Math.min(...values) / 2) * 2);
    let maxY = Math.max(6.0, Math.ceil(Math.max(...values) / 2) * 2);
    if (maxY - minY < 6) { maxY += 2; minY -= 2; }

    const getY = (val) => padTop + (maxY - val) / (maxY - minY) * plotH;
    const getX = (step) => padLeft + (step / maxSteps) * plotW;

    const stepY = (maxY - minY) > 20 ? 5 : ((maxY - minY) > 10 ? 2 : 1);
    let grid = '';
    for (let v = Math.ceil(minY / stepY) * stepY; v <= maxY; v += stepY) {
        grid += `<line x1="${padLeft}" y1="${getY(v).toFixed(1)}" x2="${width - padRight}" y2="${getY(v).toFixed(1)}" stroke="rgba(255,255,255,0.06)" stroke-width="1" /><text x="${padLeft - 6}" y="${(getY(v) + 3).toFixed(1)}" fill="rgba(255,255,255,0.4)" font-size="9" text-anchor="end" font-family="monospace">${v > 0 ? '+' : ''}${v}R</text>`;
    }

    const xStep = Math.max(1, Math.ceil(maxSteps / 10));
    for (let t = 0; t <= maxSteps; t += xStep) {
        grid += `<line x1="${getX(t).toFixed(1)}" y1="${padTop}" x2="${getX(t).toFixed(1)}" y2="${padTop + plotH}" stroke="rgba(255,255,255,0.04)" stroke-width="1" /><text x="${getX(t).toFixed(1)}" y="${padTop + plotH + 16}" fill="rgba(255,255,255,0.5)" font-size="9" text-anchor="middle" font-family="monospace">#${t}</text>`;
    }

    const lines = paths.map((path) => {
        const style = STYLE[path.percentile_target] || { grossColor: '#94a3b8', netColor: '#64748b' };
        if (!path.series?.length) return '';

        // Gross path line (solid)
        const grossD = `M ${path.series.map((p) => `${getX(p[0]).toFixed(1)},${getY(p[1]).toFixed(1)}`).join(' L ')}`;
        const end = path.series[path.series.length - 1];
        const gLabel = `${path.label} (Gross: ${signed(path.gross_terminal_r)})`;

        let pathSvg = `<g><path d="${grossD}" fill="none" stroke="${style.grossColor}" stroke-width="2.2" opacity="0.9"><title>${gLabel}</title></path><circle cx="${getX(end[0]).toFixed(1)}" cy="${getY(end[1]).toFixed(1)}" r="3.5" fill="${style.grossColor}" stroke="#0b0f19" stroke-width="1"><title>${gLabel}</title></circle></g>`;

        // Net path line (dashed) if supported
        if (netSupported && end[2] != null) {
            const netD = `M ${path.series.map((p) => `${getX(p[0]).toFixed(1)},${getY(p[2]).toFixed(1)}`).join(' L ')}`;
            const nLabel = `${path.label} (Net: ${signed(path.net_terminal_r)})`;
            pathSvg += `<g><path d="${netD}" fill="none" stroke="${style.netColor}" stroke-width="1.8" stroke-dasharray="3 3" opacity="0.85"><title>${nLabel}</title></path><circle cx="${getX(end[0]).toFixed(1)}" cy="${getY(end[2]).toFixed(1)}" r="3" fill="${style.netColor}" stroke="#0b0f19" stroke-width="1"><title>${nLabel}</title></circle></g>`;
        }
        return pathSvg;
    }).join('');

    const zeroY = getY(0).toFixed(1);
    container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Representative historical 30-day paths" style="width: 100%; height: auto; display: block; overflow: visible;">${grid}<line x1="${padLeft}" y1="${zeroY}" x2="${width - padRight}" y2="${zeroY}" stroke="#e2e8f0" stroke-width="1.2" stroke-dasharray="3 3" opacity="0.6" />${lines}</svg>`;

    legend.replaceChildren(...paths.map((path) => {
        const style = STYLE[path.percentile_target] || { grossColor: '#94a3b8', netColor: '#64748b' };
        const item = el('div', 'candidate-legend-item');
        item.style.display = 'flex';
        item.style.alignItems = 'center';
        item.style.gap = '6px';
        item.style.fontSize = '0.8rem';

        const dot = el('span');
        dot.style.display = 'inline-block';
        dot.style.width = '12px';
        dot.style.height = '3px';
        dot.style.background = style.grossColor;

        const netNote = netSupported && path.net_terminal_r != null ? ` · Net ${signed(path.net_terminal_r)}` : '';
        item.append(dot, el('span', '', `${path.label.split(' · ')[0]} (${signed(path.gross_terminal_r)}${netNote})`));
        return item;
    }));
}

export function renderDistribution(buckets, nonOvSummary, netSupported) {
    const container = document.getElementById('paths-distribution');
    const benchmarkEl = document.getElementById('paths-benchmark');
    if (!buckets?.length) {
        container.textContent = 'No distribution data';
        benchmarkEl.textContent = '';
        return;
    }

    container.replaceChildren(...buckets.map((b) => {
        const row = el('div', 'candidate-dist-row');
        row.style.display = 'flex';
        row.style.alignItems = 'center';
        row.style.gap = '8px';
        row.style.marginBottom = '6px';
        row.style.fontSize = '0.8rem';

        const label = el('span', '', b.label);
        label.style.width = '80px';
        label.style.textAlign = 'right';
        label.style.fontFamily = 'monospace';

        const barWrap = el('div');
        barWrap.style.flex = '1';
        barWrap.style.background = 'rgba(255,255,255,0.06)';
        barWrap.style.borderRadius = '3px';
        barWrap.style.height = '14px';
        barWrap.style.position = 'relative';

        const fill = el('div');
        fill.style.width = `${Math.min(100, b.pct)}%`;
        fill.style.height = '100%';
        fill.style.borderRadius = '3px';
        fill.style.background = b.label.includes('>') || b.label.includes('+') ? '#4ade80' : (b.label.includes('-') ? '#f87171' : '#38bdf8');
        barWrap.appendChild(fill);

        const count = el('span', '', `${b.count} (${b.pct}%)`);
        count.style.width = '85px';
        count.style.fontSize = '0.75rem';
        count.style.color = 'var(--text-secondary)';

        row.append(label, barWrap, count);
        return row;
    }));

    if (nonOvSummary) {
        benchmarkEl.innerHTML = `<strong>Non-overlapping reference:</strong> ${formatNumber(nonOvSummary.selected_start_count)} non-overlapping 30-day windows: median terminal R <strong>${signed(nonOvSummary.median_terminal_r)}</strong> (profitable ${pctStr(nonOvSummary.profitable_path_pct)}).`;
    } else {
        benchmarkEl.textContent = '';
    }
}
