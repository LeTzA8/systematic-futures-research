import { formatNumber, formatPercent, formatR } from '../../core/format.js';

function cell(text, className = '') {
    const td = document.createElement('td');
    td.textContent = text;
    if (className) td.className = className;
    return td;
}

function directPercent(value, digits = 2) {
    return value === null || value === undefined || !Number.isFinite(Number(value))
        ? '—'
        : `${Number(value).toFixed(digits)}%`;
}

function ci(value) {
    return value && value.low !== null && value.high !== null
        ? `${Number(value.low).toFixed(2)}%–${Number(value.high).toFixed(2)}%`
        : '—';
}

function netR(value) {
    return formatR(value, 2);
}

function delta(value, suffix, digits = 2) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return ['—', 'explorer-muted'];
    const number = Number(value);
    return [`${number > 0 ? '+' : ''}${number.toFixed(digits)}${suffix}`, number > 0 ? 'explorer-positive' : number < 0 ? 'explorer-negative' : ''];
}

export function renderResults(data, elements) {
    const baseline = data.baseline;
    const filtered = data.filtered;
    const winDelta = delta(filtered.win_rate_delta_pp, 'pp');
    const expectancyDelta = delta(filtered.expectancy_delta_r, 'R', 3);
    const rows = [
        ['Total setups', formatNumber(baseline.total), formatNumber(filtered.total), directPercent(filtered.retained_pct)],
        ['Decided', formatNumber(baseline.decided), formatNumber(filtered.decided), '—'],
        ['Decided %', directPercent(baseline.decided_pct), directPercent(filtered.decided_pct), '—'],
        ['Wins', formatNumber(baseline.wins), formatNumber(filtered.wins), '—'],
        ['Losses', formatNumber(baseline.losses), formatNumber(filtered.losses), '—'],
        ['Ambiguous', formatNumber(baseline.ambiguous), formatNumber(filtered.ambiguous), '—'],
        ['No exit', formatNumber(baseline.no_exit), formatNumber(filtered.no_exit), '—'],
        ['Invalid at entry', formatNumber(baseline.invalid_at_entry), formatNumber(filtered.invalid_at_entry), '—'],
        ['No data', formatNumber(baseline.no_data), formatNumber(filtered.no_data), '—'],
        ['Win rate', formatPercent(baseline.win_rate, 2), formatPercent(filtered.win_rate, 2), winDelta[0], winDelta[1]],
        ['Wilson 95% CI', ci(baseline.win_rate_ci_95), ci(filtered.win_rate_ci_95), '—'],
        ['Net R', netR(baseline.net_r), netR(filtered.net_r), '—'],
        ['Expectancy', formatR(baseline.expectancy_r, 3), formatR(filtered.expectancy_r, 3), expectancyDelta[0], expectancyDelta[1]],
    ];
    elements.body.replaceChildren(...rows.map(([label, baselineValue, filteredValue, change, changeClass]) => {
        const row = document.createElement('tr');
        row.append(cell(label), cell(baselineValue), cell(filteredValue), cell(change, changeClass || ''));
        return row;
    }));
    elements.rule.textContent = data.filter_description || 'All setups (no filters)';
    elements.filterId.textContent = data.filters?.length ? data.filter_id : '-';
    elements.target.textContent = `+${Number(data.target_r).toFixed(2)}R`;
    elements.direction.textContent = data.direction_mode === 'reverse' ? 'Reverse' : 'Original';
}

export function clearResults(elements) {
    elements.body.replaceChildren();
}
