// Result renderers shared by the Execution page and the Candidate Workspace Execution tab.
// Both pages include the same result markup (templates/execution/_results_*.html), so the
// element ids below exist on either page.

const $ = (id) => document.getElementById(id);

export function text(id, value) {
    const element = $(id);
    if (element) element.textContent = value ?? '—';
}

export function number(value, digits = 0) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return Number(value).toLocaleString(undefined, {
        minimumFractionDigits: digits,
        maximumFractionDigits: digits,
    });
}

export function percentRatio(value, digits = 1) {
    return value === null || value === undefined ? '—' : `${(Number(value) * 100).toFixed(digits)}%`;
}

export function percentValue(value, digits = 1) {
    return value === null || value === undefined ? '—' : `${Number(value).toFixed(digits)}%`;
}

export function rValue(value, digits = 3) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : ''}${numeric.toFixed(digits)}R`;
}

export function usd(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : numeric < 0 ? '-' : ''}$${Math.abs(numeric).toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
    })}`;
}

export function setTone(element, value) {
    if (!element) return;
    element.classList.remove('execution-value-positive', 'execution-value-negative');
    if (Number(value) > 0) element.classList.add('execution-value-positive');
    if (Number(value) < 0) element.classList.add('execution-value-negative');
}

export function appendCells(row, values) {
    values.forEach((entry) => {
        const cell = document.createElement('td');
        if (entry instanceof Node) cell.appendChild(entry);
        else cell.textContent = entry ?? '—';
        row.appendChild(cell);
    });
}

export function emptyRow(tbody, columns, message) {
    tbody.replaceChildren();
    const row = tbody.insertRow();
    const cell = row.insertCell();
    cell.colSpan = columns;
    cell.textContent = message;
}

export function renderCandidateCard(payload) {
    const analysis = payload.analysis;
    const card = $('exec-candidate-card');
    if (!analysis || payload.scope !== 'candidate') {
        card.hidden = true;
        return;
    }
    card.hidden = false;
    text('exec-cand-id-badge', `Candidate ${analysis.candidate_id}`);
    text('exec-cand-rule-text', analysis.rule_description || analysis.predicate_labels?.join(' AND ') || '—');
    text('exec-cand-period-badge', analysis.period_scope || 'all');
    text('exec-cand-target-badge', `${number(analysis.target_r, 2)} R`);
    text('exec-cand-matched', number(analysis.matched_setups));
    text('exec-cand-tradeable', number(analysis.tradeable_setups));
    text('exec-cand-tradeability-rate', percentRatio(analysis.tradeability_rate));
    text('exec-cand-gross-exp', rValue(analysis.gross_expectancy_r));
    text('exec-cand-fees-exp', rValue(analysis.fee_adjusted_expectancy_r));
    text('exec-cand-avg-stop', `${number(analysis.avg_risk_ticks, 2)}t`);
    text('exec-cand-avg-contracts', number(analysis.avg_contracts, 2));

    const scenarios = Object.fromEntries((payload.scenarios || []).map((item) => [item.slippage_profile, item]));
    [['light', 'exec-cand-1t-exp'], ['moderate', 'exec-cand-2t-exp'], ['heavy', 'exec-cand-4t-exp'], ['stress', 'exec-cand-8t-exp']]
        .forEach(([profile, id]) => {
            text(id, rValue(scenarios[profile]?.expectancy_r));
            setTone($(id), scenarios[profile]?.expectancy_r);
        });
    text('exec-cand-shift-2t', percentValue(scenarios.moderate?.outcome_shift_pct ?? analysis.outcome_changed_pct));
}

export function renderSummary(analysis) {
    const eligible = analysis.matched_setups ?? analysis.eligible_setups;
    const netWr = analysis.executable_wr ?? analysis.slipped_wr;
    text('exec-kpi-tradeability', `${percentRatio(analysis.tradeability_rate)} (${number(analysis.tradeable_setups)} / ${number(eligible)})`);
    text('exec-kpi-wr', `${percentRatio(analysis.gross_wr)} → ${percentRatio(netWr)}`);
    text('exec-kpi-expectancy', `${rValue(analysis.gross_expectancy_r, 4)} → ${rValue(analysis.all_in_net_expectancy_r, 4)}`);
    const executionDrag = analysis.execution_drag_r ?? analysis.slippage_drag_r ?? 0;
    const totalDrag = analysis.total_drag_r ?? analysis.total_execution_drag_r ?? 0;
    text('exec-kpi-drag-r', `-${number(totalDrag, 2)} R (penalty -${number(executionDrag, 2)}, fees -${number(analysis.fee_drag_r, 2)})`);
    const executionUsd = analysis.execution_drag_usd ?? analysis.slippage_drag_usd ?? 0;
    const feesUsd = analysis.fee_drag_usd ?? analysis.fees_usd ?? 0;
    text('exec-kpi-drag-usd', usd(-(executionUsd + feesUsd)));
    text('exec-kpi-net-pnl', usd(analysis.net_pnl_usd));
    setTone($('exec-kpi-net-pnl'), analysis.net_pnl_usd);
    setTone($('exec-kpi-expectancy'), analysis.all_in_net_expectancy_r);

    const formats = {
        gross_total_r: (value) => rValue(value, 2),
        net_total_r: (value) => rValue(value, 2),
        gross_pnl_usd: usd,
        avg_planned_risk_usd: usd,
    };
    document.querySelectorAll('#exec-detail-metrics [data-metric]').forEach((element) => {
        const key = element.dataset.metric;
        const fallbackKey = key === 'eligible_setups' ? 'matched_setups' : key === 'slipped_decided_trades' ? 'decided_trades' : key;
        const value = analysis[key] ?? analysis[fallbackKey];
        element.textContent = formats[key] ? formats[key](value) : number(value);
    });
}

export function renderScenarios(scenarios) {
    const tbody = $('exec-scenarios-tbody');
    if (!scenarios?.length) return emptyRow(tbody, 13, 'No scenarios are available for this selection.');
    tbody.replaceChildren();
    const penaltyLabels = { zero: '0 ticks', ideal: '0 ticks', light: '1 tick', moderate: '2 ticks', heavy: '4 ticks', stress: '8 ticks' };
    scenarios.forEach((scenario) => {
        const row = document.createElement('tr');
        appendCells(row, [
            scenario.scenario,
            penaltyLabels[scenario.slippage_profile] || scenario.slippage_profile,
            scenario.fee_profile,
            number(scenario.tradeable_setups),
            number(scenario.decided_trades),
            percentRatio(scenario.wr, 2),
            rValue(scenario.expectancy_r, 4),
            rValue(-Number(scenario.fee_drag_r || 0), 2),
            rValue(-Number(scenario.execution_drag_r ?? scenario.slippage_drag_r ?? 0), 2),
            rValue(-Number(scenario.total_drag_r ?? scenario.total_execution_drag_r ?? 0), 2),
            rValue(scenario.total_r, 2),
            usd(scenario.net_pnl_usd),
            percentValue(scenario.outcome_shift_pct, 2),
        ]);
        tbody.appendChild(row);
    });
}

export function renderDiagnostics(analysis) {
    const riskBody = $('exec-ticks-tbody');
    riskBody.replaceChildren();
    (analysis.risk_tick_buckets || []).forEach((bucket) => {
        const row = document.createElement('tr');
        appendCells(row, [bucket.bucket, number(bucket.eligible_n), `${number(bucket.tradeable_n)} (${percentRatio(bucket.tradeability_rate)})`, number(bucket.avg_contracts, 2), percentRatio(bucket.gross_wr), percentRatio(bucket.slipped_wr), rValue(-Number(bucket.fee_cost_r || 0), 4), rValue(-Number(bucket.slippage_drag_r || 0), 4), rValue(bucket.net_expectancy_r, 4), percentRatio(bucket.outcome_change_rate, 2)]);
        riskBody.appendChild(row);
    });
    if (!riskBody.children.length) emptyRow(riskBody, 10, 'No risk-bucket data.');

    const transitionBody = $('exec-transitions-tbody');
    transitionBody.replaceChildren();
    (analysis.transition_matrix || []).filter((item) => item.count > 0).forEach((item) => {
        const row = document.createElement('tr');
        appendCells(row, [item.from_outcome, item.to_outcome, number(item.count), percentValue(item.pct_of_tradeable, 2)]);
        transitionBody.appendChild(row);
    });
    if (!transitionBody.children.length) emptyRow(transitionBody, 4, 'No outcome transitions.');
}

export function renderAnalysis(payload) {
    if (!payload?.available || !payload.analysis) throw new Error(payload?.error || 'Execution data is not available.');
    renderCandidateCard(payload);
    renderSummary(payload.analysis);
    renderScenarios(payload.scenarios);
    renderDiagnostics(payload.analysis);
}
