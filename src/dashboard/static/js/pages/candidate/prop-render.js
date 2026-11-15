import { clearState, el, formatNumber, renderState } from './shared.js';
import { OUTCOMES, OUTCOME_LABEL, fixed, isNum, money, pct, plain } from './prop-format.js';
import { createAccountPathsChart, pathSummaryRows } from './prop-account-chart.js';

// Prop Evaluation result renderers, shared by the Candidate Workspace (30-Day Paths > Prop Evaluation) and the
// setup Simulate page. Pure DOM output from an API payload into the element IDs of
// templates/shared/_prop_results.html; the hosts own configuration, requests and URL state.

export { OUTCOMES, OUTCOME_LABEL, isNum, money, pct, plain };
const CURVE_COLORS = ['#34d399', '#f87171', '#fbbf24', '#38bdf8', '#a78bfa'];
const DESCENDING_FIRST = [
    'terminal_pnl', 'terminal_balance', 'max_drawdown_usd', 'max_runup_usd', 'trades_taken',
    'mean_risk_usd', 'median_risk_usd', 'max_risk_usd', 'pct_trades_at_floor', 'dll_lockouts',
];

const tone = (value) => (!isNum(value) ? '' : Number(value) > 0 ? 'combo-pos' : Number(value) < 0 ? 'combo-neg' : '');

export function modeText(mode) {
    if (!mode) return '—';
    const names = mode.values.map((v) => OUTCOME_LABEL[v] || v);
    return mode.tied
        ? `Tied: ${names.join(' / ')} · ${mode.pct.toFixed(1)}% each`
        : `${names[0]} · ${mode.pct.toFixed(1)}%`;
}

function byId(id) {
    return document.getElementById(id);
}

/**
 * @param {object} host
 * @param {(setupId: string) => string} host.setupHrefFor  link target of a setup / opportunity ID
 * @param {(startDate: string, signal: AbortSignal) => Promise<object>} host.loadDetail  one evaluation's trade-by-trade payload
 */
export function createPropResultsView({ setupHrefFor, loadDetail }) {
    const view = { sort: { key: 'start_date', desc: false }, data: null, detailVersion: 0, detailController: null };
    // Clicking a path on the chart (or "Inspect trades" on a highlighted one) opens the same inspector as the table's button.
    const chart = createAccountPathsChart({ onInspect: (startDate) => openDetail(startDate) });

    function statSection(container, title, rows) {
        const block = el('div', 'prop-stat-block');
        if (title) block.append(el('h3', 'prop-stat-title', title));
        for (const [label, value, toneClass] of rows) {
            const row = el('div', 'prop-stat-row');
            row.append(el('span', 'prop-stat-label', label), el('span', `prop-stat-value ${toneClass || ''}`.trim(), value));
            block.append(row);
        }
        container.append(block);
    }

    function renderCards(data) {
        const s = data.summary;
        const cards = [
            ['Evaluations', formatNumber(s.evaluations), 'historical 30-day starts', ''],
            ...OUTCOMES.map((name) => [
                OUTCOME_LABEL[name], pct(s.pct[name]), `${formatNumber(s.counts[name])} of ${formatNumber(s.evaluations)}`, name.toLowerCase(),
            ]),
            ['Most common outcome', modeText(s.mode), s.mode ? `${formatNumber(s.mode.count)} of ${formatNumber(s.mode.total)} evaluations` : '', 'mode'],
        ];
        byId('prop-outcome-cards').replaceChildren(...cards.map(([label, value, sub, kind]) => {
            const card = el('div', `prop-card ${kind ? `prop-card-${kind}` : ''}`.trim());
            card.dataset.card = kind || 'evaluations';
            card.append(el('span', 'prop-card-label', label), el('strong', 'prop-card-value', value), el('span', 'prop-card-sub', sub));
            return card;
        }));
        const rb = data.rulebook;
        byId('prop-summary-sub').textContent = `${rb.display_name} · ${data.risk_policy_label} · ${data.fee_profile.replaceAll('_', ' ')} · ${data.penalty_profile} execution penalty · ${data.period_scope}. ${data.equity_model}`;
    }

    function renderStats(data) {
        const s = data.summary;
        const box = byId('prop-stats');
        box.replaceChildren();
        statSection(box, 'Terminal P&L', [
            ['Mean', money(s.terminal_pnl.mean, { sign: true }), tone(s.terminal_pnl.mean)],
            ['Median', money(s.terminal_pnl.median, { sign: true }), tone(s.terminal_pnl.median)],
            ['10th percentile', money(s.terminal_pnl.p10, { sign: true }), tone(s.terminal_pnl.p10)],
            ['90th percentile', money(s.terminal_pnl.p90, { sign: true }), tone(s.terminal_pnl.p90)],
        ]);
        statSection(box, 'Drawdown & runup', [
            ['Median max drawdown', money(s.max_drawdown_usd.median)],
            ['90th pct max drawdown', money(s.max_drawdown_usd.p90)],
            ['Worst max drawdown', money(s.max_drawdown_usd.worst), 'combo-neg'],
            ['Median max runup', money(s.max_runup_usd.median)],
            ['90th pct max runup', money(s.max_runup_usd.p90)],
        ]);
        const days = (d) => (d.n ? `${plain(d.median)} (p10 ${plain(d.p10)} – p90 ${plain(d.p90)}) · n=${formatNumber(d.n)}` : '—');
        statSection(box, 'Timing', [
            ['Calendar days to pass', days(s.pass_days)],
            ['Calendar days to fail', days(s.fail_days)],
        ]);
        statSection(box, 'Trades per evaluation', [
            ['Median (p10 – p90)', `${plain(s.trades_per_evaluation.median)} (${plain(s.trades_per_evaluation.p10)} – ${plain(s.trades_per_evaluation.p90)})`],
            ['Median trades to pass', plain(s.trades_to_pass_median)],
            ['Median trades to fail', plain(s.trades_to_fail_median)],
            ['Zero-trade windows', `${formatNumber(s.zero_trade_windows)} (${pct(s.zero_trade_windows / s.evaluations * 100)})`, s.zero_trade_windows ? 'prop-warn' : ''],
        ]);
    }

    function renderRisk(data) {
        const s = data.summary;
        const r = s.risk;
        const box = byId('prop-risk-diag');
        box.replaceChildren();
        byId('prop-risk-sub').textContent = `${data.risk_policy_label}. Computed for every attempted trade (${formatNumber(r.attempts)}), including trades skipped for size.`;
        statSection(box, 'Risk budget per trade', [
            ['Starting budget', money(r.starting_budget_usd, { digits: 2 })],
            ['Mean', money(r.mean, { digits: 2 })],
            ['Median (p10 – p90)', `${money(r.median, { digits: 2 })} (${money(r.p10, { digits: 2 })} – ${money(r.p90, { digits: 2 })})`],
            ['Min / max', `${money(r.min, { digits: 2 })} / ${money(r.max, { digits: 2 })}`],
        ]);
        const floorPolicy = data.risk_policy.policy === 'buffer_divisor';
        statSection(box, 'Risk floor', floorPolicy ? [
            ['Trades at floor', pct(r.pct_trades_at_floor)],
            ['Evaluations hitting the floor', pct(r.pct_evaluations_hitting_floor)],
            ['Median buffer when floor first binds', money(r.median_buffer_at_first_floor_usd)],
        ] : [['Floor', 'Not applicable to a fixed-dollar policy']]);
        const c = s.contracts;
        const contractRows = [
            ['Median (p10 – p90)', `${plain(c.median)} (${plain(c.p10)} – ${plain(c.p90)})`],
            ['Trades skipped: zero contracts', formatNumber(c.skipped_zero_contracts), c.skipped_zero_contracts ? 'prop-warn' : ''],
        ];
        // Only the setup-driven page can enable a Trading Policy, so only it ever reports skips.
        if (s.trade_layers && s.trade_layers.skipped_trading_policy) {
            contractRows.push(['Skipped by trading policy', formatNumber(s.trade_layers.skipped_trading_policy)]);
        }
        contractRows.push(['Trades still open when evaluation ended', formatNumber(c.trades_open_at_end)]);
        statSection(box, 'Contracts', contractRows);
        renderDll(box, s, data.rulebook);
        // MLL is the only terminal failure rule: a daily loss limit locks a session but never fails the account.
        const reasons = Object.entries(s.failure_reasons || {});
        statSection(box, 'Failure reasons', reasons.length
            ? reasons.map(([reason, v]) => [`Failed — ${reason}`, `${pct(v.pct)} (${formatNumber(v.count)})`])
            : [['Failures', 'None in these windows']]);
    }

    function renderDll(box, s, rulebook) {
        const d = s.dll;
        if (!d) return;
        if (!d.enabled) {
            statSection(box, 'Daily loss limit', [['Daily loss limit', 'Off for this account']]);
        } else {
            statSection(box, `Daily loss limit · ${money(rulebook.daily_loss_limit_usd)}`, [
                ['Rule', 'Locks trading for the rest of the session; the account stays active'],
                ['Paths with ≥ 1 lockout', `${formatNumber(d.paths_with_lockout)} (${pct(d.pct_paths_with_lockout)})`, d.paths_with_lockout ? 'prop-warn' : ''],
                ['Total lockout events', formatNumber(d.total_lockouts)],
                ['Lockouts per path (mean / median / max)', `${plain(d.mean_lockouts_per_path, 2)} / ${plain(d.median_lockouts_per_path, 1)} / ${formatNumber(d.max_lockouts_per_path)}`],
                ['Opportunities skipped by a lockout', formatNumber(d.opportunities_skipped)],
                ['Lockouts that cost ≥ 1 opportunity', `${formatNumber(d.sessions_losing_opportunities)} (mean ${plain(d.mean_sessions_losing_opportunities_per_path, 2)} per path)`],
            ]);
        }
        box.lastElementChild.id = 'prop-dll-diag';
    }

    function barRows(container, rows) {
        container.replaceChildren(...rows.map(({ label, count, pctValue, color }) => {
            const row = el('div', 'candidate-dist-row prop-dist-row');
            const track = el('div', 'prop-dist-track');
            const fill = el('div', 'prop-dist-fill');
            fill.style.width = `${Math.min(100, pctValue)}%`;
            fill.style.background = color;
            track.append(fill);
            row.append(el('span', 'prop-dist-label', label), track, el('span', 'prop-dist-count', `${formatNumber(count)} (${pctValue.toFixed(1)}%)`));
            return row;
        }));
    }

    function renderDistributions(data) {
        const s = data.summary;
        const pnl = s.terminal_pnl_distribution;
        byId('prop-pnl-sub').textContent = pnl.bin_width ? `Fixed bins of ${money(pnl.bin_width)}.` : '—';
        barRows(byId('prop-pnl-dist'), pnl.bins.map((b) => ({
            label: `${money(b.lo)} to ${money(b.hi)}`, count: b.count, pctValue: b.pct,
            color: b.hi <= 0 ? '#f87171' : b.lo >= 0 ? '#4ade80' : '#38bdf8',
        })));
        const dd = s.max_drawdown_distribution;
        byId('prop-dd-sub').textContent = dd.bin_width ? `Fixed bins of ${money(dd.bin_width)}.` : '—';
        barRows(byId('prop-dd-dist'), dd.bins.map((b) => ({
            label: `${money(b.lo)} to ${money(b.hi)}`, count: b.count, pctValue: b.pct, color: '#fb923c',
        })));
    }

    function drawCurves(container, series, rulebook, windowDays = 30) {
        const width = 800;
        const height = 260;
        const pad = { left: 56, right: 24, top: 16, bottom: 30 };
        const plotW = width - pad.left - pad.right;
        const plotH = height - pad.top - pad.bottom;
        if (!series.length) {
            container.textContent = 'No curves to draw.';
            return;
        }
        const threshold = rulebook.starting_balance_usd - rulebook.max_loss_usd;
        const target = rulebook.starting_balance_usd + rulebook.profit_target_usd;
        const values = [threshold, target, rulebook.starting_balance_usd];
        series.forEach((s) => s.curve.forEach((p) => values.push(p[1])));
        const span = Math.max(1, Math.max(...values) - Math.min(...values));
        const minY = Math.min(...values) - span * 0.04;
        const maxY = Math.max(...values) + span * 0.04;
        // x is the position on the calendar-day axis, [0, windowDays]: day N starts at x = N - 1.
        const x = (day) => pad.left + (day / windowDays) * plotW;
        const y = (value) => pad.top + ((maxY - value) / (maxY - minY)) * plotH;

        let grid = '';
        for (let i = 0; i <= 4; i += 1) {
            const value = minY + ((maxY - minY) * i) / 4;
            grid += `<line x1="${pad.left}" y1="${y(value).toFixed(1)}" x2="${width - pad.right}" y2="${y(value).toFixed(1)}" stroke="rgba(255,255,255,0.06)" /><text x="${pad.left - 6}" y="${(y(value) + 3).toFixed(1)}" fill="rgba(255,255,255,0.45)" font-size="9" text-anchor="end" font-family="monospace">${money(value)}</text>`;
        }
        for (let d = 0; d < windowDays; d += 5) {
            grid += `<text x="${x(d).toFixed(1)}" y="${height - 10}" fill="rgba(255,255,255,0.5)" font-size="9" text-anchor="middle" font-family="monospace">day ${d + 1}</text>`;
        }
        const ref = (value, color, label) => `<line x1="${pad.left}" y1="${y(value).toFixed(1)}" x2="${width - pad.right}" y2="${y(value).toFixed(1)}" stroke="${color}" stroke-dasharray="4 3" opacity="0.7"><title>${label}</title></line>`;
        const lines = series.map((s, index) => {
            const color = s.color || CURVE_COLORS[index % CURVE_COLORS.length];
            const pts = s.curve.map((p) => `${x(p[0]).toFixed(1)},${y(p[1]).toFixed(1)}`);
            const last = s.curve[s.curve.length - 1];
            return `<g><path d="M ${pts.join(' L ')}" fill="none" stroke="${color}" stroke-width="2" opacity="0.9"><title>${s.label}</title></path><circle cx="${x(last[0]).toFixed(1)}" cy="${y(last[1]).toFixed(1)}" r="3.5" fill="${color}"><title>${s.label}</title></circle></g>`;
        }).join('');
        container.innerHTML = `<svg viewBox="0 0 ${width} ${height}" role="img" aria-label="Prop account balance curves" style="width:100%;height:auto;display:block;overflow:visible">${grid}${ref(target, '#34d399', `Profit target ${money(target)}`)}${ref(rulebook.starting_balance_usd, '#e2e8f0', 'Starting balance')}${ref(threshold, '#f87171', `Initial failure threshold ${money(threshold)}`)}${lines}</svg>`;
    }

    // ---- every account path + the ending-balance distribution ---------------------------------------------------

    function renderPathsSection(data) {
        const s = data.summary;
        const dist = s.terminal_balance_distribution;
        byId('prop-paths-sub').textContent = `All ${formatNumber(s.evaluations)} simulated start paths (passed, failed, expired and zero-trade) `
            + `with the ending balance of each. ${data.equity_model}`;
        chart.render(data);
        renderDistribution(dist, s);
    }

    function renderDistribution(dist, s) {
        const box = byId('prop-dist-stats');
        box.replaceChildren();
        const st = dist.stats;
        const h = dist.histogram;
        statSection(box, 'Summary statistics', [
            ['N (every start path)', formatNumber(st.n)],
            ['Mean', money(st.mean, { digits: 2 })],
            ['Median', money(st.median, { digits: 2 })],
            ['Standard deviation', money(st.std, { digits: 2 })],
            ['Skewness', fixed(st.skewness, 2)],
            ['Excess kurtosis', fixed(st.excess_kurtosis, 2)],
        ]);
        const methodName = { freedman_diaconis: 'Freedman–Diaconis', scott: 'Scott', single_value: 'Single value' }[h.method] || '—';
        statSection(box, 'Histogram', [
            ['Bin rule', methodName],
            ['Bins', `${formatNumber(h.bin_count)}${h.capped ? ` (capped from ${formatNumber(h.requested_bin_count)})` : ''}`],
            ['Bin width', money(h.bin_width, { digits: 2 })],
            ['Total frequency', formatNumber(h.n)],
        ]);
        statSection(box, 'Outcome mix', OUTCOMES.map((name) => [
            OUTCOME_LABEL[name], `${formatNumber(s.counts[name])} (${pct(s.pct[name])})`,
        ]));
        byId('prop-dist-note').textContent = `${dist.definitions} The dashed amber curve (when shown) is a fitted normal reference built `
            + 'from this sample\'s own mean and standard deviation; it is a yardstick for the shape, not a claim that the balances are normally distributed. '
            + 'Targets, the loss limit, the daily lockout and expiry all bound this process, so skew, truncation and several peaks are expected.';
        byId('prop-hist-table').replaceChildren(...histogramTable(h));
    }

    function histogramTable(h) {
        const head = document.createElement('thead');
        const headRow = document.createElement('tr');
        headRow.append(...['Balance from', 'to', 'Evaluations', 'Passed', 'Failed', 'Expired'].map((text) => el('th', '', text)));
        head.append(headRow);
        const body = document.createElement('tbody');
        h.bins.forEach((b) => {
            const tr = document.createElement('tr');
            tr.append(
                el('td', 'candidate-mono', money(b.lo, { digits: 2 })), el('td', 'candidate-mono', money(b.hi, { digits: 2 })),
                el('td', 'candidate-mono', formatNumber(b.count)),
                ...OUTCOMES.map((name) => el('td', 'candidate-mono', formatNumber((b.groups || {})[name] || 0))),
            );
            body.append(tr);
        });
        return [head, body];
    }

    function renderCompare(data) {
        const panelEl = byId('prop-compare-panel');
        const table = byId('prop-compare-table');
        if (!data.comparison?.length) {
            panelEl.hidden = true;
            table.replaceChildren();
            return;
        }
        panelEl.hidden = false;
        const cols = data.comparison;
        const rows = [
            ['Starting balance', (c) => money(c.rulebook.starting_balance_usd)],
            ['Profit target', (c) => money(c.rulebook.profit_target_usd)],
            ['Max loss / MLL', (c) => money(c.rulebook.max_loss_usd)],
            ['Pass %', (c) => pct(c.summary.pct.PASSED)],
            ['Fail %', (c) => pct(c.summary.pct.FAILED)],
            ['Expire %', (c) => pct(c.summary.pct.EXPIRED)],
            ['Most common outcome', (c) => modeText(c.summary.mode)],
            ['Median terminal P&L', (c) => money(c.summary.terminal_pnl.median, { sign: true })],
            ['Median max drawdown', (c) => money(c.summary.max_drawdown_usd.median)],
            ['Median risk / trade', (c) => money(c.summary.risk.median, { digits: 2 })],
        ];
        const head = document.createElement('thead');
        const headRow = document.createElement('tr');
        headRow.append(el('th', '', ''), ...cols.map((c) => el('th', '', c.rulebook.display_name)));
        head.append(headRow);
        const body = document.createElement('tbody');
        rows.forEach(([label, fn]) => {
            const tr = document.createElement('tr');
            tr.append(el('td', '', label), ...cols.map((c) => el('td', 'candidate-mono', fn(c))));
            body.append(tr);
        });
        table.replaceChildren(head, body);
    }

    function outcomeBadge(outcome, reason) {
        return el('span', `prop-badge prop-badge-${outcome.toLowerCase()}`, OUTCOME_LABEL[outcome] + (reason ? ` · ${reason}` : ''));
    }

    function renderTable(paths) {
        byId('prop-table-count').textContent = formatNumber(paths.length);
        const { key, desc } = view.sort;
        const sorted = [...paths].sort((a, b) => {
            const va = a[key];
            const vb = b[key];
            if (va == null && vb == null) return 0;
            if (va == null) return desc ? -1 : 1;
            if (vb == null) return desc ? 1 : -1;
            if (typeof va === 'string') return desc ? vb.localeCompare(va) : va.localeCompare(vb);
            return desc ? vb - va : va - vb;
        });
        byId('prop-body').replaceChildren(...sorted.map((p) => {
            const tr = document.createElement('tr');
            const inspect = el('button', 'btn btn-secondary btn-sm prop-inspect', 'Inspect');
            inspect.type = 'button';
            inspect.dataset.start = p.start_date;
            inspect.addEventListener('click', () => openDetail(p.start_date));
            const link = (id) => {
                if (!id) return document.createTextNode('—');
                const a = el('a', 'candidate-mono candidate-setup-link', id);
                a.href = setupHrefFor(id);
                return a;
            };
            const cell = (node) => { const td = document.createElement('td'); td.append(node); return td; };
            tr.append(
                cell(inspect),
                el('td', 'candidate-mono', p.start_date),
                el('td', 'candidate-mono', p.end_date),
                cell(outcomeBadge(p.outcome, p.failure_reason)),
                el('td', 'candidate-mono', p.outcome_date || '—'),
                el('td', '', p.outcome_day == null ? '—' : String(p.outcome_day)),
                el('td', '', p.trades_taken === 0 ? '0 (zero-trade)' : String(p.trades_taken)),
                el('td', '', p.trades_skipped ? String(p.trades_skipped) : '0'),
                el('td', p.dll_lockouts ? 'prop-warn' : '', String(p.dll_lockouts ?? 0)),
                el('td', 'candidate-mono', money(p.terminal_balance)),
                el('td', `candidate-mono ${tone(p.terminal_pnl)}`, money(p.terminal_pnl, { sign: true })),
                el('td', 'candidate-mono', money(p.max_drawdown_usd)),
                el('td', 'candidate-mono', money(p.max_runup_usd)),
                el('td', 'candidate-mono', money(p.min_remaining_buffer_usd)),
                el('td', 'candidate-mono', money(p.mean_risk_usd)),
                el('td', 'candidate-mono', money(p.median_risk_usd)),
                el('td', 'candidate-mono', money(p.max_risk_usd)),
                el('td', '', p.pct_trades_at_floor == null ? '—' : pct(p.pct_trades_at_floor, 0)),
                cell(link(p.first_setup_id)),
                cell(link(p.last_setup_id)),
            );
            return tr;
        }));
        document.querySelectorAll('#prop-table th.sortable').forEach((th) => {
            const sortKey = th.dataset.sort;
            th.classList.toggle('combo-sorted', sortKey === view.sort.key);
            th.dataset.dir = sortKey === view.sort.key ? (view.sort.desc ? 'desc' : 'asc') : '';
        });
    }

    // ---- path detail ---------------------------------------------------------------------------

    function renderDetailSummary(d) {
        const box = byId('prop-detail-summary');
        box.replaceChildren();
        const lockouts = d.dll_lockout_dates?.length ? ` (${d.dll_lockout_dates.join(', ')})` : '';
        const rows = [
            ...pathSummaryRows(d),
            ['DLL lockout sessions', `${d.dll_lockouts ?? 0}${lockouts}`],
            ['Skipped: DLL lockout / zero contracts / trading policy', `${d.skipped_dll_lockout ?? 0} / ${d.skipped_zero_contracts ?? 0} / ${d.skipped_trading_policy ?? 0}`],
        ];
        statSection(box, 'Selected evaluation', rows);
    }

    async function openDetail(startDate) {
        const version = ++view.detailVersion;
        view.detailController?.abort();
        const controller = new AbortController();
        view.detailController = controller;
        const section = byId('prop-detail-panel');
        const detailState = byId('prop-detail-state');
        section.hidden = false;
        byId('prop-detail-title').textContent = `Evaluation starting ${startDate}`;
        byId('prop-detail-sub').textContent = 'Loading trade-by-trade account trajectory…';
        byId('prop-detail-body').replaceChildren();
        byId('prop-detail-curve').replaceChildren();
        byId('prop-detail-summary').replaceChildren();
        chart.select(startDate);                                  // the inspected path is the highlighted one on the chart
        renderState(detailState, 'loading', 'Loading evaluation detail…');
        section.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
        try {
            const data = await loadDetail(startDate, controller.signal);
            if (version !== view.detailVersion) return;
            clearState(detailState);
            const d = data.detail;
            byId('prop-detail-title').textContent = `Evaluation starting ${d.start_date} — ${OUTCOME_LABEL[d.outcome]}${d.failure_reason ? ` (${d.failure_reason})` : ''}`;
            const lockoutText = d.dll_lockouts ? ` · ${d.dll_lockouts} DLL lockout${d.dll_lockouts === 1 ? '' : 's'}` : '';
            byId('prop-detail-sub').textContent = `${d.trades.length} trade record${d.trades.length === 1 ? '' : 's'} · terminal ${money(d.terminal_balance)} (${money(d.terminal_pnl, { sign: true })}) · max drawdown ${money(d.max_drawdown_usd)}${lockoutText}`;
            renderDetailSummary(d);
            drawCurves(byId('prop-detail-curve'), [{ curve: d.curve, label: `${d.start_date} account balance`, color: '#38bdf8' }], data.rulebook);
            byId('prop-detail-body').replaceChildren(...d.trades.map((t) => {
                const tr = document.createElement('tr');
                const skipped = t.status.startsWith('SKIPPED');
                if (skipped) tr.className = 'prop-row-skipped';
                const a = el('a', 'candidate-mono candidate-setup-link', t.setup_id);
                a.href = setupHrefFor(t.setup_id);
                const tdLink = document.createElement('td');
                tdLink.append(a);
                // An ACTIVE account inside a daily-loss lockout is still ACTIVE; the lockout is shown beside the state.
                const state = t.status === 'SETTLED'
                    ? `${t.state_after}${t.dll_locked && t.state_after === 'ACTIVE' ? ' · DLL locked' : ''}`
                    : t.status.replaceAll('_', ' ').toLowerCase();
                tr.append(
                    el('td', '', t.trade_number == null ? '—' : String(t.trade_number)),
                    el('td', 'candidate-mono', (t.order_ts || '').replace('T', ' ').slice(0, 19)),
                    tdLink,
                    el('td', '', t.instrument),
                    el('td', 'candidate-mono', money(t.balance_before, { digits: 2 })),
                    el('td', 'candidate-mono', money(t.threshold_before, { digits: 2 })),
                    el('td', 'candidate-mono', money(t.buffer_before, { digits: 2 })),
                    el('td', 'candidate-mono', `${money(t.risk_budget_usd, { digits: 2 })}${t.at_floor ? ' (floor)' : ''}`),
                    el('td', '', t.stop_ticks == null ? '—' : String(t.stop_ticks)),
                    el('td', '', skipped ? '0' : String(t.contracts)),
                    el('td', 'candidate-mono', t.fee_usd == null ? '—' : money(t.fee_usd, { digits: 2 })),
                    el('td', `candidate-mono ${tone(t.gross_r)}`, t.gross_r == null ? '—' : `${t.gross_r > 0 ? '+' : ''}${Number(t.gross_r).toFixed(2)}R`),
                    el('td', `candidate-mono ${tone(t.net_pnl_usd)}`, t.net_pnl_usd == null ? '—' : money(t.net_pnl_usd, { sign: true, digits: 2 })),
                    el('td', 'candidate-mono', t.status === 'SETTLED' ? money(t.balance_after, { digits: 2 }) : '—'),
                    el('td', 'candidate-mono', t.status === 'SETTLED' ? money(t.buffer_after, { digits: 2 }) : '—'),
                    el('td', '', state),
                );
                return tr;
            }));
            if (!d.trades.length) {
                const tr = document.createElement('tr');
                const td = el('td', 'research-note', 'No trades fell inside this 30-day window: the evaluation expired with no activity.');
                td.colSpan = 16;
                tr.append(td);
                byId('prop-detail-body').append(tr);
            }
        } catch (error) {
            if (error.name === 'AbortError' || version !== view.detailVersion) return;
            renderState(detailState, 'error', 'Could not load evaluation detail', error.message);
        }
    }

    function wire() {
        document.querySelectorAll('#prop-table th.sortable').forEach((th) => th.addEventListener('click', () => {
            const sortKey = th.dataset.sort;
            if (view.sort.key === sortKey) view.sort.desc = !view.sort.desc;
            else { view.sort.key = sortKey; view.sort.desc = DESCENDING_FIRST.includes(sortKey); }
            if (view.data?.paths) renderTable(view.data.paths);
        }));
        byId('prop-detail-close').addEventListener('click', closeDetail);
    }

    function closeDetail() {
        view.detailController?.abort();
        byId('prop-detail-panel').hidden = true;
    }

    wire();
    return {
        /** Fill every result section from a successful, supported prop payload. */
        render(data) {
            view.data = data;
            renderCards(data);
            renderStats(data);
            renderRisk(data);
            renderDistributions(data);
            renderPathsSection(data);
            renderCompare(data);
            renderTable(data.paths || []);
        },
        closeDetail,
        abort() { view.detailController?.abort(); },
        /** Redraw the path chart (for example after its container became visible). */
        redrawPaths() { chart.redraw(); },
    };
}

