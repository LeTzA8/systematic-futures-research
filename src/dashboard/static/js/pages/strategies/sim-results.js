import { el, formatNumber } from '../candidate/shared.js';
import { money } from '../candidate/prop-render.js';

// Provenance, opportunity-layer and replay-coverage panels shown above every simulation result, so a result
// states exactly what was simulated and can be reproduced.

const byId = (id) => document.getElementById(id);

function periodText(period) {
    const resolved = `${period.resolved.start} → ${period.resolved.end}`;
    return period.mode === 'full'
        ? `Full available period · ${resolved}`
        : `Custom · ${resolved}`;
}

function rulebookText(rulebook) {
    if (!rulebook) return '—';
    const trail = rulebook.trailing_mode === 'static' ? 'static max loss' : `${rulebook.trailing_mode} trailing${rulebook.trailing_lock_threshold_usd != null ? ` (locks at ${money(rulebook.trailing_lock_threshold_usd)})` : ''}`;
    const dll = rulebook.daily_loss_limit_usd != null ? `, daily loss limit ${money(rulebook.daily_loss_limit_usd)} (session lockout, not a failure)` : '';
    return `${rulebook.display_name}: balance ${money(rulebook.starting_balance_usd)}, target ${money(rulebook.profit_target_usd)}, max loss ${money(rulebook.max_loss_usd)}, ${trail}${dll}, min days ${rulebook.minimum_trading_days}. Local research preset, not an official rulebook.`;
}

function mixText(mix) {
    const parts = Object.entries(mix.counts || {}).map(([name, count]) => `${name.replaceAll('_', ' ').toLowerCase()} ${formatNumber(count)}`);
    const flag = (label, value) => (value == null ? '' : ` · ${label} ${value}%`);
    return `${formatNumber(mix.trades)} trades: ${parts.join(', ')}${flag('ambiguous', mix.ambiguous_pct)}${flag('open at the replay boundary', mix.no_exit_pct)}`;
}

export function renderProvenance(data) {
    const p = data.simulation;
    const rows = [
        ['Setup', `${p.setup.name} · ${p.setup.deployability} · ${p.setup.opportunity_universe.display_name}`],
        ['Trading policy', p.trading_policy.label],
        ['Execution policy', `${p.execution_policy.lens_label} · fees ${p.execution_policy.fee_profile_label} · ${p.execution_policy.penalty_profile} execution penalty`],
        ...(data.exit_management ? [['Exit management', `${data.exit_management.strategy_label}: ${data.exit_management.label}. Replayed on complete one-minute bars: a stop updated from a completed bar takes effect on the next bar, stops only ratchet, and nothing is inferred inside a candle. The hard target stays.`]] : []),
        ...(data.managed_replay?.outcome_mix ? [['Replay trade outcomes', mixText(data.managed_replay.outcome_mix)]] : []),
        ['Risk policy', `${p.risk_policy.name}: ${p.risk_policy.label} (${p.risk_policy.id})`],
        ['Rulebook', p.mode === 'prop' ? rulebookText(p.rulebook) : 'Not used in Strategy mode'],
        ['Replay', `+${p.replay_policy.target_r}R · execution model ${p.replay_policy.execution_model_version} · ${p.replay_policy.resolution} bars`],
        ['Period', periodText(p.period)],
        ['Start paths', `${p.starts.mode === 'all' ? 'All eligible paths' : `Sample of ${formatNumber(p.starts.requested_count)}`} · ${formatNumber(p.starts.selected_start_count)} of ${formatNumber(p.starts.eligible_start_count)} eligible 30-day starts · ${p.starts.window}`],
        ['Simulation ID', `${p.simulation_id} (engine ${p.engine_version})`],
    ];
    byId('sim-provenance').replaceChildren(...rows.map(([label, value]) => {
        const row = el('div');
        row.append(el('dt', '', label), el('dd', '', value));
        return row;
    }));
}

function layer(label, value, sub = '') {
    const item = el('div', 'sim-layer');
    item.dataset.layer = label.toLowerCase().replaceAll(/[^a-z]+/g, '-');
    item.append(el('span', '', label), el('strong', '', value));
    if (sub) item.append(el('small', '', sub));
    return item;
}

const arrow = () => el('span', 'sim-layer-arrow', '→');

export function renderLayers(data) {
    const l = data.layers;
    const nodes = [layer('Setup matches', formatNumber(l.setup_matches), 'raw historical population')];
    nodes.push(arrow(), layer('Replay covered', formatNumber(l.replay_covered), 'have stored outcomes'));
    if (data.mode === 'strategy') {
        nodes.push(arrow(), layer('Tradeable', formatNumber(l.tradeable), 'decided outcomes'));
        nodes.push(arrow(), layer('Trades taken', formatNumber(l.after_trading_policy), l.trading_policy_skipped ? `${formatNumber(l.trading_policy_skipped)} skipped by trading policy` : 'after trading policy'));
    } else {
        nodes.push(arrow(), layer('Tradeable', formatNumber(l.tradeable), 'outcomes in the trade book'));
        const t = l.per_evaluation_totals;
        if (t) {
            nodes.push(arrow(), layer('Trade attempts', formatNumber(t.attempts), 'summed over all evaluations'));
            nodes.push(arrow(), layer('Trades taken', formatNumber(t.taken), 'summed over all evaluations'));
            nodes.push(layer('Zero-contract skips', formatNumber(t.skipped_zero_contracts), 'too little risk budget'));
            if (data.simulation.trading_policy.one_trade_per_session) {
                nodes.push(layer('Trading-policy skips', formatNumber(t.skipped_trading_policy), 'second trade in a session'));
            }
        }
    }
    byId('sim-layers').replaceChildren(...nodes);
}

export function renderCoverage(data) {
    const box = byId('sim-coverage');
    const coverage = data.replay_coverage;
    const incomplete = (coverage.layers || []).filter((layer) => layer.status !== 'complete');
    if (!incomplete.length) {
        box.hidden = true;
        box.replaceChildren();
        return;
    }
    box.replaceChildren(
        el('strong', '', 'Replay coverage is incomplete'),
        el('p', '', coverage.message || 'Some matched opportunities have no stored replay result and were not simulated.'),
    );
    const list = el('ul', 'sim-coverage-list');
    incomplete.forEach((item) => {
        const sample = item.missing_sample.length ? ` — e.g. ${item.missing_sample.slice(0, 3).join(', ')}` : '';
        list.append(el('li', '', `${item.label}: ${formatNumber(item.covered)} of ${formatNumber(item.matched)} covered, ${formatNumber(item.missing)} missing${sample}. ${item.consequence}`));
    });
    box.append(list);
    box.hidden = false;
}

/** The explicit-coverage 409: nothing could be simulated; say exactly what is missing and what not to expect. */
export function coverageErrorMessage(payload) {
    const layers = payload?.replay_coverage?.layers || [];
    const detail = layers.filter((item) => item.status !== 'complete').map((item) => `${item.label}: ${formatNumber(item.covered)} of ${formatNumber(item.matched)} covered`).join('; ');
    return detail ? `${payload.error} (${detail})` : payload.error;
}

