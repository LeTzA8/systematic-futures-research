import { fetchJson } from '../../core/api.js';
import { byId, money, setStatus, table } from './dom.js';

// Settings > Execution Profiles: the fee schedules and the deterministic execution-penalty (slippage) scenarios the replay
// engine understands. Inspection only: they are selected inline in Simulate and Research, and they are code-defined.

export async function initExecutionProfiles() {
    const status = byId('exec-status');
    try {
        const [fees, penalties] = await Promise.all([fetchJson('/api/replay/fee-profiles'), fetchJson('/api/replay/slippage-profiles')]);
        byId('exec-fees-wrap').replaceChildren(table(
            ['Fee profile', 'Description', 'All-in per contract per side', 'Basis'],
            fees.profiles.map((p) => [p.name, p.description, money(p.default_total_per_side), p.is_provisional ? 'Provisional research assumption' : 'Verified schedule']),
            { empty: 'No fee profiles.', className: 'settings-table' },
        ));
        byId('exec-penalties-wrap').replaceChildren(table(
            ['Execution penalty', 'Entry (ticks)', 'Stop (ticks)', 'Target (ticks)', 'Forced exit (ticks)', 'Basis', 'Description'],
            penalties.profiles.map((p) => [
                p.label || p.name, p.entry_slippage_ticks, p.stop_slippage_ticks, p.target_slippage_ticks, p.forced_exit_slippage_ticks,
                p.is_sensitivity_scenario ? 'Sensitivity scenario' : 'Reference', p.description,
            ]),
            { empty: 'No execution penalty profiles.', className: 'settings-table' },
        ));
        setStatus(status, '');
    } catch (error) {
        setStatus(status, error.message || 'Execution profiles could not be loaded.', 'error');
    }
}
