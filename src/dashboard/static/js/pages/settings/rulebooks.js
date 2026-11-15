import { fetchJson } from '../../core/api.js';
import { createRulebookEditor } from '../../core/rulebook-editor.js';
import { CUSTOM, presetFields, rulebookFields } from '../../core/rulebook.js';
import { button, byId, el, link, money, setStatus, table } from './dom.js';

// Settings > Prop Rulebooks. Built-in templates (code presets) are never edited; saved rulebooks are immutable and identified
// by their values. "Editing" means clone -> change the draft -> save a NEW rulebook. A run always carries the full values, so
// nothing here can change what an earlier Simulate or Research run meant. Saving is optional everywhere else.

const state = { options: null, editor: null };

function provenanceText(rulebook) {
    const provenance = rulebook.provenance || {};
    if (rulebook.builtin) return 'Built-in template';
    if (provenance.kind === 'clone') return `Clone of ${provenance.source_rulebook_definition_id}`;
    return (provenance.kind || 'manual').replaceAll('_', ' ');
}

function trailingText(rulebook) {
    if (rulebook.trailing_mode === 'static') return 'Static';
    const label = state.options.trailing_modes.find((mode) => mode.id === rulebook.trailing_mode)?.label || rulebook.trailing_mode;
    return rulebook.trailing_lock_threshold_usd == null ? label : `${label} · locks at ${money(rulebook.trailing_lock_threshold_usd)}`;
}

function openEditor(values, title) {
    const panel = byId('rb-editor-panel');
    panel.hidden = false;
    byId('rb-editor-title').textContent = title;
    state.editor.set(values);
    byId('st-save-name').value = '';
    panel.querySelector('.rb-save').open = true;
    panel.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function renderTable(rulebooks) {
    const rows = rulebooks.map((rulebook) => {
        const name = el('span');
        name.append(el('strong', '', rulebook.display_name));
        name.append(el('br'));
        name.append(el('small', 'settings-muted', rulebook.builtin ? rulebook.rulebook_id : rulebook.id));
        const actions = el('div', 'settings-actions');
        actions.append(
            button('Clone', () => openEditor(
                { ...rulebookFields(rulebook), base: rulebook.rulebook_id }, `Clone of ${rulebook.display_name} (saved as a new rulebook)`,
            )),
            link('Load into Research', `/research/v2/new?rulebook=${encodeURIComponent(rulebook.rulebook_id)}`),
            link('Load into Simulate', `/simulate?mode=prop&rulebook=${encodeURIComponent(rulebook.rulebook_id)}`),
        );
        return [
            name, provenanceText(rulebook), money(rulebook.starting_balance_usd), money(rulebook.profit_target_usd),
            money(rulebook.max_loss_usd), trailingText(rulebook),
            rulebook.daily_loss_limit_usd == null ? 'Off' : `${money(rulebook.daily_loss_limit_usd)} (session lockout)`,
            rulebook.minimum_trading_days, actions,
        ];
    });
    byId('rb-table-wrap').replaceChildren(table(
        ['Rulebook', 'Kind', 'Starting balance', 'Profit target', 'Max loss / MLL', 'Trailing drawdown', 'Daily loss limit', 'Min days', ''],
        rows, { empty: 'No rulebooks.', className: 'settings-table' },
    ));
}

async function load() {
    const status = byId('rb-status');
    try {
        const data = await fetchJson('/api/prop-rulebooks');
        // The editor and this table share ONE options object, so a save shows up in both.
        state.options = { rulebooks: data.rulebooks, trailing_modes: data.trailing_modes };
        renderTable(state.options.rulebooks);
        byId('rb-notice').textContent = data.notice;
        setStatus(status, '');
        const saved = data.rulebooks.filter((rulebook) => !rulebook.builtin).length;
        byId('rb-count').textContent = `${data.rulebooks.length} rulebooks · ${saved} saved`;
        return data;
    } catch (error) {
        setStatus(status, error.message || 'Rulebooks could not be loaded.', 'error');
        return null;
    }
}

export async function initRulebooks() {
    if (!(await load())) return;
    state.editor = createRulebookEditor({
        root: byId('st-rulebook-editor'), idPrefix: 'st', getOptions: () => state.options, allowSave: true,
        onSaved: async () => { await load(); state.editor.refreshChoices(); },
    });
    byId('rb-new').addEventListener('click', () => openEditor(
        { ...presetFields(state.options, state.options.rulebooks[0].rulebook_id), base: CUSTOM }, 'New rulebook',
    ));
}
