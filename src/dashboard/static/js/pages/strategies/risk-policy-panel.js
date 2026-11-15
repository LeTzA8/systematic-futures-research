import { fetchJson } from '../../core/api.js';
import { riskAllowedInMode } from './sim-config.js';

// Risk policy selector: choose a preset, edit a draft, save a draft as a NEW immutable preset.
//
// A saved preset is never edited in place (that would silently change what past results meant); "Edit Draft" copies
// the selected preset into editable fields, and "Save New Preset" posts those parameters as a new definition. The
// server keys presets by their parameters, so saving values that already exist selects the existing preset.

const byId = (id) => document.getElementById(id);
const DRAFT_VALUE = '__draft__';
const money = (value) => `$${Number(value).toLocaleString('en-US', { maximumFractionDigits: 2 })}`;

export function describeRisk(type, params) {
    return type === 'fixed'
        ? `Fixed ${money(params.risk_usd)} per trade`
        : `Remaining buffer / ${Number(params.divisor)}, ${money(params.floor_usd)} floor`;
}

export function createRiskPolicyPanel({ getOptions, getMode, onChange }) {
    const select = byId('sim-risk-preset');
    const typeText = byId('sim-risk-type');
    const fields = { risk_usd: byId('sim-risk-usd'), divisor: byId('sim-risk-divisor'), floor_usd: byId('sim-risk-floor') };
    const editButton = byId('sim-risk-edit');
    const discardButton = byId('sim-risk-discard');
    const saveBox = byId('sim-risk-save');
    const nameInput = byId('sim-risk-name');
    const saveButton = byId('sim-risk-save-button');
    const note = byId('sim-risk-note');
    const TYPE_LABEL = { fixed: 'Fixed Dollar', buffer_divisor: 'Remaining Buffer / Divisor + Floor' };

    const panel = { policyId: null, draft: null };

    const policies = () => getOptions().risk_policies;
    const selectedPolicy = () => policies().find((policy) => policy.id === panel.policyId) || null;

    function setNote(message = '', tone = '') {
        note.textContent = message;
        note.dataset.tone = tone;
    }

    function render() {
        const mode = getMode();
        const options = [];
        for (const policy of policies()) {
            const option = document.createElement('option');
            option.value = policy.id;
            option.textContent = policy.name;
            const allowed = riskAllowedInMode(policy.type, mode);
            option.disabled = !allowed;
            if (!allowed) option.textContent += ' (Prop Evaluation only)';
            options.push(option);
        }
        if (panel.draft) {
            const option = document.createElement('option');
            option.value = DRAFT_VALUE;
            option.textContent = 'Draft (unsaved)';
            options.push(option);
        }
        select.replaceChildren(...options);
        select.value = panel.draft ? DRAFT_VALUE : panel.policyId;

        const source = panel.draft || selectedPolicy()?.parameters;
        const type = panel.draft ? panel.draft.type : selectedPolicy()?.type;
        const params = panel.draft ? panel.draft : selectedPolicy()?.parameters || {};
        typeText.textContent = type ? `Type: ${TYPE_LABEL[type]}. ${describeRisk(type, params)}.` : '';
        document.querySelectorAll('#sim-risk-card [data-risk-field]').forEach((label) => { label.hidden = label.dataset.riskField !== type; });
        for (const [key, input] of Object.entries(fields)) {
            if (source && source[key] !== undefined) input.value = source[key];
            input.disabled = !panel.draft;
        }
        editButton.hidden = Boolean(panel.draft);
        discardButton.hidden = !panel.draft;
        saveBox.hidden = !panel.draft;
        if (panel.draft && !nameInput.value) nameInput.value = panel.draft.name || '';
    }

    function readDraftFields() {
        const d = panel.draft;
        const read = (input) => (input.value === '' ? NaN : Number(input.value));
        if (d.type === 'fixed') d.risk_usd = read(fields.risk_usd);
        else { d.divisor = read(fields.divisor); d.floor_usd = read(fields.floor_usd); }
    }

    function startDraft() {
        const policy = selectedPolicy();
        if (!policy) return;
        panel.draft = {
            type: policy.type, name: `Copy of ${policy.name}`,
            risk_usd: policy.parameters.risk_usd ?? 300,
            divisor: policy.parameters.divisor ?? 3,
            floor_usd: policy.parameters.floor_usd ?? 300,
        };
        nameInput.value = panel.draft.name;
        setNote('Editing a draft. Saved presets are immutable: save your edits as a new preset.');
        render();
        fields[panel.draft.type === 'fixed' ? 'risk_usd' : 'divisor'].focus();
        onChange();
    }

    function discardDraft() {
        panel.draft = null;
        setNote('');
        render();
        onChange();
    }

    async function saveDraft() {
        readDraftFields();
        const d = panel.draft;
        const name = nameInput.value.trim();
        if (!name) { setNote('Give the preset a name.', 'error'); nameInput.focus(); return; }
        const parameters = d.type === 'fixed' ? { risk_usd: d.risk_usd } : { divisor: d.divisor, floor_usd: d.floor_usd };
        saveButton.disabled = true;
        setNote('Saving…');
        try {
            const saved = await fetchJson('/api/risk-policies', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ name, type: d.type, parameters }),
            });
            const options = getOptions();
            const known = options.risk_policies.find((policy) => policy.id === saved.id);
            if (!known) options.risk_policies.push(saved);
            panel.policyId = saved.id;
            panel.draft = null;
            nameInput.value = '';
            setNote(saved.already_saved
                ? `These parameters already exist as “${saved.name}”; it is selected.`
                : `Saved “${saved.name}” as an immutable preset (${saved.id}).`, 'success');
            render();
            onChange();
        } catch (error) {
            setNote(error.message, 'error');
        } finally {
            saveButton.disabled = false;
        }
    }

    select.addEventListener('change', () => {
        if (select.value === DRAFT_VALUE) return;
        panel.policyId = select.value;
        panel.draft = null;
        setNote('');
        render();
        onChange();
    });
    editButton.addEventListener('click', startDraft);
    discardButton.addEventListener('click', discardDraft);
    saveButton.addEventListener('click', saveDraft);
    Object.values(fields).forEach((input) => input.addEventListener('input', () => {
        if (!panel.draft) return;
        readDraftFields();
        typeText.textContent = `Type: ${TYPE_LABEL[panel.draft.type]}. ${describeRisk(panel.draft.type, panel.draft)}.`;
        onChange();
    }));

    return {
        /** `{ policyId, draft }` of the current selection (draft is a plain object or null). */
        get value() { return { policyId: panel.policyId, draft: panel.draft ? { ...panel.draft, name: nameInput.value } : null }; },
        set(selection) {
            panel.policyId = selection.policyId;
            panel.draft = selection.draft ? { ...selection.draft } : null;
            setNote('');
            render();
        },
        /** Mode changed: policies that need an account are unavailable in Strategy mode. */
        refresh: render,
    };
}
