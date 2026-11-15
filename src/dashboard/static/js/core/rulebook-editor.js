import { fetchJson } from './api.js';
import {
    CUSTOM, describeRulebookValues, findRulebook, isModified, parseNumber, presetFields, rulebookFields, rulebookLabel,
    rulebookPayload, validateRulebook,
} from './rulebook.js';

// The Prop rulebook editor: ONE component used by Simulate and by Research (New Research). It edits the PropRuleBook
// fields exactly (see core/rulebook.js); picking a template fills the fields, any field can then be edited inline, and the
// run always freezes the exact current values. "Save as reusable rulebook" is optional: an inline rulebook is complete
// on its own, and a saved ID is only a convenience (the API hands back an immutable, semantically identified definition).

function node(tag, className = '', text = null) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null) item.textContent = text;
    return item;
}

function option(value, label) {
    const item = document.createElement('option');
    item.value = String(value);
    item.textContent = label;
    return item;
}

/**
 * @param {object} config
 * @param {HTMLElement} config.root         container the editor renders into
 * @param {string} config.idPrefix          control ids are `${idPrefix}-rulebook`, `-balance`, `-profit-target`, `-max-loss`,
 *                                          `-min-days`, `-trailing`, `-trail-lock`, `-dll-enabled`, `-dll`
 * @param {() => {rulebooks: object[], trailing_modes: object[]}} config.getOptions
 * @param {(values: object) => void} [config.onChange]   called after every USER edit (never on programmatic set)
 * @param {boolean} [config.allowSave]      offer "Save as reusable rulebook"
 * @param {(saved: object) => void} [config.onSaved]     called with the saved definition after a successful save
 */
export function createRulebookEditor({ root, idPrefix, getOptions, onChange = () => {}, allowSave = true, onSaved = () => {} }) {
    const id = (name) => `${idPrefix}-${name}`;
    const field = (labelText, control, hint = null) => {
        const label = node('label');
        label.append(document.createTextNode(labelText), control);
        if (hint) label.append(node('small', 'rb-hint', hint));
        return label;
    };
    const numberInput = (name, { min, step, placeholder = '' }) => {
        const input = node('input', 'form-input');
        Object.assign(input, { id: id(name), type: 'number', min, step, placeholder });
        return input;
    };

    const preset = node('select', 'form-select form-select-sm');
    preset.id = id('rulebook');
    const balance = numberInput('balance', { min: 1, step: 1000 });
    const target = numberInput('profit-target', { min: 1, step: 100 });
    const maxLoss = numberInput('max-loss', { min: 1, step: 100 });
    const minDays = numberInput('min-days', { min: 0, step: 1 });
    const trailing = node('select', 'form-select form-select-sm');
    trailing.id = id('trailing');
    const trailLock = numberInput('trail-lock', { min: 0, step: 100, placeholder: 'None' });
    const dllOn = node('input');
    Object.assign(dllOn, { id: id('dll-enabled'), type: 'checkbox' });
    const dll = numberInput('dll', { min: 1, step: 100, placeholder: 'Off' });
    dll.setAttribute('aria-label', 'Daily loss limit ($)');

    const name = node('span', 'rb-name');
    const modified = node('span', 'rb-modified', '· Modified');
    modified.hidden = true;
    const reset = node('button', 'btn btn-secondary btn-sm rb-reset', 'Reset to preset');
    reset.type = 'button';
    reset.hidden = true;
    const status = node('p', 'rb-status');
    status.append(name, modified, reset);
    const summary = node('p', 'rb-help rb-summary');
    const problem = node('p', 'rb-problem');
    problem.setAttribute('role', 'alert');
    problem.hidden = true;

    const dllLabel = node('label', 'rb-check');
    dllLabel.title = 'Reaching the limit locks trading for the rest of that session. It does not fail the evaluation; the next session continues.';
    dllLabel.append(dllOn, node('span', '', 'Daily loss limit (session lockout)'), dll);

    const fields = node('div', 'rb-fields');
    fields.append(
        field('Starting balance ($)', balance), field('Profit target ($)', target),
        field('Max loss / MLL ($)', maxLoss), field('Min trading days', minDays),
        field('Trailing drawdown', trailing), field('Trail lock level ($)', trailLock, 'Blank = none'),
    );

    const saveBox = node('details', 'rb-save');
    const saveName = node('input', 'form-input');
    Object.assign(saveName, { id: id('save-name'), type: 'text', maxLength: 120, placeholder: 'e.g. 50K · $2,500 MLL · DLL $1,000' });
    saveName.setAttribute('aria-label', 'Rulebook name');
    const saveButton = node('button', 'btn btn-secondary btn-sm', 'Save new rulebook');
    saveButton.type = 'button';
    saveButton.id = id('save');
    const saveNote = node('p', 'rb-help rb-save-note');
    saveNote.setAttribute('role', 'status');
    saveBox.append(
        node('summary', '', 'Save as reusable rulebook'),
        field('Rulebook name', saveName), saveButton, saveNote,
        node('p', 'rb-help', 'Optional. A saved rulebook is immutable and identified by its values; running does not require saving, and a run always keeps the exact values you see here.'),
    );

    const wrapper = node('div', 'rb-editor');
    wrapper.append(
        field('Rulebook', preset), status, fields, dllLabel, summary, problem,
        node('p', 'rb-help', 'Rulebooks are local research presets, not official provider rules. The daily loss limit only locks the rest of that session; MLL is the only rule that fails an account.'),
    );
    if (allowSave) wrapper.append(saveBox);
    root.replaceChildren(wrapper);

    let state = presetFields(getOptions(), getOptions().rulebooks[0].rulebook_id);

    function renderChoices() {
        const options = getOptions();
        const builtin = options.rulebooks.filter((rulebook) => rulebook.builtin === true);
        const saved = options.rulebooks.filter((rulebook) => !builtin.includes(rulebook));
        const group = (label, items) => {
            if (!items.length) return null;
            const element = node('optgroup');
            element.label = label;
            element.append(...items.map((rulebook) => option(rulebook.rulebook_id, rulebook.display_name)));
            return element;
        };
        preset.replaceChildren(...[group('Built-in templates', builtin), group('Saved rulebooks', saved)].filter(Boolean), option(CUSTOM, 'Custom rulebook (no template)'));
        trailing.replaceChildren(...options.trailing_modes.map((mode) => option(mode.id, mode.label)));
    }

    function writeControls() {
        preset.value = [...preset.options].some((item) => item.value === state.base) ? state.base : CUSTOM;
        balance.value = state.balance;
        target.value = state.target;
        maxLoss.value = state.maxLoss;
        minDays.value = state.minDays;
        trailing.value = state.trailing;
        trailLock.value = state.trailLock;
        dllOn.checked = state.dllOn;
        dll.disabled = !state.dllOn;
        dll.value = state.dllOn ? state.dll : '';
        refresh();
    }

    function readControls() {
        state = {
            base: state.base,
            balance: parseNumber(balance.value),
            target: parseNumber(target.value),
            maxLoss: parseNumber(maxLoss.value),
            minDays: minDays.value === '' ? 0 : parseNumber(minDays.value),
            trailing: trailing.value,
            trailLock: trailLock.value === '' ? '' : parseNumber(trailLock.value),
            dllOn: dllOn.checked,
            dll: dllOn.checked ? parseNumber(dll.value) : '',
        };
    }

    function refresh() {
        const options = getOptions();
        const changed = isModified(state, options);
        name.textContent = rulebookLabel(state, options).replace(' · Modified', '');
        modified.hidden = !changed;
        reset.hidden = !changed;
        dll.disabled = !dllOn.checked;
        summary.textContent = describeRulebookValues(state, name.textContent);
        const message = validateRulebook(state);
        problem.hidden = !message;
        problem.textContent = message || '';
        saveButton.disabled = Boolean(message);
    }

    function userChanged() {
        readControls();
        refresh();
        onChange({ ...state });
    }

    [balance, target, maxLoss, minDays, trailLock, dll].forEach((input) => {
        input.addEventListener('input', userChanged);
        input.addEventListener('change', userChanged);
    });
    trailing.addEventListener('change', userChanged);
    dllOn.addEventListener('change', () => {
        dll.disabled = !dllOn.checked;
        if (dllOn.checked && !(Number(dll.value) > 0)) dll.value = '1000';
        if (!dllOn.checked) dll.value = '';                       // off means no limit, never a stale amount
        userChanged();
    });
    preset.addEventListener('change', () => {
        if (preset.value === CUSTOM) {
            state = { ...state, base: CUSTOM };
        } else {
            state = presetFields(getOptions(), preset.value);
        }
        writeControls();
        onChange({ ...state });
    });
    reset.addEventListener('click', () => {
        state = presetFields(getOptions(), state.base);
        writeControls();
        onChange({ ...state });
    });

    async function save() {
        readControls();
        const message = validateRulebook(state);
        if (message) { saveNote.dataset.tone = 'error'; saveNote.textContent = message; return; }
        const title = saveName.value.trim();
        if (!title) { saveNote.dataset.tone = 'error'; saveNote.textContent = 'Name the rulebook before saving it.'; return; }
        const body = rulebookPayload(state, getOptions());
        saveNote.dataset.tone = '';
        saveNote.textContent = 'Saving…';
        try {
            const saved = await fetchJson('/api/prop-rulebooks', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    name: title,
                    starting_balance_usd: body.starting_balance_usd, profit_target_usd: body.profit_target_usd, max_loss_usd: body.max_loss_usd,
                    trailing_mode: body.trailing_mode, trailing_lock_threshold_usd: body.trailing_lock_threshold_usd,
                    daily_loss_limit_usd: body.daily_loss_limit_usd, minimum_trading_days: body.minimum_trading_days,
                    provenance: state.base === CUSTOM ? { kind: 'manual' } : { kind: 'clone', source_rulebook_definition_id: findRulebook(getOptions(), state.base)?.id },
                }),
            });
            const options = getOptions();
            if (!findRulebook(options, saved.rulebook_id)) options.rulebooks.push(saved);
            state = presetFields(options, saved.rulebook_id);
            renderChoices();
            writeControls();
            saveNote.dataset.tone = 'success';
            saveNote.textContent = saved.already_saved ? `These values were already saved as “${saved.name}”.` : `Saved as “${saved.name}” (${saved.id}).`;
            saveName.value = '';
            onChange({ ...state });
            onSaved(saved);
        } catch (error) {
            saveNote.dataset.tone = 'error';
            saveNote.textContent = error.message;
        }
    }
    saveButton.addEventListener('click', save);

    renderChoices();
    writeControls();

    return {
        element: wrapper,
        /** Current values (the PropRuleBook form shape of core/rulebook.js). */
        get value() { return { ...state }; },
        /** Programmatically show values (no onChange). */
        set(values) { state = { ...values }; renderChoices(); writeControls(); },
        /** Re-read the template/saved list after it changed elsewhere. */
        refreshChoices() { renderChoices(); writeControls(); },
        validate: () => validateRulebook(state),
        payload: () => rulebookPayload(state, getOptions()),
        fromObject: (rulebook) => rulebookFields(rulebook),
    };
}
