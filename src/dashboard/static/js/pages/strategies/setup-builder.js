// Setup builder: name, description and a conjunction of point-in-time conditions.
//
// Used by both "Create setup" (empty) and "Clone setup" (prefilled draft). Every selectable feature, operator,
// allowed value, unit and deployability comes from the Feature Catalog (/api/features); nothing about risk size
// or setup sequence is hard-coded here. The server revalidates and is authoritative for deployability and
// identity; this module only helps compose a valid draft.

const DEPLOYABILITY_RANK = { MANUAL: 0, ASSISTED: 1, AUTOMATED: 2 };
const ORIGIN_PREFIX = 'origin.';

function node(tag, className = '', text = null, attrs = {}) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null && text !== undefined) item.textContent = text;
    for (const [key, value] of Object.entries(attrs)) item.setAttribute(key, value);
    return item;
}

function option(value, label) {
    const item = document.createElement('option');
    item.value = value;
    item.textContent = label;
    return item;
}

export function describeValue(feature, operator, value) {
    const unit = feature?.unit && !['ordinal'].includes(feature.unit) ? ` ${feature.unit}` : '';
    if (operator === 'between' && Array.isArray(value)) return `${value[0]} – ${value[1]}${unit}`;
    return `${typeof value === 'string' ? value : JSON.stringify(value)}${unit}`;
}

export function deployabilityOf(conditions, byId) {
    let level = null;
    for (const condition of conditions) {
        const feature = byId.get(condition.feature_id);
        if (!feature) continue;
        if (level === null || DEPLOYABILITY_RANK[feature.deployability] > DEPLOYABILITY_RANK[level]) level = feature.deployability;
    }
    return level;
}

/**
 * @param {HTMLElement} container  element the builder renders into
 * @param {object} options
 * @param {object[]} options.catalog  every feature from /api/features
 * @param {{feature_id: string, operator: string, value: any}[]} [options.conditions]  initial conjunction
 * @param {string} [options.name] @param {string} [options.description]
 * @param {string} options.submitLabel
 * @param {(draft: {name: string, description: string, predicates: object[]}) => Promise<void>} options.onSubmit
 * @param {() => void} [options.onCancel]
 */
export function createSetupBuilder(container, { catalog, conditions = [], name = '', description = '', submitLabel, onSubmit, onCancel }) {
    const byId = new Map(catalog.map((feature) => [feature.id, feature]));
    // Only valid point-in-time, searchable features are selectable. Origin gates arriving with a clone stay visible
    // as locked conditions: they are always true inside canonical_setups_v1.
    const selectable = catalog.filter((feature) => feature.point_in_time && feature.searchable);
    const state = { conditions: conditions.map((c) => ({ ...c })) };

    container.replaceChildren();
    const form = node('form', 'sb-form');
    form.noValidate = true;

    const nameInput = node('input', 'form-input', null, { type: 'text', maxlength: '160', required: '', 'aria-label': 'Setup name', placeholder: 'e.g. ES buys' });
    nameInput.value = name;
    const descriptionInput = node('input', 'form-input', null, { type: 'text', maxlength: '500', 'aria-label': 'Description', placeholder: 'Optional intent and provenance note' });
    descriptionInput.value = description;
    const identity = node('div', 'research-form-grid');
    const nameLabel = node('label', '', 'Setup name');
    nameLabel.append(nameInput);
    const descriptionLabel = node('label', '', 'Description');
    descriptionLabel.append(descriptionInput);
    identity.append(nameLabel, descriptionLabel);

    // ---- condition editor ----
    const featureSelect = node('select', 'form-select', null, { 'aria-label': 'Feature' });
    const categories = [...new Set(selectable.map((feature) => feature.category))];
    for (const category of categories) {
        const group = node('optgroup', '', null, { label: category });
        selectable.filter((feature) => feature.category === category).forEach((feature) => group.append(option(feature.id, feature.label)));
        featureSelect.append(group);
    }
    const operatorSelect = node('select', 'form-select', null, { 'aria-label': 'Operator' });
    const valueBox = node('span', 'sb-value');
    const addButton = node('button', 'btn btn-secondary', 'Add condition', { type: 'button' });
    const editor = node('div', 'research-structured sb-editor');
    const featureLabel = node('label', 'research-condition-field', 'Feature');
    featureLabel.append(featureSelect);
    const operatorLabel = node('label', '', 'Operator');
    operatorLabel.append(operatorSelect);
    const valueLabel = node('label', '', 'Value');
    valueLabel.append(valueBox);
    editor.append(featureLabel, operatorLabel, valueLabel, addButton);

    const help = node('dl', 'sb-help');
    const chips = node('div', 'research-chips sb-chips', null, { 'aria-live': 'polite' });
    const summary = node('p', 'research-note sb-summary');
    const actions = node('div', 'research-actions');
    const submit = node('button', 'btn btn-primary', submitLabel, { type: 'submit' });
    const status = node('span', 'sb-status', '', { role: 'status' });
    actions.append(submit);
    if (onCancel) {
        const cancel = node('button', 'btn btn-secondary', 'Cancel', { type: 'button' });
        cancel.addEventListener('click', onCancel);
        actions.append(cancel);
    }
    actions.append(status);
    form.append(identity, editor, help, chips, summary, actions);
    container.append(form);

    let valueInputs = [];

    function selected() {
        return byId.get(featureSelect.value);
    }

    function renderValueInputs() {
        const feature = selected();
        valueBox.replaceChildren();
        valueInputs = [];
        if (!feature) return;
        const between = operatorSelect.value === 'between';
        const make = (placeholder) => {
            let input;
            if (!between && (feature.allowed_values || feature.data_type === 'bool')) {
                input = node('select', 'form-select', null, { 'aria-label': 'Value' });
                const values = feature.allowed_values || [true, false];
                values.forEach((value) => input.append(option(String(value), String(value))));
            } else {
                const numeric = feature.data_type === 'int' || feature.data_type === 'number';
                input = node('input', 'form-input', null, {
                    type: numeric ? 'number' : 'text', 'aria-label': between ? placeholder : 'Value', placeholder,
                    step: feature.data_type === 'int' ? '1' : 'any',
                });
            }
            valueInputs.push(input);
            valueBox.append(input);
        };
        if (between) { make('min'); make('max'); }
        else make(feature.value_hint || feature.unit || 'Value');
    }

    function readValue(feature) {
        const raw = valueInputs.map((input) => input.value.trim());
        if (raw.some((text) => !text)) throw new Error('Enter a value for the condition.');
        const convert = (text) => {
            if (feature.data_type === 'bool') return text.toLowerCase() === 'true';
            if (feature.data_type === 'int' || feature.data_type === 'number') {
                const value = Number(text);
                if (!Number.isFinite(value)) throw new Error('Enter a finite numeric value.');
                return value;
            }
            if (feature.allowed_values && feature.allowed_values.every((v) => typeof v === 'number')) return Number(text);
            return text;
        };
        const values = raw.map(convert);
        if (operatorSelect.value === 'between') {
            if (values[0] > values[1]) throw new Error('The lower bound must not exceed the upper bound.');
            return values;
        }
        return values[0];
    }

    function renderHelp() {
        const feature = selected();
        help.replaceChildren();
        if (!feature) return;
        operatorSelect.replaceChildren(...feature.allowed_operators.map((operator) => option(operator, operator)));
        const rows = [
            ['Label', feature.label], ['Category', feature.category], ['Definition', feature.description],
            ['Known at', feature.known_at], ['Unit', feature.unit || '—'], ['Deployability', feature.deployability],
            ['Allowed values', feature.allowed_values ? feature.allowed_values.join(', ') : '—'],
        ];
        rows.forEach(([label, value]) => {
            const row = node('div', 'sb-help-row');
            row.append(node('dt', '', label), node('dd', label === 'Deployability' ? `sb-deploy sb-deploy-${value.toLowerCase()}` : '', value));
            help.append(row);
        });
        renderValueInputs();
    }

    function renderChips() {
        chips.replaceChildren(...state.conditions.map((condition, index) => {
            const feature = byId.get(condition.feature_id);
            const locked = condition.feature_id.startsWith(ORIGIN_PREFIX);
            const chip = node('span', 'research-chip', null, locked ? { title: 'Origin gate: true for every opportunity in canonical_setups_v1' } : {});
            const label = node(locked ? 'span' : 'button', locked ? '' : 'sb-chip-edit',
                `${feature?.label || condition.feature_id} ${condition.operator} ${describeValue(feature, condition.operator, condition.value)}`,
                locked ? {} : { type: 'button', title: 'Edit this condition' });
            if (!locked) {
                label.addEventListener('click', () => {
                    state.conditions.splice(index, 1);
                    featureSelect.value = condition.feature_id;
                    renderHelp();
                    operatorSelect.value = condition.operator;
                    renderValueInputs();
                    const values = Array.isArray(condition.value) ? condition.value : [condition.value];
                    valueInputs.forEach((input, i) => { input.value = String(values[i]); });
                    renderChips();
                });
            }
            chip.append(label, node('small', '', locked ? 'origin gate' : (feature?.deployability || '')));
            if (!locked) {
                const remove = node('button', '', '×', { type: 'button', 'aria-label': `Remove ${feature?.label || condition.feature_id}` });
                remove.addEventListener('click', () => { state.conditions.splice(index, 1); renderChips(); });
                chip.append(remove);
            }
            return chip;
        }));
        const level = deployabilityOf(state.conditions, byId);
        summary.textContent = state.conditions.length
            ? `${state.conditions.length} condition${state.conditions.length === 1 ? '' : 's'} · deployability ${level} (the most demanding condition). Conditions are combined with AND.`
            : 'No conditions yet. A setup needs at least one point-in-time condition.';
    }

    function setStatus(message, tone = '') {
        status.textContent = message;
        status.dataset.tone = tone;
    }

    addButton.addEventListener('click', () => {
        try {
            const feature = selected();
            const condition = { feature_id: feature.id, operator: operatorSelect.value, value: readValue(feature) };
            if (state.conditions.some((item) => item.feature_id === condition.feature_id)) {
                throw new Error('Only one condition per feature is allowed. Remove the existing one first.');
            }
            state.conditions.push(condition);
            renderChips();
            renderValueInputs();
            setStatus('');
        } catch (error) {
            setStatus(error.message, 'error');
        }
    });
    featureSelect.addEventListener('change', renderHelp);
    operatorSelect.addEventListener('change', renderValueInputs);
    form.addEventListener('submit', async (event) => {
        event.preventDefault();
        if (!nameInput.value.trim()) { setStatus('A setup name is required.', 'error'); return; }
        if (!state.conditions.length) { setStatus('Add at least one condition.', 'error'); return; }
        submit.disabled = true;
        setStatus('Saving…', 'loading');
        try {
            await onSubmit({ name: nameInput.value.trim(), description: descriptionInput.value.trim(), predicates: state.conditions.map((c) => ({ ...c })) });
        } catch (error) {
            setStatus(error.message, 'error');
        } finally {
            submit.disabled = false;
        }
    });

    renderHelp();
    renderChips();
    return {
        focus: () => nameInput.focus(),
        conditions: () => state.conditions.map((c) => ({ ...c })),
        setStatus,
    };
}
