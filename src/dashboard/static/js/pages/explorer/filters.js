function node(tag, className = '', text = null) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== null && text !== undefined) element.textContent = text;
    return element;
}

function trimDecimal(value, minDigits = 0, maxDigits = 4) {
    const [whole, raw = ''] = Number(value).toFixed(maxDigits).split('.');
    const fraction = raw.replace(/0+$/, '').padEnd(minDigits, '0');
    return fraction ? `${whole}.${fraction}` : whole;
}

function displayValue(dimension, value) {
    if (dimension.value_type === 'number') {
        const numeric = Number(value) === 0 ? 0 : Number(value);
        if (dimension.display_format === 'percent') return `${trimDecimal(numeric * 100)}%`;
        if (dimension.display_format === 'signed_percent') {
            return `${numeric > 0 ? '+' : ''}${trimDecimal(numeric * 100, 2)}%`;
        }
        return trimDecimal(numeric);
    }
    const labels = dimension.value_labels || {};
    if (Object.prototype.hasOwnProperty.call(labels, value)) return labels[value];
    return String(value);
}

function operatorLabel(operator) {
    return ({ '<=': '≤', '>=': '≥', between: 'between' })[operator] || operator;
}

export function createFilterBuilder({ chips, panel, addButton, clearButton, onChange }) {
    let definitions = [];
    let definitionsByField = new Map();
    let filters = [];
    let featuresStatus = null;

    function label(filter) {
        const dimension = definitionsByField.get(filter.field);
        if (!dimension) return `${filter.field} ${filter.operator} ${String(filter.value)}`;
        if (dimension.value_type === 'bool') {
            const enabled = filter.value === true || String(filter.value).toLowerCase() === 'true';
            if (enabled) return dimension.label;
            const split = dimension.label.split(': ');
            return split.length > 1 ? `${split.shift()}: Not ${split.join(': ')}` : `Not ${dimension.label}`;
        }
        const suffix = dimension.unit ? ` ${dimension.unit}` : '';
        if (filter.operator === 'between' && Array.isArray(filter.value)) {
            return `${dimension.label} ${displayValue(dimension, filter.value[0])} to ${displayValue(dimension, filter.value[1])}${suffix}`;
        }
        return `${dimension.label} ${operatorLabel(filter.operator)} ${displayValue(dimension, filter.value)}${suffix}`;
    }

    function close() {
        panel.hidden = true;
        panel.replaceChildren();
        addButton.setAttribute('aria-expanded', 'false');
    }

    function emit() {
        onChange(filters.map((filter) => ({
            ...filter,
            value: Array.isArray(filter.value) ? [...filter.value] : filter.value,
        })));
    }

    function apply(field, operator, value) {
        filters = filters.filter((filter) => filter.field !== field);
        filters.push({ field, operator, value });
        close();
        renderChips();
        emit();
    }

    function remove(field) {
        filters = filters.filter((filter) => filter.field !== field);
        renderChips();
        emit();
    }

    function renderChips() {
        chips.replaceChildren();
        if (!filters.length) chips.append(node('span', 'explorer-no-filters', 'No filters - all stored setups'));
        filters.forEach((filter) => {
            const chip = node('span', 'explorer-filter-chip');
            chip.append(node('span', '', label(filter)));
            const button = node('button', '', '×');
            button.type = 'button';
            button.setAttribute('aria-label', `Remove ${label(filter)}`);
            button.addEventListener('click', () => remove(filter.field));
            chip.append(button);
            chips.append(chip);
        });
        clearButton.hidden = filters.length === 0;
    }

    function helpFor(dimension) {
        const fragments = [];
        if (dimension.description) fragments.push(dimension.description);
        if (dimension.source === 'setup_features' && featuresStatus && !featuresStatus.available) {
            fragments.push(featuresStatus.message);
        }
        if (dimension.observed && dimension.observed.non_null) {
            const observed = dimension.observed;
            fragments.push(`Observed ${displayValue(dimension, observed.min)} to ${displayValue(dimension, observed.max)}; median ${displayValue(dimension, observed.median)}.`);
        }
        return fragments.join(' ');
    }

    function renderEditor(dimension) {
        panel.replaceChildren();
        const back = node('button', 'explorer-filter-option', '← All fields');
        back.type = 'button';
        back.addEventListener('click', renderDimensions);
        panel.append(back, node('strong', '', dimension.label));
        const help = helpFor(dimension);
        if (help) panel.append(node('div', 'explorer-filter-help', help));

        if (dimension.presets?.length) {
            const presets = node('div', 'explorer-filter-values');
            dimension.presets.forEach((preset) => {
                const button = node('button', 'explorer-filter-option', preset.label);
                button.type = 'button';
                button.addEventListener('click', () => apply(dimension.field, preset.operator, preset.value));
                presets.append(button);
            });
            panel.append(presets);
        }

        if (dimension.value_type === 'bool') {
            const values = node('div', 'explorer-filter-values');
            [['Yes', true], ['No', false]].forEach(([text, value]) => {
                const button = node('button', 'explorer-filter-option', text);
                button.type = 'button';
                button.addEventListener('click', () => apply(dimension.field, '=', value));
                values.append(button);
            });
            panel.append(values);
            return;
        }

        if (dimension.allowed_values?.length) {
            const values = node('div', 'explorer-filter-values');
            dimension.allowed_values.forEach((value) => {
                const button = node('button', 'explorer-filter-option', displayValue(dimension, value));
                button.type = 'button';
                button.addEventListener('click', () => apply(dimension.field, dimension.operators[0], value));
                values.append(button);
            });
            panel.append(values);
            return;
        }

        const current = filters.find((filter) => filter.field === dimension.field);
        const editor = node('div', 'explorer-filter-editor');
        const operator = node('select', 'form-select');
        (dimension.operators || ['=']).forEach((value) => {
            const option = node('option', '', operatorLabel(value));
            option.value = value;
            operator.append(option);
        });
        if (current) operator.value = current.operator;

        const makeInput = () => {
            const input = node('input', 'form-input');
            input.type = dimension.value_type === 'date' ? 'date' : 'number';
            input.step = dimension.integer_only || dimension.value_type === 'int' ? '1' : 'any';
            return input;
        };
        const first = makeInput();
        const second = makeInput();
        const and = node('span', '', 'and');
        if (current) {
            if (Array.isArray(current.value)) [first.value, second.value] = current.value;
            else first.value = current.value;
        }
        const error = node('span', 'explorer-filter-error');
        const updateBetween = () => {
            const between = operator.value === 'between';
            second.hidden = !between;
            and.hidden = !between;
        };
        operator.addEventListener('change', updateBetween);
        updateBetween();
        const submit = node('button', 'btn btn-secondary btn-sm', 'Apply');
        submit.type = 'button';
        submit.addEventListener('click', () => {
            error.textContent = '';
            if (!first.value) { error.textContent = 'Enter a value.'; return; }
            const parse = (input) => dimension.value_type === 'date' ? input.value : Number(input.value);
            const low = parse(first);
            if (dimension.value_type !== 'date' && (!Number.isFinite(low) || ((dimension.integer_only || dimension.value_type === 'int') && !Number.isInteger(low)))) {
                error.textContent = 'Enter a valid number.'; return;
            }
            if (operator.value !== 'between') { apply(dimension.field, operator.value, low); return; }
            if (!second.value) { error.textContent = 'Enter an upper bound.'; return; }
            const high = parse(second);
            if ((dimension.value_type !== 'date' && !Number.isFinite(high)) || low > high) {
                error.textContent = 'Bounds are invalid or reversed.'; return;
            }
            apply(dimension.field, 'between', [low, high]);
        });
        editor.append(operator, first, and, second, submit, error);
        panel.append(editor);
        first.focus();
    }

    function renderDimensions() {
        panel.replaceChildren();
        const groups = new Map();
        definitions.forEach((dimension) => {
            if (!groups.has(dimension.category)) groups.set(dimension.category, []);
            groups.get(dimension.category).push(dimension);
        });
        groups.forEach((dimensions, category) => {
            panel.append(node('div', 'explorer-filter-category', category));
            const options = node('div', 'explorer-filter-values');
            dimensions.forEach((dimension) => {
                const button = node('button', 'explorer-filter-option', dimension.label);
                button.type = 'button';
                button.title = dimension.description || '';
                button.addEventListener('click', () => renderEditor(dimension));
                options.append(button);
            });
            panel.append(options);
        });
    }

    addButton.addEventListener('click', () => {
        if (!panel.hidden) { close(); return; }
        panel.hidden = false;
        addButton.setAttribute('aria-expanded', 'true');
        renderDimensions();
    });
    clearButton.addEventListener('click', () => {
        filters = [];
        close();
        renderChips();
        emit();
    });

    return {
        setDefinitions(nextDefinitions, nextFeaturesStatus = null) {
            definitions = nextDefinitions || [];
            definitionsByField = new Map(definitions.map((dimension) => [dimension.field, dimension]));
            featuresStatus = nextFeaturesStatus;
            renderChips();
        },
        setFilters(nextFilters, { notify = false } = {}) {
            filters = Array.isArray(nextFilters) ? nextFilters.map((filter) => ({
                field: filter.field,
                operator: filter.operator,
                value: Array.isArray(filter.value) ? [...filter.value] : filter.value,
            })) : [];
            close();
            renderChips();
            if (notify) emit();
        },
        getFilters() { return filters.map((filter) => ({ ...filter, value: Array.isArray(filter.value) ? [...filter.value] : filter.value })); },
        label,
    };
}
