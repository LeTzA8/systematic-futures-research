// The deployment-search form: exit management, account rules, the base account rulebook and the fixed execution environment.
//
// ONE implementation shared by New Automation and by the Research → Automation pipeline planner, so a pipeline configures its
// Automation stage with exactly the controls (and the same request shape) Automation itself uses. The markup is the Jinja partial
// automation/_deployment_fields.html. The server stays the authority on counts and validity; this module only collects values.

export const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
export const fmtR = (v) => `${Number(v)}R`;
export const fmtUsd = (v) => `$${Number(v).toLocaleString()}`;
export const fmtFraction = (v) => `${Number((Number(v) * 100).toFixed(4))}% MLL`;
export const fmtDays = (v) => `${v} ${Number(v) === 1 ? 'day' : 'days'}`;

/**
 * @param {{ byId: (id: string) => HTMLElement, onChange: () => void }} deps  `onChange` is called after every edit.
 */
export function createDeploymentForm({ byId, onChange }) {
    let options = null;

    // -- Value picker: suggested values as checkboxes plus custom values ---------------------------------------------------

    function renderPicker(container, { values, checked, format, allowOff = false, integer = false, allowZero = false }) {
        container.dataset.integer = integer ? '1' : '';
        container.dataset.allowZero = allowZero ? '1' : '';
        const checkedSet = new Set((checked ?? values).map(String));
        const items = [];
        if (allowOff) items.push(`<label><input type='checkbox' value='off' ${checkedSet.has('off') ? 'checked' : ''}> Off</label>`);
        values.forEach((v) => items.push(`<label><input type='checkbox' value='${esc(v)}' ${checkedSet.has(String(v)) ? 'checked' : ''}> ${esc(format(v))}</label>`));
        container.innerHTML = `
            <div class='checkbox-row'>${items.join('')}</div>
            <div class='chip-add'>
                <input type='number' class='form-control form-control-sm' step='any' placeholder='Custom value' aria-label='Custom value'>
                <button type='button' class='btn btn-secondary btn-sm'>Add</button>
            </div>`;
        container._format = format;
        const input = container.querySelector('.chip-add input');
        const add = () => {
            const raw = input.value.trim();
            if (raw === '') return;
            const value = Number(raw);
            const bad = !Number.isFinite(value) || (allowZero ? value < 0 : value <= 0) || (integer && !Number.isInteger(value));
            if (bad) {
                input.setCustomValidity('Enter a valid value');
                input.reportValidity?.();
                input.setCustomValidity('');
                return;
            }
            const existing = Array.from(container.querySelectorAll('input[type=checkbox]')).find((box) => box.value !== 'off' && Number(box.value) === value);
            if (existing) existing.checked = true;
            else {
                const label = document.createElement('label');
                label.innerHTML = `<input type='checkbox' value='${esc(value)}' checked> ${esc(format(value))}`;
                container.querySelector('.checkbox-row').append(label);
            }
            input.value = '';
            onChange();
        };
        container.querySelector('.chip-add button').addEventListener('click', add);
        input.addEventListener('keydown', (event) => {
            if (event.key === 'Enter') {
                event.preventDefault();
                add();
            }
        });
    }

    function pickerValues(container) {
        return Array.from(container.querySelectorAll('input[type=checkbox]:checked')).map((box) => (box.value === 'off' ? null : Number(box.value)));
    }

    // -- Exit management ---------------------------------------------------------------------------------------------------

    function renderStrategies() {
        const root = byId('auto-strategies');
        root.replaceChildren();
        options.strategies.forEach((strategy) => {
            const card = document.createElement('article');
            card.className = 'auto-strategy';
            card.dataset.strategy = strategy.id;
            const params = strategy.params.map((p) => `
                <div class='auto-param' data-param-wrap='${esc(p.name)}'>
                    <h4>${esc(p.label)}</h4>
                    <div class='value-picker' data-strategy-param='${esc(p.name)}'></div>
                </div>`).join('');
            const modes = strategy.id === 'be_then_trail' ? `
                <div class='auto-param' data-param-wrap='trail_modes'>
                    <h4>Trail type</h4>
                    <div class='checkbox-row' data-strategy-param='trail_modes'>
                        ${options.trail_modes.map((m) => `<label><input type='checkbox' value='${esc(m.id)}' checked> ${esc(m.label)}</label>`).join('')}
                    </div>
                </div>` : '';
            card.innerHTML = `
                <label class='auto-strategy-head'>
                    <input type='checkbox' class='auto-strategy-toggle' ${strategy.default_selected ? 'checked' : ''} aria-label='${esc(strategy.label)}'>
                    <span><strong>${esc(strategy.label)}</strong><small>${esc(strategy.description)}</small></span>
                </label>
                <div class='auto-strategy-params' ${strategy.default_selected ? '' : 'hidden'}>${params}${modes}</div>`;
            root.append(card);
            strategy.params.forEach((p) => {
                renderPicker(card.querySelector(`[data-strategy-param='${p.name}']`), {
                    values: p.defaults, checked: p.defaults, format: fmtR, integer: false, allowZero: p.name === 'lock_rs',
                });
            });
        });
        syncTrailDistance();
    }

    function strategyCard(id) {
        return document.querySelector(`.auto-strategy[data-strategy='${id}']`);
    }

    function syncTrailDistance() {
        const card = strategyCard('be_then_trail');
        if (!card) return;
        const rDistance = card.querySelector("[data-strategy-param='trail_modes'] input[value='r_distance']").checked;
        const wrap = card.querySelector("[data-param-wrap='trail_distance_rs']");
        if (wrap) wrap.hidden = !rDistance;
    }

    function exitSpace() {
        const strategies = {};
        document.querySelectorAll('.auto-strategy').forEach((card) => {
            if (!card.querySelector('.auto-strategy-toggle').checked) return;
            // BE -> Trail only has a trail distance when its R-distance mode is selected.
            const wantsDistance = card.dataset.strategy !== 'be_then_trail'
                || Boolean(card.querySelector("[data-strategy-param='trail_modes'] input[value='r_distance']:checked"));
            const params = {};
            card.querySelectorAll('[data-strategy-param]').forEach((node) => {
                const name = node.dataset.strategyParam;
                if (name === 'trail_modes') params.trail_modes = Array.from(node.querySelectorAll('input:checked')).map((box) => box.value);
                else if (name !== 'trail_distance_rs' || wantsDistance) params[name] = pickerValues(node);
            });
            strategies[card.dataset.strategy] = params;
        });
        return { target_rs: pickerValues(byId('auto-target-rs')), strategies };
    }

    function accountSpace() {
        const onetrade = Array.from(byId('auto-onetrade').querySelectorAll('input:checked')).map((box) => box.value === 'on');
        return {
            dlls_usd: pickerValues(byId('auto-dll-usd')),
            dll_fractions_of_mll: pickerValues(byId('auto-dll-fractions')),
            one_trade_per_session: onetrade,
            min_trading_days: pickerValues(byId('auto-min-days')),
        };
    }

    function baseRulebook() {
        const lock = byId('auto-base-traillock').value.trim();
        return {
            starting_balance_usd: Number(byId('auto-base-balance').value),
            profit_target_usd: Number(byId('auto-base-target').value),
            max_loss_usd: Number(byId('auto-base-maxloss').value),
            trailing_mode: byId('auto-base-trailing').value,
            trailing_lock_threshold_usd: !lock || lock.toLowerCase() === 'none' ? null : Number(lock),
        };
    }

    function execution() {
        return { fee_profile: byId('auto-fee-profile').value, penalty_profile: byId('auto-penalty-profile').value, resolution: '1m' };
    }

    /** Everything the deployment search is made of (no candidates, no periods): the request body's deployment part. */
    function deployment() {
        return { exit_space: exitSpace(), account_space: accountSpace(), base_rulebook: baseRulebook(), execution: execution() };
    }

    function populateSelect(select, items, placeholder) {
        select.replaceChildren();
        if (placeholder != null) select.append(new Option(placeholder, ''));
        items.forEach(([value, label]) => select.append(new Option(label, value)));
    }

    /** Fills the controls from `/api/automation/options` (the same options the Automation planner loads). */
    function init(loaded) {
        options = loaded;
        populateSelect(byId('auto-fee-profile'), options.execution.fee_profiles.map((p) => [p.name, p.name.replaceAll('_', ' ')]), null);
        populateSelect(byId('auto-penalty-profile'), options.execution.penalty_profiles.map((p) => [p.name, p.label]), null);
        byId('auto-fee-profile').value = options.execution.default_fee_profile;
        byId('auto-penalty-profile').value = options.execution.default_penalty_profile;

        renderPicker(byId('auto-target-rs'), { values: options.defaults.target_rs, checked: [1.0, 1.5, 2.0, 3.0], format: fmtR });
        renderPicker(byId('auto-dll-usd'), { values: options.defaults.dlls_usd, checked: ['off'], format: fmtUsd, allowOff: true });
        renderPicker(byId('auto-dll-fractions'), { values: options.defaults.dll_fractions_of_mll, checked: [], format: fmtFraction });
        renderPicker(byId('auto-min-days'), { values: options.defaults.min_trading_days, checked: [0], format: fmtDays, integer: true, allowZero: true });
        renderStrategies();

        byId('auto-strategies').addEventListener('change', (event) => {
            const card = event.target.closest('.auto-strategy');
            if (event.target.classList.contains('auto-strategy-toggle')) card.querySelector('.auto-strategy-params').hidden = !event.target.checked;
            syncTrailDistance();
            onChange();
        });
        for (const id of ['auto-target-rs', 'auto-dll-usd', 'auto-dll-fractions', 'auto-onetrade', 'auto-min-days']) byId(id).addEventListener('change', onChange);
        for (const id of ['auto-base-balance', 'auto-base-target', 'auto-base-maxloss', 'auto-base-trailing', 'auto-base-traillock', 'auto-fee-profile', 'auto-penalty-profile']) {
            byId(id).addEventListener('change', onChange);
        }
    }

    return { init, deployment, exitSpace, accountSpace, baseRulebook, execution, populateSelect };
}
