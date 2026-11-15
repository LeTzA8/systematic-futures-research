import { fetchJson } from '../../core/api.js';
import { button, byId, el, link, money, setStatus, table } from './dom.js';

// Settings > Risk Policies. Saved policies are immutable and keyed by their parameters (name-free). Their maths is the
// simulator's own (fixed dollar, or remaining-buffer / divisor with a floor): this page lists, inspects, clones and saves;
// it does not define how risk is sized. Simulate and Research still choose risk inline; nothing here is a required detour.

const PARAMETER_LABELS = { risk_usd: 'Risk amount ($)', divisor: 'Divisor', floor_usd: 'Minimum risk ($)' };
const state = { data: null };

function parametersText(policy) {
    if (policy.type === 'fixed') return `${money(policy.parameters.risk_usd)} per trade`;
    return `max(buffer ÷ ${policy.parameters.divisor}, ${money(policy.parameters.floor_usd)})`;
}

function renderParameterFields(typeId, values = {}) {
    const spec = state.data.types.find((type) => type.id === typeId);
    const box = byId('risk-parameters');
    box.replaceChildren(...spec.parameters.map((name) => {
        const label = el('label');
        label.append(document.createTextNode(PARAMETER_LABELS[name] || name));
        const input = el('input', 'form-input');
        Object.assign(input, { type: 'number', min: 0, step: name === 'divisor' ? 0.5 : 50, id: `risk-param-${name}` });
        if (values[name] !== undefined) input.value = values[name];
        label.append(input);
        return label;
    }));
    byId('risk-type-help').textContent = spec.description;
}

function openForm(policy = null) {
    const panel = byId('risk-form-panel');
    panel.hidden = false;
    const type = policy ? policy.type : state.data.types[0].id;
    byId('risk-type').value = type;
    byId('risk-name').value = policy ? `Copy of ${policy.name}` : '';
    byId('risk-form-title').textContent = policy ? `Clone of ${policy.name} (saved as a new policy)` : 'New risk policy';
    renderParameterFields(type, policy ? policy.parameters : {});
    setStatus(byId('risk-save-note'), '');
    panel.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

function renderTable(policies) {
    const rows = policies.map((policy) => {
        const name = el('span');
        name.append(el('strong', '', policy.name), el('br'), el('small', 'settings-muted', policy.id));
        const actions = el('div', 'settings-actions');
        actions.append(
            button('Clone', () => openForm(policy)),
            link('Use in Simulate', `/simulate?${policy.needs_account ? 'mode=prop&' : ''}risk_policy=${encodeURIComponent(policy.id)}`),
        );
        const provenance = policy.builtin ? 'Built-in preset'
            : policy.provenance?.kind === 'clone' ? `Clone of ${policy.provenance.source_risk_policy_id}`
                : (policy.provenance?.kind || 'manual').replaceAll('_', ' ');
        return [name, policy.type_label, parametersText(policy), policy.needs_account ? 'Prop only (needs an account)' : 'Strategy and Prop', provenance, actions];
    });
    byId('risk-table-wrap').replaceChildren(table(
        ['Policy', 'Type', 'Sizing', 'Used in', 'Kind', ''], rows, { empty: 'No risk policies.', className: 'settings-table' },
    ));
}

async function load() {
    try {
        state.data = await fetchJson('/api/risk-policies');
        renderTable(state.data.policies);
        byId('risk-count').textContent = `${state.data.policies.length} policies · ${state.data.policies.filter((p) => !p.builtin).length} saved`;
        const select = byId('risk-type');
        select.replaceChildren(...state.data.types.map((type) => {
            const option = el('option', '', type.label);
            option.value = type.id;
            return option;
        }));
        setStatus(byId('risk-status'), '');
        return true;
    } catch (error) {
        setStatus(byId('risk-status'), error.message || 'Risk policies could not be loaded.', 'error');
        return false;
    }
}

async function save(event) {
    event.preventDefault();
    const note = byId('risk-save-note');
    const type = byId('risk-type').value;
    const spec = state.data.types.find((item) => item.id === type);
    const parameters = Object.fromEntries(spec.parameters.map((name) => [name, byId(`risk-param-${name}`).value === '' ? null : Number(byId(`risk-param-${name}`).value)]));
    setStatus(note, 'Saving…', 'loading');
    try {
        const saved = await fetchJson('/api/risk-policies', {
            method: 'POST', body: JSON.stringify({ name: byId('risk-name').value, type, parameters }),
        });
        await load();                                  // the list shows the policy before the note says it was saved
        setStatus(note, saved.already_saved ? `These parameters were already saved as “${saved.name}”.` : `Saved as “${saved.name}” (${saved.id}).`, 'success');
    } catch (error) {
        setStatus(note, error.message, 'error');
    }
}

export async function initRiskPolicies() {
    if (!(await load())) return;
    byId('risk-new').addEventListener('click', () => openForm());
    byId('risk-type').addEventListener('change', (event) => renderParameterFields(event.target.value));
    byId('risk-form').addEventListener('submit', save);
}
