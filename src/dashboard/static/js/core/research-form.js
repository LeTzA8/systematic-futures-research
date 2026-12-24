import { escapeHtml } from './format.js';
import { createRulebookEditor } from './rulebook-editor.js';
import { CUSTOM, findRulebook, presetFields } from './rulebook.js';

// The Research configuration form (setup search, risk grid, directions, rulebook, execution, periods).
//
// ONE implementation shared by New Research and by the Research → Automation pipeline planner, so a pipeline configures its Research
// stage with exactly Research's own controls and sends exactly the request Research itself accepts. The markup is the Jinja partial
// research/_v2_config_fields.html. The server (parse_config) stays the authority on validity.

// A blank field means "none", never 0 (Number('') is 0, which would silently add a $0 risk / divisor to the grid).
const parseList = (value) => String(value).split(',').map((v) => v.trim()).filter((v) => v !== '').map(Number).filter((v) => Number.isFinite(v) && v >= 0);

export function createResearchForm({ byId }) {
    const state = { options: null, rulebook: null };
    const selected = (selector) => [...document.querySelectorAll(selector)].filter((node) => node.checked).map((node) => node.value);

    /** The request body Research takes (the run freezes the EXACT current rulebook values, never a template reference). */
    function payload() {
        const d = state.options.defaults;
        return {
            target_r: Number(byId('v2-target').value),
            families: selected('[data-v2-family]'),
            max_depth: Number(byId('v2-max-depth').value),
            min_support: Number(byId('v2-min-support').value),
            directions: selected('[data-v2-direction]'),
            risk: { fixed: parseList(byId('v2-fixed-risk').value), buffer: { divisors: parseList(byId('v2-divisors').value), floors: parseList(byId('v2-floors').value) } },
            rulebook: state.rulebook.payload(),
            one_trade_per_session: byId('v2-one-trade').checked,
            fee_profile: byId('v2-fee').value,
            penalty_profile: byId('v2-penalty').value,
            discovery_end: byId('v2-discovery-end').value,
            confirmation_end: byId('v2-confirmation-end').value || null,
            screening_starts: Number(byId('v2-screening-starts').value),
            max_survivors: Number(byId('v2-max-survivors').value),
            retention_z: d.retention.z,
        };
    }

    /** Fills every control from the Research options; returns a notice when something requested in the URL could not be applied. */
    function fill(options, { rulebookFromUrl = null, onRulebookChange = null } = {}) {
        let notice = '';
        state.options = options;
        const d = options.defaults;
        byId('research-v2-universe').textContent = `${options.opportunity_universe.label} (${options.opportunity_universe.id}). ${options.opportunity_universe.notice}`;
        byId('research-v2-families').replaceChildren(...options.families.map((family) => {
            const label = document.createElement('label');
            label.className = 'research-check';
            label.innerHTML = `<input data-v2-family type='checkbox' value='${escapeHtml(family.id)}' checked> <span>${escapeHtml(family.label)}</span><small>${escapeHtml(family.description)}</small>`;
            return label;
        }));
        byId('v2-directions').replaceChildren(...options.directions.map((direction) => {
            const label = document.createElement('label');
            label.className = 'research-check';
            label.innerHTML = `<input data-v2-direction type='checkbox' value='${escapeHtml(direction.id)}' ${d.directions.includes(direction.id) ? 'checked' : ''}> ${escapeHtml(direction.label)}`;
            return label;
        }));
        const option = (value, label, chosen = false) => `<option value='${escapeHtml(value)}' ${chosen ? 'selected' : ''}>${escapeHtml(label)}</option>`;
        byId('v2-target').innerHTML = options.replay_targets.map((item) => option(item.target_r, `+${item.target_r}R (${item.setups.toLocaleString()} stored)`, Number(item.target_r) === Number(d.target_r))).join('');
        byId('v2-fee').innerHTML = options.fee_profiles.map((item) => option(item.name, item.name, item.name === d.fee_profile)).join('');
        byId('v2-penalty').innerHTML = options.penalty_profiles.map((item) => option(item.name, item.label, item.name === d.penalty_profile)).join('');
        byId('v2-max-depth').innerHTML = [...Array(options.max_search_depth + 1).keys()].map((depth) => option(depth, `${depth} additional condition${depth === 1 ? '' : 's'}`, depth === d.max_depth)).join('');
        byId('v2-fixed-risk').value = d.risk_grid.fixed_usd.join(', ');
        byId('v2-divisors').value = d.risk_grid.buffer.divisors.join(', ');
        byId('v2-floors').value = d.risk_grid.buffer.floors_usd.join(', ');
        byId('v2-discovery-end').value = d.periods.discovery_end;
        byId('v2-min-support').value = d.min_support;
        byId('v2-screening-starts').value = d.screening.starts;
        byId('v2-max-survivors').value = d.retention.max_survivors;
        byId('v2-one-trade').checked = d.trading_policy.one_trade_per_session;

        // The Rulebook is the shared editor (also used by Simulate). ?rulebook=<id> preselects a template or saved rulebook,
        // e.g. "Load into Research" from Settings; an unknown id is reported, never replaced silently.
        state.rulebook = createRulebookEditor({ root: byId('v2-rulebook-editor'), idPrefix: 'v2', getOptions: () => state.options, onChange: onRulebookChange || undefined });
        const wanted = rulebookFromUrl;
        if (wanted && wanted !== CUSTOM) {
            if (findRulebook(options, wanted)) state.rulebook.set(presetFields(options, wanted));
            else notice = `Rulebook '${wanted}' was not found; showing the default template instead.`;
        } else {
            state.rulebook.set(presetFields(options, options.rulebooks[0].rulebook_id));
        }
        return notice;
    }

    /** The rulebook problem (empty when valid). */
    function problem() {
        return state.rulebook.validate();
    }

    return { payload, fill, problem, options: () => state.options, rulebook: () => state.rulebook };
}
