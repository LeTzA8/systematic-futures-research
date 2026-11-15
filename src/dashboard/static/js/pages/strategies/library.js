import { fetchJson } from '../../core/api.js';
import { createSetupBuilder } from './setup-builder.js';

// Setups: saved SetupDefinitions (immutable), their raw matches and date coverage, and the setup builder.
// A setup answers "what market situation am I studying?". Trading policy, execution, risk and the account are
// chosen when it is simulated, never saved into the setup. "Editing" a setup means Clone -> change the draft -> save a new one.

const state = document.getElementById('setup-library-state');
const list = document.getElementById('setup-library-list');
const builderRoot = document.getElementById('setup-builder');
const number = (value) => (value === null || value === undefined ? '—' : Number(value).toLocaleString());

function node(tag, className = '', text = null) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null) item.textContent = text;
    return item;
}

function provenanceLabel(provenance) {
    const kind = (provenance?.kind || 'manual').replaceAll('_', ' ');
    if (provenance?.kind === 'promoted_candidate') return `promoted from candidate ${provenance.source_candidate_id}`;
    if (provenance?.kind === 'clone') return 'clone';
    return kind;
}

function renderDefinitions(definitions) {
    state.hidden = true;
    list.hidden = false;
    list.replaceChildren(...definitions.map((definition) => {
        const card = node('article', 'setup-card');
        card.dataset.setupId = definition.id;
        const head = node('div', 'setup-card-head');
        const detail = `/strategies/setups/${encodeURIComponent(definition.id)}`;
        const link = node('a', 'setup-card-name', definition.name);
        link.href = detail;
        head.append(link, node('span', `sb-deploy sb-deploy-${definition.deployability.toLowerCase()}`, definition.deployability));
        const description = node('p', 'setup-card-description', definition.description || 'No description.');
        const coverage = definition.date_coverage && definition.date_coverage.first_session
            ? `${definition.date_coverage.first_session} → ${definition.date_coverage.last_session}` : '—';
        const facts = node('dl', 'setup-card-facts');
        [
            ['Matches', definition.match_count == null ? '—' : `${number(definition.match_count)} opportunities`],
            ['Conditions', String(definition.predicates.length)],
            ['Date coverage', coverage],
            ['Universe', definition.opportunity_universe.display_name || definition.opportunity_universe.label],
            ['Provenance', provenanceLabel(definition.provenance)],
        ].forEach(([label, value]) => {
            const row = node('div');
            row.append(node('dt', '', label), node('dd', '', value));
            facts.append(row);
        });
        const actions = node('div', 'setup-card-actions');
        const action = (label, href, className = 'btn btn-secondary btn-sm') => {
            const item = node('a', className, label);
            item.href = href;
            return item;
        };
        actions.append(
            action('View', detail),
            action('Browse Matches', `${detail}#setup-matches`),
            action('Clone', `${detail}?clone=1`),
            action('Simulate', `/simulate?setup=${encodeURIComponent(definition.id)}`, 'btn btn-primary btn-sm'),
        );
        card.append(head, description, facts, actions);
        return card;
    }));
}

async function load() {
    try {
        const [catalog, library] = await Promise.all([
            fetchJson('/api/features'),
            fetchJson('/api/strategies/setups?include_match_counts=1'),
        ]);
        renderDefinitions(library.definitions);
        createSetupBuilder(builderRoot, {
            catalog: catalog.features,
            submitLabel: 'Save immutable setup',
            onSubmit: async (draft) => {
                const saved = await fetchJson('/api/strategies/setups', {
                    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(draft),
                });
                location.assign(`/strategies/setups/${encodeURIComponent(saved.id)}`);
            },
        });
    } catch (error) {
        state.hidden = false;
        state.dataset.tone = 'error';
        state.textContent = error.message;
    }
}

load();
