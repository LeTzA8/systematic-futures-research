import { fetchJson } from '../../core/api.js';
import { createSetupBuilder, describeValue } from './setup-builder.js';

// Setup detail: the launch point for browsing matches, cloning and simulating one saved SetupDefinition.
// A match opens the Opportunity detail carrying this setup (?from_setup=), so the opportunity page can lead back here.

const root = document.getElementById('setup-detail');
const id = root.dataset.setupDefinitionId;
const encoded = encodeURIComponent(id);
const stateBox = document.getElementById('setup-detail-state');
const content = document.getElementById('setup-detail-content');
const PAGE_SIZE = 25;
const number = (value) => Number(value).toLocaleString();

function node(tag, className = '', text = null) {
    const item = document.createElement(tag);
    if (className) item.className = className;
    if (text !== null && text !== undefined) item.textContent = text;
    return item;
}

function setText(idName, value) {
    document.getElementById(idName).textContent = value ?? '—';
}

function table(headers, rows, className = '') {
    const element = node('table', className);
    const head = node('thead');
    const headRow = node('tr');
    headers.forEach((header) => headRow.append(node('th', '', header)));
    head.append(headRow);
    const body = node('tbody');
    rows.forEach((cells) => {
        const row = node('tr');
        cells.forEach((cell) => {
            const td = node('td');
            if (cell instanceof Node) td.append(cell); else td.textContent = cell ?? '—';
            row.append(td);
        });
        body.append(row);
    });
    element.append(head, body);
    return element;
}

function metaItem(label, value, title = '') {
    const item = node('div', 'research-context-item');
    if (title) item.title = title;
    const strong = node('strong');
    if (value instanceof Node) strong.append(value); else strong.textContent = value ?? '—';
    item.append(node('span', '', label), strong);
    return item;
}

function provenanceNode(provenance, handoff) {
    const holder = node('span');
    if (provenance.kind === 'promoted_candidate') {
        holder.append(document.createTextNode('Promoted from candidate '));
        const link = node('a', 'candidate-mono', provenance.source_candidate_id);
        link.href = handoff.source_candidate?.workspace_url || '#';
        holder.append(link, document.createTextNode(` · run ${provenance.source_run_id}`));
    } else if (provenance.kind === 'clone') {
        holder.append(document.createTextNode('Clone of '));
        const link = node('a', 'candidate-mono', provenance.source_setup_definition_id);
        link.href = `/strategies/setups/${encodeURIComponent(provenance.source_setup_definition_id)}`;
        holder.append(link);
    } else {
        holder.textContent = provenance.kind.replaceAll('_', ' ');
    }
    return holder;
}

function renderConditions(definition) {
    document.getElementById('setup-detail-predicates').replaceChildren(table(
        ['Condition', 'Category', 'Definition', 'Operator', 'Value', 'Unit', 'Known at', 'Deployability'],
        definition.predicates.map((predicate) => [
            predicate.feature.label, predicate.feature.category, predicate.feature.description, predicate.operator,
            describeValue({ unit: null }, predicate.operator, predicate.value), predicate.feature.unit || '—',
            predicate.feature.known_at, predicate.feature.deployability,
        ]),
    ));
}

// ---- matches (Browse Matches) ----

const matches = { offset: 0, total: 0 };

async function loadMatches(offset) {
    const status = document.getElementById('setup-matches-status');
    status.textContent = 'Loading matches…';
    try {
        const page = await fetchJson(`/api/strategies/setups/${encoded}/matches?limit=${PAGE_SIZE}&offset=${offset}`);
        matches.offset = page.offset;
        matches.total = page.total;
        const rows = page.rows.map((row) => {
            const link = node('a', 'candidate-mono', row.opportunity_id);
            link.href = `/setups/${encodeURIComponent(row.opportunity_id)}?from_setup=${encoded}`;
            return [link, row.session_date, row.side, row.instrument, (row.order_creation_ts || '').replace('T', ' ').slice(0, 19), row.legacy_setup_sequence];
        });
        document.getElementById('setup-match-list').replaceChildren(table(
            ['Opportunity', 'Session', 'Side', 'Instrument', 'Order creation', 'Legacy sequence'], rows,
        ));
        const first = page.total ? page.offset + 1 : 0;
        status.textContent = page.total
            ? `Showing ${number(first)}–${number(page.offset + page.rows.length)} of ${number(page.total)} opportunities, chronological.`
            : 'This setup matches no historical opportunity.';
        document.getElementById('setup-matches-prev').disabled = page.offset === 0;
        document.getElementById('setup-matches-next').disabled = !page.has_more;
    } catch (error) {
        status.textContent = error.message;
    }
}

// ---- clone ----

let builder = null;

function openClone(definition, catalog) {
    const panel = document.getElementById('setup-clone-panel');
    panel.hidden = false;
    builder = createSetupBuilder(document.getElementById('setup-clone-builder'), {
        catalog,
        conditions: definition.predicates.map((p) => ({ feature_id: p.feature_id, operator: p.operator, value: p.value })),
        name: `Copy of ${definition.name}`,
        description: definition.description,
        submitLabel: 'Save as new immutable setup',
        onCancel: () => { panel.hidden = true; },
        onSubmit: async (draft) => {
            // The server derives the draft first (so semantic duplicates resolve to the existing record) and records provenance.
            const saved = await fetchJson('/api/strategies/setups', {
                method: 'POST', headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ ...draft, clone_of: definition.id }),
            });
            location.assign(`/strategies/setups/${encodeURIComponent(saved.id)}`);
        },
    });
    builder.focus();
    panel.scrollIntoView({ block: 'nearest', behavior: 'smooth' });
}

async function load() {
    try {
        const [definition, handoff, catalog] = await Promise.all([
            fetchJson(`/api/strategies/setups/${encoded}`),
            fetchJson(`/api/strategies/setups/${encoded}/simulation-handoff`),
            fetchJson('/api/features'),
        ]);
        stateBox.hidden = true;
        content.hidden = false;
        document.title = `${definition.name} · Setups · Backtest Research Dashboard`;
        setText('setup-detail-name', definition.name);
        setText('setup-detail-description', definition.description || 'No description.');
        const deploy = document.getElementById('setup-detail-deployability');
        deploy.textContent = definition.deployability;
        deploy.className = `sb-deploy sb-deploy-${definition.deployability.toLowerCase()}`;
        deploy.title = Object.entries(definition.deployability_breakdown || {}).map(([level, ids]) => `${level}: ${ids.length}`).join(' · ');

        const meta = document.getElementById('setup-detail-meta');
        meta.replaceChildren(
            metaItem('Opportunity universe', definition.opportunity_universe.display_name || definition.opportunity_universe.label, definition.opportunity_universe.scope_note),
            metaItem('Universe ID', definition.opportunity_universe.id),
            metaItem('Matches', `${number(definition.match_summary.count)} opportunities`, 'Raw population before any trading policy, risk or account rule.'),
            metaItem('Date coverage', definition.match_summary.first_session ? `${definition.match_summary.first_session} → ${definition.match_summary.last_session}` : '—'),
            metaItem('Provenance', provenanceNode(definition.provenance, handoff)),
            metaItem('Conditions', String(definition.predicates.length)),
            metaItem('Catalog version', definition.catalog_version),
            metaItem('Setup ID', definition.id),
        );
        document.getElementById('setup-match-count').textContent = number(definition.match_summary.count);
        renderConditions(definition);

        const simulate = document.getElementById('setup-action-simulate');
        simulate.href = handoff.simulate_url;
        document.getElementById('setup-action-browse').addEventListener('click', () => {
            document.getElementById('setup-matches').scrollIntoView({ block: 'start', behavior: 'smooth' });
        });
        document.getElementById('setup-action-clone').addEventListener('click', () => openClone(definition, catalog.features));
        if (handoff.source_candidate) {
            const source = document.getElementById('setup-source-link');
            source.hidden = false;
            source.href = handoff.source_candidate.workspace_url;
        }
        document.getElementById('setup-matches-prev').addEventListener('click', () => loadMatches(Math.max(0, matches.offset - PAGE_SIZE)));
        document.getElementById('setup-matches-next').addEventListener('click', () => loadMatches(matches.offset + PAGE_SIZE));
        await loadMatches(0);
        if (new URLSearchParams(location.search).get('clone') === '1') openClone(definition, catalog.features);
        else if (location.hash === '#setup-matches') document.getElementById('setup-matches').scrollIntoView({ block: 'start' });
    } catch (error) {
        stateBox.hidden = false;
        stateBox.dataset.tone = 'error';
        stateBox.textContent = error.message;
        content.hidden = true;
    }
}

load();
