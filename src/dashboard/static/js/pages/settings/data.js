import { fetchJson } from '../../core/api.js';
import { byId, count, el, facts, setStatus, table } from './dom.js';

// Settings > Data / Signal: READ-ONLY. The product has exactly one opportunity universe and its signal source is frozen;
// changing a signal parameter would redefine the universe and require rebuilding everything downstream, so this page
// shows what the universe is and what it was built from, and offers no control.

const day = (value) => (value ? String(value).slice(0, 10) : '—');
const when = (value) => (value ? String(value).replace('T', ' ').slice(0, 19) : '—');

function buildLine(build) {
    if (!build) return 'No build record stored';
    const parts = [];
    if (build.built_at) parts.push(`built ${when(build.built_at)}`);
    if (build.feature_version) parts.push(build.feature_version);
    if (build.build_seconds != null) parts.push(`${Number(build.build_seconds).toFixed(1)}s`);
    return parts.join(' · ') || 'Build record stored';
}

export async function initData() {
    const status = byId('data-status');
    const body = byId('data-body');
    try {
        const data = await fetchJson('/api/settings/data');
        const universe = data.opportunity_universe;
        const setups = data.setups;
        const features = data.builds.setup_features;
        const notice = el('p', 'research-note', data.notice);
        notice.dataset.settingsReadonly = 'true';

        const universePanel = el('section', 'settings-card');
        universePanel.append(el('h3', '', 'Opportunity universe'), facts([
            ['Universe', `${universe.display_name} (${universe.id})`], ['Version', universe.version], ['Scope', universe.scope_note],
            ['Origin gates', universe.origin_gates.join(', ')],
        ]));

        const setupsPanel = el('section', 'settings-card');
        setupsPanel.append(el('h3', '', 'Opportunities'), facts([
            ['Opportunities (setups)', count(setups.count)], ['Date coverage', `${day(setups.first_session)} → ${day(setups.last_session)}`],
            ['By instrument', setups.by_instrument.map((item) => `${item.instrument}: ${count(item.rows)}`).join(' · ')],
            ['Signal version', setups.signal_versions.map((item) => `${item.value} (${count(item.rows)})`).join(', ') || 'Not recorded'],
            ['Dataset version', setups.dataset_versions.map((item) => `${item.value} (${count(item.rows)})`).join(', ') || 'Not recorded'],
        ]));
        if (setups.error) setupsPanel.append(el('p', 'settings-muted', setups.error));

        const resolutions = el('section', 'settings-card');
        resolutions.append(el('h3', '', 'Data resolutions'), table(
            ['Resolution', 'Available', 'Rows', 'First bar (UTC)', 'Last bar (UTC)', 'Instruments'],
            data.resolutions.map((item) => [item.resolution, item.available ? 'Yes' : 'No', count(item.rows), when(item.first_ts), when(item.last_ts), item.instruments.join(', ')]),
            { className: 'settings-table' },
        ));

        const builds = el('section', 'settings-card');
        builds.append(el('h3', '', 'Build provenance'), facts([
            ['Feature catalog version', data.builds.feature_catalog_version],
            ['Setup features', `${features.present ? `${count(features.current_rows)} of ${count(features.rows)} rows at ${features.expected_version}` : 'Not built'}`],
            ['Setup features build', buildLine(features.build)],
        ]));

        const more = el('p', 'research-note');
        more.append(document.createTextNode('Replay coverage, database health and diagnostics are under '));
        const anchor = el('a', '', 'System');
        anchor.href = data.system_href;
        more.append(anchor, document.createTextNode('.'));

        body.replaceChildren(notice, universePanel, setupsPanel, resolutions, builds, more);
        setStatus(status, '');
    } catch (error) {
        setStatus(status, error.message || 'Data and signal facts could not be loaded.', 'error');
    }
}
