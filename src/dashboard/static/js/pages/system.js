import { fetchJson } from '../core/api.js';
import { formatBytes, formatDate, formatDateTime, formatDuration } from '../core/format.js';
import {
    UNAVAILABLE, countText, el, guardSection, keyValueList, link, pill,
    renderChecks, renderJobs, renderUnavailable, setBanner, table, unavailableNote,
} from '../core/status-view.js';

const root = document.querySelector('[data-system-page]');

const JOB_POLL_MS = 2500;

const state = {
    version: 0,        // bumped per full load; stale responses are ignored
    controller: null,
    jobsVersion: 0,    // bumped per job poll and per full load
    jobsController: null,
    jobsTimer: null,
    wasRunning: false,
};

function section(name) {
    return root.querySelector(`[data-section='${name}']`);
}

const OVERALL = Object.freeze({
    ok: ['ok', 'All checks passed'],
    warning: ['warning', 'Needs attention'],
    error: ['error', 'Problems found'],
});

const LEVEL_LABEL = Object.freeze({ error: 'Error', warning: 'Warning', info: 'Note' });

const VERSION_STATE = Object.freeze({
    match: ['ok', 'Matches code'],
    mismatch: ['warning', 'Differs from code'],
    recorded: ['info', 'Recorded'],
    not_recorded: ['unavailable', 'Not recorded'],
});

function percent(value) {
    return value === null || value === undefined ? '—' : `${Number(value).toFixed(value >= 99.95 || value === 0 ? 0 : 1)}%`;
}

function targetText(value) {
    return value === null || value === undefined ? '—' : `${Number(value)}R`;
}

function shortVersion(value) {
    return /^[0-9a-f]{40}$/.test(value) ? value.slice(0, 12) : value;
}

function versionNode(values) {
    if (!values || !values.length) return 'Not recorded';
    const wrap = el('span');
    values.forEach((value, index) => {
        if (index) wrap.append(document.createTextNode(', '));
        const text = el('span', '', shortVersion(value));
        text.title = value;
        wrap.append(text);
    });
    return wrap;
}

function range(first, last, { dates = true } = {}) {
    if (!first || !last) return '—';
    return dates ? `${formatDate(first)} → ${formatDate(last)}` : `${first} → ${last}`;
}

function subheading(text) {
    return el('h3', 'status-subheading', text);
}

// -- sections ---------------------------------------------------------------

function renderHealth(health) {
    const body = section('health');
    const chip = document.getElementById('system-health-chip');
    chip.replaceChildren();
    if (guardSection(body, health)) return;
    renderChecks(body, health.checks);
    const [status, text] = OVERALL[health.status] || OVERALL.warning;
    chip.append(pill(status, text));
}

function renderDatabase(database) {
    const body = section('database');
    if (guardSection(body, database)) return;
    const objects = table([
        { label: 'Relation', render: (item) => item.name },
        { label: 'Role', render: (item) => item.role },
        { label: 'Kind', render: (item) => item.kind || '—' },
        { label: 'Required', render: (item) => (item.required ? 'Yes' : 'No') },
        { label: 'Rows', align: 'right', render: (item) => (item.present ? countText(item.rows) : '—') },
        {
            label: 'State',
            render: (item) => {
                if (!item.present) return item.required ? pill('error', 'Missing') : pill('info', 'Not created');
                return item.rows === null ? pill('unavailable', UNAVAILABLE) : pill('ok', 'Present');
            },
        },
    ], database.objects, { caption: 'Database relations' });
    body.replaceChildren(
        keyValueList([
            ['Engine', `${database.type} ${database.engine_version}`],
            ['Connection', `${database.connected ? 'Connected' : 'Not connected'} · ${database.latency_ms} ms`],
            ['File', database.in_memory ? 'In-memory database' : database.file_name],
            ['File size', database.size_bytes === null ? '—' : formatBytes(database.size_bytes)],
            ['Storage in use', database.used_bytes === null ? '—' : `${formatBytes(database.used_bytes)} used · ${formatBytes(database.free_bytes)} free`],
            ['Write-ahead log', database.wal_bytes === null ? '—' : database.wal_bytes === 0 ? 'None pending' : `${formatBytes(database.wal_bytes)} pending`],
            ['Last checked', formatDateTime(database.checked_at)],
        ]),
        subheading('Relations'),
        objects,
    );
}

function barsPanel(title, bars) {
    const panel = el('article', 'status-subpanel');
    panel.append(subheading(title));
    if (bars.available === false) {
        panel.append(unavailableNote(bars.reason === 'missing' ? 'Not present in this database.' : bars.error));
        return panel;
    }
    panel.append(keyValueList([
        ['Rows', countText(bars.rows)],
        ['Range (UTC)', range(bars.first_ts, bars.last_ts)],
    ]));
    panel.append(table([
        { label: 'Instrument', render: (item) => item.instrument },
        { label: 'Rows', align: 'right', render: (item) => countText(item.rows) },
        { label: 'First bar', render: (item) => formatDate(item.first_ts) },
        { label: 'Last bar', render: (item) => formatDate(item.last_ts) },
    ], bars.instruments, { empty: 'No bars stored.', caption: `${title} by instrument` }));
    return panel;
}

function renderDatasets(datasets) {
    const body = section('datasets');
    const setups = datasets.setups;
    const setupsPanel = el('article', 'status-subpanel');
    setupsPanel.append(subheading('Canonical setups'));
    if (setups.available === false) {
        setupsPanel.append(unavailableNote(setups.error));
    } else {
        setupsPanel.append(
            keyValueList([
                ['Setups', countText(setups.rows)],
                ['Session range', range(setups.first_session, setups.last_session)],
                ['By instrument', setups.by_instrument.length ? setups.by_instrument.map((item) => `${item.instrument} ${countText(item.rows)}`).join(' · ') : '—'],
                ['Signal version', (setups.signal_versions || []).map((item) => shortVersion(item.value)).join(', ') || 'Not recorded'],
                ['Dataset version', (setups.dataset_versions || []).map((item) => item.value).join(', ') || 'Not recorded'],
            ]),
        );
    }
    const grid = el('div', 'status-columns');
    grid.append(barsPanel('1m bars', datasets.bars_1m), barsPanel('1s bars', datasets.bars_1s));
    body.replaceChildren(setupsPanel, grid);
}

function renderDerived(derived) {
    const body = section('derived');
    const features = derived.setup_features;
    const featuresPanel = el('article', 'status-subpanel');
    featuresPanel.append(subheading('Setup features'));
    if (features.available === false) {
        featuresPanel.append(unavailableNote(features.error));
    } else {
        featuresPanel.append(keyValueList([
            ['Current-version rows', features.present ? countText(features.current_rows) : 'Not built'],
            ['Current version', features.expected_version],
            ['Stored versions', features.versions.length ? features.versions.map((item) => `${item.version} (${countText(item.rows)})`).join(', ') : 'Not recorded'],
            ['Coverage of setups', percent(features.coverage_pct)],
            ['Last build', features.build ? formatDateTime(features.build.built_at) : 'Not recorded'],
            ['Build time', features.build && features.build.build_seconds !== null ? formatDuration(features.build.build_seconds) : '—'],
        ]));
    }

    const grid = el('div', 'status-columns');
    grid.append(featuresPanel);
    body.replaceChildren(grid);
}

function coveragePill(item) {
    if (item.matched_setups === null) return '—';
    return item.complete ? pill('ok', 'Complete') : pill('warning', 'Partial');
}

function resultsTable(source, caption) {
    return table([
        { label: 'Target', align: 'right', render: (item) => targetText(item.target_r) },
        { label: 'Model', render: (item) => item.execution_model_version },
        { label: 'Resolution', render: (item) => item.resolution },
        { label: 'Rows', align: 'right', render: (item) => countText(item.rows) },
        { label: 'Setups covered', align: 'right', render: (item) => (item.matched_setups === null ? '—' : countText(item.matched_setups)) },
        { label: 'Coverage', align: 'right', render: (item) => percent(item.coverage_pct) },
        { label: 'State', render: coveragePill },
    ], source.configurations, { empty: 'No results stored.', caption });
}

function resultsPanel(title, source, description) {
    const panel = el('article', 'status-subpanel');
    panel.append(subheading(title));
    if (source.available === false) {
        panel.append(unavailableNote(source.error));
        return panel;
    }
    panel.append(keyValueList(description), resultsTable(source, title));
    return panel;
}

function renderReplay(replay) {
    const body = section('replay');
    const fixed = replay.fixed_r;
    const reverse = replay.reverse;
    const directions = [];
    if (fixed.available !== false && fixed.rows) directions.push('original');
    if (reverse.available !== false && reverse.rows) directions.push('reverse');

    const panels = el('div', 'status-stack');
    panels.append(
        resultsPanel('Fixed-R results (original direction)', fixed, [
            ['Rows', countText(fixed.rows)],
            ['Targets', fixed.available === false ? UNAVAILABLE : (fixed.available_targets || []).map(targetText).join(' · ') || 'None stored'],
            ['Direction modes stored', directions.join(', ') || 'None'],
            ['Execution model versions', (fixed.execution_model_versions || []).join(', ') || 'Not recorded'],
            ['Resolutions', (fixed.resolutions || []).join(', ') || '—'],
        ]),
        resultsPanel('Reverse fixed-R results', reverse, [
            ['Rows', countText(reverse.rows)],
            ['Stored', reverse.present ? 'Yes' : 'Not generated'],
        ]),
    );

    const slipped = replay.slipped;
    const slippedPanel = el('article', 'status-subpanel');
    slippedPanel.append(subheading('Slipped fixed-R results (adverse execution)'));
    if (slipped.available === false) {
        slippedPanel.append(unavailableNote(slipped.error));
    } else {
        slippedPanel.append(table([
            { label: 'Slippage profile', render: (item) => item.name },
            { label: 'Rows', align: 'right', render: (item) => countText(item.rows) },
        ], slipped.profiles, { empty: 'No slipped results stored.', caption: 'Slipped results by profile' }));
    }
    panels.append(slippedPanel);

    const managed = replay.managed;
    const managedPanel = el('article', 'status-subpanel');
    managedPanel.append(subheading('Managed (break-even) results'));
    if (managed.available === false) {
        managedPanel.append(unavailableNote(managed.error));
    } else {
        managedPanel.append(
            keyValueList([
                ['Rows', countText(managed.rows)],
                ['Cached configurations', countText(managed.configurations.length)],
                ['Complete / incomplete', `${countText(managed.complete_configurations)} / ${countText(managed.incomplete_configurations)}`],
            ]),
            table([
                { label: 'Direction', render: (item) => item.direction_mode },
                { label: 'Target', align: 'right', render: (item) => targetText(item.target_r) },
                { label: 'BE trigger', align: 'right', render: (item) => targetText(item.break_even_trigger_r) },
                { label: 'Model', render: (item) => item.execution_model_version },
                { label: 'Resolution', render: (item) => item.resolution },
                { label: 'Rows', align: 'right', render: (item) => countText(item.rows) },
                { label: 'Coverage', align: 'right', render: (item) => percent(item.coverage_pct) },
                { label: 'State', render: coveragePill },
            ], managed.configurations, { empty: 'No managed configuration has been generated.', caption: 'Managed result configurations' }),
        );
    }
    panels.append(managedPanel);
    body.replaceChildren(panels);
}

function storeCard(title, store, facts, latest) {
    const card = el('article', 'status-subpanel');
    card.append(subheading(title));
    if (store.available === false) {
        card.append(unavailableNote(store.error));
        return card;
    }
    card.append(keyValueList(facts));
    if (latest) {
        const row = el('p', 'status-latest');
        row.append(document.createTextNode('Latest: '), link(latest.href, latest.label, 'status-id-link'));
        card.append(row);
    }
    return card;
}

function renderResearch(research) {
    const body = section('research');
    const combination = research.combination;
    const stability = research.stability;
    const walkforward = research.walkforward;
    const reviews = research.reviews;
    const versionList = (items) => (items && items.length ? items.map((item) => item.version).join(', ') : 'Not recorded');

    const grid = el('div', 'status-columns');
    grid.append(
        storeCard('Combination Research', combination, [
            ['Runs', countText(combination.runs)],
            ['Candidate results', countText(combination.results)],
            ['Frozen predicates', countText(combination.predicates)],
            ['Engine version', versionList(combination.engine_versions)],
            ['Store created', combination.present ? 'Yes' : 'On first run'],
        ], combination.latest ? { href: combination.latest.href, label: combination.latest.run_label ? `${combination.latest.run_label} (${combination.latest.run_id})` : combination.latest.run_id } : null),
        storeCard('Stability audits', stability, [
            ['Audit runs', countText(stability.runs)],
            ['Candidate summaries', countText(stability.candidates)],
            ['Yearly rows', countText(stability.yearly_rows)],
            ['Rolling rows', countText(stability.rolling_rows)],
            ['Version', versionList(stability.versions)],
        ], stability.latest ? { href: stability.latest.source_run_id ? `/research/runs/${encodeURIComponent(stability.latest.source_run_id)}` : '/research/legacy', label: stability.latest.stability_run_id } : null),
        storeCard('Walk-forward', walkforward, [
            ['Runs', countText(walkforward.runs)],
            ['Fold results', countText(walkforward.results)],
            ['Version', versionList(walkforward.versions)],
        ], walkforward.latest ? { href: '/research/walkforward', label: walkforward.latest.wf_run_id } : null),
        storeCard('Manual setup reviews', reviews, [
            ['Reviews', countText(reviews.rows)],
            ['By status', reviews.by_status && reviews.by_status.length ? reviews.by_status.map((item) => `${item.status} ${countText(item.rows)}`).join(' · ') : '—'],
        ], null),
    );
    body.replaceChildren(grid);
}

function renderVersions(versions) {
    const body = section('versions');
    if (guardSection(body, versions)) return;
    body.replaceChildren(table([
        { label: 'Component', render: (item) => item.label },
        { label: 'Defined in code', render: (item) => item.code || '—' },
        { label: 'Stored with data', render: (item) => versionNode(item.stored) },
        {
            label: 'State',
            render: (item) => {
                const [status, text] = VERSION_STATE[item.state] || VERSION_STATE.not_recorded;
                return pill(status, text);
            },
        },
    ], versions.items, { caption: 'Versions' }));
}

function renderJobsSection(jobs) {
    const body = section('jobs');
    if (guardSection(body, jobs)) return;
    const readable = jobs.managers.filter((job) => job.state);
    renderJobs(body, readable);
    jobs.managers.filter((job) => !job.state).forEach((job) => {
        body.append(el('p', 'status-unavailable', `${job.title}: status unavailable — ${job.error || 'unknown error'}`));
    });
}

function renderDiagnostics(warnings) {
    const body = section('warnings');
    if (!Array.isArray(warnings)) {
        renderUnavailable(body, 'Diagnostics could not be computed.');
        return;
    }
    if (!warnings.length) {
        body.replaceChildren(el('p', 'status-muted', 'No warnings or notes.'));
        return;
    }
    const list = el('ul', 'status-warnings');
    warnings.forEach((item) => {
        const row = el('li', 'status-warning');
        row.dataset.level = item.level;
        const head = el('div', 'status-check-head');
        head.append(el('strong', '', item.title), pill(item.level, LEVEL_LABEL[item.level] || item.level));
        row.append(head, el('p', '', item.detail));
        list.append(row);
    });
    body.replaceChildren(list);
}

function renderEnvironment(environment) {
    const body = section('environment');
    if (guardSection(body, environment)) return;
    const packages = environment.packages || {};
    body.replaceChildren(
        subheading('Environment'),
        keyValueList([
            ['Python', `${environment.implementation} ${environment.python}`],
            ['Platform', environment.platform],
            ['DuckDB', packages.duckdb || 'Not installed'],
            ['Flask', packages.flask || 'Not installed'],
            ['pandas', packages.pandas || 'Not installed'],
            ['NumPy', packages.numpy || 'Not installed'],
            ['PyArrow', packages.pyarrow || 'Not installed'],
            ['Dashboard process started', formatDateTime(environment.server_started_at)],
        ]),
    );
}

function renderAll(data) {
    renderHealth(data.health);
    renderDatabase(data.database);
    renderDatasets(data.datasets);
    renderDerived(data.derived);
    renderReplay(data.replay);
    renderResearch(data.research);
    renderVersions(data.versions);
    renderJobsSection(data.jobs);
    renderDiagnostics(data.warnings);
    renderEnvironment(data.environment);
}

function renderAllUnavailable(message) {
    ['health', 'database', 'datasets', 'derived', 'replay', 'research', 'versions', 'jobs', 'warnings', 'environment']
        .forEach((name) => renderUnavailable(section(name), message));
    document.getElementById('system-health-chip').replaceChildren();
}

// -- loading ----------------------------------------------------------------

function scheduleJobs() {
    window.clearTimeout(state.jobsTimer);
    state.jobsTimer = null;
    if (!document.hidden) state.jobsTimer = window.setTimeout(pollJobs, JOB_POLL_MS);
}

async function pollJobs() {
    state.jobsVersion += 1;
    const version = state.jobsVersion;
    state.jobsController?.abort();
    const controller = new AbortController();
    state.jobsController = controller;
    try {
        const data = await fetchJson('/api/system/status?sections=jobs', { signal: controller.signal });
        if (version !== state.jobsVersion) return;
        renderJobsSection(data.jobs);
        const running = data.jobs?.running_count > 0;
        // A job that just finished may have changed counts and coverage; refresh everything once.
        if (state.wasRunning && !running) {
            state.wasRunning = false;
            loadStatus({ quiet: true });
            return;
        }
        state.wasRunning = running;
        if (running) scheduleJobs();
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.jobsVersion) return;
        scheduleJobs();
    }
}

async function loadStatus({ quiet = false } = {}) {
    state.version += 1;
    state.jobsVersion += 1;   // a full load supersedes any job poll still in flight
    const version = state.version;
    state.controller?.abort();
    state.jobsController?.abort();
    window.clearTimeout(state.jobsTimer);
    const controller = new AbortController();
    state.controller = controller;
    const status = document.getElementById('system-status');
    if (!quiet) setBanner(status, 'Loading system status…', 'loading');
    try {
        const data = await fetchJson('/api/system/status', { signal: controller.signal });
        if (version !== state.version) return;
        renderAll(data);
        const checked = new Date(data.generated_at).toLocaleTimeString();
        document.getElementById('system-checked').textContent = `Checked ${checked}`;
        const warnings = (data.warnings || []).filter((item) => item.level !== 'info').length;
        setBanner(
            status,
            warnings ? `${warnings} ${warnings === 1 ? 'warning' : 'warnings'} found. See Diagnostics.` : 'No warnings. All checks passed.',
            warnings ? 'warning' : 'success',
        );
        state.wasRunning = Boolean(data.jobs?.running_count > 0);
        if (state.wasRunning) scheduleJobs();
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.version) return;
        renderAllUnavailable(error.message || 'System status could not be loaded.');
        setBanner(status, error.message || 'System status could not be loaded.', 'error');
    }
}

if (root) {
    document.getElementById('system-refresh').addEventListener('click', () => loadStatus());
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden && state.wasRunning) pollJobs();
    });
    window.addEventListener('beforeunload', () => {
        window.clearTimeout(state.jobsTimer);
        state.controller?.abort();
        state.jobsController?.abort();
    });
    loadStatus();
}
