import { fetchJson } from '../core/api.js';
import { formatDate, formatDateTime, formatDuration } from '../core/format.js';
import { describeJob, getJobSummary } from '../core/jobs.js';
import {
    UNAVAILABLE, countText, el, guardSection, link, metricTile, pill,
    renderChecks, renderJobs, renderUnavailable, setBanner, table, unavailableNote,
} from '../core/status-view.js';

const root = document.querySelector('[data-overview-page]');

const JOB_POLL_ACTIVE_MS = 2000;
const JOB_POLL_IDLE_MS = 15000;

const state = {
    version: 0,          // bumped per data load; stale responses are ignored
    controller: null,
    jobsVersion: 0,      // bumped per job poll
    jobsTimer: null,
    wasRunning: false,
    lastJobs: null,      // most recent job summary, for the "running now" line
};

function section(name) {
    return root.querySelector(`[data-section='${name}']`);
}

function targetText(targets) {
    if (targets === null || targets === undefined) return UNAVAILABLE;
    if (!targets.length) return 'None stored';
    return targets.map((target) => `${Number(target)}R`).join(' · ');
}

function renderDataset(dataset) {
    const body = section('dataset');
    if (guardSection(body, dataset)) return;
    const range = dataset.setups === null
        ? UNAVAILABLE
        : dataset.first_session && dataset.last_session
            ? `${formatDate(dataset.first_session)} → ${formatDate(dataset.last_session)}`
            : '—';
    body.replaceChildren(
        metricTile('Canonical setups', countText(dataset.setups)),
        metricTile('Setup date range', range, { note: 'Session dates' }),
        metricTile('Fixed-R targets', targetText(dataset.fixed_r_targets), { note: 'Stored for the default replay model' }),
        metricTile('Fixed-R results', countText(dataset.fixed_r_rows)),
        metricTile('Managed results', countText(dataset.managed_rows), { note: 'Break-even, generated on demand' }),
        metricTile('Research runs', countText(dataset.combination_runs), { note: 'Combination Research' }),
        metricTile('Walk-forward runs', countText(dataset.walkforward_runs)),
        metricTile('Stability audits', countText(dataset.stability_runs)),
    );
}

function activityCard(title, entry, rows, { emptyText, emptyHref, emptyLabel }) {
    const card = el('article', 'status-activity');
    card.append(el('h3', '', title));
    if (entry.available === false) {
        card.append(unavailableNote(entry.error));
        return card;
    }
    if (!entry.latest) {
        card.append(el('p', 'status-muted', emptyText));
        card.append(link(emptyHref, emptyLabel, 'status-job-link'));
        return card;
    }
    const latest = entry.latest;
    const heading = el('p', 'status-activity-id');
    heading.append(link(latest.href || emptyHref, rows.id(latest), 'status-id-link'));
    card.append(heading);
    const list = el('dl', 'status-job-meta');
    rows.facts(latest).forEach(([label, value]) => {
        const row = el('div');
        row.append(el('dt', '', label), el('dd', '', value));
        list.append(row);
    });
    card.append(list);
    return card;
}

function renderActivity(activity) {
    const body = section('activity');
    if (guardSection(body, activity)) return;
    const cards = el('div', 'status-activity-grid');
    cards.append(
        activityCard('Latest Combination Research', activity.combination, {
            id: (run) => run.run_id,
            facts: (run) => [
                ['Created', formatDateTime(run.created_at)],
                ['Target', run.target_r === null ? '—' : `${Number(run.target_r)}R`],
                ['Evaluated', countText(run.candidates_evaluated)],
                ['Eligible', countText(run.eligible_candidates)],
                ['Pareto', countText(run.pareto_candidates)],
                ['Runtime', formatDuration(run.runtime_seconds)],
            ],
        }, { emptyText: 'No research run has been saved yet.', emptyHref: '/research/new', emptyLabel: 'Start an experiment' }),
        activityCard('Latest Walk-Forward', activity.walkforward, {
            id: (run) => run.wf_run_id,
            facts: (run) => [
                ['Created', formatDateTime(run.created_at)],
                ['Target', run.target_r === null ? '—' : `${Number(run.target_r)}R`],
                ['Test years', `${run.start_test_year ?? '—'}–${run.end_test_year ?? '—'}`],
                ['Folds', countText(run.total_folds)],
                ['Runtime', formatDuration(run.runtime_seconds)],
            ],
        }, { emptyText: 'No walk-forward run has been saved yet.', emptyHref: '/research/walkforward', emptyLabel: 'Open Walk-Forward' }),
        activityCard('Latest Stability audit', activity.stability, {
            id: (run) => run.stability_run_id,
            facts: (run) => [
                ['Created', formatDateTime(run.created_at)],
                ['Source run', run.source_run_id || '—'],
                ['Scope', run.scope || '—'],
                ['Candidates', countText(run.candidate_count)],
                ['Runtime', formatDuration(run.runtime_seconds)],
            ],
        }, { emptyText: 'No stability audit has been saved yet.', emptyHref: '/research/legacy', emptyLabel: 'Open legacy research runs' }),
    );
    const running = el('div', 'status-running-now');
    running.dataset.section = 'running';
    running.append(el('p', 'status-muted', 'Checking running jobs…'));
    body.replaceChildren(cards, running);
    renderRunningNow(state.lastJobs);
}

function renderRunningNow(jobs) {
    const container = root.querySelector('[data-section="running"]');
    if (!container) return;
    if (!jobs) return;
    const running = jobs.map(describeJob).filter((job) => job.running);
    if (!running.length) {
        container.replaceChildren(el('p', 'status-muted', 'No jobs are running.'));
        return;
    }
    const list = el('ul', 'status-running-list');
    running.forEach((job) => {
        const item = el('li');
        const pct = job.progressPct === null ? '' : ` · ${job.progressPct.toFixed(1)}%`;
        item.append(pill(job.cancelling ? 'warning' : 'running', job.cancelling ? 'Cancelling' : 'Running'), link(job.href, `${job.title}${pct}`));
        list.append(item);
    });
    container.replaceChildren(el('p', 'status-muted', `${running.length} running now`), list);
}

function renderRecentRuns(recent) {
    const body = section('recent_runs');
    const count = document.getElementById('overview-runs-count');
    if (guardSection(body, recent)) {
        count.textContent = UNAVAILABLE;
        return;
    }
    count.textContent = `${recent.runs.length} shown`;
    body.replaceChildren(table([
        {
            label: 'Run',
            render: (run) => {
                const wrap = document.createElement('div');
                wrap.append(link(run.href, run.run_label || run.run_id, 'status-id-link'));
                if (run.run_label && run.run_label !== run.run_id) {
                    const sub = document.createElement('div');
                    sub.className = 'status-run-subid text-muted';
                    sub.style.fontSize = '0.75rem';
                    sub.style.fontFamily = 'monospace';
                    sub.textContent = run.run_id;
                    wrap.append(sub);
                }
                return wrap;
            },
        },
        { label: 'Target', align: 'right', render: (run) => (run.target_r === null ? '—' : `${Number(run.target_r)}R`) },
        { label: 'Discovery', render: (run) => `${run.discovery_start ? formatDate(run.discovery_start) : 'start'} → ${formatDate(run.discovery_end)}` },
        { label: 'Confirmation', render: (run) => `${formatDate(run.confirmation_start)} → ${run.confirmation_end ? formatDate(run.confirmation_end) : 'end'}` },
        { label: 'Evaluated', align: 'right', render: (run) => countText(run.candidates_evaluated) },
        { label: 'Eligible', align: 'right', render: (run) => countText(run.eligible_candidates) },
        { label: 'Pareto', align: 'right', render: (run) => countText(run.pareto_candidates) },
        { label: 'Runtime', align: 'right', render: (run) => formatDuration(run.runtime_seconds) },
    ], recent.runs, { empty: 'No research runs have been saved yet.', caption: 'Recent Combination Research runs' }));
}

function renderHealth(health) {
    const body = section('health');
    if (guardSection(body, health)) return;
    renderChecks(body, health.checks);
}

function renderAllUnavailable(message) {
    ['dataset', 'activity', 'recent_runs', 'health'].forEach((name) => renderUnavailable(section(name), message));
    document.getElementById('overview-runs-count').textContent = UNAVAILABLE;
}

async function loadOverview({ quiet = false } = {}) {
    state.version += 1;
    const version = state.version;
    state.controller?.abort();
    const controller = new AbortController();
    state.controller = controller;
    const status = document.getElementById('overview-status');
    if (!quiet) setBanner(status, 'Loading overview…', 'loading');
    try {
        const data = await fetchJson('/api/overview', { signal: controller.signal });
        if (version !== state.version) return;
        renderDataset(data.dataset);
        renderActivity(data.activity);
        renderRecentRuns(data.recent_runs);
        renderHealth(data.health);
        const attention = (data.health?.checks || []).filter((check) => ['warning', 'error', 'unavailable'].includes(check.status));
        setBanner(
            status,
            attention.length
                ? `Updated ${new Date(data.generated_at).toLocaleTimeString()} · ${attention.length} data health ${attention.length === 1 ? 'check needs' : 'checks need'} attention.`
                : `Updated ${new Date(data.generated_at).toLocaleTimeString()} · all data health checks passed.`,
            attention.length ? 'warning' : 'success',
        );
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.version) return;
        renderAllUnavailable(error.message || 'The overview could not be loaded.');
        setBanner(status, error.message || 'The overview could not be loaded.', 'error');
    }
}

function scheduleJobs(delay) {
    window.clearTimeout(state.jobsTimer);
    state.jobsTimer = null;
    if (document.hidden) return;
    state.jobsTimer = window.setTimeout(refreshJobs, delay);
}

async function refreshJobs() {
    state.jobsVersion += 1;
    const version = state.jobsVersion;
    const body = section('jobs');
    try {
        const summary = await getJobSummary();
        if (version !== state.jobsVersion) return;
        state.lastJobs = summary.jobs;
        if (summary.jobs.length) {
            renderJobs(body, summary.jobs);
            if (summary.failedCount) body.append(el('p', 'status-muted', `${summary.failedCount} job status endpoint(s) could not be read.`));
        } else {
            renderUnavailable(body, 'No job status could be read.');
        }
        renderRunningNow(summary.jobs);
        const running = summary.runningCount > 0;
        // A job that just finished may have added a run or changed counts.
        if (state.wasRunning && !running) loadOverview({ quiet: true });
        state.wasRunning = running;
        scheduleJobs(running ? JOB_POLL_ACTIVE_MS : JOB_POLL_IDLE_MS);
    } catch (error) {
        if (version !== state.jobsVersion) return;
        renderUnavailable(body, error.message || 'Job status could not be read.');
        scheduleJobs(JOB_POLL_IDLE_MS);
    }
}

function refreshAll() {
    loadOverview();
    refreshJobs();
}

if (root) {
    document.getElementById('overview-refresh').addEventListener('click', refreshAll);
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden) refreshJobs();
    });
    window.addEventListener('beforeunload', () => {
        window.clearTimeout(state.jobsTimer);
        state.controller?.abort();
    });
    refreshAll();
}
