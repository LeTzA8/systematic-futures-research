import { fetchJson } from './api.js';

// `label` is the short text of the shell indicator; `title` names the job on the Overview
// and System pages. system_status.JOB_DEFINITIONS repeats this table (a test pins them).
const STATUS_ENDPOINTS = Object.freeze([
    { kind: 'research_v2', label: 'Research', title: 'Research', href: '/research', endpoint: '/api/research/v2/status' },
    { kind: 'research', label: 'Research job', title: 'Combination Research', href: '/research/new', endpoint: '/api/research/combinations/status' },
    { kind: 'stability', label: 'Stability job', title: 'Stability audit', href: '/research/legacy', endpoint: '/api/research/stability/status' },
    { kind: 'walkforward', label: 'Walk-Forward job', title: 'Walk-Forward', href: '/research/walkforward', endpoint: '/api/research/walkforward/status' },
    { kind: 'managed_replay', label: 'Managed replay job', title: 'Managed replay', href: '/research/legacy', endpoint: '/api/replay/managed-results/status' },
    { kind: 'fixed_r', label: 'Fixed-R replay job', title: 'Fixed-R replay', href: '/explorer', endpoint: '/api/replay/fixed-r/status' },
    { kind: 'automation', label: 'Automation', title: 'Automation', href: '/automation', endpoint: '/api/automation/status' },
    { kind: 'replay_coverage', label: 'Replay coverage', title: 'Replay coverage build', href: '/automation/new', endpoint: '/api/automation/coverage/build/status' },
    { kind: 'pipeline', label: 'Research → Automation', title: 'Research → Automation', href: '/automation/pipelines', endpoint: '/api/automation/pipelines/status' },
    { kind: 'signal_validation', label: 'Signal Validation', title: 'Signal Validation', href: '/research/signal-validation', endpoint: '/api/research/signal-validation/status' },
    { kind: 'baseline', label: 'Baseline Comparison', title: 'Baseline Comparison', href: '/automation', endpoint: '/api/automation/baseline/status' },
    { kind: 'exit_diagnostic', label: 'Exit Policy Diagnostic', title: 'Exit Policy Diagnostic', href: '/automation', endpoint: '/api/automation/exit-diagnostic/status' },
    { kind: 'sensitivity', label: 'Simulator Sensitivity', title: 'Simulator Sensitivity', href: '/automation', endpoint: '/api/automation/sensitivity/status' },
    { kind: 'next_bar_be', label: 'S3 Next-Bar BE', title: 'S3 Next-Bar BE', href: '/automation', endpoint: '/api/automation/next-bar-be/status' },
    { kind: 'nested_walkforward', label: 'Nested Walk-Forward', title: 'Nested Walk-Forward Validation', href: '/research/walkforward-validation', endpoint: '/api/research/nested-walkforward/status' },
]);

const TERMINAL_STATUSES = new Set(['IDLE', 'COMPLETE', 'FAILED', 'CANCELLED']);

export function isRunningStatus(status) {
    return Boolean(status) && !TERMINAL_STATUSES.has(String(status).toUpperCase());
}

// A running pipeline orchestrates other jobs (Research, a coverage build, Automation): the indicator names the pipeline, not its child.
export function pickActiveJob(jobs) {
    return jobs.find((job) => job.kind === 'pipeline' && describeJob(job).running) || jobs.find((job) => describeJob(job).running);
}

export async function getJobSummary() {
    const results = await Promise.allSettled(STATUS_ENDPOINTS.map(async (definition) => ({
        ...definition,
        state: await fetchJson(definition.endpoint),
    })));
    const jobs = results.filter((result) => result.status === 'fulfilled').map((result) => result.value);
    const failedCount = results.length - jobs.length;
    return {
        runningCount: jobs.filter((job) => isRunningStatus(job.state.status)).length,
        failedCount,
        jobs,
        statuses: jobs.map((job) => job.state),
    };
}

function finite(value) {
    if (value === null || value === undefined || value === '') return null;
    const number = Number(value);
    return Number.isFinite(number) ? number : null;
}

// Each manager reports its own configuration shape; this reduces them to one readable line.
function summarizeConfig(config) {
    if (!config || typeof config !== 'object') return '';
    const parts = [];
    const target = finite(config.target_r);
    if (target !== null) parts.push(`${target}R`);
    if (config.direction_mode) parts.push(String(config.direction_mode));
    const breakEven = finite(config.break_even_trigger_r);
    if (breakEven !== null) parts.push(`BE ${breakEven}R`);
    if (config.scope) parts.push(`${config.scope} scope`);
    if (config.source_run_id) parts.push(`source ${config.source_run_id}`);
    const depth = finite(config.max_depth);
    if (depth !== null) parts.push(`depth ${depth}`);
    if (config.discovery_end) parts.push(`discovery to ${config.discovery_end}`);
    if (config.start_test_year && config.end_test_year) parts.push(`test years ${config.start_test_year}–${config.end_test_year}`);
    return parts.join(' · ');
}

// One shape for every job, whether it came from getJobSummary() (the browser polled the
// status endpoints) or from /api/system/status (the server read the managers): both carry
// the same `state` payload, so a card renders identically on Overview and System.
export function describeJob(job) {
    const state = job.state || {};
    const jobState = state.job_state || (isRunningStatus(state.status) ? 'running' : String(state.status || 'IDLE').toLowerCase());
    const running = jobState === 'running' || jobState === 'cancelling';
    return {
        kind: job.kind,
        title: job.title || job.label,
        jobState,
        running,
        cancelling: jobState === 'cancelling',
        stage: state.stage_label || state.status || 'Idle',
        message: state.message || '',
        config: summarizeConfig(state.config),
        progressPct: finite(state.progress_pct),
        elapsedSeconds: finite(state.elapsed_seconds) ?? finite(state.runtime_seconds),
        etaSeconds: running ? finite(state.estimated_remaining_seconds) : null,
        startedAt: state.started_at || null,
        completedAt: state.completed_at || null,
        error: state.error || null,
        href: state.workspace_href || job.href,
    };
}
