// Labels and formatting shared by the Automation pages (runs list, run page, result page).

export const esc = (value) => String(value ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

export const STRATEGY_LABELS = {
    fixed_target: 'Fixed Target',
    break_even: 'Break Even',
    r_trail: 'R Trail',
    prev_bar_trail: 'Previous 1m Bar Trail',
    be_then_trail: 'BE → Trail',
    profit_lock: 'Profit Lock',
};
export const TRAIL_MODE_LABELS = { r_distance: 'R distance', prev_bar: 'Previous 1m bar' };
export const DIRECTION_LABELS = { original: 'Original', reverse: 'Reverse' };

export const strategyLabel = (id) => STRATEGY_LABELS[id] || String(id ?? 'Fixed Target');
export const directionLabel = (id) => DIRECTION_LABELS[id] || String(id ?? '—');
export const rText = (value) => (value == null ? '—' : `${Number(value)}R`);
export const usd = (value) => (value == null ? '—' : `$${Number(value).toLocaleString()}`);
export const pct = (value, digits = 1) => (value == null ? '—' : `${Number(value).toFixed(digits)}%`);
export const dllText = (value) => (value == null ? 'Off' : usd(value));

/** The arming / trailing parameters of one deployment, compactly ("BE 1R · trail 1.5R / 0.5R"). */
export function paramText(row) {
    const parts = [];
    if (row.be_arm_r != null) parts.push(`BE ${rText(row.be_arm_r)}`);
    if (row.trail_arm_r != null) {
        const how = row.trail_mode === 'r_distance' ? ` / ${rText(row.trail_distance_r)}` : ' / prev bar';
        parts.push(`trail ${rText(row.trail_arm_r)}${how}`);
    }
    if (row.lock_arm_r != null) parts.push(`lock +${rText(row.lock_r)} @ ${rText(row.lock_arm_r)}`);
    return parts.length ? parts.join(' · ') : '—';
}

export const exitText = (row) => row.exit_label || strategyLabel(row.exit_strategy);

export function researchRunHref(runId) {
    return runId ? `/research/v2/runs/${encodeURIComponent(runId)}` : null;
}

export function researchResultHref(runId, resultId) {
    return runId && resultId ? `/research/v2/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}` : null;
}

/** "Setup · Direction · Risk" for a candidate-shaped object. */
export function candidateText(candidate) {
    const setup = candidate.setup_label || candidate.setup_name || candidate.setup_definition_id || '—';
    const risk = candidate.risk_policy_label || candidate.risk_policy?.label || '—';
    return `${setup} · ${directionLabel(candidate.direction)} · ${risk}`;
}

export const isLegacyRun = (run) => Number(run?.automation_version || 1) < 2;

// ---------------------------------------------------------------------------
// Research → Automation pipelines
// ---------------------------------------------------------------------------

export const PIPELINE_STATUS_LABELS = {
    CREATED: 'Created',
    RESEARCH_RUNNING: 'Research running',
    RESEARCH_FAILED: 'Research failed',
    CANDIDATES_FROZEN: 'Candidates frozen',
    NO_CANDIDATES: 'No candidates',
    COVERAGE_CHECKING: 'Checking replay coverage',
    COVERAGE_REQUIRED: 'Replay coverage required',
    COVERAGE_BUILDING: 'Building replay',
    AUTOMATION_READY: 'Automation ready',
    AUTOMATION_RUNNING: 'Automation running',
    AUTOMATION_FAILED: 'Automation failed',
    COMPLETED: 'Complete',
    CANCELLED: 'Cancelled',
};
export const pipelineStatusLabel = (status) => PIPELINE_STATUS_LABELS[status] || String(status ?? '—');
export const pipelineHref = (id) => `/automation/pipelines/${encodeURIComponent(id)}`;
export const automationRunHref = (id) => (id ? `/automation/runs/${encodeURIComponent(id)}` : null);
