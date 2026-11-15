import { fetchJson } from '../core/api.js';

export { fetchJson };

export const COMBINATION_RUNNING = new Set([
    'PREPARING', 'BUILDING RULE MATRIX', 'SEARCHING DEPTH 1',
    'SEARCHING DEPTH 2', 'SEARCHING DEPTH 3', 'RANKING',
    'CONFIRMATION', 'PERSISTING',
]);

export function isCombinationRunning(state) {
    return COMBINATION_RUNNING.has(String(state?.status || '').toUpperCase());
}

// Break-even triggers offered as analysis lenses; only those strictly below the run target apply.
export const BREAK_EVEN_THRESHOLDS = Object.freeze([0.5, 0.75, 1, 1.25, 1.5]);

export function breakEvenOptions(targetR) {
    return BREAK_EVEN_THRESHOLDS.filter((value) => value < Number(targetR));
}

// Canonical URL / label form of a break-even trigger: 1 -> "1.0", 0.75 -> "0.75".
export function formatBreakEven(value) {
    const text = String(Number(value));
    return text.includes('.') ? text : `${text}.0`;
}

export function formatRunLabel(run) {
    if (!run) return '';
    if (run.run_label) return run.run_label;
    const config = run.config && typeof run.config === 'object' ? run.config : {};
    const stored = (name) => run[name] ?? config[name];
    const parts = [];
    if (stored('target_r') != null && Number.isFinite(Number(stored('target_r')))) {
        const tr = Number(stored('target_r'));
        parts.push(`${Number.isInteger(tr) ? tr : tr.toFixed(2)}R`);
    }
    if (stored('max_depth') != null) {
        parts.push(`D${stored('max_depth')}`);
    }
    const formatRange = (start, end) => {
        const sYr = start ? String(start).slice(0, 4) : '';
        const eYr = end ? String(end).slice(0, 4) : '';
        if (sYr && eYr) {
            if (sYr === eYr) return sYr;
            if (sYr.length === 4 && eYr.length === 4 && sYr.slice(0, 2) === eYr.slice(0, 2)) {
                return `${sYr}–${eYr.slice(2)}`;
            }
            return `${sYr}–${eYr}`;
        }
        if (eYr) return `→${eYr}`;
        if (sYr) return `${sYr}→`;
        return '';
    };
    const dRange = formatRange(run.discovery_start, run.discovery_end);
    const cRange = formatRange(run.confirmation_start, run.confirmation_end);
    if (dRange && cRange) {
        parts.push(`${dRange} → ${cRange}`);
    } else if (dRange) {
        parts.push(dRange);
    } else if (cRange) {
        parts.push(cRange);
    }
    return parts.join(' · ');
}

export function candidateWorkspaceHref(runId, candidateId, tab = 'summary', lens = {}) {
    const params = new URLSearchParams();
    if (lens.direction === 'reverse') params.set('direction', 'reverse');
    if (lens.breakEven) params.set('be', formatBreakEven(lens.breakEven));
    const path = `/research/runs/${encodeURIComponent(runId)}/candidates/${encodeURIComponent(candidateId)}/${tab}`;
    return params.toString() ? `${path}?${params}` : path;
}

export function formatNumber(value, digits = 0) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return Number(value).toLocaleString(undefined, { minimumFractionDigits: digits, maximumFractionDigits: digits });
}

export function formatPercent(value, digits = 1) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return `${(Number(value) * 100).toFixed(digits)}%`;
}

export function formatDirectPercent(value, digits = 1) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    return `${Number(value).toFixed(digits)}%`;
}

export function formatR(value, digits = 3) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : ''}${numeric.toFixed(digits)}R`;
}

export function formatDuration(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(Number(seconds))) return '—';
    const total = Math.max(0, Math.round(Number(seconds)));
    const hours = Math.floor(total / 3600);
    const minutes = Math.floor((total % 3600) / 60);
    const secs = total % 60;
    if (hours) return `${hours}h ${minutes}m ${secs}s`;
    if (minutes) return `${minutes}m ${secs}s`;
    return `${secs}s`;
}

export function formatTimestamp(value) {
    if (!value) return '—';
    const date = new Date(value);
    return Number.isNaN(date.valueOf()) ? String(value) : date.toLocaleString();
}

export function setStatus(element, message, tone = '') {
    if (!element) return;
    element.textContent = message;
    element.dataset.tone = tone;
}

function progressItem(label, value) {
    const item = document.createElement('div');
    const name = document.createElement('span');
    const content = document.createElement('strong');
    name.textContent = label;
    content.textContent = value;
    item.append(name, content);
    return item;
}

export function renderJobProgress(root, state) {
    if (!root) return;
    const pct = state.status === 'COMPLETE'
        ? 100
        : Math.max(0, Math.min(100, Number(state.progress_pct || 0)));
    const completed = Number(state.completed_work || state.evaluated_combinations || 0);
    const total = Number(state.total_work || 0);
    const eta = state.estimated_remaining_seconds;
    const etaText = state.status === 'COMPLETE'
        ? 'Complete'
        : total > 0 && completed >= total
            ? 'Finalizing…'
            : eta === null || eta === undefined
                ? (isCombinationRunning(state) ? 'Calculating…' : '—')
                : `~${formatDuration(eta)}`;

    const heading = document.createElement('div');
    heading.className = 'research-card-heading';
    const stage = document.createElement('strong');
    stage.textContent = state.stage_label || state.status || 'Ready';
    const percent = document.createElement('strong');
    percent.textContent = `${pct.toFixed(1)}%`;
    heading.append(stage, percent);

    const track = document.createElement('div');
    track.className = 'research-progress-track';
    track.setAttribute('role', 'progressbar');
    track.setAttribute('aria-valuemin', '0');
    track.setAttribute('aria-valuemax', '100');
    track.setAttribute('aria-valuenow', pct.toFixed(1));
    const bar = document.createElement('div');
    bar.className = 'research-progress-bar';
    bar.style.width = `${pct}%`;
    track.appendChild(bar);

    const message = document.createElement('p');
    message.textContent = state.message || '';
    message.className = 'research-note';

    const meta = document.createElement('div');
    meta.className = 'research-progress-meta';
    meta.append(
        progressItem('Evaluated', total > 0 ? `${formatNumber(completed)} / ${formatNumber(total)}` : formatNumber(completed)),
        progressItem('Elapsed', formatDuration(state.elapsed_seconds ?? state.runtime_seconds)),
        progressItem('Estimated remaining', etaText),
        progressItem('Eligible so far', formatNumber(state.eligible_candidates || 0)),
    );
    root.replaceChildren(heading, track, message, meta);
}

export function metric(label, value) {
    const item = document.createElement('div');
    item.className = 'research-metric';
    const name = document.createElement('span');
    name.textContent = label;
    const content = document.createElement('strong');
    content.textContent = value;
    item.append(name, content);
    return item;
}

export function poll(endpoint, onState, interval = 750) {
    let stopped = false;
    let timer = null;
    const tick = async () => {
        if (stopped) return;
        try {
            const state = await fetchJson(endpoint);
            await onState(state);
            if (!stopped && isCombinationRunning(state)) timer = window.setTimeout(tick, interval);
        } catch (error) {
            if (!stopped) timer = window.setTimeout(tick, Math.max(interval, 1500));
        }
    };
    tick();
    return () => { stopped = true; if (timer) window.clearTimeout(timer); };
}
