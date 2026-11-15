// DOM helpers shared by the Overview and System pages. Everything is built with
// textContent / createElement so API strings are never interpreted as markup.
import { formatDuration } from './format.js';
import { describeJob } from './jobs.js';

export const UNAVAILABLE = 'Unavailable';

const JOB_STATE_LABELS = Object.freeze({
    idle: 'Idle',
    running: 'Running',
    cancelling: 'Cancelling',
    failed: 'Failed',
    complete: 'Complete',
    cancelled: 'Cancelled',
});

// Pill colour family per job state (see status.css `data-status`).
const JOB_STATE_STATUS = Object.freeze({
    idle: 'idle',
    running: 'running',
    cancelling: 'warning',
    failed: 'error',
    complete: 'ok',
    cancelled: 'unavailable',
});

export function el(tag, className = '', text = '') {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== '') element.textContent = text;
    return element;
}

// A real zero stays "0"; a metric the server could not determine (null) is "Unavailable".
export function countText(value) {
    if (value === null || value === undefined || value === '' || !Number.isFinite(Number(value))) return UNAVAILABLE;
    return Number(value).toLocaleString();
}

export function setBanner(element, message, tone = '') {
    if (!element) return;
    element.textContent = message;
    element.dataset.tone = tone;
}

export function pill(status, text) {
    const element = el('span', 'status-pill', text);
    element.dataset.status = status;
    return element;
}

export function metricTile(label, value, { note = '' } = {}) {
    const tile = el('div', 'status-metric');
    tile.append(el('span', '', label), el('strong', '', value));
    if (value === UNAVAILABLE) tile.dataset.state = 'unavailable';
    if (note) tile.append(el('small', '', note));
    return tile;
}

export function unavailableNote(message) {
    const block = el('p', 'status-unavailable');
    block.append(el('strong', '', UNAVAILABLE), document.createTextNode(message ? ` — ${message}` : ''));
    return block;
}

export function renderUnavailable(container, message) {
    if (!container) return;
    container.replaceChildren(unavailableNote(message));
}

// A section the server marked unavailable renders as such; returns true when it did.
export function guardSection(container, section) {
    if (!section || section.available === false) {
        renderUnavailable(container, section?.error || 'This section could not be loaded.');
        return true;
    }
    return false;
}

export function keyValueList(pairs) {
    const list = el('dl', 'status-kv');
    pairs.forEach(([label, value]) => {
        const row = el('div');
        const term = el('dt', '', label);
        const detail = el('dd', '', value === null || value === undefined || value === '' ? '—' : String(value));
        if (value === UNAVAILABLE) detail.dataset.state = 'unavailable';
        row.append(term, detail);
        list.append(row);
    });
    return list;
}

// columns: [{ label, align?: 'left'|'right', render(row) -> string | Node }]
export function table(columns, rows, { empty = 'Nothing to show.', caption = '' } = {}) {
    const wrap = el('div', 'status-table-wrap');
    const element = el('table');
    if (caption) element.append(el('caption', 'status-visually-hidden', caption));
    const head = element.createTHead().insertRow();
    columns.forEach((column) => {
        const th = el('th', '', column.label);
        th.scope = 'col';
        if (column.align === 'right') th.dataset.align = 'right';
        head.append(th);
    });
    const body = element.createTBody();
    if (!rows.length) {
        const cell = body.insertRow().insertCell();
        cell.colSpan = columns.length;
        cell.className = 'status-empty';
        cell.textContent = empty;
    }
    rows.forEach((row) => {
        const tr = body.insertRow();
        columns.forEach((column) => {
            const td = tr.insertCell();
            if (column.align === 'right') td.dataset.align = 'right';
            const content = column.render(row);
            if (content instanceof Node) td.append(content);
            else td.textContent = content === null || content === undefined || content === '' ? '—' : String(content);
        });
    });
    wrap.append(element);
    return wrap;
}

export function link(href, text, className = '') {
    const anchor = el('a', className, text);
    anchor.href = href;
    return anchor;
}

export function renderChecks(container, checks) {
    const list = el('ul', 'status-checks');
    checks.forEach((check) => {
        const item = el('li', 'status-check');
        item.dataset.status = check.status;
        item.dataset.check = check.id;
        const head = el('div', 'status-check-head');
        head.append(el('strong', '', check.label), pill(check.status, check.state_label));
        item.append(head);
        if (check.detail) item.append(el('p', '', check.detail));
        if (check.note) item.append(el('p', 'status-check-note', check.note));
        list.append(item);
    });
    container.replaceChildren(list);
}

function jobMeta(label, value) {
    const row = el('div');
    row.append(el('dt', '', label), el('dd', '', value));
    return row;
}

function jobCard(job) {
    const details = describeJob(job);
    const card = el('li', 'status-job');
    card.dataset.jobKind = details.kind;
    card.dataset.jobState = details.jobState;

    const head = el('div', 'status-job-head');
    head.append(
        el('strong', '', details.title),
        pill(JOB_STATE_STATUS[details.jobState] || 'idle', JOB_STATE_LABELS[details.jobState] || details.jobState),
    );
    card.append(head);
    if (details.jobState === 'idle') return card;

    const summary = details.running ? [details.stage, details.message].filter(Boolean).join(' · ') : details.message;
    if (summary) card.append(el('p', 'status-job-message', summary));
    if (details.error && details.error !== details.message) card.append(el('p', 'status-job-error', details.error));
    if (details.config) card.append(el('p', 'status-job-config', `Configuration: ${details.config}`));

    if (details.running && details.progressPct !== null) {
        const pct = Math.max(0, Math.min(100, details.progressPct));
        const track = el('div', 'status-progress');
        track.setAttribute('role', 'progressbar');
        track.setAttribute('aria-label', `${details.title} progress`);
        track.setAttribute('aria-valuemin', '0');
        track.setAttribute('aria-valuemax', '100');
        track.setAttribute('aria-valuenow', pct.toFixed(1));
        const bar = el('div', 'status-progress-bar');
        bar.style.width = `${pct}%`;
        track.append(bar);
        card.append(track);
    }

    const meta = el('dl', 'status-job-meta');
    if (details.progressPct !== null && details.running) meta.append(jobMeta('Progress', `${details.progressPct.toFixed(1)}%`));
    meta.append(jobMeta('Elapsed', formatDuration(details.elapsedSeconds)));
    if (details.running) meta.append(jobMeta('ETA', details.etaSeconds === null ? '—' : `~${formatDuration(details.etaSeconds)}`));
    card.append(meta);
    card.append(link(details.href, details.running ? 'Open progress view' : 'Open workspace', 'status-job-link'));
    return card;
}

// jobs: [{ kind, title, label, href, state }] from getJobSummary() or /api/system/status.
export function renderJobs(container, jobs) {
    if (!jobs.length) {
        renderUnavailable(container, 'No job status could be read.');
        return;
    }
    const order = { running: 0, cancelling: 0, failed: 1, complete: 2, cancelled: 3, idle: 4 };
    const sorted = [...jobs].sort((a, b) => (order[describeJob(a).jobState] ?? 5) - (order[describeJob(b).jobState] ?? 5));
    const list = el('ul', 'status-jobs');
    sorted.forEach((job) => list.append(jobCard(job)));
    container.replaceChildren(list);
}
