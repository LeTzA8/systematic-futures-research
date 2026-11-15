import { fetchJson } from './api.js';

const versions = new WeakMap();
const RUNNING = new Set(['PREPARING', 'RUNNING']);

function nextVersion(container) {
    const value = (versions.get(container) || 0) + 1;
    versions.set(container, value);
    return value;
}

function node(tag, className = '', text = '') {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text) element.textContent = text;
    return element;
}

function number(value) {
    return Number(value).toLocaleString();
}

function formatR(value) {
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : ''}${numeric.toFixed(Number.isInteger(numeric) ? 1 : 2)}R`;
}

function render(container, state, title, lines, action = null) {
    const card = node('div', 'managed-results-card');
    card.dataset.state = state;
    card.setAttribute('role', state === 'running' ? 'status' : 'alert');
    card.append(node('strong', '', title));
    lines.filter(Boolean).forEach((line) => card.append(node('span', '', line)));
    if (action) {
        const button = node('button', `btn ${action.kind === 'cancel' ? 'btn-danger' : 'btn-primary'}`, action.label);
        button.type = 'button';
        button.addEventListener('click', action.onClick);
        card.append(button);
    }
    container.replaceChildren(card);
    container.hidden = false;
}

export function isManagedResultsMissing(error) {
    return error?.response?.status === 409 && error?.payload?.reason === 'managed_results_missing';
}

export function clearManagedResults(container) {
    if (!container) return;
    nextVersion(container);
    container.replaceChildren();
    container.hidden = true;
}

export function showManagedResultsUnavailable(container, payload, { onComplete } = {}) {
    if (!container || payload?.reason !== 'managed_results_missing') return;
    const version = nextVersion(container);
    const config = {
        target_r: payload.target_r,
        direction_mode: payload.direction_mode,
        break_even_trigger_r: payload.break_even_trigger_r,
        execution_model_version: payload.execution_model_version || 'v1',
        resolution: payload.resolution || '1m',
    };
    const configurationLines = [
        `Target: ${formatR(config.target_r)}`,
        `Management: BE @ ${formatR(config.break_even_trigger_r)}`,
        `Direction: ${config.direction_mode === 'reverse' ? 'Reverse' : 'Original'}`,
    ];

    const active = () => versions.get(container) === version;

    async function completed() {
        if (!active()) return;
        clearManagedResults(container);
        await onComplete?.();
    }

    async function cancel() {
        try {
            await fetchJson('/api/replay/managed-results/cancel', { method: 'POST' });
            if (active()) render(container, 'cancelled', 'Managed replay cancellation requested', configurationLines);
        } catch (error) {
            if (active()) render(container, 'error', 'Managed replay could not be cancelled', [error.message]);
        }
    }

    function renderRunning(status) {
        const progress = status.total
            ? `${number(status.completed || 0)} / ${number(status.total)} (${Number(status.progress_pct || 0).toFixed(1)}%)`
            : 'Preparing replay...';
        const elapsed = Number(status.elapsed_seconds || 0).toFixed(1);
        const eta = status.estimated_remaining_seconds == null
            ? ''
            : `Estimated remaining: ${Number(status.estimated_remaining_seconds).toFixed(1)}s`;
        render(container, 'running', 'Generating managed results...', [
            ...configurationLines,
            `Progress: ${progress}`,
            `Elapsed: ${elapsed}s`,
            eta,
        ], { label: 'Cancel', kind: 'cancel', onClick: cancel });
    }

    async function poll(initial) {
        let status = initial;
        while (active() && RUNNING.has(String(status.status).toUpperCase())) {
            renderRunning(status);
            await new Promise((resolve) => window.setTimeout(resolve, 750));
            if (!active()) return;
            status = await fetchJson('/api/replay/managed-results/status');
        }
        if (!active()) return;
        if (status.status === 'COMPLETE') return completed();
        if (status.status === 'CANCELLED') {
            render(container, 'cancelled', 'Managed replay was cancelled', configurationLines, {
                label: 'Generate Managed Results', onClick: start,
            });
            return;
        }
        render(container, 'error', 'Managed replay failed', [status.error || status.message, ...configurationLines], {
            label: 'Retry Managed Results', onClick: start,
        });
    }

    async function start() {
        if (!active()) return;
        render(container, 'running', 'Starting managed replay...', configurationLines);
        try {
            const status = await fetchJson('/api/replay/managed-results/run', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(config),
            });
            if (status.status === 'COMPLETE') await completed();
            else await poll(status);
        } catch (error) {
            if (!active()) return;
            render(container, 'error', 'Managed replay could not be started', [error.message, ...configurationLines], {
                label: 'Retry Managed Results', onClick: start,
            });
        }
    }

    render(container, 'missing', 'Break-even results are not generated for this configuration.', configurationLines, {
        label: 'Generate Managed Results', onClick: start,
    });
}
