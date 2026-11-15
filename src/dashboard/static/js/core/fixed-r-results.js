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
    const card = node('div', 'managed-results-card fixed-r-results-card');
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

export function isFixedRResultsMissing(payload) {
    if (!payload) return false;
    if (['fixed_r_missing', 'fixed_r_results_missing'].includes(payload.reason)) return true;
    if (payload.available === false && typeof payload.message === 'string') {
        return payload.message.includes('not been generated') || payload.message.includes('Evaluate all setups');
    }
    return false;
}

export function clearFixedRResults(container) {
    if (!container) return;
    nextVersion(container);
    container.replaceChildren();
    container.hidden = true;
}

export function showFixedRResultsUnavailable(container, payload, { onComplete } = {}) {
    if (!container || !isFixedRResultsMissing(payload)) return;
    const version = nextVersion(container);
    const config = {
        target_r: Number(payload.target_r ?? payload.target ?? 2.0),
        execution_model_version: payload.execution_model_version || 'v1',
        resolution: payload.resolution || '1m',
    };
    const configurationLines = [
        `Target: ${formatR(config.target_r)}`,
        `Resolution: ${config.resolution}`,
        `Model: ${config.execution_model_version}`,
    ];

    const active = () => versions.get(container) === version;

    async function completed() {
        if (!active()) return;
        clearFixedRResults(container);
        await onComplete?.();
    }

    async function cancel() {
        try {
            await fetchJson('/api/replay/fixed-r/cancel', { method: 'POST' });
            if (active()) render(container, 'cancelled', 'Fixed-R replay cancellation requested', configurationLines);
        } catch (error) {
            if (active()) render(container, 'error', 'Fixed-R replay could not be cancelled', [error.message]);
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
        render(container, 'running', `Generating Fixed-R results for ${formatR(config.target_r)}...`, [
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
            status = await fetchJson('/api/replay/fixed-r/status');
        }
        if (!active()) return;
        if (status.status === 'COMPLETE') return completed();
        if (status.status === 'CANCELLED') {
            render(container, 'cancelled', 'Fixed-R replay was cancelled', configurationLines, {
                label: 'Generate Fixed-R Results', onClick: start,
            });
            return;
        }
        render(container, 'error', 'Fixed-R replay failed', [status.error || status.message, ...configurationLines], {
            label: 'Retry Fixed-R Results', onClick: start,
        });
    }

    async function start() {
        if (!active()) return;
        render(container, 'running', `Starting Fixed-R replay for ${formatR(config.target_r)}...`, configurationLines);
        try {
            const status = await fetchJson('/api/replay/fixed-r/generate', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(config),
            });
            if (status.status === 'COMPLETE') await completed();
            else await poll(status);
        } catch (error) {
            if (!active()) return;
            render(container, 'error', 'Fixed-R replay could not be started', [error.message, ...configurationLines], {
                label: 'Retry Fixed-R Results', onClick: start,
            });
        }
    }

    render(container, 'missing', `Fixed-R results for ${formatR(config.target_r)} have not been generated.`, configurationLines, {
        label: 'Generate Fixed-R Results', onClick: start,
    });
}
