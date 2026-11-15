import { fetchJson } from '../../core/api.js';
import {
    buildExplorerHref,
    buildSetupHref,
    decodePopulationState,
} from '../../core/population.js';

export { fetchJson };

// Chart resolution is intentionally independent from replay resolution. Every
// numerical setup replay in this workspace must remain on canonical 1m data.
export const REPLAY_RESOLUTION = '1m';

export const STORAGE_KEYS = Object.freeze({
    target: 'bt_setup_target_r',
    riskBudget: 'bt_risk_budget_usd',
    feeProfile: 'bt_fee_profile',
    slippageProfile: 'bt_slippage_profile',
});

export function byId(id) {
    return document.getElementById(id);
}

export function element(tag, className = '', text = null) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== null && text !== undefined) node.textContent = text;
    return node;
}

export function setText(idOrElement, value, fallback = '—') {
    const node = typeof idOrElement === 'string' ? byId(idOrElement) : idOrElement;
    if (node) node.textContent = value === null || value === undefined || value === '' ? fallback : String(value);
}

export function setStatus(node, message = '', tone = '') {
    if (!node) return;
    node.textContent = message;
    if (tone) node.dataset.tone = tone;
    else delete node.dataset.tone;
}

export function setBadge(node, label, tone = '') {
    if (!node) return;
    node.textContent = label || '—';
    if (tone) node.dataset.tone = tone;
    else delete node.dataset.tone;
}

export function number(value, digits = 2, fallback = '—') {
    const parsed = Number(value);
    return Number.isFinite(parsed) ? parsed.toFixed(digits) : fallback;
}

export function money(value, fallback = '—') {
    const parsed = Number(value);
    return Number.isFinite(parsed)
        ? parsed.toLocaleString(undefined, { style: 'currency', currency: 'USD', minimumFractionDigits: 2, maximumFractionDigits: 2 })
        : fallback;
}

export function normalizeSetupId(value) {
    return String(value ?? '').trim();
}

export function isAbortError(error) {
    return error?.name === 'AbortError';
}

export function safeStorageGet(key, fallback = null) {
    try {
        return window.localStorage.getItem(key) ?? fallback;
    } catch (_error) {
        return fallback;
    }
}

export function safeStorageSet(key, value) {
    try {
        if (value === null || value === undefined || value === '') window.localStorage.removeItem(key);
        else window.localStorage.setItem(key, String(value));
    } catch (_error) {
        // Storage is a convenience. The workspace remains usable without it.
    }
}

export function setupIdFromPath(pathname = window.location.pathname) {
    const match = /^\/setups\/([^/]+)\/?$/u.exec(pathname);
    if (!match) return '';
    try {
        return decodeURIComponent(match[1]);
    } catch (_error) {
        return match[1];
    }
}

export function readPopulation(search = window.location.search) {
    const encoded = new URLSearchParams(search).get('population');
    if (!encoded) return { population: null, encoded: null, invalid: false };
    const population = decodePopulationState(encoded);
    return { population, encoded, invalid: population === null };
}

export function populationLabel(population) {
    if (!population) return 'Canonical population';
    const parts = [`+${number(population.target, 2)}R filtered population`];
    if (population.source_candidate) parts.push(population.source_candidate);
    if (population.period && population.period !== 'all') parts.push(population.period);
    if (population.direction_mode === 'reverse') parts.push('reverse direction');
    if (population.source_break_even) parts.push(`source BE @ +${number(population.source_break_even, 2)}R`);
    if (population.unmanaged_warning) parts.push('unmanaged outcomes');
    return parts.join(' · ');
}

export function setupHref(setupId, population = null) {
    return buildSetupHref(normalizeSetupId(setupId), population);
}

export function explorerHref(population = null) {
    return population ? buildExplorerHref(population) : '/explorer';
}

function navigationBody(population, setupId, reviewStatus = null) {
    const body = {
        target_r: population.target,
        filters: population.filters,
        direction_mode: population.direction_mode,
        resolution: REPLAY_RESOLUTION,
    };
    if (setupId) body.setup_id = setupId;
    if (reviewStatus && reviewStatus !== 'all') body.review_status = reviewStatus;
    return body;
}

export async function fetchNavigation(setupId, population, reviewStatus = null, signal = null) {
    const anchor = normalizeSetupId(setupId);
    if (population) {
        return fetchJson('/api/analysis/slice/navigation', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(navigationBody(population, anchor, reviewStatus)),
            signal,
        });
    }
    const params = new URLSearchParams();
    if (anchor) params.set('setup_id', anchor);
    if (reviewStatus && reviewStatus !== 'all') params.set('review_status', reviewStatus);
    const query = params.toString();
    return fetchJson(`/api/setups/navigation${query ? `?${query}` : ''}`, { signal });
}

export async function fetchRandomSetup(population = null, reviewStatus = null, signal = null) {
    if (population) {
        const body = {
            target_r: population.target,
            filters: population.filters,
            direction_mode: population.direction_mode,
            resolution: REPLAY_RESOLUTION,
        };
        if (reviewStatus && reviewStatus !== 'all') body.review_status = reviewStatus;
        return fetchJson('/api/analysis/slice/random', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
            signal,
        });
    }
    const params = new URLSearchParams();
    if (reviewStatus && reviewStatus !== 'all') params.set('review_status', reviewStatus);
    const query = params.toString();
    return fetchJson(`/api/setups/random${query ? `?${query}` : ''}`, { signal });
}

export function fetchSetup(setupId, signal) {
    return fetchJson(`/api/setup/${encodeURIComponent(setupId)}`, { signal });
}

export function fetchBars(setupId, { timeframe, lookback, lookforward }, signal) {
    const params = new URLSearchParams({
        timeframe,
        lookback: String(lookback),
        lookforward: String(lookforward),
    });
    return fetchJson(`/api/setup/${encodeURIComponent(setupId)}/bars?${params}`, { signal });
}

export function fetchReplay(setupId, controls, signal) {
    const params = new URLSearchParams({
        target_r: String(controls.targetR),
        resolution: REPLAY_RESOLUTION,
    });
    if (Number.isFinite(controls.riskBudget) && controls.riskBudget > 0) {
        params.set('risk_budget_usd', String(controls.riskBudget));
    }
    if (controls.feeProfile && controls.feeProfile !== 'none') {
        params.set('fee_profile', controls.feeProfile);
    }
    if (controls.slippageProfile && controls.slippageProfile !== 'none') {
        params.set('slippage_profile', controls.slippageProfile);
    }
    return fetchJson(`/api/replay/fixed-r/${encodeURIComponent(setupId)}?${params}`, { signal });
}

export function fetchExecutionProfiles(signal) {
    return Promise.all([
        fetchJson('/api/replay/fee-profiles', { signal }),
        fetchJson('/api/replay/slippage-profiles', { signal }),
    ]);
}

export function saveSetupReview(setupId, review, signal) {
    return fetchJson(`/api/setup/${encodeURIComponent(setupId)}/review`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(review),
        signal,
    });
}
