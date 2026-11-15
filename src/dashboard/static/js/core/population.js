// URL-safe population state shared by Explorer, Setups, and research links.

const DIRECTIONS = new Set(['original', 'reverse']);
const PERIODS = new Set(['all', 'discovery', 'confirmation']);

function bytesToBinary(bytes) {
    const chunks = [];
    for (let index = 0; index < bytes.length; index += 0x8000) {
        chunks.push(String.fromCharCode(...bytes.subarray(index, index + 0x8000)));
    }
    return chunks.join('');
}

export function encodeBase64UrlJson(value) {
    const json = JSON.stringify(value);
    if (json === undefined) throw new TypeError('Population state must be JSON serializable.');
    const binary = bytesToBinary(new TextEncoder().encode(json));
    return btoa(binary).replaceAll('+', '-').replaceAll('/', '_').replace(/=+$/u, '');
}

export function decodeBase64UrlJson(encoded) {
    if (typeof encoded !== 'string' || !encoded || !/^[A-Za-z0-9_-]+$/u.test(encoded)) return null;
    if (encoded.length % 4 === 1) return null;
    try {
        const base64 = encoded.replaceAll('-', '+').replaceAll('_', '/').padEnd(Math.ceil(encoded.length / 4) * 4, '=');
        const binary = atob(base64);
        const bytes = Uint8Array.from(binary, (character) => character.charCodeAt(0));
        return JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(bytes));
    } catch (_error) {
        return null;
    }
}

function optionalText(state, key) {
    const value = state?.[key];
    if (value === null || value === undefined || value === '') return null;
    return String(value);
}

export function canonicalPopulationState(state = {}) {
    if (!state || typeof state !== 'object' || Array.isArray(state)) return null;
    const target = Number(state.target);
    if (!Number.isFinite(target) || target <= 0 || !Array.isArray(state.filters)) return null;
    const direction = String(state.direction_mode || 'original').toLowerCase();
    if (!DIRECTIONS.has(direction)) return null;

    const canonical = {
        target,
        filters: state.filters,
        direction_mode: direction,
    };
    const sourceCandidate = optionalText(state, 'source_candidate');
    const sourceRun = optionalText(state, 'source_run');
    const period = optionalText(state, 'period');
    if (sourceCandidate) canonical.source_candidate = sourceCandidate;
    if (sourceRun) canonical.source_run = sourceRun;
    if (period && PERIODS.has(period)) canonical.period = period;

    const sourceBreakEven = Number(state.source_break_even);
    if (Number.isFinite(sourceBreakEven) && sourceBreakEven > 0) {
        canonical.source_break_even = sourceBreakEven;
    }
    if (state.unmanaged_warning === true || canonical.source_break_even) {
        canonical.unmanaged_warning = true;
    }
    return canonical;
}

export function encodePopulationState(state) {
    const canonical = canonicalPopulationState(state);
    if (!canonical) throw new TypeError('Invalid population state.');
    return encodeBase64UrlJson(canonical);
}

export function decodePopulationState(encoded) {
    return canonicalPopulationState(decodeBase64UrlJson(encoded));
}

export function buildExplorerHref(state) {
    return `/explorer?state=${encodePopulationState(state)}`;
}

export function buildSetupsHref(state) {
    return `/setups?population=${encodePopulationState(state)}`;
}

export function buildSetupHref(setupId, state = null) {
    const id = String(setupId ?? '').trim();
    if (!id) throw new TypeError('A setup ID is required.');
    const base = `/setups/${encodeURIComponent(id)}`;
    return state ? `${base}?population=${encodePopulationState(state)}` : base;
}
