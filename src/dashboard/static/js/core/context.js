import { readQuery } from './url.js';

// Shared cross-page URL contract. The legacy dashboard's #slice= state is not part
// of it; pages share state through these names.
export const CONTEXT_KEYS = Object.freeze([
    'scope',
    'run_id',
    'candidate_id',
    'candidate_view',
    'view',
    'sort',
    'order',
    'q',
    'offset',
    'target',
    'target_r',
    'direction',
    'break_even',
    'be',
    'period',
    'horizon',
    'fee_profile',
    'penalty_profile',
    'risk_budget_usd',
    'execution_penalty',
    'risk_budget',
]);

const NUMERIC_KEYS = new Set([
    'target',
    'target_r',
    'break_even',
    'be',
    'horizon',
    'risk_budget',
    'risk_budget_usd',
    'offset',
]);

export function parseDashboardContext(search = window.location.search) {
    const query = readQuery(search);
    const context = {};
    for (const key of CONTEXT_KEYS) {
        if (!(key in query) || query[key] === '') continue;
        if (NUMERIC_KEYS.has(key)) {
            const value = Number(query[key]);
            if (Number.isFinite(value)) context[key] = value;
        } else {
            context[key] = query[key];
        }
    }
    return context;
}

export function serializeDashboardContext(context = {}) {
    const query = new URLSearchParams();
    for (const key of CONTEXT_KEYS) {
        const value = context[key];
        if (value !== null && value !== undefined && value !== '') {
            query.set(key, String(value));
        }
    }
    return query;
}
