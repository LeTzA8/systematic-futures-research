import { readQuery, writeQuery } from '../../core/url.js';
import {
    clearState, el, fetchJson, formatNumber, lensBadges, lensLabel, parsePeriod, periodFilters, periodLabel,
    renderState, setupHref, startCandidateWorkspace,
} from './shared.js';
import { createPropPanel } from './prop.js';
import { renderChart, renderDistribution, renderPathsTable, renderSummaryTable } from './paths-render.js';

// 30-Day Historical Evaluation Window Simulator for the frozen candidate.
// Connects point-in-time sizing, fees, and adverse execution adjustments with calendar paths.

const DESCENDING_FIRST = [
    'gross_terminal_r', 'net_terminal_r', 'gross_max_drawdown_r', 'net_max_drawdown_r',
    'gross_max_runup_r', 'net_max_runup_r', 'trade_count',
];

const query = readQuery();
const stateBox = document.getElementById('paths-state');
const content = document.getElementById('paths-content');
const startsButtons = [...document.querySelectorAll('#paths-starts-buttons button')];
const customInput = document.getElementById('paths-custom-input');
const eligibleCountEl = document.getElementById('paths-eligible-count');
const periodButtons = [...document.querySelectorAll('#paths-period button')];
const riskBudgetInput = document.getElementById('paths-risk-budget');
const feeProfileSelect = document.getElementById('paths-fee-profile');
const penaltyProfileSelect = document.getElementById('paths-penalty-profile');
const netNoticeEl = document.getElementById('paths-net-notice');
const horizonMigrationEl = document.getElementById('paths-horizon-migration');

const state = {
    ctx: null,
    period: parsePeriod(query.period, 'confirmation'),
    starts: query.paths || 'all',
    riskBudget: Number(query.risk_budget_usd) || 300,
    feeProfile: query.fee_profile || 'prop_firm_standard',
    penaltyProfile: query.penalty_profile || query.slippage_profile || 'moderate',
    sort: { key: 'path_id', desc: false },
    data: null,
    version: 0,
    controller: null,
    profilesLoaded: false,
    // 'strategy' (default) or 'prop'. Each mode loads lazily; Strategy re-runs after shared changes made in Prop.
    analysis: query.analysis === 'prop' ? 'prop' : 'strategy',
    strategyStale: true,
};

function renderTable(paths, netSupported) {
    renderPathsTable(paths, netSupported, {
        sort: state.sort,
        setupHrefFor: (setupId) => setupHref(setupId, populationFor()),
    });
}

function syncUrl() {
    writeQuery({
        period: state.period,
        paths: state.starts !== 'all' ? state.starts : null,
        risk_budget_usd: state.riskBudget !== 300 ? state.riskBudget : null,
        fee_profile: state.feeProfile !== 'prop_firm_standard' ? state.feeProfile : null,
        penalty_profile: state.penaltyProfile !== 'moderate' ? state.penaltyProfile : null,
        horizon: null,
    });
    periodButtons.forEach((button) => {
        const active = button.dataset.period === state.period;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    state.ctx?.refreshLinks?.();
}

function syncStartControls() {
    const knownPreset = ['all', '250', '100', '50'].includes(String(state.starts));
    startsButtons.forEach((button) => {
        const active = knownPreset ? button.dataset.starts === String(state.starts) : button.dataset.starts === 'custom';
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    if (customInput) {
        customInput.style.display = knownPreset ? 'none' : 'inline-block';
        if (!knownPreset) customInput.value = String(state.starts);
    }
}

async function loadProfiles() {
    if (state.profilesLoaded) return;
    try {
        const [feeData, slipData] = await Promise.all([
            fetchJson('/api/replay/fee-profiles'),
            fetchJson('/api/replay/slippage-profiles'),
        ]);

        if (feeProfileSelect && feeData?.profiles) {
            feeProfileSelect.replaceChildren(...feeData.profiles.map((p) => {
                const opt = document.createElement('option');
                opt.value = p.name;
                opt.textContent = p.name.replaceAll('_', ' ').toUpperCase();
                return opt;
            }));
            feeProfileSelect.value = state.feeProfile;
        }

        if (penaltyProfileSelect && slipData?.profiles) {
            penaltyProfileSelect.replaceChildren(...slipData.profiles.map((p) => {
                const opt = document.createElement('option');
                opt.value = p.name;
                opt.textContent = p.label || p.name;
                return opt;
            }));
            penaltyProfileSelect.value = state.penaltyProfile;
        }
        state.profilesLoaded = true;
    } catch (e) {
        console.warn('Could not load fee/penalty profiles:', e);
    }
}

function applyEligible(count) {
    state.eligibleCount = Number(count || 0);
    if (eligibleCountEl) {
        eligibleCountEl.textContent = `Eligible historical starts: ${formatNumber(state.eligibleCount)}`;
    }
    startsButtons.forEach((button) => {
        const requested = Number(button.dataset.starts);
        button.disabled = Number.isFinite(requested) && requested > state.eligibleCount;
    });
    if (customInput) customInput.max = String(state.eligibleCount);
}

// Population handed to the Setups navigator from a path row (candidate rule + period bounds).
function populationFor() {
    if (!state.ctx) return null;
    return {
        targetR: state.ctx.run?.target_r,
        filters: [...(state.ctx.candidate?.filters || []), ...periodFilters(state.ctx.run || {}, state.period)],
        direction: state.ctx.lens.direction,
        sourceCandidate: state.ctx.candidateId,
        sourceRun: state.ctx.runId,
        period: state.period,
        sourceBreakEven: state.ctx.lens.breakEven,
        unmanagedWarning: Boolean(state.ctx.lens.breakEven),
    };
}

// A shared control (start points, period, fee, penalty) changed: refresh the active analysis.
function refresh() {
    if (state.analysis === 'prop') {
        state.strategyStale = true;
        prop.markStale();
        syncUrl();
        return;
    }
    loadPaths();
}

async function loadPaths() {
    if (!state.ctx) return;
    const version = ++state.version;
    state.controller?.abort();
    const controller = new AbortController();
    state.controller = controller;

    syncUrl();
    renderState(stateBox, 'loading', 'Simulating 30-Day Historical Paths…', 'Evaluating chronological 30-calendar-day evaluation windows.');
    content.hidden = true;

    const params = new URLSearchParams({
        period_scope: state.period,
        paths: state.starts,
        direction_mode: state.ctx.lens.direction,
        risk_budget_usd: String(state.riskBudget),
        fee_profile: state.feeProfile,
        penalty_profile: state.penaltyProfile,
    });
    if (state.ctx.lens.breakEven) {
        params.set('break_even_trigger_r', String(state.ctx.lens.breakEven));
        params.set('be', String(state.ctx.lens.breakEven));
    }

    try {
        const data = await fetchJson(state.ctx.candidateApi(`/start-paths?${params}`), { signal: controller.signal });
        if (version !== state.version || controller.signal.aborted) return;
        state.data = data;
        clearState(stateBox);
        document.getElementById('paths-semantics')?.replaceChildren(
            el('span', '', 'Showing'),
            ...lensBadges({ direction: data.direction_mode || state.ctx.lens.direction, breakEven: data.break_even_trigger_r ?? state.ctx.lens.breakEven }),
        );
        const dependenceText = document.getElementById('paths-dependence-text');
        if (dependenceText) {
            const coverage = data.available_data_start && data.available_data_end
                ? `; available coverage is ${data.available_data_start} through ${data.available_data_end}`
                : '';
            dependenceText.textContent = `This is descriptive historical analysis, not Monte Carlo. Starts come from the ${data.calendar_source || 'market session calendar'}${coverage}.`;
        }

        applyEligible(data.eligible_start_count);

        // Net notice
        if (netNoticeEl) {
            if (!data.net_supported && data.net_notice) {
                netNoticeEl.hidden = false;
                netNoticeEl.textContent = data.net_notice;
            } else {
                netNoticeEl.hidden = true;
                netNoticeEl.replaceChildren();
            }
        }

        renderSummaryTable(data);
        renderChart(data.representative_paths, data.net_supported);
        renderDistribution(data.terminal_r_distribution, data.non_overlapping_summary, data.net_supported);
        renderTable(data.paths || [], data.net_supported);

        content.hidden = false;
        state.strategyStale = false;
    } catch (error) {
        if (error.name === 'AbortError' || version !== state.version) return;
        if (state.ctx.handleManagedResultsMissing(error)) return;
        renderState(stateBox, 'error', 'Could not simulate 30-day paths', error.message);
    }
}

function wireControls() {
    // Start points buttons
    startsButtons.forEach((btn) => btn.addEventListener('click', () => {
        const val = btn.dataset.starts;
        startsButtons.forEach((b) => b.classList.toggle('active', b === btn));
        if (val === 'custom') {
            customInput.style.display = 'inline-block';
            customInput.focus();
            if (customInput.value) {
                state.starts = customInput.value;
                refresh();
            }
        } else {
            customInput.style.display = 'none';
            state.starts = val;
            refresh();
        }
    }));

    if (customInput) {
        customInput.addEventListener('change', () => {
            const num = parseInt(customInput.value, 10);
            const eligible = Number(state.eligibleCount || state.data?.eligible_start_count || 0);
            if (num > 0 && (!eligible || num <= eligible)) {
                state.starts = String(num);
                refresh();
            } else {
                renderState(stateBox, 'error', 'Invalid start-point count', `Choose a value from 1 to ${eligible || 'the eligible count'}.`);
            }
        });
    }

    // Period buttons
    periodButtons.forEach((btn) => btn.addEventListener('click', () => {
        state.period = btn.dataset.period;
        periodButtons.forEach((b) => b.classList.toggle('active', b === btn));
        refresh();
    }));

    // Execution settings
    if (riskBudgetInput) {
        riskBudgetInput.addEventListener('change', () => {
            const val = parseFloat(riskBudgetInput.value);
            if (val > 0) {
                state.riskBudget = val;
                loadPaths();
            }
        });
    }

    if (feeProfileSelect) {
        feeProfileSelect.addEventListener('change', () => {
            state.feeProfile = feeProfileSelect.value;
            refresh();
        });
    }

    if (penaltyProfileSelect) {
        penaltyProfileSelect.addEventListener('change', () => {
            state.penaltyProfile = penaltyProfileSelect.value;
            refresh();
        });
    }

    // Sortable table headers
    document.querySelectorAll('#paths-table th.sortable').forEach((th) => th.addEventListener('click', () => {
        const key = th.dataset.sort;
        if (state.sort.key === key) {
            state.sort.desc = !state.sort.desc;
        } else {
            state.sort.key = key;
            state.sort.desc = DESCENDING_FIRST.includes(key);
        }
        if (state.data?.paths) {
            renderTable(state.data.paths, state.data.net_supported);
        }
    }));
}

const analysisButtons = [...document.querySelectorAll('#paths-analysis button')];
const strategyBox = document.getElementById('paths-strategy');
const propBox = document.getElementById('paths-prop');
const analysisHint = document.getElementById('paths-analysis-hint');
const riskBudgetField = document.getElementById('paths-risk-budget-field');
const HINTS = {
    strategy: 'How the candidate performed over each historical 30-day window.',
    prop: 'What a prop-style account would have done over each window, under your rulebook and risk policy.',
};

const prop = createPropPanel({
    getCtx: () => state.ctx,
    getShared: () => ({
        period: state.period,
        starts: state.starts,
        feeProfile: state.feeProfile,
        penaltyProfile: state.penaltyProfile,
    }),
    onEligible: applyEligible,
    setupHrefFor: (setupId) => setupHref(setupId, populationFor()),
});

const PROP_URL_KEYS = [
    'rulebook', 'balance', 'target', 'max_loss', 'trailing', 'trail_lock', 'dll', 'min_days',
    'risk_policy', 'divisor', 'floor', 'risk_usd', 'compare', 'run',
];

async function setAnalysis(mode, { initial = false } = {}) {
    state.analysis = mode === 'prop' ? 'prop' : 'strategy';
    analysisButtons.forEach((button) => {
        const active = button.dataset.analysis === state.analysis;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    strategyBox.hidden = state.analysis !== 'strategy';
    propBox.hidden = state.analysis !== 'prop';
    if (riskBudgetField) riskBudgetField.hidden = state.analysis === 'prop';
    if (analysisHint) analysisHint.textContent = HINTS[state.analysis];
    if (state.analysis === 'strategy') {
        prop.abort();
        if (!initial) writeQuery({ analysis: null, ...Object.fromEntries(PROP_URL_KEYS.map((key) => [key, null])) });
        if (state.ctx && state.strategyStale) await loadPaths();
    } else {
        stateBox.hidden = true;
        content.hidden = true;
        if (!initial) writeQuery({ analysis: 'prop' });
        if (state.ctx) await prop.activate();
    }
}

analysisButtons.forEach((button) => button.addEventListener('click', () => {
    if (button.dataset.analysis !== state.analysis) setAnalysis(button.dataset.analysis);
}));

wireControls();
syncStartControls();
setAnalysis(state.analysis, { initial: true });
if (query.horizon && horizonMigrationEl) horizonMigrationEl.hidden = false;

startCandidateWorkspace({
    onLoading() {
        renderState(stateBox, 'loading', 'Loading candidate context…');
    },
    async onContext(ctx) {
        state.ctx = ctx;
        await loadProfiles();
        if (state.analysis === 'prop') await prop.activate();
        else await loadPaths();
    },
    async onLens(ctx) {
        state.ctx = ctx;
        if (state.analysis === 'prop') {
            state.strategyStale = true;
            prop.lensChanged(ctx);
        } else {
            await loadPaths();
        }
    },
    onContextError(ctx, failure) {
        renderState(stateBox, failure.kind, failure.title, failure.message, failure.action);
        content.hidden = true;
    },
});
