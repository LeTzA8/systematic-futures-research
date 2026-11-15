import { readQuery, writeQuery } from '../../core/url.js';
import { clearState, fetchJson, renderState } from './shared.js';
import { createPropResultsView, money, plain } from './prop-render.js';

export { modeText, money } from './prop-render.js';

// Prop Evaluation analysis inside Candidate 30-Day Paths.
// Runs a stateful prop account over each selected historical 30-day window on the server
// (src/research/prop_simulator.py). This module owns the account / risk configuration, its URL
// state, and rendering. Fee schedule, execution penalty, start selection and period are shared
// with Strategy mode through the host.

const LENS_NOTICE = 'Prop-account simulation is available for Original and Reverse with break-even Off. Break-even is unavailable because exact managed execution-adjusted dollar outcomes (fees and execution penalty) are not stored for it.';

const DEFAULT_RISK = { riskPolicy: 'buffer_divisor', divisor: 3, floor: 300, riskUsd: 300 };
const FALLBACK_RULEBOOK = {
    rulebook_id: 'custom_50k', starting_balance_usd: 50000, profit_target_usd: 3000, max_loss_usd: 2000,
    trailing_mode: 'eod', trailing_lock_threshold_usd: 50000, daily_loss_limit_usd: null, minimum_trading_days: 0,
};

const num = (value) => (value === '' || value === null || value === undefined ? NaN : Number(value));
const isNum = (value) => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));

function byId(id) {
    return document.getElementById(id);
}

export function createPropPanel({ getCtx, getShared, onEligible, setupHrefFor }) {
    const root = byId('paths-prop');
    const stateBox = byId('prop-state');
    const results = byId('prop-results');
    const staleBox = byId('prop-stale');
    const lensNotice = byId('prop-lens-notice');
    const runButton = byId('prop-run');
    const field = {
        rulebook: byId('prop-rulebook'), balance: byId('prop-balance'), target: byId('prop-target'),
        maxLoss: byId('prop-max-loss'), trailing: byId('prop-trailing'), trailLock: byId('prop-trail-lock'),
        dllOn: byId('prop-dll-enabled'), dll: byId('prop-dll'), minDays: byId('prop-min-days'),
        riskPolicy: byId('prop-risk-policy'), divisor: byId('prop-divisor'), floor: byId('prop-floor'),
        riskUsd: byId('prop-risk-usd'), compare: byId('prop-compare'),
    };

    const panel = {
        presets: null,
        cfg: null,
        data: null,
        version: 0,
        controller: null,
        initialized: false,
    };

    const view = createPropResultsView({
        setupHrefFor,
        loadDetail: (startDate, signal) => {
            const ctx = getCtx();
            return fetchJson(ctx.candidateApi(`/prop-paths?${requestParams(ctx, { start_date: startDate })}`), { signal });
        },
    });

    // ---- configuration -------------------------------------------------------------------------

    const presetById = (id) => (panel.presets?.rulebooks || []).find((rb) => rb.rulebook_id === id) || null;

    function cfgFromRulebook(rb, rulebookId) {
        const base = rb || FALLBACK_RULEBOOK;
        return {
            rulebook: rulebookId,
            balance: base.starting_balance_usd,
            target: base.profit_target_usd,
            maxLoss: base.max_loss_usd,
            trailing: base.trailing_mode,
            trailLock: base.trailing_lock_threshold_usd ?? '',
            dllOn: base.daily_loss_limit_usd != null,
            dll: base.daily_loss_limit_usd ?? '',
            minDays: base.minimum_trading_days || 0,
            ...DEFAULT_RISK,
            compare: false,
        };
    }

    function baseFor(rulebookId) {
        return cfgFromRulebook(presetById(rulebookId) || presetById('custom_50k'), rulebookId);
    }

    function cfgFromQuery(query) {
        const ids = (panel.presets?.rulebooks || []).map((rb) => rb.rulebook_id);
        const rulebook = ids.includes(query.rulebook) || query.rulebook === 'custom' ? query.rulebook : 'custom_50k';
        const cfg = baseFor(rulebook);
        const numeric = { balance: 'balance', target: 'target', max_loss: 'maxLoss', min_days: 'minDays', divisor: 'divisor', floor: 'floor', risk_usd: 'riskUsd' };
        for (const [param, key] of Object.entries(numeric)) {
            if (isNum(query[param])) cfg[key] = Number(query[param]);
        }
        const modes = (panel.presets?.trailing_modes || []).map((m) => m.id);
        if (modes.includes(query.trailing)) cfg.trailing = query.trailing;
        if (query.trail_lock === 'none') cfg.trailLock = '';
        else if (isNum(query.trail_lock)) cfg.trailLock = Number(query.trail_lock);
        if (query.dll === 'off') { cfg.dllOn = false; cfg.dll = ''; }
        else if (isNum(query.dll)) { cfg.dllOn = true; cfg.dll = Number(query.dll); }
        if (query.risk_policy === 'fixed') cfg.riskPolicy = 'fixed';
        cfg.compare = query.compare === '1';
        return cfg;
    }

    function writeCfgToControls() {
        const c = panel.cfg;
        field.rulebook.value = c.rulebook;
        field.balance.value = c.balance;
        field.target.value = c.target;
        field.maxLoss.value = c.maxLoss;
        field.trailing.value = c.trailing;
        field.trailLock.value = c.trailLock;
        field.dllOn.checked = c.dllOn;
        field.dll.disabled = !c.dllOn;
        field.dll.value = c.dllOn ? c.dll : '';
        field.minDays.value = c.minDays;
        field.riskPolicy.value = c.riskPolicy;
        field.divisor.value = c.divisor;
        field.floor.value = c.floor;
        field.riskUsd.value = c.riskUsd;
        field.compare.checked = c.compare;
        root.querySelectorAll('[data-risk-field]').forEach((node) => {
            node.hidden = node.dataset.riskField !== c.riskPolicy;
        });
        const explain = byId('prop-risk-explain');
        explain.textContent = c.riskPolicy === 'fixed'
            ? `Every trade risks ${money(c.riskUsd)}, regardless of the account state.`
            : `Risk per trade = max(remaining MLL buffer / ${plain(c.divisor)}, ${money(c.floor)}). The floor is not clamped, so near the failure threshold it can exceed one-third of the remaining buffer.`;
    }

    function readControls() {
        const c = panel.cfg;
        c.rulebook = field.rulebook.value;
        c.balance = num(field.balance.value);
        c.target = num(field.target.value);
        c.maxLoss = num(field.maxLoss.value);
        c.trailing = field.trailing.value;
        c.trailLock = field.trailLock.value === '' ? '' : num(field.trailLock.value);
        c.dllOn = field.dllOn.checked;
        c.dll = c.dllOn ? num(field.dll.value) : '';
        c.minDays = field.minDays.value === '' ? 0 : num(field.minDays.value);
        c.riskPolicy = field.riskPolicy.value;
        c.divisor = num(field.divisor.value);
        c.floor = num(field.floor.value);
        c.riskUsd = num(field.riskUsd.value);
        c.compare = field.compare.checked;
    }

    function validate() {
        const c = panel.cfg;
        const bad = (message) => ({ message });
        if (!(c.balance > 0)) return bad('Starting balance must be a positive number.');
        if (!(c.target > 0)) return bad('Profit target must be a positive number.');
        if (!(c.maxLoss > 0)) return bad('Max loss / MLL must be a positive number.');
        if (c.maxLoss >= c.balance) return bad('Max loss / MLL must be smaller than the starting balance.');
        if (c.trailLock !== '' && !(c.trailLock >= c.balance - c.maxLoss)) return bad('Trail lock level cannot be below the initial failure threshold.');
        if (c.trailLock !== '' && c.trailing === 'static') return bad('A trail lock level only applies to a trailing drawdown mode.');
        if (c.dllOn && !(c.dll > 0)) return bad('Enter a positive daily loss limit or turn it off.');
        if (!(c.minDays >= 0)) return bad('Minimum trading days cannot be negative.');
        if (c.riskPolicy === 'fixed' && !(c.riskUsd > 0)) return bad('Risk per trade must be positive.');
        if (c.riskPolicy !== 'fixed' && !(c.divisor > 0)) return bad('Buffer divisor must be positive.');
        if (c.riskPolicy !== 'fixed' && !(c.floor >= 0)) return bad('Minimum risk cannot be negative.');
        return null;
    }

    function cfgParams() {
        const c = panel.cfg;
        return {
            rulebook: c.rulebook,
            starting_balance_usd: String(c.balance),
            profit_target_usd: String(c.target),
            max_loss_usd: String(c.maxLoss),
            trailing_mode: c.trailing,
            trailing_lock_usd: c.trailLock === '' ? '' : String(c.trailLock),
            daily_loss_limit_usd: c.dllOn ? String(c.dll) : '',
            minimum_trading_days: String(c.minDays || 0),
            risk_policy: c.riskPolicy,
            divisor: String(c.divisor),
            floor_usd: String(c.floor),
            risk_usd: String(c.riskUsd),
        };
    }

    function syncUrl({ run = false } = {}) {
        const c = panel.cfg;
        const base = baseFor(c.rulebook);
        const diff = (key, value, baseline) => (String(value) !== String(baseline) ? value : null);
        writeQuery({
            analysis: 'prop',
            rulebook: c.rulebook !== 'custom_50k' ? c.rulebook : null,
            balance: diff('balance', c.balance, base.balance),
            target: diff('target', c.target, base.target),
            max_loss: diff('max_loss', c.maxLoss, base.maxLoss),
            trailing: diff('trailing', c.trailing, base.trailing),
            trail_lock: String(c.trailLock) !== String(base.trailLock) ? (c.trailLock === '' ? 'none' : c.trailLock) : null,
            dll: c.dllOn !== base.dllOn || (c.dllOn && String(c.dll) !== String(base.dll)) ? (c.dllOn ? c.dll : 'off') : null,
            min_days: diff('min_days', c.minDays, base.minDays),
            risk_policy: c.riskPolicy !== DEFAULT_RISK.riskPolicy ? c.riskPolicy : null,
            divisor: c.divisor !== DEFAULT_RISK.divisor ? c.divisor : null,
            floor: c.floor !== DEFAULT_RISK.floor ? c.floor : null,
            risk_usd: c.riskUsd !== DEFAULT_RISK.riskUsd ? c.riskUsd : null,
            compare: c.compare ? '1' : null,
            run: run ? '1' : null,
        });
    }

    // ---- request helpers -----------------------------------------------------------------------

    function lensSupported(ctx) {
        return !ctx || !ctx.lens.breakEven;
    }

    function requestParams(ctx, extra = {}) {
        const shared = getShared();
        const params = new URLSearchParams({
            period_scope: shared.period,
            paths: shared.starts,
            direction_mode: ctx.lens.direction,
            fee_profile: shared.feeProfile,
            penalty_profile: shared.penaltyProfile,
            ...cfgParams(),
            ...extra,
        });
        if (ctx.lens.breakEven) {
            params.set('be', String(ctx.lens.breakEven));
            params.set('break_even_trigger_r', String(ctx.lens.breakEven));
        }
        return params;
    }

    function showLensNotice(ctx) {
        const supported = lensSupported(ctx);
        lensNotice.hidden = supported;
        lensNotice.textContent = supported ? '' : LENS_NOTICE;
        runButton.disabled = !supported;
        if (!supported) results.hidden = true;
        return supported;
    }

    // ---- run / state ---------------------------------------------------------------------------

    function markStale() {
        if (!panel.initialized) return;
        const hasResults = !results.hidden;
        staleBox.hidden = !hasResults;
        results.classList.toggle('prop-results-stale', hasResults);
        syncUrl({ run: false });
    }

    async function run() {
        const ctx = getCtx();
        if (!ctx || !panel.initialized) return;
        if (!showLensNotice(ctx)) return;
        readControls();
        const problem = validate();
        if (problem) {
            renderState(stateBox, 'error', 'Check the prop account settings', problem.message);
            return;
        }
        const version = ++panel.version;
        panel.controller?.abort();
        const controller = new AbortController();
        panel.controller = controller;
        syncUrl({ run: true });
        view.closeDetail();
        staleBox.hidden = true;
        results.hidden = true;
        results.classList.remove('prop-results-stale');
        runButton.disabled = true;
        renderState(stateBox, 'loading', 'Simulating prop evaluations…', 'Running a stateful account through every selected historical 30-day window.');
        try {
            const compare = panel.cfg.compare ? { compare: 'accounts' } : {};
            const data = await fetchJson(ctx.candidateApi(`/prop-paths?${requestParams(ctx, compare)}`), { signal: controller.signal });
            if (version !== panel.version || controller.signal.aborted) return;
            panel.data = data;
            clearState(stateBox);
            onEligible(data.eligible_start_count);
            if (!data.prop_supported) {
                lensNotice.hidden = false;
                lensNotice.textContent = data.prop_notice || LENS_NOTICE;
                return;
            }
            if (!data.summary) {
                renderState(stateBox, 'empty', 'No eligible historical starts', data.status_message || 'No 30-day windows fit the selected period.');
                return;
            }
            view.render(data);
            results.hidden = false;
        } catch (error) {
            if (error.name === 'AbortError' || version !== panel.version) return;
            if (ctx.handleManagedResultsMissing?.(error)) return;
            renderState(stateBox, 'error', 'Could not run the prop simulation', error.message);
        } finally {
            if (version === panel.version) showLensNotice(getCtx());
        }
    }

    // ---- wiring --------------------------------------------------------------------------------

    function populateStaticOptions() {
        field.trailing.replaceChildren(...(panel.presets?.trailing_modes || []).map((m) => {
            const opt = document.createElement('option');
            opt.value = m.id;
            opt.textContent = m.label;
            return opt;
        }));
    }

    function applyPreset(id) {
        const rb = presetById(id);
        if (!rb) return;
        const keep = { riskPolicy: panel.cfg.riskPolicy, divisor: panel.cfg.divisor, floor: panel.cfg.floor, riskUsd: panel.cfg.riskUsd, compare: panel.cfg.compare };
        panel.cfg = { ...cfgFromRulebook(rb, id), ...keep };
        writeCfgToControls();
    }

    function wire() {
        field.rulebook.addEventListener('change', () => {
            if (field.rulebook.value !== 'custom') applyPreset(field.rulebook.value);
            else panel.cfg.rulebook = 'custom';
            markStale();
        });
        const accountFields = ['balance', 'target', 'maxLoss', 'trailing', 'trailLock', 'dll', 'minDays'];
        accountFields.forEach((key) => field[key].addEventListener('change', () => {
            readControls();
            // Editing any rule makes this an edited / custom rulebook rather than the bundled preset.
            if (panel.cfg.rulebook !== 'custom') {
                const base = baseFor(panel.cfg.rulebook);
                const changed = ['balance', 'target', 'maxLoss', 'trailing', 'minDays'].some((k) => String(panel.cfg[k]) !== String(base[k]))
                    || String(panel.cfg.trailLock) !== String(base.trailLock) || panel.cfg.dllOn !== base.dllOn
                    || (panel.cfg.dllOn && String(panel.cfg.dll) !== String(base.dll));
                if (changed) panel.cfg.rulebook = 'custom';
            }
            writeCfgToControls();
            markStale();
        }));
        field.dllOn.addEventListener('change', () => {
            readControls();
            if (panel.cfg.dllOn && !(panel.cfg.dll > 0)) panel.cfg.dll = 1000;
            if (panel.cfg.rulebook !== 'custom') panel.cfg.rulebook = 'custom';
            writeCfgToControls();
            markStale();
        });
        ['riskPolicy', 'divisor', 'floor', 'riskUsd', 'compare'].forEach((key) => field[key].addEventListener('change', () => {
            readControls();
            writeCfgToControls();
            markStale();
        }));
        runButton.addEventListener('click', run);
    }

    return {
        /** Called when the Prop Evaluation mode becomes visible. */
        async activate() {
            const ctx = getCtx();
            if (!panel.initialized) {
                try {
                    panel.presets = await fetchJson('/api/research/prop/presets');
                } catch (error) {
                    renderState(stateBox, 'error', 'Could not load prop presets', error.message);
                    return;
                }
                populateStaticOptions();
                panel.cfg = cfgFromQuery(readQuery());
                writeCfgToControls();
                wire();
                panel.initialized = true;
                syncUrl({ run: readQuery().run === '1' });
                if (showLensNotice(ctx) && readQuery().run === '1') await run();
                return;
            }
            showLensNotice(ctx);
        },
        /** Shared controls (period, starts, fee, penalty) changed. */
        markStale,
        /** Candidate direction / break-even lens changed. */
        lensChanged(ctx) {
            if (!panel.initialized) return;
            showLensNotice(ctx);
            markStale();
        },
        abort() {
            panel.controller?.abort();
            view.abort();
        },
    };
}
