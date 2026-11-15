import {
    byId,
    element,
    explorerHref,
    fetchExecutionProfiles,
    fetchReplay,
    fetchSetup,
    isAbortError,
    money,
    normalizeSetupId,
    number,
    readPopulation,
    safeStorageGet,
    safeStorageSet,
    setBadge,
    setStatus,
    setText,
    setupHref,
    setupIdFromPath,
    STORAGE_KEYS,
} from './shared.js';
import { createSetupNavigator } from './navigator.js';
import { createSetupCharts } from './charts.js';
import { createSetupReview } from './review.js';
import {
    clearFixedRResults,
    isFixedRResultsMissing,
    showFixedRResultsUnavailable,
} from '../../core/fixed-r-results.js';

const root = byId('setups-workspace');

if (root) {
    const landing = byId('setups-landing');
    const landingStatus = byId('setups-landing-status');
    const detailShell = byId('setups-detail-shell');
    const detailContent = byId('setup-detail-content');
    const pageStatus = byId('setup-page-state');
    const returnLink = byId('setups-return-explorer');
    const replayStatus = byId('setup-replay-status');
    const fixedRCard = byId('setup-fixed-r-card');
    const targetControl = byId('setup-target-r');
    const riskControl = byId('setup-risk-budget');
    const feeControl = byId('setup-fee-profile');
    const slippageControl = byId('setup-slippage-profile');

    // The Setup this opportunity was opened from (a match link carries it); kept in the URL across prev/next navigation.
    const fromSetup = new URLSearchParams(window.location.search).get('from_setup') || '';
    const populationRead = readPopulation();
    const state = {
        population: populationRead.population,
        setup: null,
        setupVersion: 0,
        setupController: null,
        replayVersion: 0,
        replayController: null,
        profileVersion: 0,
        profileController: null,
    };

    function setPopulation(population) {
        state.population = population;
        navigator.setPopulation(population);
        returnLink.href = explorerHref(population);
        returnLink.hidden = !population;                    // Explorer is a hidden legacy page: offered only when it supplied the population
    }

    function updateUrl(setupId, replace) {
        let href = setupHref(setupId, state.population);
        if (fromSetup) href += `${href.includes('?') ? '&' : '?'}from_setup=${encodeURIComponent(fromSetup)}`;
        if (replace) window.history.replaceState({}, '', href);
        else window.history.pushState({}, '', href);
    }

    function clearReplay() {
        clearFixedRResults(fixedRCard);
        [
            'setup-replay-fill-price', 'setup-replay-fill-time', 'setup-replay-stop',
            'setup-replay-target', 'setup-replay-exit-time', 'setup-replay-exit-reason',
            'setup-replay-contracts', 'setup-replay-planned-risk', 'setup-replay-unused-budget',
            'setup-replay-gross-pnl', 'setup-replay-fees', 'setup-replay-net',
        ].forEach((id) => setText(id, null));
        setBadge(byId('setup-replay-outcome'), '—');
    }

    function renderMetadata(setup) {
        setText('setup-title', setup.setup_id);
        setText('setup-session-date', setup.session_date ? 'Session ' + String(setup.session_date).slice(0, 10) : null);
        const side = String(setup.side || '').toUpperCase();
        setBadge(byId('setup-side-badge'), side, side.toLowerCase());
        const instrument = setup.instrument_contract
            ? setup.instrument + ' · ' + setup.instrument_contract
            : setup.instrument;
        setText('setup-instrument', instrument);
        setText('setup-entry-price', number(setup.entry_price, 2));
        setText('setup-stop-price', number(setup.structural_stop_price, 2));
        setText('setup-risk-points', setup.risk_points == null ? null : number(setup.risk_points, 2) + ' pts');
        setText('setup-risk-ticks', setup.risk_ticks == null ? null : String(setup.risk_ticks) + ' ticks');
        setText('setup-signal-time', setup.signal_ts_sgt);
        setText('setup-confirm-time', setup.confirm_ts_sgt);
        setText('setup-order-time', setup.order_creation_ts_sgt);
    }

    function renderFeatures(setup) {
        const panel = setup.feature_panel;
        const grid = byId('setup-features-grid');
        grid.replaceChildren();
        if (!panel || panel.setup_id !== setup.setup_id) {
            setText('setup-features-version', null, '');
            setStatus(byId('setup-features-state'), 'Setup features are unavailable for this setup.', 'warning');
            return;
        }
        setText('setup-features-version', panel.feature_version || '', '');
        setStatus(
            byId('setup-features-state'),
            panel.message || (panel.available ? '' : 'Stored setup features are unavailable.'),
            panel.available ? '' : 'warning',
        );
        (panel.groups || []).forEach((group) => {
            const card = element('article', 'setups-feature-group');
            card.append(element('h3', '', group.category));
            (group.items || []).forEach((item) => {
                const row = element('div', 'setups-feature-row');
                const label = element('span', '', item.label);
                const value = element('strong', '', item.display || '—');
                value.dataset.field = item.field;
                value.dataset.null = String(item.value === null || item.value === undefined);
                const source = item.source === 'canonical' ? ' Canonical setup row.' : '';
                const missing = item.value == null && item.null_hint ? ' ' + item.null_hint : '';
                row.title = (item.description || '') + source + missing;
                row.append(label, value);
                card.append(row);
            });
            grid.append(card);
        });
    }

    function currentReplayControls() {
        return {
            targetR: Number(targetControl.value),
            riskBudget: Number(riskControl.value),
            feeProfile: feeControl.value,
            slippageProfile: slippageControl.value,
        };
    }

    function renderReplay(result) {
        const outcome = result.outcome || 'NO_DATA';
        const tone = outcome === 'WIN' ? 'win' : outcome === 'LOSS' ? 'loss' : outcome === 'AMBIGUOUS' ? 'ambiguous' : '';
        setBadge(byId('setup-replay-outcome'), outcome.replaceAll('_', ' '), tone);
        setText('setup-replay-fill-price', result.fill_price == null ? null : number(result.fill_price, 2));
        setText('setup-replay-fill-time', result.fill_time_clock_sgt);
        setText('setup-replay-stop', result.structural_stop_price == null ? null : number(result.structural_stop_price, 2));
        setText('setup-replay-target', result.target_price == null ? null : number(result.target_price, 2));
        setText('setup-replay-exit-time', result.exit_time_clock_sgt);
        setText('setup-replay-exit-reason', result.exit_reason);

        const sizing = result.position_sizing;
        setText('setup-replay-contracts', sizing ? sizing.contracts : null);
        setText('setup-replay-planned-risk', sizing ? money(sizing.planned_position_risk_usd) : null);
        setText('setup-replay-unused-budget', sizing ? money(sizing.unused_risk_budget_usd) : null);

        const fees = result.fee_calculation;
        const allIn = result.side_by_side?.net_fee_slippage;
        const rawR = outcome === 'WIN'
            ? Number(result.effective_target_r ?? result.target_r)
            : outcome === 'LOSS' ? -1 : null;
        setText('setup-replay-gross-pnl', fees?.gross_pnl_usd == null ? null : money(fees.gross_pnl_usd));
        setText('setup-replay-fees', fees?.total_fee_usd == null ? null : money(fees.total_fee_usd));
        const netPnl = allIn?.net_pnl_usd ?? fees?.net_pnl_usd;
        const netR = allIn?.net_r ?? fees?.net_r ?? rawR;
        setText(
            'setup-replay-net',
            netPnl == null && netR == null
                ? null
                : (netPnl == null ? '—' : money(netPnl)) + ' / ' + (netR == null ? '—' : number(netR, 3) + 'R'),
        );
    }

    async function loadReplay(setupId = state.setup?.setup_id) {
        if (!setupId) return;
        const controls = currentReplayControls();
        if (!Number.isFinite(controls.targetR) || controls.targetR <= 0) {
            setStatus(replayStatus, 'Target R must be a positive number.', 'error');
            return;
        }
        if (!Number.isFinite(controls.riskBudget) || controls.riskBudget <= 0) {
            setStatus(replayStatus, 'Risk budget must be a positive number.', 'error');
            return;
        }
        const version = ++state.replayVersion;
        state.replayController?.abort();
        const controller = new AbortController();
        state.replayController = controller;
        clearReplay();
        setStatus(replayStatus, 'Loading canonical 1m stored replay…', 'loading');
        try {
            const result = await fetchReplay(setupId, controls, controller.signal);
            if (controller.signal.aborted || version !== state.replayVersion || state.setup?.setup_id !== setupId) return;
            renderReplay(result);
            setStatus(replayStatus, 'Canonical 1m replay loaded. Chart timeframe is display-only.', 'success');
        } catch (error) {
            if (isAbortError(error) || version !== state.replayVersion) return;
            if (isFixedRResultsMissing(error.payload)) {
                setStatus(replayStatus, 'Stored replay results are required for this target.', 'warning');
                showFixedRResultsUnavailable(fixedRCard, error.payload, {
                    onComplete: () => loadReplay(setupId),
                });
                return;
            }
            setStatus(replayStatus, 'Replay could not be loaded: ' + error.message, 'error');
        }
    }

    function persistReplayControls() {
        safeStorageSet(STORAGE_KEYS.target, targetControl.value);
        safeStorageSet(STORAGE_KEYS.riskBudget, riskControl.value);
        safeStorageSet(STORAGE_KEYS.feeProfile, feeControl.value);
        safeStorageSet(STORAGE_KEYS.slippageProfile, slippageControl.value);
    }

    function addOptions(select, profiles, labelFor) {
        const selected = safeStorageGet(
            select === feeControl ? STORAGE_KEYS.feeProfile : STORAGE_KEYS.slippageProfile,
            'none',
        );
        (profiles || []).forEach((profile) => {
            const option = element('option', '', labelFor(profile));
            option.value = profile.name;
            select.append(option);
        });
        select.value = [...select.options].some((option) => option.value === selected) ? selected : 'none';
    }

    async function loadProfiles() {
        const version = ++state.profileVersion;
        state.profileController?.abort();
        const controller = new AbortController();
        state.profileController = controller;
        try {
            const [fees, slippage] = await fetchExecutionProfiles(controller.signal);
            if (controller.signal.aborted || version !== state.profileVersion) return;
            addOptions(feeControl, fees.profiles, (profile) => profile.name + ' · ' + profile.description);
            addOptions(slippageControl, slippage.profiles, (profile) => profile.label || profile.name);
        } catch (error) {
            if (!isAbortError(error) && version === state.profileVersion) {
                setStatus(replayStatus, 'Execution profiles are unavailable; using reference execution.', 'warning');
            }
        }
    }

    function showLanding(message = 'Enter a setup ID to begin.', tone = '') {
        state.setupVersion += 1;
        state.setupController?.abort();
        state.replayVersion += 1;
        state.replayController?.abort();
        state.setup = null;
        landing.hidden = false;
        detailShell.hidden = true;
        detailContent.hidden = true;
        setStatus(landingStatus, message, tone);
        document.title = 'Setups · Backtest Research Dashboard';
    }

    async function openSetup(rawSetupId, { replace = false, updateHistory = true } = {}) {
        const setupId = normalizeSetupId(rawSetupId);
        if (!setupId) {
            showLanding();
            return false;
        }
        if (updateHistory) updateUrl(setupId, replace);
        const version = ++state.setupVersion;
        state.setupController?.abort();
        state.replayVersion += 1;
        state.replayController?.abort();
        const controller = new AbortController();
        state.setupController = controller;
        landing.hidden = true;
        detailShell.hidden = false;
        detailContent.hidden = true;
        setStatus(pageStatus, 'Loading setup ' + setupId + '…', 'loading');
        try {
            const setup = await fetchSetup(setupId, controller.signal);
            if (controller.signal.aborted || version !== state.setupVersion) return false;
            state.setup = setup;
            renderMetadata(setup);
            renderFeatures(setup);
            review.render(setup);
            charts.setSetup(setup);
            detailContent.hidden = false;
            setStatus(pageStatus, '');
            document.title = setup.setup_id + ' · Setups · Backtest Research Dashboard';
            document.querySelectorAll('[data-setup-search] input[name=setup_id]').forEach((input) => {
                input.value = setup.setup_id;
            });
            navigator.load(setup.setup_id);
            loadReplay(setup.setup_id);
            return true;
        } catch (error) {
            if (isAbortError(error) || version !== state.setupVersion) return false;
            state.setup = null;
            charts.state.version += 1;
            charts.state.controller?.abort();
            detailContent.hidden = true;
            setStatus(pageStatus, 'Unknown or unavailable setup ' + setupId + ': ' + error.message, 'error');
            return false;
        }
    }

    const charts = createSetupCharts();
    const review = createSetupReview({
        onSaved(savedSetup) {
            if (state.setup?.setup_id === savedSetup.setup_id) state.setup = savedSetup;
            navigator.load(savedSetup.setup_id);
        },
    });
    const navigator = createSetupNavigator({
        population: state.population,
        onNavigate(setupId, options) {
            openSetup(setupId, { replace: options?.replace === true, updateHistory: true });
        },
    });

    [targetControl, riskControl, feeControl, slippageControl].forEach((control) => {
        control.addEventListener('change', () => {
            persistReplayControls();
            loadReplay();
        });
    });

    window.addEventListener('keydown', (event) => {
        if (event.defaultPrevented || event.altKey || event.ctrlKey || event.metaKey) return;
        const target = event.target;
        if (target?.matches?.('input, textarea, select, button, [contenteditable=true]')) return;
        const key = event.key === 'ArrowLeft' ? 'previous_setup_id' : event.key === 'ArrowRight' ? 'next_setup_id' : null;
        const setupId = key ? navigator.state.data?.[key] : null;
        if (!setupId) return;
        event.preventDefault();
        openSetup(setupId);
    });

    window.addEventListener('popstate', () => {
        const next = readPopulation();
        setPopulation(next.population);
        const setupId = setupIdFromPath();
        if (setupId) openSetup(setupId, { updateHistory: false });
        else showLanding(next.invalid ? 'The population link is invalid. Enter a setup ID to browse all canonical setups.' : undefined, next.invalid ? 'warning' : '');
    });

    window.addEventListener('beforeunload', () => {
        state.setupController?.abort();
        state.replayController?.abort();
        state.profileController?.abort();
        navigator.destroy();
        charts.destroy();
        review.destroy();
    });

    async function initialize() {
        targetControl.value = safeStorageGet(STORAGE_KEYS.target, targetControl.value);
        riskControl.value = safeStorageGet(STORAGE_KEYS.riskBudget, riskControl.value);
        await loadProfiles();
        setPopulation(state.population);
        const setupId = root.dataset.setupId || setupIdFromPath();
        if (populationRead.invalid) {
            setStatus(pageStatus, 'The population link is invalid; canonical navigation will be used.', 'warning');
        }
        if (root.dataset.setupNotFound === 'true' && setupId) {
            landing.hidden = true;
            detailShell.hidden = false;
            detailContent.hidden = true;
            setStatus(pageStatus, 'Unknown setup ' + setupId + '.', 'error');
            return;
        }
        if (setupId) {
            await openSetup(setupId, { replace: true, updateHistory: false });
        } else if (state.population) {
            landing.hidden = true;
            detailShell.hidden = false;
            await navigator.openFirst({ replace: true });
        } else {
            showLanding(populationRead.invalid ? 'The population link is invalid. Enter a setup ID to browse all canonical setups.' : undefined, populationRead.invalid ? 'warning' : '');
        }
    }

    initialize();
}
