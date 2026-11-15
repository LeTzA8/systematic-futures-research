import { ApiError, fetchJson } from '../../core/api.js';
import { readQuery, writeQuery } from '../../core/url.js';
import { clearState, el, formatNumber, renderState } from '../candidate/shared.js';
import { renderChart, renderDistribution, renderPathsTable, renderSummaryTable } from '../candidate/paths-render.js';
import { createPropResultsView } from '../candidate/prop-render.js';
import {
    EXIT_FIXED, MODE_PROP, MODE_STRATEGY, breakEvenChoices, configFromQuery, configKey, configToPayload, configToQuery,
    defaultRiskId, exitFields, exitIsManaged, formatBreakEven, importedValues, riskAllowedInMode, riskPolicyById, validateConfig,
} from './sim-config.js';
import { createRulebookEditor } from '../../core/rulebook-editor.js';
import { createRiskPolicyPanel, describeRisk } from './risk-policy-panel.js';
import { coverageErrorMessage, renderCoverage, renderLayers, renderProvenance } from './sim-results.js';

// Simulate: pick ONE saved SetupDefinition (the Setup Dataset), ONE manually chosen configuration, ONE Run action.
// Controls -> compact URL (reload / back / forward restore the setup and the configuration) -> POST /api/simulations
// -> the existing Strategy and Prop Evaluation result views. Changing any control after a run marks the results stale.
// The page is the single simulator: /simulate?setup=<id> is its address, and a Research result hands off to it
// with every frozen value in the query (shown in the import banner and in the controls themselves).

const byId = (id) => document.getElementById(id);
const root = byId('simulate-page');

const HINTS = {
    [MODE_STRATEGY]: 'How the setup performed over each historical 30-day window, in R and net of fees and execution penalty.',
    [MODE_PROP]: 'What a prop-style account would have done over each window, under your rulebook and risk policy.',
};
const DESCENDING_FIRST = ['gross_terminal_r', 'net_terminal_r', 'gross_max_drawdown_r', 'net_max_drawdown_r', 'gross_max_runup_r', 'net_max_runup_r', 'trade_count'];

const ui = {
    form: byId('sim-form'), run: byId('sim-run'), runHint: byId('sim-run-hint'), stale: byId('sim-stale'),
    state: byId('sim-state'), loadState: byId('sim-load-state'), results: byId('sim-results'),
    strategyResults: byId('sim-strategy-results'), propResults: byId('sim-prop-results'),
    modeButtons: [...document.querySelectorAll('#sim-mode button')],
    oneTrade: byId('sim-one-trade'), direction: byId('sim-direction'), breakEven: byId('sim-break-even'),
    fee: byId('sim-fee-profile'), penalty: byId('sim-penalty-profile'), target: byId('sim-target-r'),
    lensNotice: byId('sim-lens-notice'), accountCard: byId('sim-account-card'), compare: byId('sim-compare'),
    exitWrap: byId('sim-exit-wrap'), exit: byId('sim-exit'), exitParams: byId('sim-exit-params'), exitHelp: byId('sim-exit-help'),
    exitBeArm: byId('sim-exit-be-arm'), exitTrailArm: byId('sim-exit-trail-arm'), exitTrailMode: byId('sim-exit-trail-mode'),
    exitTrailDist: byId('sim-exit-trail-dist'), exitLockArm: byId('sim-exit-lock-arm'), exitLock: byId('sim-exit-lock'),
    period: byId('sim-period'), periodCustom: byId('sim-period-custom'), periodStart: byId('sim-period-start'), periodEnd: byId('sim-period-end'),
    starts: byId('sim-starts'), startsCustomWrap: byId('sim-starts-custom-wrap'), startsCustom: byId('sim-starts-custom'),
    startsHelp: byId('sim-starts-help'),
    setupSelect: byId('sim-setup-select'), pickPrompt: byId('sim-pick-prompt'), importBanner: byId('sim-import'),
    setupLink: byId('sim-setup-link'), setupLinkSep: byId('sim-setup-link-sep'), viewSetup: byId('sim-view-setup'),
};

const app = {
    options: null, setupId: '', setups: [], setup: null, setupVersion: 0, cfg: null, riskPanel: null, propView: null, rulebookEditor: null,
    lastKey: null, lastPayload: null, version: 0, controller: null, eligible: null,
    strategySort: { key: 'path_id', desc: false },
};

const option = (value, label) => {
    const item = document.createElement('option');
    item.value = String(value);
    item.textContent = label;
    return item;
};
// An opportunity row opens the Opportunity detail, which leads back to the Setup it was reached from.
const setupHrefFor = (opportunityId) => {
    const origin = app.setupId ? `?from_setup=${encodeURIComponent(app.setupId)}` : '';
    return `/setups/${encodeURIComponent(opportunityId)}${origin}`;
};

// ---------------------------------------------------------------------------------------------------------
// Static options
// ---------------------------------------------------------------------------------------------------------

function populateOptions() {
    const o = app.options;
    ui.fee.replaceChildren(...o.fee_profiles.map((p) => option(p.name, p.name.replaceAll('_', ' ').replace(/^\w/, (c) => c.toUpperCase()))));
    ui.penalty.replaceChildren(...o.penalty_profiles.map((p) => option(p.name, p.label)));
    const targets = o.replay_targets.filter((t) => t.execution_model_version === 'v1' && t.resolution === '1m');
    ui.target.replaceChildren(...targets.map((t) => option(t.target_r, `+${t.target_r}R (${formatNumber(t.setups)} setups stored)`)));
    ui.exit.replaceChildren(...o.exit_management.strategies.map((s) => option(s.id, s.label)));
    ui.exitTrailMode.replaceChildren(...o.exit_management.trail_modes.map((m) => option(m.id, m.label)));
    ui.exitHelp.textContent = o.exit_management.help;
}

const EXIT_INPUTS = () => ({
    be_arm: [ui.exitBeArm, 'beArm'], trail_arm: [ui.exitTrailArm, 'trailArm'], trail_mode: [ui.exitTrailMode, 'trailMode'],
    trail_dist: [ui.exitTrailDist, 'trailDist'], lock_arm: [ui.exitLockArm, 'lockArm'], lock_r: [ui.exitLock, 'lockR'],
});

// Exit management applies to Prop Evaluation; only the fields of the chosen strategy are shown (a prev-bar trail has no distance).
function updateExitControls() {
    const prop = app.cfg.mode === MODE_PROP;
    ui.exitWrap.hidden = !prop;
    ui.exitHelp.hidden = !prop;
    const strategy = ui.exit.value || EXIT_FIXED;
    const fields = new Set(exitFields(app.options, strategy));
    if (strategy === 'be_then_trail' && ui.exitTrailMode.value !== 'r_distance') fields.delete('trail_dist');
    ui.exitParams.hidden = !(prop && exitIsManaged({ strategy }));
    ui.exitParams.querySelectorAll('[data-exit-field]').forEach((label) => { label.hidden = !fields.has(label.dataset.exitField); });
}

function populateBreakEven() {
    const choices = breakEvenChoices(app.options, app.cfg.targetR);
    ui.breakEven.replaceChildren(option('off', 'Off'), ...choices.map((v) => option(formatBreakEven(v), `+${formatBreakEven(v)}R`)));
    ui.breakEven.value = app.cfg.breakEven ? formatBreakEven(app.cfg.breakEven) : 'off';
}

// ---------------------------------------------------------------------------------------------------------
// cfg <-> controls
// ---------------------------------------------------------------------------------------------------------

function writeControls() {
    const { cfg } = app;
    ui.modeButtons.forEach((button) => {
        const active = button.dataset.mode === cfg.mode;
        button.classList.toggle('active', active);
        button.setAttribute('aria-pressed', String(active));
    });
    byId('sim-mode-help').textContent = HINTS[cfg.mode];
    ui.oneTrade.checked = cfg.oneTrade;
    ui.direction.value = cfg.direction;
    ui.fee.value = cfg.feeProfile;
    ui.penalty.value = cfg.penaltyProfile;
    ui.target.value = String(cfg.targetR);
    populateBreakEven();
    ui.exit.value = cfg.exit.strategy;
    Object.values(EXIT_INPUTS()).forEach(([input, key]) => { input.value = cfg.exit[key]; });
    updateExitControls();
    app.riskPanel.set(cfg.risk);
    ui.accountCard.hidden = cfg.mode !== MODE_PROP;
    app.rulebookEditor.set(cfg.rulebook);
    ui.compare.checked = cfg.compare;
    ui.period.value = cfg.period.mode;
    ui.periodCustom.hidden = cfg.period.mode !== 'custom';
    ui.periodStart.value = cfg.period.start;
    ui.periodEnd.value = cfg.period.end;
    const preset = ['all', '250', '100', '50'].includes(String(cfg.starts));
    ui.starts.value = preset ? String(cfg.starts) : 'custom';
    ui.startsCustomWrap.hidden = preset;
    if (!preset) ui.startsCustom.value = String(cfg.starts);
    updateDerived();
}

function readControls() {
    const { cfg } = app;
    cfg.oneTrade = ui.oneTrade.checked;
    cfg.direction = ui.direction.value;
    cfg.breakEven = ui.breakEven.value === 'off' ? null : Number(ui.breakEven.value);
    cfg.exit.strategy = ui.exit.value || EXIT_FIXED;
    Object.values(EXIT_INPUTS()).forEach(([input, key]) => { cfg.exit[key] = input.value; });
    updateExitControls();
    cfg.feeProfile = ui.fee.value;
    cfg.penaltyProfile = ui.penalty.value;
    const previousTarget = cfg.targetR;
    cfg.targetR = Number(ui.target.value);
    if (cfg.targetR !== previousTarget) {
        // Break-even triggers must be strictly below the target.
        if (cfg.breakEven && !breakEvenChoices(app.options, cfg.targetR).includes(cfg.breakEven)) cfg.breakEven = null;
        populateBreakEven();
    }
    const risk = app.riskPanel.value;
    cfg.risk = risk;
    cfg.rulebook = app.rulebookEditor.value;                    // the shared editor owns every account field
    cfg.compare = ui.compare.checked;
    cfg.period = { mode: ui.period.value, start: ui.periodStart.value, end: ui.periodEnd.value };
    if (ui.starts.value === 'custom') {
        const n = Math.floor(Number(ui.startsCustom.value));
        cfg.starts = Number.isFinite(n) && n > 0 ? n : 'custom-invalid';
    } else {
        cfg.starts = ui.starts.value === 'all' ? 'all' : Number(ui.starts.value);
    }
}

function updateDerived() {
    const { cfg } = app;
    ui.periodCustom.hidden = ui.period.value !== 'custom';
    ui.startsCustomWrap.hidden = ui.starts.value !== 'custom';
    // Prop simulates Original and Reverse; only break-even has no stored fee/penalty-adjusted dollar outcomes.
    const lensBlocked = cfg.mode === MODE_PROP && Boolean(cfg.breakEven);
    ui.lensNotice.hidden = !lensBlocked;
    ui.lensNotice.textContent = lensBlocked ? `${app.options.notices.prop_lens} ${app.options.exit_management.prop_hint}` : '';
    ui.run.disabled = Boolean(lensBlocked) || app.running === true;
    if (app.eligible != null) {
        [...ui.starts.options].forEach((item) => {
            const n = Number(item.value);
            item.disabled = Number.isFinite(n) && n > app.eligible;
        });
    }
}

// ---------------------------------------------------------------------------------------------------------
// URL + stale state
// ---------------------------------------------------------------------------------------------------------

// A Run adds a history entry (so Back returns to the previous run or configuration). The first edit after a run also
// adds one: otherwise editing would overwrite the run's own entry and Back could never return to it. Further edits
// replace the current entry, so typing never floods the history.
function syncUrl({ run = false, push = false } = {}) {
    const leavingRun = !run && readQuery().run === '1';
    writeQuery({ setup: app.setupId || null, ...configToQuery(app.cfg, app.options), run: run ? '1' : null }, { replace: !(push || leavingRun) });
}

function refreshStale() {
    const hasResults = !ui.results.hidden && app.lastKey !== null;
    const stale = hasResults && configKey(app.cfg, app.setupId, app.options) !== app.lastKey;
    ui.stale.hidden = !stale;
    ui.results.classList.toggle('sim-results-stale', stale);
}

function onConfigChanged() {
    updateDerived();
    syncUrl({ run: false });
    refreshStale();
    ui.runHint.textContent = !ui.stale.hidden ? 'Configuration changed since the last run.' : 'One setup, one configuration, one run.';
}

function applyQuery() {
    const { cfg, warnings } = configFromQuery(readQuery(), app.options);
    app.cfg = cfg;
    writeControls();
    clearState(ui.loadState);
    if (warnings.length) {
        ui.loadState.hidden = false;
        ui.loadState.className = 'candidate-notice';
        ui.loadState.dataset.tone = 'warn';
        ui.loadState.textContent = warnings.join(' ');
    }
}

// ---------------------------------------------------------------------------------------------------------
// Mode switching (a risk policy that needs an account cannot size a Strategy run)
// ---------------------------------------------------------------------------------------------------------

function setMode(mode) {
    const { cfg } = app;
    cfg.mode = mode;
    const draft = cfg.risk.draft;
    const policy = riskPolicyById(app.options, cfg.risk.policyId);
    let message = '';
    if (draft) {
        if (!riskAllowedInMode(draft.type, mode)) {
            cfg.risk = { policyId: defaultRiskId(app.options, mode), draft: null };
            message = 'The buffer-based draft needs an account, so Strategy mode uses the default fixed risk.';
        }
    } else if (!cfg.riskTouched) {
        cfg.risk.policyId = defaultRiskId(app.options, mode);
    } else if (policy && !riskAllowedInMode(policy.type, mode)) {
        cfg.risk.policyId = defaultRiskId(app.options, mode);
        message = `${policy.name} needs an account, so Strategy mode uses the default fixed risk.`;
    }
    writeControls();
    if (message) {
        ui.runHint.textContent = message;
    }
    onConfigChanged();
}

// ---------------------------------------------------------------------------------------------------------
// Run + results
// ---------------------------------------------------------------------------------------------------------

function sortHeaders() {
    document.querySelectorAll('#paths-table th.sortable').forEach((th) => th.addEventListener('click', () => {
        const key = th.dataset.sort;
        const sort = app.strategySort;
        if (sort.key === key) sort.desc = !sort.desc;
        else { sort.key = key; sort.desc = DESCENDING_FIRST.includes(key); }
        if (app.data?.paths) renderPathsTable(app.data.paths, app.data.net_supported, { sort, setupHrefFor });
    }));
}

function renderStrategy(data) {
    ui.propResults.hidden = true;
    ui.strategyResults.hidden = false;
    const netNotice = byId('paths-net-notice');
    netNotice.hidden = !(!data.net_supported && data.net_notice);
    netNotice.textContent = !data.net_supported && data.net_notice ? data.net_notice : '';
    const coverage = data.available_data_start && data.available_data_end ? `; available market data runs ${data.available_data_start} through ${data.available_data_end}` : '';
    byId('sim-strategy-dependence').textContent = `This is descriptive historical analysis, not Monte Carlo. Start dates come from the ${data.calendar_source || 'market session calendar'}${coverage}.`;
    renderSummaryTable(data);
    renderChart(data.representative_paths, data.net_supported);
    renderDistribution(data.terminal_r_distribution, data.non_overlapping_summary, data.net_supported);
    renderPathsTable(data.paths || [], data.net_supported, { sort: app.strategySort, setupHrefFor });
    byId('paths-content').hidden = false;
}

function renderProp(data) {
    ui.strategyResults.hidden = true;
    ui.propResults.hidden = false;
    const lensNotice = byId('prop-lens-notice');
    const results = byId('prop-results');
    results.hidden = true;
    lensNotice.hidden = data.prop_supported;
    lensNotice.textContent = data.prop_supported ? '' : (data.prop_notice || app.options.notices.prop_lens);
    if (!data.prop_supported || !data.summary) return;
    app.propView.render(data);
    results.hidden = false;
}

async function run({ push = true } = {}) {
    const problem = validateConfig(app.cfg);
    if (problem) {
        renderState(ui.state, 'error', 'Check the simulation settings', problem);
        return;
    }
    const version = ++app.version;
    app.controller?.abort();
    const controller = new AbortController();
    app.controller = controller;
    const payload = configToPayload(app.cfg, app.setupId, app.options);
    const key = JSON.stringify(payload);
    app.running = true;
    updateDerived();
    syncUrl({ run: true, push });
    app.propView.closeDetail();
    ui.stale.hidden = true;
    ui.results.hidden = true;
    ui.results.classList.remove('sim-results-stale');
    renderState(ui.state, 'loading', 'Simulating…', 'Running every eligible historical 30-day window. All paths can take a few seconds for a large setup.');
    try {
        const data = await fetchJson('/api/simulations', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(payload), signal: controller.signal,
        });
        if (version !== app.version) return;
        app.data = data;
        app.lastKey = key;
        app.lastPayload = payload;
        app.eligible = data.simulation.starts.eligible_start_count;
        clearState(ui.state);
        renderProvenance(data);
        renderLayers(data);
        renderCoverage(data);
        if (data.mode === MODE_PROP) renderProp(data); else renderStrategy(data);
        ui.results.hidden = false;
        ui.runHint.textContent = `Simulation ${data.simulation.simulation_id} complete.`;
    } catch (error) {
        if (error.name === 'AbortError' || version !== app.version) return;
        app.lastKey = null;
        const message = error instanceof ApiError && error.payload?.code === 'replay_coverage_missing'
            ? coverageErrorMessage(error.payload) : error.message;
        renderState(ui.state, 'error', error.payload?.code === 'replay_coverage_missing' ? 'Replay coverage is missing' : 'Could not run the simulation', message);
    } finally {
        if (version === app.version) {
            app.running = false;
            updateDerived();
            refreshStale();
        }
    }
}

// ---------------------------------------------------------------------------------------------------------
// Setup header
// ---------------------------------------------------------------------------------------------------------

function renderHeader(setup) {
    byId('sim-setup-name').textContent = setup.name;
    ui.setupLink.textContent = setup.name;
    const detailHref = `/strategies/setups/${encodeURIComponent(setup.id)}`;
    ui.setupLink.href = detailHref;
    ui.setupLink.hidden = false;
    ui.setupLinkSep.hidden = false;
    ui.viewSetup.href = detailHref;
    ui.viewSetup.hidden = false;
    document.title = `Simulate ${setup.name} · Backtest Research Dashboard`;
    const badge = (text, tone = '', title = '') => {
        const item = el('span', 'candidate-badge', text);
        if (tone) item.dataset.tone = tone;
        if (title) item.title = title;
        return item;
    };
    byId('sim-setup-badges').replaceChildren(
        badge(setup.deployability, setup.deployability === 'MANUAL' ? '' : 'warn', 'Deployability of the setup. Risk and account choices never change it.'),
        badge(`Universe: ${setup.opportunity_universe.display_name || setup.opportunity_universe.label}`, 'muted', setup.opportunity_universe.scope_note),
        badge(`${formatNumber(setup.match_summary.count)} historical matches`, '', 'Raw setup matches, before any trading policy or account rule.'),
        badge(`${setup.predicates.length} condition${setup.predicates.length === 1 ? '' : 's'}`, 'muted'),
    );
}

// ---------------------------------------------------------------------------------------------------------
// Wiring
// ---------------------------------------------------------------------------------------------------------

function wire() {
    ui.modeButtons.forEach((button) => button.addEventListener('click', () => {
        if (button.dataset.mode !== app.cfg.mode) setMode(button.dataset.mode);
    }));
    const inputs = [
        ui.oneTrade, ui.direction, ui.breakEven, ui.fee, ui.penalty, ui.target, ui.period, ui.periodStart, ui.periodEnd,
        ui.starts, ui.startsCustom, ui.compare, ui.exit, ui.exitBeArm, ui.exitTrailArm, ui.exitTrailMode, ui.exitTrailDist,
        ui.exitLockArm, ui.exitLock,
    ];
    inputs.forEach((input) => {
        const handler = () => { readControls(); onConfigChanged(); };
        input.addEventListener('change', handler);
        if (input.tagName === 'INPUT' && ['number', 'date'].includes(input.type)) input.addEventListener('input', handler);
    });
    ui.form.addEventListener('submit', (event) => { event.preventDefault(); run(); });
    ui.setupSelect.addEventListener('change', () => selectSetup(ui.setupSelect.value));
    window.addEventListener('popstate', async () => {
        const wasRun = readQuery().run === '1';
        resetResults();
        applyQuery();
        const id = (readQuery().setup || '').trim();
        if (id !== app.setupId) await loadSetup(id);
        renderImportBanner();
        if (wasRun && app.setup) run({ push: false });
    });
    sortHeaders();
}

// ---------------------------------------------------------------------------------------------------------
// Setup Dataset picker
// ---------------------------------------------------------------------------------------------------------

function populateSetupSelect() {
    ui.setupSelect.replaceChildren(
        option('', app.setups.length ? 'Select a setup dataset…' : 'No saved setups yet'),
        ...app.setups.map((definition) => option(definition.id, `${definition.name} · ${definition.predicates.length} condition${definition.predicates.length === 1 ? '' : 's'}`)),
    );
}

function resetResults() {
    app.controller?.abort();
    app.version += 1;
    app.running = false;
    app.lastKey = null;
    app.data = null;
    app.eligible = null;
    ui.results.hidden = true;
    ui.results.classList.remove('sim-results-stale');
    ui.stale.hidden = true;
    clearState(ui.state);
}

function clearHeader() {
    byId('sim-setup-name').textContent = '';
    byId('sim-setup-badges').replaceChildren();
    ui.setupLink.hidden = true;
    ui.setupLinkSep.hidden = true;
    ui.viewSetup.hidden = true;
    document.title = 'Simulate · Backtest Research Dashboard';
}

/** Load the chosen Setup Dataset (or show the picker prompt when there is none). Resolves true when the simulator is usable. */
async function loadSetup(id) {
    const version = ++app.setupVersion;
    app.setupId = id;
    app.setup = null;
    ui.setupSelect.value = app.setups.some((definition) => definition.id === id) ? id : '';
    if (app.setupErrorShown) {                       // a previous "setup not found" goes; config warnings (applyQuery) stay
        clearState(ui.loadState);
        app.setupErrorShown = false;
    }
    if (!id) {
        clearHeader();
        ui.form.hidden = true;
        ui.pickPrompt.hidden = false;
        return false;
    }
    ui.pickPrompt.hidden = true;
    byId('sim-setup-name').textContent = '…';
    try {
        const setup = await fetchJson(`/api/strategies/setups/${encodeURIComponent(id)}`);
        if (version !== app.setupVersion) return false;
        app.setup = setup;
    } catch (error) {
        if (version !== app.setupVersion) return false;
        clearHeader();
        ui.form.hidden = true;
        renderState(ui.loadState, 'error', error.payload?.code === 'setup_not_found' || /not found/i.test(error.message) ? 'This setup was not found' : 'The setup could not be loaded', error.message,
            { label: 'Back to Setups', href: '/strategies/setups' });
        app.setupErrorShown = true;
        return false;
    }
    renderHeader(app.setup);
    ui.form.hidden = false;
    updateDerived();
    return true;
}

async function selectSetup(id) {
    if (id === app.setupId) return;
    resetResults();
    writeQuery({ setup: id || null, run: null }, { replace: false });
    await loadSetup(id);
    renderImportBanner();
}

// ---------------------------------------------------------------------------------------------------------
// Research hand-off: an explicit, visible statement of what was imported
// ---------------------------------------------------------------------------------------------------------

function renderImportBanner() {
    const query = readQuery();
    const box = ui.importBanner;
    if (!query.from_run || !app.setup) { box.hidden = true; box.replaceChildren(); return; }
    const isAuto = String(query.from_run).startsWith('AUT-');
    const title = el('strong', '', `Imported from ${isAuto ? 'Automation' : 'Research'} run ${query.from_run}`);
    const items = importedValues(app.cfg, app.setup, app.options, { describeRisk });
    const list = el('dl', 'sim-provenance');
    items.forEach(([label, value]) => {
        const row = el('div');
        row.append(el('dt', '', label), el('dd', '', value));
        list.append(row);
    });
    const note = el('p', 'sim-help', 'These values are frozen in the controls below; changing any of them makes the results stale. Nothing was substituted: anything that could not be applied is listed in the notice above.');
    box.replaceChildren(title);
    if (query.from_result) {
        const link = el('a', '', ` · Back to the ${isAuto ? 'Automation' : 'Research'} result`);
        link.href = isAuto
            ? `/automation/runs/${encodeURIComponent(query.from_run)}/results/${encodeURIComponent(query.from_result)}`
            : `/research/v2/runs/${encodeURIComponent(query.from_run)}/results/${encodeURIComponent(query.from_result)}`;
        title.append(link);
    }
    box.append(list, note);
    box.hidden = false;
}

async function init() {
    try {
        const [options, library] = await Promise.all([fetchJson('/api/simulations/options'), fetchJson('/api/strategies/setups')]);
        app.options = options;
        app.setups = library.definitions;
    } catch (error) {
        renderState(ui.loadState, 'error', 'The simulation page could not load', error.message,
            { label: 'Back to Setups', href: '/strategies/setups' });
        ui.form.hidden = true;
        ui.setupSelect.disabled = true;
        return;
    }
    populateSetupSelect();
    populateOptions();
    app.rulebookEditor = createRulebookEditor({
        root: byId('sim-rulebook-editor'), idPrefix: 'sim', getOptions: () => app.options,
        onChange: () => { readControls(); onConfigChanged(); },
    });
    app.riskPanel = createRiskPolicyPanel({
        getOptions: () => app.options,
        getMode: () => app.cfg.mode,
        onChange: () => { app.cfg.risk = app.riskPanel.value; app.cfg.riskTouched = true; onConfigChanged(); },
    });
    app.propView = createPropResultsView({
        setupHrefFor,
        loadDetail: (startDate, signal) => fetchJson('/api/simulations', {
            method: 'POST', headers: { 'Content-Type': 'application/json' }, signal,
            body: JSON.stringify({ ...app.lastPayload, detail_start_date: startDate }),
        }),
    });
    applyQuery();
    wire();
    const wantsRun = readQuery().run === '1';
    const usable = await loadSetup((readQuery().setup || root.dataset.setupDefinitionId || '').trim());
    updateDerived();
    syncUrl({ run: usable && wantsRun });
    renderImportBanner();
    if (usable && wantsRun) await run({ push: false });
}

init();
