import { fetchJson } from '../../core/api.js';
import { createPropResultsView } from '../candidate/prop-render.js';
import {
    directionLabel, exitText, isLegacyRun, pct, researchResultHref, researchRunHref, rText, strategyLabel, TRAIL_MODE_LABELS, usd,
} from './shared.js';

const root = document.querySelector('[data-automation-page="result"]');
const runId = root.dataset.runId;
const resultId = root.dataset.resultId;
const byId = (id) => document.getElementById(id);

let currentPeriod = 'discovery';
let resultMeta = null;
let propView = null;
let loadToken = 0;

const titleCase = (value) => String(value ?? '—').replace(/_/g, ' ').replace(/\b\w/g, (c) => c.toUpperCase());
const UNAVAILABLE = 'unavailable (run summary not loaded)';

function fill(id, items) {
    const dl = byId(id);
    dl.replaceChildren();
    items.forEach(([label, value]) => {
        const div = document.createElement('div');
        const dt = document.createElement('dt');
        dt.textContent = label;
        const dd = document.createElement('dd');
        if (value instanceof Node) dd.append(value);
        else dd.textContent = value;
        div.append(dt, dd);
        dl.append(div);
    });
}

function link(href, text) {
    const a = document.createElement('a');
    a.href = href;
    a.textContent = text;
    return a;
}

const SELECTION_TEXT = { pareto: 'Pareto candidates', all_retained: 'all retained candidates', selected: 'selected manually' };

/** Every Research run / result the candidate came from, collapsed (a candidate found by several runs keeps them all). */
function sourcesNode(sources, id) {
    const details = document.createElement('details');
    details.className = 'auto-sources';
    details.id = id;
    const summary = document.createElement('summary');
    const runs = new Set(sources.map((s) => s.research_run_id)).size;
    summary.textContent = `Research Sources (${sources.length})`;
    summary.title = `${sources.length} Research results in ${runs} run${runs === 1 ? '' : 's'}`;
    const list = document.createElement('ul');
    sources.forEach((s) => {
        const li = document.createElement('li');
        li.dataset.sourceRun = s.research_run_id;
        li.dataset.sourceResult = s.research_result_id;
        li.append(link(researchRunHref(s.research_run_id), s.research_run_id), ' / ', link(researchResultHref(s.research_run_id, s.research_result_id), s.research_result_id));
        const notes = [s.pareto_discovery === true ? 'Discovery Pareto' : null, s.selection ? `taken as ${SELECTION_TEXT[s.selection] || s.selection}` : null].filter(Boolean);
        if (notes.length) li.append(` · ${notes.join(' · ')}`);
        list.append(li);
    });
    details.append(summary, list);
    return details;
}

// Frozen values come from what this result's run stored (row.run), never from current defaults.
function renderFrozenConfig(row) {
    const legacy = isLegacyRun(row.run);
    const config = row.run?.config || {};
    const meta = row.run?.metadata || {};
    const exec = config.execution;
    const periods = config.periods;
    const rb = row.frozen_rulebook || {};
    const setupName = row.setup_label || meta.setup_name || row.setup_definition_id || row.run?.setup_definition_id;
    const exit = row.exit || { strategy: 'fixed_target' };
    const em = { ...row, exit_label: exit.label, exit_strategy: exit.strategy };
    byId('auto-res-title').textContent = `${setupName} · ${directionLabel(row.direction)} · ${row.risk_policy?.label || row.risk_policy_id} — ${exitText(em)} · ${rText(row.target_r)} target`;
    byId('auto-res-sub').textContent = `Configuration #${row.config_index + 1} of run ${runId}`;
    byId('auto-res-legacy').hidden = !legacy;

    // Back links: candidate -> Research candidate; run -> Research run.
    const src = { run: row.source_research_run_id, result: row.source_research_result_id };
    const sources = row.research_sources || [];
    const multiple = sources.length > 1;
    const backCandidate = byId('auto-back-candidate');
    const backRun = byId('auto-back-research-run');
    backCandidate.hidden = backRun.hidden = true;
    byId('auto-res-backlinks').querySelectorAll('.auto-sources').forEach((node) => node.remove());
    if (multiple) {
        // Several Research sources: all of their links, collapsed, instead of the two single buttons.
        byId('auto-res-backlinks').prepend(sourcesNode(sources, 'auto-res-backlink-sources'));
    } else {
        if (researchResultHref(src.run, src.result)) {
            backCandidate.href = researchResultHref(src.run, src.result);
            backCandidate.hidden = false;
        }
        if (researchRunHref(src.run)) {
            backRun.href = researchRunHref(src.run);
            backRun.hidden = false;
        }
    }

    const setupId = row.setup_definition_id || row.run?.setup_definition_id;
    // A Research candidate's setup need not be in the Setups library (Research rebuilds it from its conditions): link only when there is a page to open.
    const setupLinked = Boolean(setupId) && row.setup_saved !== false;
    fill('auto-res-candidate', [
        ['Setup', setupLinked
            ? link(`/strategies/setups/${encodeURIComponent(setupId)}`, `${setupName} (${setupId})`)
            : `${setupName}${setupId ? ` (${setupId}) · not saved to the Setups library; rebuilt from its Research conditions` : ''}`],
        ['Risk Policy', row.risk_policy?.label || row.risk_policy_id],
        ['Direction', directionLabel(row.direction)],
        ...(multiple
            ? [[`Research Sources (${sources.length})`, sourcesNode(sources, 'auto-res-sources')]]
            : [['Research run', src.run ? link(researchRunHref(src.run), src.run) : '— (not from a Research run)'],
                ['Research result', src.result ? link(researchResultHref(src.run, src.result), src.result) : '—']]),
    ]);

    const trailMode = exit.trail_mode ? (TRAIL_MODE_LABELS[exit.trail_mode] || exit.trail_mode) : 'n/a';
    fill('auto-res-deployment', [
        ['Target R', `${rText(row.target_r)} (hard target)`],
        ['Exit management', strategyLabel(exit.strategy)],
        ['Break-even arm', exit.be_arm_r != null ? rText(exit.be_arm_r) : 'n/a'],
        ['Trail arm', exit.trail_arm_r != null ? rText(exit.trail_arm_r) : 'n/a'],
        ['Trail type', trailMode],
        ['Trail distance', exit.trail_distance_r != null ? rText(exit.trail_distance_r) : 'n/a'],
        ['Profit lock', exit.lock_arm_r != null ? `+${rText(exit.lock_r)} after ${rText(exit.lock_arm_r)}` : 'n/a'],
        ['Max holding time', 'Not searched (no time exit)'],
        ['Daily Loss Limit (DLL)', row.dll_usd != null ? `${usd(row.dll_usd)} (session lockout)` : 'Off'],
        ['One trade per session', row.one_trade_per_session ? 'On (1 taken trade/session max)' : 'Off (all matched opportunities traded)'],
        ['Minimum trading days', `${row.minimum_trading_days} settled sessions required to pass`],
    ]);

    const trailStr = rb.trailing_mode === 'static' ? 'Static MLL' : `${rb.trailing_mode} trailing`;
    const lockStr = rb.trailing_lock_threshold_usd != null ? ` · lock at ${usd(rb.trailing_lock_threshold_usd)}` : '';
    const starts = (n) => (n != null ? ` · ${Number(n).toLocaleString()} account starts` : '');
    fill('auto-res-fixed', [
        ['Account rulebook', `${usd(rb.starting_balance_usd)} balance · ${usd(rb.profit_target_usd)} target · ${usd(rb.max_loss_usd)} MLL (${trailStr}${lockStr})`],
        ['Fee profile', exec ? titleCase(exec.fee_profile) : UNAVAILABLE],
        ['Execution penalty (fixed for the run)', exec ? titleCase(exec.penalty_profile) : UNAVAILABLE],
        ['Replay', exec ? `${exec.resolution} · execution model ${exec.execution_model_version}${exec.managed_exit_version ? ` · managed exits ${exec.managed_exit_version}` : ''}` : UNAVAILABLE],
        ['Discovery period', periods ? `${periods.discovery_start || 'start of data'} → ${periods.discovery_end}${starts(meta.discovery_starts_count)}` : UNAVAILABLE],
        ['Confirmation period', periods ? `${periods.confirmation_start} → ${periods.confirmation_end || 'end of data'}${starts(meta.confirmation_starts_count)}` : UNAVAILABLE],
    ]);

    const mix = row.replay_mix;
    byId('auto-res-mix-panel').hidden = !mix;
    if (mix) {
        fill('auto-res-mix', [
            ['Trades in the replay', Number(mix.trades).toLocaleString()],
            ['Outcomes', Object.entries(mix.counts).map(([k, v]) => `${titleCase(k)} ${Number(v).toLocaleString()}`).join(' · ')],
            ['Ambiguous share', pct(mix.ambiguous_pct)],
            ['Still open at the replay boundary', pct(mix.no_exit_pct)],
        ]);
    }
}

function periodNote(period) {
    const periods = resultMeta?.run?.config?.periods;
    const meta = resultMeta?.run?.metadata || {};
    if (!periods) return period === 'discovery' ? 'Discovery period (dates unavailable: run summary not loaded).' : 'Confirmation period (dates unavailable: run summary not loaded).';
    if (period === 'discovery') {
        const n = meta.discovery_starts_count != null ? `; ${Number(meta.discovery_starts_count).toLocaleString()} account starts` : '';
        return `Discovery period: the window this configuration was ranked on (${periods.discovery_start || 'start of data'} → ${periods.discovery_end}${n}).`;
    }
    const n = meta.confirmation_starts_count != null ? `; ${Number(meta.confirmation_starts_count).toLocaleString()} account starts` : '';
    return `Confirmation period: measured under the frozen configuration, never used to choose it (${periods.confirmation_start} → ${periods.confirmation_end || 'end of data'}${n}).`;
}

async function loadInSimulate() {
    const button = byId('auto-res-load-sim-btn');
    const message = byId('auto-res-load-sim-msg');
    message.hidden = true;
    button.disabled = true;
    try {
        // POST is the explicit user action: it saves a Research candidate's setup if needed, then returns the hand-off URL.
        const data = await fetchJson(
            `/api/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}/simulate-url?period=${encodeURIComponent(currentPeriod)}`,
            { method: 'POST', body: JSON.stringify({}) });
        window.location.href = data.simulate_url;
    } catch (err) {
        message.textContent = `Could not load in Simulate: ${err.message}`;
        message.hidden = false;
        button.disabled = false;
    }
}

async function loadPeriodDetail(period) {
    currentPeriod = period;
    const loadBox = byId('auto-res-sim-loading');
    const container = byId('auto-res-sim-container');
    const periodInfo = byId('auto-res-period-info');

    loadBox.hidden = false;
    loadBox.textContent = `Reconstructing simulation for ${period === 'discovery' ? 'Discovery' : 'Confirmation'} period…`;
    loadBox.dataset.tone = '';
    container.hidden = true;
    periodInfo.textContent = periodNote(period);

    const token = ++loadToken;
    try {
        const data = await fetchJson(`/api/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}/detail?period=${encodeURIComponent(period)}`);
        if (token !== loadToken) return;                      // a newer period was requested meanwhile

        // Render via the shared PropResultsView, exactly as the Simulate page does.
        if (!propView) {
            propView = createPropResultsView({
                setupHrefFor: (id) => `/strategies/setups/${encodeURIComponent(id)}`,
                loadDetail: async (startDate, signal) => fetchJson(
                    `/api/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}/detail?period=${encodeURIComponent(currentPeriod)}&detail_start_date=${encodeURIComponent(startDate)}`,
                    { signal }),
            });
        }
        propView.closeDetail();
        // The shared template keeps its results hidden until the caller reveals them after rendering.
        const results = byId('prop-results');
        results.hidden = true;
        if (!data.prop_supported || !data.summary) {
            loadBox.hidden = false;
            loadBox.textContent = data.status_message || data.prop_notice || 'This period has no evaluable account starts.';
            loadBox.dataset.tone = 'info';
            return;
        }
        propView.render(data);
        results.hidden = false;
        loadBox.hidden = true;
        container.hidden = false;
    } catch (err) {
        if (token !== loadToken) return;
        loadBox.hidden = false;
        loadBox.textContent = `Simulation reconstruction failed: ${err.message}`;
        loadBox.dataset.tone = 'error';
    }
}

function setupPeriodSwitch() {
    const btnDisc = byId('btn-period-discovery');
    const btnConf = byId('btn-period-confirmation');

    btnDisc.addEventListener('click', () => {
        if (currentPeriod === 'discovery') return;
        btnDisc.className = 'btn btn-primary active';
        btnConf.className = 'btn btn-secondary';
        loadPeriodDetail('discovery');
    });

    btnConf.addEventListener('click', () => {
        if (currentPeriod === 'confirmation') return;
        btnConf.className = 'btn btn-primary active';
        btnDisc.className = 'btn btn-secondary';
        loadPeriodDetail('confirmation');
    });
}

async function init() {
    byId('auto-res-load-sim-btn').addEventListener('click', loadInSimulate);
    try {
        resultMeta = await fetchJson(`/api/automation/runs/${encodeURIComponent(runId)}/results/${encodeURIComponent(resultId)}`);
        renderFrozenConfig(resultMeta);
        setupPeriodSwitch();
        await loadPeriodDetail('discovery');
    } catch (err) {
        byId('auto-res-sim-loading').textContent = `Failed to load result: ${err.message}`;
        byId('auto-res-sim-loading').dataset.tone = 'error';
    }
}

init();
