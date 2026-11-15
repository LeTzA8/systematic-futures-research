import { fetchJson } from '../../core/api.js';
import { esc } from './shared.js';

// Fill Missing Coverage, for the Automation planner.
//
//   preflight (read-only) -> [Fill Missing Coverage] -> confirmation = the exact build plan -> [Build Missing Coverage]
//   -> background job (its own job, never an Automation run) -> the planner re-checks coverage -> the user presses Run.
//
// Nothing here writes replay except the explicit POST in startBuild(), and that POST carries the request frozen when the plan
// was shown (never the form's current state) plus the exact layers the user confirmed.

const POLL_MS = 1000;
const RUNNING = new Set(['PREPARING', 'PLANNING', 'PREREQUISITES', 'BUILDING', 'VALIDATING']);
const STEP_ICON = { pending: '○', building: '◔', done: '✓', skipped: '✓', failed: '✗', cancelled: '⊘', not_run: '○' };
const STEP_TEXT = { pending: 'waiting', building: 'building', done: 'built', skipped: 'already complete', failed: 'failed', cancelled: 'cancelled', not_run: 'not run' };

export const isRunning = (state) => Boolean(state) && RUNNING.has(String(state.status || '').toUpperCase());

function duration(seconds) {
    if (seconds == null || !Number.isFinite(Number(seconds))) return '—';
    const total = Math.round(Number(seconds));
    const minutes = Math.floor(total / 60);
    return minutes ? `${minutes}m ${String(total % 60).padStart(2, '0')}s` : `${total}s`;
}

const statusWord = (status) => (status === 'complete' ? '✓ Covered' : status === 'partial' ? '◐ Partially stored' : '✗ Missing stored replay');
const rText = (value) => `${Number(value)}R`;
const penaltyText = (profile) => String(profile || '').replace(/^./, (c) => c.toUpperCase());

/** The unique stored layers the request needs (a layer shared by many candidates is one row) and what managed exits need. */
export function renderCoverageSummary(coverage) {
    const parts = [];
    const stored = coverage.stored_requirements || [];
    const missing = stored.filter((r) => r.blocking);
    const covered = stored.filter((r) => !r.blocking);
    const row = (r) => `<tr data-status='${esc(r.status)}' data-direction='${esc(r.direction)}' data-target='${esc(r.target_r)}'>
        <td>${esc(r.direction_label)}</td><td>${esc(rText(r.target_r))}</td><td>${esc(penaltyText(r.penalty_profile))}</td>
        <td>${statusWord(r.status)}${r.candidates_total > 1 ? ` · needed by ${Number(r.candidates_total)} candidates` : ''}</td></tr>`;
    const head = '<thead><tr><th>Direction</th><th>Target</th><th>Penalty</th><th>Status</th></tr></thead>';
    if (missing.length) {
        parts.push(`<div class='coverage-stored' data-kind='missing'><h4>Missing Fixed-Target Replay</h4>
            <table class='coverage-table'>${head}<tbody>${missing.map(row).join('')}</tbody></table></div>`);
    }
    if (covered.length) {
        parts.push(`<details class='coverage-stored' data-kind='covered'><summary>Covered fixed-target replay (${covered.length})</summary>
            <table class='coverage-table'>${head}<tbody>${covered.map(row).join('')}</tbody></table></details>`);
    }
    const managed = coverage.managed_requirements || [];
    if (managed.length) {
        const items = managed.map((m) => {
            const detail = m.status === 'complete'
                ? '1m bars available · generated at run time · no stored replay build needed'
                : m.status === 'partial'
                    ? `1m bars partly available · ${esc(m.reason || '')}`
                    : `Missing source bars. Cannot be repaired from Automation${m.reason ? ` (${esc(m.reason)})` : ''}`;
            const mark = m.status === 'complete' ? '✓' : m.status === 'partial' ? '◐' : '✗';
            return `<li data-status='${esc(m.status)}' data-strategy='${esc(m.strategy)}'>${mark} <strong>${esc(m.label)}</strong> — ${detail}</li>`;
        });
        parts.push(`<div class='coverage-managed-box'><h4>Managed exits · runtime-generated from canonical 1m bars</h4>
            <ul class='coverage-managed'>${items.join('')}</ul>
            <p class='coverage-note'>Managed strategies are never stored as replay, so there is nothing to fill for them. Their one requirement is the market-data bars.</p></div>`);
    }
    return parts.join('');
}

export function createFillController({ byId, buildPayload, onBuilt }) {
    const ui = {
        button: byId('auto-fill-btn'), panel: byId('auto-fill-panel'), plan: byId('auto-fill-plan'), planBody: byId('auto-fill-plan-body'),
        build: byId('auto-fill-build'), cancel: byId('auto-fill-cancel'), job: byId('auto-fill-job'), stage: byId('auto-fill-stage'),
        current: byId('auto-fill-current'), bar: byId('auto-fill-bar'), counts: byId('auto-fill-counts'), elapsed: byId('auto-fill-elapsed'),
        steps: byId('auto-fill-steps'), message: byId('auto-fill-message'), stop: byId('auto-fill-stop'), close: byId('auto-fill-close'),
    };
    let plan = null;
    let frozenBody = null;
    let timer = null;
    let notified = true;      // whether the planner has been told how the current job ended

    const showPlan = () => { ui.panel.hidden = false; ui.plan.hidden = false; ui.job.hidden = true; };
    const showJob = () => { ui.panel.hidden = false; ui.plan.hidden = true; ui.job.hidden = false; };
    const hidePanel = () => { ui.panel.hidden = true; ui.plan.hidden = true; ui.job.hidden = true; };

    function setAvailable(available) {
        ui.button.hidden = !available;
    }

    // -- confirmation: exactly what will be built ---------------------------------------------------------------------

    function renderPlan(p, note) {
        const list = (items, render) => `<ul>${items.map(render).join('')}</ul>`;
        const buildableMissing = (p.missing || []).filter((r) => r.buildable);
        const html = [];
        if (note) html.push(`<p class='fill-message' data-tone='error' role='alert'>${esc(note)}</p>`);
        if (p.nothing_to_build) {
            html.push(`<p class='fill-nothing'>${esc(p.message)}</p>`);
        } else {
            html.push(`<p class='fill-count'>Requested missing combinations: <strong>${buildableMissing.length}</strong></p>`);
            if (buildableMissing.length) {
                html.push(`<div class='fill-requested'>${list(buildableMissing, (r) => `<li data-key='${esc(r.key)}'>${esc(r.label)}</li>`)}</div>`);
            }
            if ((p.prerequisites || []).length) {
                html.push(`<h5>Additional prerequisites</h5><div class='fill-prereqs'>${list(p.prerequisites, (s) => `<li data-key='${esc(s.key)}'>${esc(s.label)}</li>`)}</div>`);
            }
            if ((p.errors || []).length) {
                html.push(`<h5>Cannot build this replay target</h5><div class='fill-error fill-errors'>${list(p.errors, (e) => `<li>${esc(e.label)} — ${esc(e.reason)}</li>`)}</div>`);
            }
            const s = p.summary || {};
            const facts = [
                `Missing combinations: ${Number(s.missing_combinations || 0)}`, `Existing combinations: ${Number(s.existing_combinations || 0)}`,
                `Required prerequisite builds: ${Number(s.prerequisite_builds || 0)}`,
            ];
            if (s.setups_per_layer != null) facts.push(`Expected setups per layer: ${Number(s.setups_per_layer).toLocaleString()}`);
            html.push(`<p class='coverage-note fill-facts'>${esc(facts.join(' · '))}</p>`);
            html.push(`<p class='coverage-note'>Existing covered rows will not be rebuilt. Each layer is built whole (every canonical opportunity), and nothing is rounded, borrowed from another direction or penalty, or replaced by the nearest target.</p>`);
        }
        ui.planBody.innerHTML = html.join('');
        ui.build.hidden = !p.buildable;
        ui.build.disabled = !p.buildable;
        ui.cancel.textContent = p.nothing_to_build || !p.buildable ? 'Close' : 'Cancel';
    }

    async function openPlan() {
        const payload = buildPayload();
        if (!payload.candidate_source) return;
        // Attach to a build that is already running instead of planning a second one.
        try {
            const active = await fetchJson('/api/automation/coverage/build/status');
            if (isRunning(active)) { attach(active); return; }
        } catch (err) { /* the plan below reports any real problem */ }
        frozenBody = JSON.stringify(payload);
        plan = null;
        ui.planBody.textContent = 'Planning the exact replay to build…';
        ui.build.hidden = true;
        showPlan();
        try {
            plan = await fetchJson('/api/automation/coverage/plan', { method: 'POST', body: frozenBody });
            if (plan.active_build && isRunning(plan.active_build)) { attach(plan.active_build); return; }
            renderPlan(plan);
        } catch (err) {
            ui.planBody.innerHTML = `<p class='fill-message' data-tone='error' role='alert'>Could not plan the build: ${esc(err.message)}</p>`;
            ui.build.hidden = true;
        }
    }

    // -- the build: only the confirmed plan, only the frozen request ------------------------------------------------

    async function startBuild() {
        if (!plan || !frozenBody) return;
        ui.build.disabled = true;
        const body = { ...JSON.parse(frozenBody), confirmed_steps: plan.step_keys };
        notified = false;
        try {
            const state = await fetchJson('/api/automation/coverage/build', { method: 'POST', body: JSON.stringify(body) });
            handleState(state);
        } catch (err) {
            const payload = err.payload || {};
            if (payload.code === 'plan_changed' && payload.plan) {
                plan = payload.plan;
                renderPlan(plan, 'The replay to build changed since you opened this plan. Review the new plan and confirm it again.');
                return;
            }
            if (payload.code === 'coverage_build_busy' && payload.active_build) { attach(payload.active_build); return; }
            ui.build.disabled = false;
            ui.planBody.insertAdjacentHTML('afterbegin', `<p class='fill-message' data-tone='error' role='alert'>${esc(err.message)}</p>`);
        }
    }

    // -- the job ----------------------------------------------------------------------------------------------------

    function renderJob(state) {
        const running = isRunning(state);
        const pct = Math.max(0, Math.min(100, Number(state.progress_pct || 0)));
        ui.stage.textContent = state.stage_label || state.status;
        const current = state.current_step;
        ui.current.textContent = current ? `· ${current.label} (${current.index} of ${current.total})` : '';
        ui.bar.style.width = `${pct}%`;
        ui.bar.parentElement.setAttribute('aria-valuenow', String(Math.round(pct)));
        ui.counts.textContent = `${Number(state.completed_work || 0)} / ${Number(state.total_work || 0)}`;
        ui.elapsed.textContent = duration(state.elapsed_seconds);
        ui.steps.innerHTML = (state.steps || []).map((step) => {
            const progress = step.status === 'building' && step.setups_total ? ` ${Math.round((step.setups_done / step.setups_total) * 100)}%` : '';
            const took = step.seconds != null ? ` · ${duration(step.seconds)}` : '';
            return `<li data-status='${esc(step.status)}' data-key='${esc(step.key)}'>${STEP_ICON[step.status] || '○'} ${esc(step.label)}${step.role === 'prerequisite' ? ' <small>(prerequisite)</small>' : ''}
                — ${esc(STEP_TEXT[step.status] || step.status)}${progress}${took}${step.error ? ` · ${esc(step.error)}` : ''}</li>`;
        }).join('');
        let text = state.message || '';
        let tone = '';
        if (state.status === 'COMPLETE') {
            tone = 'success';
            text = state.nothing_to_build ? state.message : `${state.message} Automation was not started: press Run Automation when you are ready.`;
        } else if (state.status === 'FAILED') {
            tone = 'error';
            text = state.error || state.message;
            const remaining = (state.verification && state.verification.remaining_stored) || [];
            if (remaining.length) text += ` Still missing: ${remaining.map((r) => r.label).join('; ')}.`;
            text += ' You can retry: only the still-missing work will be built.';
        } else if (state.status === 'CANCELLED') {
            tone = 'error';
        }
        ui.message.textContent = text;
        ui.message.dataset.tone = tone;
        ui.stop.hidden = !running;
        ui.stop.disabled = Boolean(state.cancelling);
        ui.stop.textContent = state.cancelling ? 'Cancelling…' : 'Cancel build';
        ui.close.hidden = running;
    }

    function handleState(state) {
        showJob();
        renderJob(state);
        if (isRunning(state)) {
            notified = false;
            schedulePoll();
            return;
        }
        finish(state);
    }

    function attach(state) {
        notified = false;
        handleState(state);
    }

    function schedulePoll() {
        clearTimeout(timer);
        timer = setTimeout(poll, POLL_MS);
    }

    async function poll() {
        try {
            const state = await fetchJson('/api/automation/coverage/build/status');
            showJob();
            renderJob(state);
            if (isRunning(state)) { schedulePoll(); return; }
            finish(state);
        } catch (err) {
            ui.message.textContent = `Could not read the build status: ${err.message}`;
            ui.message.dataset.tone = 'error';
            schedulePoll();
        }
    }

    function finish(state) {
        clearTimeout(timer);
        if (notified) return;
        notified = true;
        // The build is only trusted after the SAME coverage preflight is read again for the planner's current settings.
        if (onBuilt) onBuilt(state);
    }

    async function cancelBuild() {
        ui.stop.disabled = true;
        try {
            await fetchJson('/api/automation/coverage/build/cancel', { method: 'POST', body: '{}' });
        } catch (err) {
            ui.message.textContent = `Could not cancel: ${err.message}`;
            ui.message.dataset.tone = 'error';
        }
        poll();
    }

    ui.button.addEventListener('click', openPlan);
    ui.cancel.addEventListener('click', hidePanel);
    ui.build.addEventListener('click', startBuild);
    ui.stop.addEventListener('click', cancelBuild);
    ui.close.addEventListener('click', hidePanel);

    return {
        setAvailable,
        /** The planner's settings changed: a plan on screen no longer matches them. A running job keeps its frozen request. */
        reset() {
            plan = null;
            frozenBody = null;
            if (!ui.plan.hidden) hidePanel();
        },
        /** On page load: show a build that is already running (started here earlier, or by another tab). */
        async attachIfRunning() {
            try {
                const state = await fetchJson('/api/automation/coverage/build/status');
                if (isRunning(state)) attach(state);
            } catch (err) { /* the job indicator reports unavailable status endpoints */ }
        },
    };
}
