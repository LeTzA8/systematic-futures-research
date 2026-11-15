// Simulation configuration: one place that maps the page's controls <-> the compact URL <-> the API request.
//
// DOM-free on purpose. The SetupDefinition is chosen on the page (/simulate?setup=<id>) and is not part of the
// configuration; only the small simulation configuration is encoded alongside it. Defaults are omitted from the URL so
// a link stays short and a default change in the backend options is picked up by old links.
//
// The account rulebook is the shared Prop rulebook of core/rulebook.js: `cfg.rulebook` holds its form values plus the
// `base` template it started from, and the request always carries the FULL current values.

import {
    CUSTOM, describeRulebookValues, findRulebook, presetFields, rulebookFields, rulebookLabel, rulebookPayload as buildRulebookPayload,
    validateRulebook,
} from '../../core/rulebook.js';

export { rulebookFields };

export const MODE_STRATEGY = 'strategy';
export const MODE_PROP = 'prop';
export const REPLAY_VERSION = 'v1';
export const REPLAY_RESOLUTION = '1m';
export const STARTS_PRESETS = ['all', '250', '100', '50'];

const num = (value) => (value === '' || value === null || value === undefined ? NaN : Number(value));
const isNum = (value) => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));

// Canonical URL / label form of a break-even trigger: 1 -> "1.0", 0.75 -> "0.75".
export function formatBreakEven(value) {
    const text = String(Number(value));
    return text.includes('.') ? text : `${text}.0`;
}

export function breakEvenChoices(options, targetR) {
    return options.break_even_options.filter((value) => value < Number(targetR));
}

// ---- exit management (the same model Automation carries: break-even, trailing stops, profit lock) -----------------------

export const EXIT_FIXED = 'fixed_target';
export const defaultExit = () => ({ strategy: EXIT_FIXED, beArm: '', trailArm: '', trailMode: 'r_distance', trailDist: '', lockArm: '', lockR: '' });

/** The control keys a strategy uses (be_arm, trail_arm, trail_mode, trail_dist, lock_arm, lock_r), from the shared registry. */
export const exitFields = (options, strategy) => options.exit_management.strategies.find((s) => s.id === strategy)?.fields || [];

export const exitIsManaged = (exit) => Boolean(exit) && exit.strategy !== EXIT_FIXED;
const rNum = (value) => (isNum(value) ? Number(value) : NaN);

/** Why an exit configuration cannot run with this hard target, or null.  Mirrors the shared server-side validation. */
export function exitProblem(exit, targetR) {
    if (!exitIsManaged(exit)) return null;
    const target = Number(targetR);
    const positive = (value, label) => (rNum(value) > 0 ? null : `${label} must be a positive number.`);
    const below = (value, label) => (rNum(value) < target ? null : `${label} (${value}R) must be strictly below the +${target}R target.`);
    switch (exit.strategy) {
        case 'break_even':
            return positive(exit.beArm, 'Break-even arm') || below(exit.beArm, 'Break-even arm');
        case 'r_trail':
            return positive(exit.trailArm, 'Trail arm') || below(exit.trailArm, 'Trail arm') || positive(exit.trailDist, 'Trail distance');
        case 'prev_bar_trail':
            return positive(exit.trailArm, 'Trail arm') || below(exit.trailArm, 'Trail arm');
        case 'be_then_trail':
            return positive(exit.beArm, 'Break-even arm') || below(exit.beArm, 'Break-even arm')
                || positive(exit.trailArm, 'Trail arm') || below(exit.trailArm, 'Trail arm')
                || (rNum(exit.trailArm) < rNum(exit.beArm) ? `The trail arm (${exit.trailArm}R) must be at or after the break-even arm (${exit.beArm}R).` : null)
                || (exit.trailMode === 'r_distance' ? positive(exit.trailDist, 'Trail distance') : null);
        case 'profit_lock':
            return positive(exit.lockArm, 'Lock arm') || below(exit.lockArm, 'Lock arm')
                || (isNum(exit.lockR) && rNum(exit.lockR) >= 0 ? null : 'Locked profit must be zero or more.')
                || (rNum(exit.lockR) < rNum(exit.lockArm) ? null : `Locked profit (${exit.lockR}R) must be below the lock arm (${exit.lockArm}R).`);
        default:
            return `Unknown exit strategy '${exit.strategy}'.`;
    }
}

/** The request / URL-independent payload the API validates strictly (only the fields the strategy uses). */
export function exitPayload(exit) {
    const n = (value) => Number(value);
    switch (exit.strategy) {
        case 'break_even': return { strategy: exit.strategy, be_arm_r: n(exit.beArm) };
        case 'r_trail': return { strategy: exit.strategy, trail_arm_r: n(exit.trailArm), trail_distance_r: n(exit.trailDist) };
        case 'prev_bar_trail': return { strategy: exit.strategy, trail_arm_r: n(exit.trailArm) };
        case 'be_then_trail':
            return {
                strategy: exit.strategy, be_arm_r: n(exit.beArm), trail_arm_r: n(exit.trailArm), trail_mode: exit.trailMode,
                ...(exit.trailMode === 'r_distance' ? { trail_distance_r: n(exit.trailDist) } : {}),
            };
        case 'profit_lock': return { strategy: exit.strategy, lock_arm_r: n(exit.lockArm), lock_r: n(exit.lockR) };
        default: return null;
    }
}

export function exitLabel(options, exit) {
    if (!exitIsManaged(exit)) return 'Fixed target';
    const base = options.exit_management.strategies.find((s) => s.id === exit.strategy)?.label || exit.strategy;
    const parts = [];
    if (isNum(exit.beArm) && ['break_even', 'be_then_trail'].includes(exit.strategy)) parts.push(`BE @ ${exit.beArm}R`);
    if (isNum(exit.trailArm) && ['r_trail', 'prev_bar_trail', 'be_then_trail'].includes(exit.strategy)) {
        const how = (exit.strategy === 'prev_bar_trail' || exit.trailMode === 'prev_bar') ? 'previous 1m bar' : `${exit.trailDist}R distance`;
        parts.push(`trail after ${exit.trailArm}R (${how})`);
    }
    if (isNum(exit.lockArm) && exit.strategy === 'profit_lock') parts.push(`lock +${exit.lockR}R @ ${exit.lockArm}R`);
    return `${base}${parts.length ? ` · ${parts.join(' · ')}` : ''}`;
}

export function riskPolicyById(options, id) {
    return options.risk_policies.find((policy) => policy.id === id) || null;
}

export function defaultRiskId(options, mode) {
    return mode === MODE_PROP ? options.default_risk_policy.prop : options.default_risk_policy.strategy;
}

/** Strategy sizes net-R from a fixed dollar budget; buffer-based policies need an account (Prop Evaluation). */
export function riskAllowedInMode(policyType, mode) {
    return mode === MODE_PROP || policyType === 'fixed';
}

export function presetRulebook(options, id) {
    return presetFields(options, id);
}

export function defaultConfig(options) {
    return {
        mode: MODE_STRATEGY,
        oneTrade: false,
        direction: 'original',
        breakEven: null,
        exit: defaultExit(),
        feeProfile: options.defaults.execution_policy.fee_profile,
        penaltyProfile: options.defaults.execution_policy.penalty_profile,
        targetR: options.default_target_r,
        risk: { policyId: defaultRiskId(options, MODE_STRATEGY), draft: null },
        riskTouched: false,
        rulebook: presetRulebook(options, options.rulebooks[0].rulebook_id),
        compare: false,
        period: { mode: 'full', start: '', end: '' },
        starts: 'all',
    };
}

export function parsePeriod(text) {
    if (!text || text === 'full') return { mode: 'full', start: '', end: '' };
    const [start, end] = String(text).split('..');
    return { mode: 'custom', start: start || '', end: end || '' };
}

export function configFromQuery(query, options) {
    const cfg = defaultConfig(options);
    const warnings = [];
    if (query.mode === MODE_PROP) cfg.mode = MODE_PROP;
    cfg.oneTrade = query.one_trade === '1';
    if (query.direction === 'reverse') cfg.direction = 'reverse';
    else if (query.direction && query.direction !== 'original') warnings.push(`Direction '${query.direction}' is not supported; using Original.`);
    if (options.fee_profiles.some((p) => p.name === query.fee_profile)) cfg.feeProfile = query.fee_profile;
    else if (query.fee_profile) warnings.push(`Fee profile '${query.fee_profile}' is unknown; using ${cfg.feeProfile}.`);
    if (options.penalty_profiles.some((p) => p.name === query.penalty_profile)) cfg.penaltyProfile = query.penalty_profile;
    else if (query.penalty_profile) warnings.push(`Execution penalty '${query.penalty_profile}' is unknown; using ${cfg.penaltyProfile}.`);
    if (isNum(query.target_r)) {
        const known = options.replay_targets.some((t) => Math.abs(t.target_r - Number(query.target_r)) < 1e-9);
        if (known) cfg.targetR = Number(query.target_r);
        else warnings.push(`Replay target +${query.target_r}R has no stored results; using +${cfg.targetR}R.`);
    }
    if (query.break_even && query.break_even !== 'off') {
        const requested = Number(query.break_even);
        if (breakEvenChoices(options, cfg.targetR).includes(requested)) cfg.breakEven = requested;
        else warnings.push(`Break-even '${query.break_even}' is not valid for a +${cfg.targetR}R target; break-even is Off.`);
    }

    // Exit management (Prop Evaluation): the same strategy / parameter vocabulary Automation uses.
    if (query.exit && query.exit !== EXIT_FIXED) {
        const known = options.exit_management.strategies.some((s) => s.id === query.exit);
        const exit = {
            strategy: query.exit, beArm: query.be_arm ?? '', trailArm: query.trail_arm ?? '',
            trailMode: query.trail_mode === 'prev_bar' || query.exit === 'prev_bar_trail' ? 'prev_bar' : 'r_distance',
            trailDist: query.trail_dist ?? '', lockArm: query.lock_arm ?? '', lockR: query.lock_r ?? '',
        };
        const problem = !known ? `Exit management '${query.exit}' is unknown.`
            : cfg.mode !== MODE_PROP ? 'Exit management runs in Prop Evaluation mode.'
            : cfg.breakEven ? 'Exit management and the break-even lens cannot both be set.' : exitProblem(exit, cfg.targetR);
        if (problem) warnings.push(`${problem} Using the fixed target.`);
        else cfg.exit = exit;
    }

    // Risk: a saved/preset ID, or an inline draft.
    cfg.risk.policyId = defaultRiskId(options, cfg.mode);
    if (query.risk_policy === 'draft') {
        const type = query.risk_type === 'fixed' ? 'fixed' : 'buffer_divisor';
        cfg.risk = {
            policyId: cfg.risk.policyId,
            draft: {
                type, name: '',
                risk_usd: isNum(query.risk_usd) ? Number(query.risk_usd) : 300,
                divisor: isNum(query.divisor) ? Number(query.divisor) : 3,
                floor_usd: isNum(query.floor) ? Number(query.floor) : 300,
            },
        };
        cfg.riskTouched = true;
    } else if (query.risk_policy) {
        const policy = riskPolicyById(options, query.risk_policy);
        if (policy && riskAllowedInMode(policy.type, cfg.mode)) { cfg.risk.policyId = policy.id; cfg.riskTouched = true; }
        else warnings.push(`Risk preset '${query.risk_policy}' is not available${policy ? ' in Strategy mode' : ''}; using the default.`);
    }

    // Account: a template (or saved rulebook) plus overrides, same URL keys the candidate Prop page uses.
    const firstTemplate = options.rulebooks[0].rulebook_id;
    let base = firstTemplate;
    if (query.rulebook === CUSTOM) base = CUSTOM;
    else if (findRulebook(options, query.rulebook)) base = query.rulebook;
    else if (query.rulebook) warnings.push(`Rulebook '${query.rulebook}' is unknown; using ${findRulebook(options, firstTemplate).display_name}.`);
    cfg.rulebook = presetFields(options, base === CUSTOM ? firstTemplate : base);
    cfg.rulebook.base = base;
    for (const [param, key] of Object.entries({ balance: 'balance', target: 'target', max_loss: 'maxLoss', min_days: 'minDays' })) {
        if (isNum(query[param])) cfg.rulebook[key] = Number(query[param]);
    }
    if (options.trailing_modes.some((m) => m.id === query.trailing)) cfg.rulebook.trailing = query.trailing;
    else if (query.trailing) warnings.push(`Trailing mode '${query.trailing}' is not supported; using ${cfg.rulebook.trailing}.`);
    if (query.trail_lock === 'none') cfg.rulebook.trailLock = '';
    else if (isNum(query.trail_lock)) cfg.rulebook.trailLock = Number(query.trail_lock);
    if (query.dll === 'off') { cfg.rulebook.dllOn = false; cfg.rulebook.dll = ''; }
    else if (isNum(query.dll)) { cfg.rulebook.dllOn = true; cfg.rulebook.dll = Number(query.dll); }
    cfg.compare = query.compare === '1';

    cfg.period = parsePeriod(query.period);
    if (query.starts && query.starts !== 'all') {
        const n = Math.floor(Number(query.starts));
        if (Number.isFinite(n) && n > 0) cfg.starts = n;
        else warnings.push(`Start paths '${query.starts}' is not a positive number; using all eligible paths.`);
    }
    return { cfg, warnings };
}

function diff(value, baseline) {
    return String(value) !== String(baseline) ? value : null;
}

export function configToQuery(cfg, options) {
    const defaults = defaultConfig(options);
    const baseRulebook = presetFields(options, cfg.rulebook.base === CUSTOM ? options.rulebooks[0].rulebook_id : cfg.rulebook.base);
    const out = {
        mode: cfg.mode === MODE_PROP ? MODE_PROP : null,
        one_trade: cfg.oneTrade ? '1' : null,
        direction: cfg.direction === 'reverse' ? 'reverse' : null,
        break_even: cfg.breakEven ? formatBreakEven(cfg.breakEven) : null,
        exit: null, be_arm: null, trail_arm: null, trail_mode: null, trail_dist: null, lock_arm: null, lock_r: null,
        fee_profile: diff(cfg.feeProfile, defaults.feeProfile),
        penalty_profile: diff(cfg.penaltyProfile, defaults.penaltyProfile),
        target_r: diff(cfg.targetR, defaults.targetR),
        risk_policy: null, risk_type: null, risk_usd: null, divisor: null, floor: null,
        rulebook: null, balance: null, target: null, max_loss: null, trailing: null, trail_lock: null, dll: null, min_days: null,
        compare: null,
        period: cfg.period.mode === 'custom' ? `${cfg.period.start}..${cfg.period.end}` : null,
        starts: cfg.starts === 'all' ? null : String(cfg.starts),
    };
    if (cfg.risk.draft) {
        const d = cfg.risk.draft;
        out.risk_policy = 'draft';
        out.risk_type = d.type;
        if (d.type === 'fixed') out.risk_usd = d.risk_usd;
        else { out.divisor = d.divisor; out.floor = d.floor_usd; }
    } else if (cfg.risk.policyId !== defaultRiskId(options, cfg.mode)) {
        out.risk_policy = cfg.risk.policyId;
    }
    if (cfg.mode === MODE_PROP && exitIsManaged(cfg.exit)) {
        const e = cfg.exit;
        out.exit = e.strategy;
        if (['break_even', 'be_then_trail'].includes(e.strategy)) out.be_arm = e.beArm;
        if (['r_trail', 'prev_bar_trail', 'be_then_trail'].includes(e.strategy)) out.trail_arm = e.trailArm;
        if (e.strategy === 'be_then_trail') out.trail_mode = e.trailMode;
        if (e.strategy === 'r_trail' || (e.strategy === 'be_then_trail' && e.trailMode === 'r_distance')) out.trail_dist = e.trailDist;
        if (e.strategy === 'profit_lock') { out.lock_arm = e.lockArm; out.lock_r = e.lockR; }
    }
    if (cfg.mode === MODE_PROP) {
        const r = cfg.rulebook;
        out.rulebook = r.base !== options.rulebooks[0].rulebook_id ? r.base : null;
        out.balance = diff(r.balance, baseRulebook.balance);
        out.target = diff(r.target, baseRulebook.target);
        out.max_loss = diff(r.maxLoss, baseRulebook.maxLoss);
        out.trailing = diff(r.trailing, baseRulebook.trailing);
        out.trail_lock = String(r.trailLock) !== String(baseRulebook.trailLock) ? (r.trailLock === '' ? 'none' : r.trailLock) : null;
        out.dll = r.dllOn !== baseRulebook.dllOn || (r.dllOn && String(r.dll) !== String(baseRulebook.dll)) ? (r.dllOn ? r.dll : 'off') : null;
        out.min_days = diff(r.minDays, baseRulebook.minDays);
        out.compare = cfg.compare ? '1' : null;
    }
    return out;
}

function riskPayload(cfg) {
    if (!cfg.risk.draft) return cfg.risk.policyId;
    const d = cfg.risk.draft;
    return d.type === 'fixed' ? { type: 'fixed', risk_usd: d.risk_usd } : { type: 'buffer_divisor', divisor: d.divisor, floor_usd: d.floor_usd };
}

/** The full rulebook object a simulation carries (never a reference to a template). */
export function rulebookPayload(cfg, options) {
    return buildRulebookPayload(cfg.rulebook, options);
}

/** The API request. `starts_mode` is always explicit here, but the backend defaults to ALL when it is absent. */
export function configToPayload(cfg, setupId, options, extra = {}) {
    const sample = cfg.starts !== 'all';
    return {
        setup_definition_id: setupId,
        mode: cfg.mode,
        period: cfg.period.mode === 'custom' ? { start: cfg.period.start || null, end: cfg.period.end || null } : 'full',
        starts_mode: sample ? 'sample' : 'all',
        ...(sample ? { starts_count: cfg.starts } : {}),
        trading_policy: { one_trade_per_session: cfg.oneTrade },
        execution_policy: {
            direction: cfg.direction,
            break_even_trigger_r: cfg.breakEven,
            fee_profile: cfg.feeProfile,
            penalty_profile: cfg.penaltyProfile,
            ...(cfg.mode === MODE_PROP && exitIsManaged(cfg.exit) ? { exit_management: exitPayload(cfg.exit) } : {}),
        },
        replay_policy: { target_r: cfg.targetR, execution_model_version: REPLAY_VERSION, resolution: REPLAY_RESOLUTION },
        risk_policy: riskPayload(cfg),
        ...(cfg.mode === MODE_PROP ? { rulebook: rulebookPayload(cfg, options), compare_accounts: cfg.compare } : {}),
        ...extra,
    };
}

/** Stable key of everything that changes the simulated outcome; compared with the last run to flag stale results. */
export function configKey(cfg, setupId, options) {
    return JSON.stringify(configToPayload(cfg, setupId, options));
}

export function validateConfig(cfg) {
    const bad = (message) => message;
    if (cfg.period.mode === 'custom') {
        if (!cfg.period.start && !cfg.period.end) return bad('Choose a start and/or end date for the custom period.');
        if (cfg.period.start && cfg.period.end && cfg.period.start > cfg.period.end) return bad('The period start is after its end.');
    }
    if (cfg.starts !== 'all' && !(Number(cfg.starts) >= 1)) return bad('Start paths must be a positive whole number.');
    const d = cfg.risk.draft;
    if (d) {
        if (d.type === 'fixed' && !(d.risk_usd > 0)) return bad('Risk amount must be positive.');
        if (d.type !== 'fixed' && !(d.divisor > 0)) return bad('Divisor must be positive.');
        if (d.type !== 'fixed' && !(d.floor_usd >= 0)) return bad('Minimum risk cannot be negative.');
        if (!riskAllowedInMode(d.type, cfg.mode)) return bad('A buffer-based risk policy needs an account: use Prop Evaluation.');
    }
    if (cfg.mode === MODE_PROP) {
        const problem = validateRulebook(cfg.rulebook);
        if (problem) return bad(problem);
        const exit = exitProblem(cfg.exit, cfg.targetR);
        if (exit) return bad(exit);
        if (exitIsManaged(cfg.exit) && cfg.breakEven) return bad('Choose either the break-even lens or an exit management, not both.');
    }
    return null;
}

export const parseNumber = num;

export { describeRulebookValues };

/**
 * Every value a Research hand-off carries, as [label, text] pairs for the import banner: exactly what the
 * controls now hold, so the page states what was imported instead of leaving it implicit.
 */
export function importedValues(cfg, setup, options, { describeRisk }) {
    const risk = cfg.risk.draft
        ? describeRisk(cfg.risk.draft.type, cfg.risk.draft)
        : (riskPolicyById(options, cfg.risk.policyId)?.label || cfg.risk.policyId);
    const items = [
        ['Setup', setup.name],
        ['Mode', cfg.mode === MODE_PROP ? 'Prop Evaluation' : 'Strategy'],
        ['Risk policy', risk],
        ['Direction', cfg.direction === 'reverse' ? 'Reverse' : 'Original'],
        ['Target', `+${cfg.targetR}R`],
        ['Exit management', exitLabel(options, cfg.exit)],
        ['Fees', cfg.feeProfile.replaceAll('_', ' ')],
        ['Execution penalty', cfg.penaltyProfile],
        ['One trade per session', cfg.oneTrade ? 'On' : 'Off'],
        ['Period', cfg.period.mode === 'custom' ? `${cfg.period.start || 'start'} → ${cfg.period.end || 'end'}` : 'Full available period'],
        ['Start paths', cfg.starts === 'all' ? 'All eligible paths' : String(cfg.starts)],
    ];
    if (cfg.mode === MODE_PROP) {
        items.splice(3, 0, ['Rulebook', describeRulebookValues(cfg.rulebook, rulebookLabel(cfg.rulebook, options))]);
    }
    return items;
}
