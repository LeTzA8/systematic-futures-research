// Prop rulebook values: ONE shape shared by Simulate, Research and Settings. DOM-free.
//
// The form shape mirrors PropRuleBook exactly (no account semantics are invented here):
//   balance <-> starting_balance_usd      target <-> profit_target_usd     maxLoss <-> max_loss_usd (MLL)
//   trailing <-> trailing_mode            trailLock <-> trailing_lock_threshold_usd ('' = none, never 0)
//   dllOn/dll <-> daily_loss_limit_usd (null = off; a session lockout, never an account failure)
//   minDays <-> minimum_trading_days
// `base` is the template/saved rulebook the values started from ('custom' = none). A rulebook is "Modified" when its
// values differ from its base. Whatever the base, a run always carries the FULL current values (rulebookPayload), so a
// mutable preset can never change what a historical run meant.

export const CUSTOM = 'custom';
export const FIELD_KEYS = Object.freeze(['balance', 'target', 'maxLoss', 'trailing', 'trailLock', 'dllOn', 'dll', 'minDays']);

const isBlank = (value) => value === '' || value === null || value === undefined;
export const parseNumber = (value) => (isBlank(value) ? NaN : Number(value));
const money = (value) => `$${Number(value).toLocaleString('en-US')}`;

/** Form values of a stored rulebook object (``PropRuleBook.to_dict()`` / a saved definition). */
export function rulebookFields(rulebook) {
    return {
        base: rulebook.rulebook_id,
        balance: rulebook.starting_balance_usd,
        target: rulebook.profit_target_usd,
        maxLoss: rulebook.max_loss_usd,
        trailing: rulebook.trailing_mode,
        trailLock: rulebook.trailing_lock_threshold_usd ?? '',
        dllOn: rulebook.daily_loss_limit_usd != null,
        dll: rulebook.daily_loss_limit_usd ?? '',
        minDays: rulebook.minimum_trading_days || 0,
    };
}

export function findRulebook(options, id) {
    return (options.rulebooks || []).find((rulebook) => rulebook.rulebook_id === id) || null;
}

/** Values of a template/saved rulebook; an unknown id falls back to the first template (callers report that). */
export function presetFields(options, id) {
    return rulebookFields(findRulebook(options, id) || options.rulebooks[0]);
}

export function sameValues(a, b) {
    return FIELD_KEYS.every((key) => String(a[key]) === String(b[key]));
}

export function isModified(values, options) {
    const template = values.base === CUSTOM ? null : findRulebook(options, values.base);
    return template ? !sameValues(values, rulebookFields(template)) : false;
}

/** "Custom 50K", "Custom 50K · Modified" or "Custom rulebook" (no template). */
export function rulebookLabel(values, options) {
    const template = values.base === CUSTOM ? null : findRulebook(options, values.base);
    if (!template) return 'Custom rulebook';
    return isModified(values, options) ? `${template.display_name} · Modified` : template.display_name;
}

/** The first problem with the values, or null. Mirrors PropRuleBook's own validation. */
export function validateRulebook(c) {
    if (!(c.balance > 0)) return 'Starting balance must be a positive number.';
    if (!(c.target > 0)) return 'Profit target must be a positive number.';
    if (!(c.maxLoss > 0)) return 'Max loss / MLL must be a positive number.';
    if (c.maxLoss >= c.balance) return 'Max loss / MLL must be smaller than the starting balance.';
    if (c.trailLock !== '' && !(c.trailLock >= c.balance - c.maxLoss)) return 'Trail lock level cannot be below the initial failure threshold.';
    if (c.trailLock !== '' && c.trailing === 'static') return 'A trail lock level only applies to a trailing drawdown mode.';
    if (c.dllOn && !(c.dll > 0)) return 'Enter a positive daily loss limit or turn it off.';
    if (!(c.minDays >= 0)) return 'Minimum trading days cannot be negative.';
    return null;
}

/**
 * The API object for a simulation or a Research run: the FULL current values, never a reference to a preset.
 * ``rulebook_id`` names the template only while the values still equal it; otherwise it is 'custom'.
 */
export function rulebookPayload(values, options) {
    const template = values.base === CUSTOM ? null : findRulebook(options, values.base);
    const modified = isModified(values, options);
    return {
        rulebook_id: template && !modified ? template.rulebook_id : CUSTOM,
        display_name: rulebookLabel(values, options),
        starting_balance_usd: values.balance,
        profit_target_usd: values.target,
        max_loss_usd: values.maxLoss,
        trailing_mode: values.trailing,
        trailing_lock_threshold_usd: values.trailLock === '' ? null : values.trailLock,
        daily_loss_limit_usd: values.dllOn ? values.dll : null,
        minimum_trading_days: values.minDays || 0,
    };
}

/** One readable line for an account rulebook: the values a run will actually use. */
export function describeRulebookValues(values, name = null) {
    const parts = [
        `${money(values.balance)} start`, `${money(values.target)} target`, `MLL ${money(values.maxLoss)}`,
        values.trailing === 'static' ? 'static drawdown' : `${values.trailing} trailing${values.trailLock === '' ? '' : `, locks at ${money(values.trailLock)}`}`,
        values.dllOn ? `DLL ${money(values.dll)} session lockout` : 'DLL off',
        `${values.minDays || 0} minimum trading days`,
    ];
    return `${name || (values.base === CUSTOM ? 'Custom rulebook' : values.base)} · ${parts.join(' · ')}`;
}

/** Describe an API rulebook object (e.g. the frozen rulebook echoed by a Research estimate). */
export function describeRulebookObject(rulebook) {
    return describeRulebookValues(rulebookFields(rulebook), rulebook.display_name || rulebook.rulebook_id);
}
