// Constants and number formatting shared by the Prop Evaluation renderers (prop-render.js re-exports them for existing importers).

export const OUTCOMES = ['PASSED', 'FAILED', 'EXPIRED'];
export const OUTCOME_LABEL = { PASSED: 'Passed', FAILED: 'Failed', EXPIRED: 'Expired' };

export const isNum = (value) => value !== null && value !== undefined && value !== '' && Number.isFinite(Number(value));

export function money(value, { sign = false, digits = 0 } = {}) {
    if (!isNum(value)) return '—';
    const n = Number(value);
    const body = `$${Math.abs(n).toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })}`;
    if (n < 0) return `−${body}`;
    return sign && n > 0 ? `+${body}` : body;
}

export const pct = (value, digits = 1) => (isNum(value) ? `${Number(value).toFixed(digits)}%` : '—');
export const plain = (value, digits = 1) => (isNum(value) ? Number(value).toFixed(digits).replace(/\.0+$/, '') : '—');

/** A statistic that can legitimately be undefined (skewness of a constant sample): shown as an em dash. */
export const fixed = (value, digits = 2) => (isNum(value) ? Number(value).toFixed(digits).replace('-', '−') : '—');
