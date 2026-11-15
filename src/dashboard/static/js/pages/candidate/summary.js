import {
    badge, clearState, el, fetchJson, formatDirectPercent, formatNumber, formatPercent, formatR,
    lensBadges, lensLabel, renderRule, renderState, selectionLabel, signedClass, startCandidateWorkspace,
} from './shared.js';

const root = document.getElementById('candidate-summary');
const metricsBody = document.getElementById('summary-metrics-body');
const metricsState = document.getElementById('summary-metrics-state');
const metricsWrap = document.getElementById('summary-metrics-wrap');

function cell(content, className = '', title = '') {
    const node = el('td', className);
    if (content instanceof Node) node.append(content);
    else node.textContent = content ?? '—';
    if (title) node.title = title;
    return node;
}

function signedPp(value, digits = 2) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : ''}${numeric.toFixed(digits)}pp`;
}

function signedCount(value) {
    if (value === null || value === undefined || !Number.isFinite(Number(value))) return '—';
    const numeric = Number(value);
    return `${numeric > 0 ? '+' : ''}${formatNumber(numeric)}`;
}

function wilson(row, period) {
    const low = row[`${period}_wilson_low`];
    const high = row[`${period}_wilson_high`];
    return low == null || high == null ? '—' : `${formatPercent(low)}–${formatPercent(high)}`;
}

function undecided(row, period) {
    const keys = ['ambiguous', 'no_exit', 'invalid_at_entry', 'no_data'];
    if (keys.every((key) => row[`${period}_${key}`] == null)) return '—';
    return keys.map((key) => formatNumber(row[`${period}_${key}`])).join(' / ');
}

function metricRows(ctx) {
    const row = ctx.lensCandidate;
    const confirmed = Boolean(row.confirmation_evaluated);
    const base = { discovery: row.discovery_baseline || {}, confirmation: row.confirmation_baseline || {} };
    const value = (period, key) => (period === 'confirmation' && !confirmed ? null : row[`${period}_${key}`]);
    const both = (render, signed = false) => ['discovery', 'confirmation'].map((period) => {
        if (period === 'confirmation' && !confirmed) return cell('—', '', 'Not confirmation-tested at search time');
        const content = render(period);
        return cell(content, signed ? signedClass(signed(period)) : '');
    });
    const diffCell = (content, raw) => cell(confirmed ? content : '—', confirmed ? signedClass(raw) : '');
    const decidedDiff = confirmed && value('confirmation', 'decided') != null && value('discovery', 'decided') != null
        ? Number(value('confirmation', 'decided')) - Number(value('discovery', 'decided'))
        : null;

    const rows = [
        ['Matched setups', both((p) => formatNumber(value(p, 'total'))), diffCell('', null)],
        ['Decided trades', both((p) => `${formatNumber(value(p, 'decided'))} (${formatDirectPercent(value(p, 'decided_pct'))})`), cell(confirmed ? signedCount(decidedDiff) : '—', '', 'Sample-size difference (confirmation − discovery)')],
        ['Wins', both((p) => formatNumber(value(p, 'wins'))), diffCell('', null)],
        ['Losses', both((p) => formatNumber(value(p, 'losses'))), diffCell('', null)],
    ];
    if (ctx.lens.breakEven) {
        rows.push(['Break-even exits', both((p) => formatNumber(value(p, 'be_exits'))), diffCell('', null)]);
    }
    rows.push(
        ['Ambiguous / no exit / invalid / no data', both((p) => undecided(row, p)), diffCell('', null)],
        ['Win rate', both((p) => formatPercent(value(p, 'win_rate'))), diffCell(signedPp(row.confirmation_minus_discovery_win_rate_pp), row.confirmation_minus_discovery_win_rate_pp)],
        ['Wilson 95% CI', both((p) => wilson(row, p)), diffCell('', null)],
        ['Net R', both((p) => formatR(value(p, 'net_r'), 2), (p) => value(p, 'net_r')), diffCell('', null)],
        ['Expectancy', both((p) => formatR(value(p, 'expectancy_r')), (p) => value(p, 'expectancy_r')), diffCell(formatR(row.confirmation_minus_discovery_expectancy_r), row.confirmation_minus_discovery_expectancy_r), true],
        ['Baseline expectancy (same period)', both((p) => formatR(base[p].expectancy_r), (p) => base[p].expectancy_r), diffCell('', null)],
        ['Δ expectancy vs baseline', both((p) => formatR(value(p, 'expectancy_delta_r')), (p) => value(p, 'expectancy_delta_r')), diffCell('', null)],
        ['Δ win rate vs baseline', both((p) => signedPp(value(p, 'win_rate_delta_pp')), (p) => value(p, 'win_rate_delta_pp')), diffCell('', null)],
        ['Retained % of period', both((p) => formatDirectPercent(value(p, 'retained_pct'), 2)), diffCell('', null)],
    );
    return rows;
}

function renderMetrics(ctx) {
    clearState(metricsState);
    metricsWrap.hidden = false;
    document.getElementById('summary-semantics').replaceChildren(el('span', '', 'Showing'), ...lensBadges(ctx.lens));
    const rows = metricRows(ctx).map(([label, cells, diff, strong]) => {
        const tr = el('tr', strong ? 'candidate-row-strong' : '');
        tr.append(cell(label), ...cells, diff);
        return tr;
    });
    if (!ctx.lensCandidate.confirmation_evaluated) {
        const note = el('tr');
        const td = cell('Confirmation was not evaluated: this candidate was not selected for confirmation at search time. Its confirmation metrics are intentionally not stored.', 'research-note');
        td.colSpan = 4;
        note.append(td);
        rows.push(note);
    }
    metricsBody.replaceChildren(...rows);
}

function identityRow(label, value) {
    const row = el('div');
    const content = el('strong');
    if (value instanceof Node) content.append(value);
    else content.textContent = value ?? '—';
    row.append(el('span', '', label), content);
    return row;
}

function renderIdentity(ctx) {
    const candidate = ctx.candidate;
    const rule = el('span');
    renderRule(rule, candidate.filter_description);
    const ranks = candidate.rank_expectancy == null
        ? '—'
        : `expectancy #${formatNumber(candidate.rank_expectancy)} · Wilson low #${formatNumber(candidate.rank_wilson_low)} · win rate #${formatNumber(candidate.rank_win_rate)} · decided #${formatNumber(candidate.rank_decided)}`;
    document.getElementById('summary-identity').replaceChildren(
        identityRow('Candidate ID', candidate.candidate_id),
        identityRow('Filter ID', candidate.filter_id),
        identityRow('Full rule', rule),
        identityRow('Predicates', String(candidate.predicate_ids || '').split(',').join(', ')),
        identityRow('Depth', String(candidate.depth)),
        identityRow('Original Pareto status', candidate.is_pareto ? 'On the original-direction discovery Pareto frontier' : 'Not on the Pareto frontier'),
        identityRow('Selection reasons', selectionLabel(candidate.selection_reasons)),
        identityRow('Confirmation-tested', candidate.confirmation_evaluated ? 'Yes' : 'No'),
        identityRow('Eligibility', candidate.eligible ? 'Eligible' : `Excluded · ${String(candidate.exclusion_reason || 'unspecified').replaceAll('_', ' ')}`),
        identityRow('Redundancy', candidate.redundant_with ? `Redundant with ${candidate.redundant_with}` : 'None recorded'),
        identityRow('Discovery ranks (eligible)', ranks),
    );
}

function renderPredicates(ctx) {
    const byId = Object.fromEntries((ctx.run.predicates || []).map((predicate) => [predicate.predicate_id, predicate]));
    const ids = String(ctx.candidate.predicate_ids || '').split(',').map((id) => id.trim()).filter(Boolean);
    document.getElementById('summary-predicate-count').textContent = `${ids.length} frozen predicate${ids.length === 1 ? '' : 's'}`;
    const rows = ids.map((id) => {
        const predicate = byId[id];
        const tr = el('tr');
        tr.dataset.predicateId = id;
        if (!predicate) {
            const missing = cell(`${id} · definition not found in the run's persisted predicates`);
            missing.colSpan = 9;
            tr.append(missing);
            return tr;
        }
        const dataSource = predicate.rule_source || predicate.source;
        const origin = [predicate.source];
        const levels = predicate.quantile_levels || [];
        const raw = predicate.raw_quantiles || [];
        const originTitle = levels.length ? `Quantile levels ${JSON.stringify(levels)} → discovery values ${JSON.stringify(raw)}` : '';
        tr.append(
            cell(id, 'candidate-mono'),
            cell(el('span', '', predicate.label)),
            cell(predicate.field, 'candidate-mono'),
            cell(dataSource),
            cell(predicate.timeframe || '—'),
            cell(predicate.operator, 'candidate-mono'),
            cell(JSON.stringify(predicate.value), 'candidate-mono'),
            cell(origin.join(' · '), '', originTitle),
            cell(`${formatNumber(predicate.discovery_support)} (${formatDirectPercent(predicate.discovery_support_pct)})`),
        );
        return tr;
    });
    document.getElementById('summary-predicate-body').replaceChildren(...rows);
}

async function renderFullSetup(ctx) {
    const state = document.getElementById('summary-full-setup-state');
    const body = document.getElementById('summary-full-setup-body');
    const promote = document.getElementById('summary-promote-setup');
    try {
        const definition = await fetchJson(`/api/research/combinations/runs/${encodeURIComponent(ctx.runId)}/candidates/${encodeURIComponent(ctx.candidateId)}/setup-definition`);
        state.hidden = true;
        body.hidden = false;
        const chip = (predicate) => {
            const node = el('span', 'research-chip', `${predicate.feature.label} ${predicate.operator} ${JSON.stringify(predicate.value)}`);
            node.title = `${predicate.feature.description}
Known at: ${predicate.feature.known_at}
Deployability: ${predicate.feature.deployability}`;
            return node;
        };
        const group = (title, predicates) => {
            const wrap = el('div', 'research-full-setup-group');
            wrap.append(el('h3', '', `${title} (${predicates.length})`), el('div', 'research-chips'));
            wrap.lastChild.replaceChildren(...predicates.map(chip));
            return wrap;
        };
        const base = definition.predicates.filter((predicate) => predicate.feature_id.startsWith('origin.'));
        const added = definition.predicates.filter((predicate) => !predicate.feature_id.startsWith('origin.'));
        body.replaceChildren(
            group('Required origin conditions', base),
            group('Candidate-added conditions', added),
            el('p', 'research-note', `Full SetupDefinition: ${definition.predicates.length} conditions · ${definition.deployability} deployability.`),
        );
        promote.disabled = false;
        promote.onclick = async () => {
            promote.disabled = true;
            promote.textContent = 'Saving…';
            try {
                const result = await fetchJson(`/api/research/combinations/runs/${encodeURIComponent(ctx.runId)}/candidates/${encodeURIComponent(ctx.candidateId)}/promote`, {
                    method: 'POST', headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ name: `Candidate ${ctx.candidateId}` }),
                });
                window.location.assign(result.detail_url);
            } catch (error) {
                state.hidden = false;
                state.textContent = error.message;
                promote.disabled = false;
                promote.textContent = 'Save as Setup';
            }
        };
    } catch (error) {
        state.textContent = error.message;
        body.hidden = true;
        promote.disabled = true;
    }
}

function showMetricsLoading(ctx) {
    metricsBody.replaceChildren();
    metricsWrap.hidden = true;
    renderState(metricsState, 'loading', 'Loading candidate metrics…', `Lens: ${lensLabel(ctx.lens)}`);
}

startCandidateWorkspace({
    onContext(ctx) {
        renderIdentity(ctx);
        renderPredicates(ctx);
        renderFullSetup(ctx);
    },
    onLens(ctx) {
        showMetricsLoading(ctx);
    },
    onLensCandidate(ctx) {
        renderMetrics(ctx);
    },
    onLensCandidateUnavailable(ctx) {
        metricsWrap.hidden = true;
        renderState(metricsState, 'no-data', 'Break-even results are not generated', 'Use Generate Managed Results above to create this lens explicitly.');
    },
    onLensCandidateError(ctx, error) {
        metricsWrap.hidden = true;
        renderState(metricsState, 'error', 'Candidate metrics could not be loaded for this lens', error.message);
    },
    onContextError(ctx, failure) {
        const box = el('div');
        renderState(box, failure.kind, failure.title, failure.message, failure.action);
        root.replaceChildren(box);
    },
});
