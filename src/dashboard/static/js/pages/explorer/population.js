import { fetchJson } from '../../core/api.js';
import { buildSetupHref, buildSetupsHref } from '../../core/population.js';
import { formatNumber, formatR } from '../../core/format.js';

const PAGE_SIZE = 50;

function td(text, className = '') {
    const element = document.createElement('td');
    element.textContent = text;
    if (className) element.className = className;
    return element;
}

function context(row) {
    const parts = [row.instrument];
    return parts.filter(Boolean).join(' · ') || '—';
}

function setupCell(row, state) {
    const cell = document.createElement('td');
    const link = document.createElement('a');
    link.href = buildSetupHref(row.setup_id, state);
    link.textContent = row.setup_id;
    link.title = 'Open this setup while preserving the current Explorer population';
    cell.append(link);
    return cell;
}

export function createPopulationTable(elements) {
    let state = null;
    let offset = 0;
    let total = 0;
    let version = 0;
    let controller = null;

    function setMessage(message, tone = '') {
        elements.state.textContent = message;
        elements.state.dataset.tone = tone;
    }

    function render(data) {
        total = Number(data.count || 0);
        const rows = data.setups || [];
        elements.body.replaceChildren(...rows.map((row) => {
            const tr = document.createElement('tr');
            const outcome = td(row.outcome || '—', 'explorer-outcome');
            outcome.dataset.outcome = row.outcome || '';
            const side = String(row.side || '').toUpperCase();
            tr.append(
                setupCell(row, state),
                td(row.session_date ? String(row.session_date).slice(0, 10) : '—'),
                td(side || '—', side === 'BUY' ? 'explorer-positive' : side === 'SELL' ? 'explorer-negative' : ''),
                td(context(row)),
                outcome,
                td(row.r_multiple == null ? '—' : formatR(row.r_multiple, 3)),
            );
            return tr;
        }));

        if (!total) {
            setMessage('No matching setups. Adjust or remove a filter.', 'warning');
            elements.table.hidden = true;
        } else {
            elements.table.hidden = false;
            setMessage('');
        }
        const start = total ? offset + 1 : 0;
        const end = Math.min(offset + rows.length, total);
        elements.label.textContent = `${formatNumber(start)}–${formatNumber(end)} of ${formatNumber(total)}`;
        elements.previous.disabled = offset <= 0;
        elements.next.disabled = offset + rows.length >= total;
        elements.copy.textContent = `${formatNumber(total)} matching setup${total === 1 ? '' : 's'}; showing ${PAGE_SIZE} per page.`;
        elements.browse.href = buildSetupsHref(state);
    }

    function setStale(isStale) {
        if (isStale) {
            elements.table.classList.add('is-stale');
            elements.body.querySelectorAll('a').forEach((link) => {
                link.style.pointerEvents = 'none';
                link.tabIndex = -1;
                link.setAttribute('aria-disabled', 'true');
            });
        } else {
            elements.table.classList.remove('is-stale');
        }
    }

    async function load() {
        if (!state) return;
        const requestVersion = ++version;
        controller?.abort();
        controller = new AbortController();
        setStale(true);
        setMessage('Loading matching setups...');
        elements.previous.disabled = true;
        elements.next.disabled = true;
        try {
            const data = await fetchJson('/api/analysis/slice/setups', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: controller.signal,
                body: JSON.stringify({
                    target_r: state.target,
                    direction_mode: state.direction_mode,
                    resolution: '1m',
                    filters: state.filters,
                    limit: PAGE_SIZE,
                    offset,
                }),
            });
            if (requestVersion !== version || controller.signal.aborted) return;
            setStale(false);
            render(data);
        } catch (error) {
            if (error.name === 'AbortError' || requestVersion !== version) return;
            setStale(false);
            elements.body.replaceChildren();
            elements.table.hidden = true;
            setMessage(`Could not load matching setups: ${error.message}`, 'error');
        }
    }

    elements.previous.addEventListener('click', () => {
        if (offset <= 0) return;
        offset = Math.max(0, offset - PAGE_SIZE);
        load();
    });
    elements.next.addEventListener('click', () => {
        if (offset + PAGE_SIZE >= total) return;
        offset += PAGE_SIZE;
        load();
    });

    return {
        async setPopulation(nextState) {
            state = nextState;
            offset = 0;
            total = 0;
            setStale(true);
            await load();
        },
        reload: load,
        cancel() {
            version += 1;
            controller?.abort();
            setStale(true);
            setMessage('Loading matching setups...');
        },
    };
}
