import { fetchJson } from '../../core/api.js';
import {
    clearFixedRResults,
    isFixedRResultsMissing,
    showFixedRResultsUnavailable,
} from '../../core/fixed-r-results.js';
import {
    canonicalPopulationState,
    decodePopulationState,
    encodePopulationState,
} from '../../core/population.js';
import { createFilterBuilder } from './filters.js';
import { createPopulationTable } from './population.js';
import { clearResults, renderResults } from './results.js';

const root = document.getElementById('explorer-page');

if (root) {
    const elements = {
        target: document.getElementById('explorer-target'),
        customTarget: document.getElementById('explorer-custom-target'),
        applyTarget: document.getElementById('explorer-apply-target'),
        directionButtons: [...document.querySelectorAll('#explorer-direction button')],
        chips: document.getElementById('explorer-filter-chips'),
        filterPanel: document.getElementById('explorer-filter-panel'),
        addFilter: document.getElementById('explorer-add-filter'),
        clearFilters: document.getElementById('explorer-clear-filters'),
        sourceNotice: document.getElementById('explorer-source-notice'),
        state: document.getElementById('explorer-state'),
        fixedRCard: document.getElementById('explorer-fixed-r-card'),
        results: document.getElementById('explorer-results'),
        warning: document.getElementById('explorer-warning'),
        metrics: {
            body: document.getElementById('explorer-metrics-body'),
            rule: document.getElementById('explorer-rule'),
            filterId: document.getElementById('explorer-filter-id'),
            target: document.getElementById('explorer-target-label'),
            direction: document.getElementById('explorer-direction-label'),
        },
        population: {
            state: document.getElementById('explorer-population-state'),
            table: document.getElementById('explorer-population-table'),
            body: document.getElementById('explorer-population-body'),
            previous: document.getElementById('explorer-page-prev'),
            next: document.getElementById('explorer-page-next'),
            label: document.getElementById('explorer-page-label'),
            copy: document.getElementById('explorer-population-copy'),
            browse: document.getElementById('explorer-browse-first'),
        },
    };

    const fallbackState = { target: 2, filters: [], direction_mode: 'original' };
    let state = fallbackState;
    let requestVersion = 0;
    let controller = null;

    function readState() {
        const params = new URLSearchParams(window.location.search);
        const encoded = params.get('state');
        if (encoded) return decodePopulationState(encoded);

        return fallbackState;
    }

    function writeState() {
        const url = new URL(window.location.href);
        url.searchParams.set('state', encodePopulationState(state));
        url.hash = '';
        window.history.replaceState({}, '', url);
    }

    function setPageState(message, tone = '') {
        elements.state.textContent = message;
        elements.state.dataset.tone = tone;
        elements.state.hidden = !message;
    }

    function renderSourceNotice() {
        const lines = [];
        if (state.source_candidate) {
            lines.push(`Loaded from candidate ${state.source_candidate}. Editing these filters does not modify the frozen research candidate.`);
        }
        if (state.source_break_even || state.unmanaged_warning) {
            const suffix = state.source_break_even ? ` (source lens: BE @ +${state.source_break_even}R)` : '';
            lines.push(`Explorer uses unmanaged stored outcomes${suffix}; break-even management is not applied to these statistics.`);
        }
        elements.sourceNotice.textContent = lines.join(' ');
        elements.sourceNotice.hidden = lines.length === 0;
        elements.sourceNotice.dataset.tone = state.unmanaged_warning ? 'warning' : '';
    }

    function syncControls() {
        const existing = [...elements.target.options].some((option) => Number(option.value) === Number(state.target));
        if (!existing) {
            const option = document.createElement('option');
            option.value = String(state.target);
            option.textContent = `${Number(state.target).toFixed(2)} R`;
            elements.target.append(option);
        }
        elements.target.value = String(state.target);
        elements.directionButtons.forEach((button) => {
            const active = button.dataset.direction === state.direction_mode;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
        renderSourceNotice();
    }

    const filterBuilder = createFilterBuilder({
        chips: elements.chips,
        panel: elements.filterPanel,
        addButton: elements.addFilter,
        clearButton: elements.clearFilters,
        onChange(filters) {
            state = { ...state, filters };
            applyState();
        },
    });
    const populationTable = createPopulationTable(elements.population);

    async function loadAnalysis() {
        const version = ++requestVersion;
        controller?.abort();
        controller = new AbortController();
        populationTable.cancel();
        elements.results.hidden = true;
        elements.warning.hidden = true;
        clearResults(elements.metrics);
        clearFixedRResults(elements.fixedRCard);
        setPageState('Loading stored population statistics...');
        try {
            const data = await fetchJson('/api/analysis/slice', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                signal: controller.signal,
                body: JSON.stringify({
                    target_r: state.target,
                    direction_mode: state.direction_mode,
                    resolution: '1m',
                    filters: state.filters,
                }),
            });
            if (version !== requestVersion || controller.signal.aborted) return;
            if (isFixedRResultsMissing(data)) {
                setPageState('');
                showFixedRResultsUnavailable(elements.fixedRCard, data, {
                    onComplete: () => loadAnalysis(),
                });
                return;
            }
            if (!data.available || !data.filtered) {
                setPageState(data.message || 'No stored outcomes are available for this replay context.', 'warning');
                return;
            }
            renderResults(data, elements.metrics);
            elements.warning.textContent = data.features_warning || '';
            elements.warning.hidden = !data.features_warning;
            elements.results.hidden = false;
            setPageState('');
            await populationTable.setPopulation(state);
        } catch (error) {
            if (error.name === 'AbortError' || version !== requestVersion) return;
            if (isFixedRResultsMissing(error?.payload)) {
                setPageState('');
                showFixedRResultsUnavailable(elements.fixedRCard, error.payload, {
                    onComplete: () => loadAnalysis(),
                });
                return;
            }
            setPageState(`The population could not be loaded: ${error.message}`, 'error');
        }
    }

    function applyState() {
        state = canonicalPopulationState(state) || fallbackState;
        writeState();
        syncControls();
        filterBuilder.setFilters(state.filters);
        loadAnalysis();
    }

    elements.target.addEventListener('change', () => {
        state = { ...state, target: Number(elements.target.value) };
        applyState();
    });
    elements.applyTarget.addEventListener('click', () => {
        const target = Number(elements.customTarget.value);
        if (!Number.isFinite(target) || target <= 0) {
            setPageState('Target R must be a positive number.', 'error');
            return;
        }
        state = { ...state, target };
        elements.customTarget.value = '';
        applyState();
    });
    elements.customTarget.addEventListener('keydown', (event) => {
        if (event.key === 'Enter') elements.applyTarget.click();
    });
    elements.directionButtons.forEach((button) => button.addEventListener('click', () => {
        if (button.dataset.direction === state.direction_mode) return;
        state = { ...state, direction_mode: button.dataset.direction };
        applyState();
    }));
    window.addEventListener('popstate', () => {
        const restored = readState();
        if (!restored) {
            setPageState('The Explorer URL contains invalid state.', 'error');
            return;
        }
        state = restored;
        syncControls();
        filterBuilder.setFilters(state.filters);
        loadAnalysis();
    });

    async function initialize() {
        const restored = readState();
        if (!restored) {
            state = fallbackState;
            setPageState('The supplied Explorer state was invalid; showing the default population.', 'warning');
        } else {
            state = restored;
        }
        syncControls();
        filterBuilder.setFilters(state.filters);
        try {
            const definitions = await fetchJson('/api/analysis/filter-definitions');
            filterBuilder.setDefinitions(definitions.dimensions || [], definitions.features_status || null);
            filterBuilder.setFilters(state.filters);
        } catch (error) {
            setPageState(`Filter definitions could not be loaded: ${error.message}`, 'error');
        }
        writeState();
        loadAnalysis();
    }

    initialize();
}
