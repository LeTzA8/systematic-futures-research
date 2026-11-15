import {
    byId,
    fetchNavigation,
    fetchRandomSetup,
    isAbortError,
    normalizeSetupId,
    populationLabel,
    setStatus,
} from './shared.js';

export function createSetupNavigator({ population = null, onNavigate }) {
    const previousButton = byId('setup-prev');
    const nextButton = byId('setup-next');
    const randomButton = byId('setup-random');
    const reviewFilter = byId('setup-review-filter');
    const firstButton = byId('setup-first-in-population');
    const position = byId('setup-position');
    const label = byId('setup-population-label');
    const note = byId('setup-navigation-note');
    const landingStatus = byId('setups-landing-status');
    const searchForms = [...document.querySelectorAll('[data-setup-search]')];

    const initialReview = new URLSearchParams(window.location.search).get('review') || 'all';
    if (reviewFilter) reviewFilter.value = initialReview;

    const state = {
        population,
        reviewStatus: initialReview,
        anchor: '',
        data: null,
        version: 0,
        controller: null,
    };

    function setControlsEnabled(enabled) {
        if (previousButton) previousButton.disabled = !enabled || !state.data?.previous_setup_id;
        if (nextButton) nextButton.disabled = !enabled || !state.data?.next_setup_id;
        if (randomButton) randomButton.disabled = !enabled || Number(state.data?.count || 0) === 0;
    }

    function render(data, anchor = '') {
        state.data = data;
        const count = Number(data.count || 0);
        const inPopulation = data.in_population !== false && Boolean(data.setup_id || anchor);
        const oneBasedPosition = Number(data.position);

        let popText = populationLabel(state.population);
        if (state.reviewStatus && state.reviewStatus !== 'all') {
            popText += ` [${state.reviewStatus}]`;
        }
        if (label) label.textContent = popText;
        if (position) {
            position.textContent = inPopulation && Number.isFinite(oneBasedPosition)
                ? `${oneBasedPosition.toLocaleString()} / ${count.toLocaleString()}`
                : `— / ${count.toLocaleString()}`;
        }
        setControlsEnabled(true);

        if (firstButton) {
            const canStart = !inPopulation && Boolean(data.first_setup_id) && count > 0;
            firstButton.hidden = !canStart;
            firstButton.disabled = !canStart;
        }

        const reviewSuffix = state.reviewStatus && state.reviewStatus !== 'all' ? ` matching review filter "${state.reviewStatus}"` : '';
        if (count === 0) {
            setStatus(note, state.population ? `No setups match this Explorer population${reviewSuffix}.` : `The setup population${reviewSuffix} is empty.`, 'warning');
        } else if (anchor && !inPopulation) {
            setStatus(note, `${anchor} is not in this population${reviewSuffix}. You can still inspect it, or open the first of ${count.toLocaleString()} matching setups.`, 'warning');
        } else if (state.population) {
            setStatus(note, `Walking ${count.toLocaleString()} setups from the linked Explorer population${reviewSuffix}.`, '');
        } else {
            setStatus(note, `Walking ${count.toLocaleString()} canonical setups${reviewSuffix}.`, '');
        }
    }

    async function load(anchor = '') {
        const setupId = normalizeSetupId(anchor);
        state.anchor = setupId;
        const version = ++state.version;
        state.controller?.abort();
        const controller = new AbortController();
        state.controller = controller;
        setControlsEnabled(false);
        setStatus(note, 'Loading population position…', 'loading');
        try {
            const data = await fetchNavigation(setupId, state.population, state.reviewStatus, controller.signal);
            if (controller.signal.aborted || version !== state.version) return null;
            render(data, setupId);
            return data;
        } catch (error) {
            if (isAbortError(error) || version !== state.version) return null;
            state.data = null;
            setControlsEnabled(false);
            if (firstButton) firstButton.hidden = true;
            setStatus(note, `Population navigation is unavailable: ${error.message}`, 'error');
            return null;
        }
    }

    async function openFirst({ replace = true } = {}) {
        const data = await load('');
        const setupId = normalizeSetupId(data?.setup_id || data?.first_setup_id);
        if (!setupId) {
            setStatus(landingStatus, state.population ? 'This Explorer population contains no setups.' : 'No canonical setup is available.', 'warning');
            return false;
        }
        onNavigate(setupId, { replace });
        return true;
    }

    function navigateFromData(key) {
        const setupId = normalizeSetupId(state.data?.[key]);
        if (setupId) onNavigate(setupId, { replace: false });
    }

    previousButton?.addEventListener('click', () => navigateFromData('previous_setup_id'));
    nextButton?.addEventListener('click', () => navigateFromData('next_setup_id'));
    firstButton?.addEventListener('click', () => navigateFromData('first_setup_id'));

    reviewFilter?.addEventListener('change', () => {
        state.reviewStatus = reviewFilter.value;
        const url = new URL(window.location.href);
        if (state.reviewStatus && state.reviewStatus !== 'all') {
            url.searchParams.set('review', state.reviewStatus);
        } else {
            url.searchParams.delete('review');
        }
        window.history.replaceState({}, '', url);
        load(state.anchor || '');
    });

    randomButton?.addEventListener('click', async () => {
        randomButton.disabled = true;
        try {
            const result = await fetchRandomSetup(state.population, state.reviewStatus);
            if (result?.setup_id) {
                onNavigate(result.setup_id, { replace: false });
            } else {
                setStatus(note, 'No setups match the active population and review filter.', 'warning');
            }
        } catch (err) {
            setStatus(note, `Could not select random setup: ${err.message}`, 'error');
        } finally {
            if (Number(state.data?.count || 0) > 0) randomButton.disabled = false;
        }
    });

    searchForms.forEach((form) => form.addEventListener('submit', (event) => {
        event.preventDefault();
        const input = form.elements.namedItem('setup_id');
        const setupId = normalizeSetupId(input?.value);
        if (!setupId) {
            setStatus(landingStatus, 'Enter a setup ID.', 'warning');
            input?.focus();
            return;
        }
        onNavigate(setupId, { replace: false });
    }));

    function setPopulation(nextPopulation) {
        state.population = nextPopulation;
        state.data = null;
        if (label) label.textContent = populationLabel(nextPopulation);
    }

    function destroy() {
        state.version += 1;
        state.controller?.abort();
    }

    if (label) label.textContent = populationLabel(population);
    return { destroy, load, openFirst, setPopulation, state };
}
