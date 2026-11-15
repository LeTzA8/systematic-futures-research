import {
    byId,
    isAbortError,
    saveSetupReview,
    setBadge,
    setStatus,
} from './shared.js';

function reviewTone(status) {
    const normalized = String(status || '').toLowerCase();
    return ['correct', 'incorrect', 'unsure'].includes(normalized) ? normalized : '';
}

export function createSetupReview({ onSaved = () => {} } = {}) {
    const badge = byId('setup-review-form-badge');
    const identityBadge = byId('setup-review-badge');
    const notes = byId('setup-review-notes');
    const meta = byId('setup-review-meta');
    const saveButton = byId('setup-review-save');
    const saveStatus = byId('setup-review-save-status');
    const radios = [...document.querySelectorAll('input[name="setup_review_status"]')];

    const state = {
        setup: null,
        version: 0,
        controller: null,
    };

    function render(setup) {
        state.version += 1;
        state.controller?.abort();
        state.setup = setup;
        const status = setup?.review_status || 'Unreviewed';
        const tone = reviewTone(status);
        setBadge(badge, status, tone);
        setBadge(identityBadge, status, tone);
        radios.forEach((radio) => { radio.checked = radio.value === status; });
        if (!radios.some((radio) => radio.checked)) {
            const unsure = radios.find((radio) => radio.value === 'Unsure');
            if (unsure) unsure.checked = true;
        }
        if (notes) notes.value = setup?.review_notes || '';
        if (meta) meta.textContent = setup?.reviewed_at ? `Reviewed ${setup.reviewed_at} UTC` : 'Not yet reviewed';
        if (saveButton) saveButton.disabled = !setup;
        setStatus(saveStatus, '', '');
    }

    async function save() {
        const setupId = state.setup?.setup_id;
        if (!setupId) return;
        const selected = radios.find((radio) => radio.checked);
        const reviewStatus = selected?.value || 'Unsure';
        const reviewNotes = notes?.value.trim() || '';
        const version = ++state.version;
        state.controller?.abort();
        const controller = new AbortController();
        state.controller = controller;
        if (saveButton) saveButton.disabled = true;
        setStatus(saveStatus, 'Saving review…', 'loading');
        try {
            const payload = await saveSetupReview(setupId, {
                review_status: reviewStatus,
                review_notes: reviewNotes,
            }, controller.signal);
            if (controller.signal.aborted || version !== state.version || state.setup?.setup_id !== setupId) return;
            const reviewedAt = payload.review?.reviewed_at || new Date().toISOString();
            state.setup = {
                ...state.setup,
                review_status: reviewStatus,
                review_notes: reviewNotes,
                reviewed_at: reviewedAt,
            };
            setBadge(badge, reviewStatus, reviewTone(reviewStatus));
            setBadge(identityBadge, reviewStatus, reviewTone(reviewStatus));
            if (meta) meta.textContent = `Reviewed ${reviewedAt} UTC`;
            setStatus(saveStatus, `Review saved for ${setupId}.`, 'success');
            onSaved(state.setup);
        } catch (error) {
            if (isAbortError(error) || version !== state.version) return;
            setStatus(saveStatus, `Review could not be saved: ${error.message}`, 'error');
        } finally {
            if (version === state.version && saveButton) saveButton.disabled = false;
        }
    }

    saveButton?.addEventListener('click', save);

    function destroy() {
        state.version += 1;
        state.controller?.abort();
    }

    return { destroy, render, save, state };
}
