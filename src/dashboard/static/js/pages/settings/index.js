import { initData } from './data.js';
import { initExecutionProfiles } from './execution.js';
import { initRiskPolicies } from './risk.js';
import { initRulebooks } from './rulebooks.js';

// Settings: supporting configuration, not another research workflow. One section is shown at a time (the URL hash names it:
// /settings#rulebooks), and each section loads the first time it is opened. The System section is the existing System
// status page script, loaded on demand into this page (no second implementation of the status logic).

const root = document.getElementById('settings-page');

const SECTIONS = {
    rulebooks: initRulebooks,
    risk: initRiskPolicies,
    execution: initExecutionProfiles,
    data: initData,
    system: () => import('../system.js'),
};
const DEFAULT = 'rulebooks';
const loaded = new Set();

function sectionFromHash() {
    const name = window.location.hash.replace('#', '');
    return name in SECTIONS ? name : DEFAULT;
}

async function activate(name) {
    root.querySelectorAll('[data-settings-tab]').forEach((tab) => {
        const active = tab.dataset.settingsTab === name;
        tab.setAttribute('aria-selected', String(active));
        if (active) tab.setAttribute('aria-current', 'page'); else tab.removeAttribute('aria-current');
    });
    root.querySelectorAll('[data-settings-section]').forEach((section) => { section.hidden = section.dataset.settingsSection !== name; });
    document.title = `${root.querySelector(`[data-settings-tab='${name}']`).textContent} · Settings · Backtest Research Dashboard`;
    if (!loaded.has(name)) {
        loaded.add(name);
        await SECTIONS[name]();
    }
}

if (root) {
    window.addEventListener('hashchange', () => activate(sectionFromHash()));
    activate(sectionFromHash());
}
