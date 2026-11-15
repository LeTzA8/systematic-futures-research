import { describeJob, getJobSummary, pickActiveJob } from './core/jobs.js';

const indicator = document.querySelector('[data-job-indicator]');

async function refreshJobIndicator() {
    if (!indicator) return;
    try {
        const summary = await getJobSummary();
        const running = summary.runningCount;
        const active = pickActiveJob(summary.jobs);
        if (active) {
            const details = describeJob(active);
            const pct = details.progressPct;
            // A pipeline orchestrates other jobs, so it names the stage it is in: "Research → Automation · Research 42.0%".
            const stage = active.kind === 'pipeline' && details.stage ? `${details.stage} ` : '';
            const progress = details.cancelling
                ? `${active.label} · cancelling`
                : Number.isFinite(pct) ? `${active.label} · ${stage}${pct.toFixed(1)}%` : `${active.label} · ${stage}running`.replace(/ +/g, ' ');
            indicator.textContent = progress;
            indicator.href = details.href;
        } else {
            indicator.textContent = 'Jobs: Idle';
            indicator.href = '/research';
        }
        indicator.dataset.state = running === 0 ? 'idle' : 'running';
        indicator.title = summary.failedCount ? `${summary.failedCount} status endpoint unavailable` : '';
    } catch (error) {
        indicator.textContent = 'Jobs: unavailable';
        indicator.dataset.state = 'unavailable';
        indicator.title = error.message;
    }
}

if (indicator) {
    refreshJobIndicator();
    window.setInterval(refreshJobIndicator, 15000);
    document.addEventListener('visibilitychange', () => {
        if (!document.hidden) refreshJobIndicator();
    });
}
