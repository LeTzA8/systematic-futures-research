import { byId, fetchBars, isAbortError, setBadge, setStatus } from './shared.js';

function fullSgtTime(timeSeconds) {
    const date = new Date(Number(timeSeconds) * 1000);
    if (Number.isNaN(date.valueOf())) return '';
    return new Intl.DateTimeFormat('en-GB', {
        timeZone: 'Asia/Singapore',
        day: '2-digit',
        month: 'short',
        year: 'numeric',
        hour: '2-digit',
        minute: '2-digit',
        second: '2-digit',
        hour12: false,
    }).format(date) + ' SGT';
}

function shortSgtTime(timeSeconds, withSeconds) {
    const date = new Date(Number(timeSeconds) * 1000 + 8 * 60 * 60 * 1000);
    if (Number.isNaN(date.valueOf())) return '';
    const hour = String(date.getUTCHours()).padStart(2, '0');
    const minute = String(date.getUTCMinutes()).padStart(2, '0');
    const second = String(date.getUTCSeconds()).padStart(2, '0');
    return withSeconds ? `${hour}:${minute}:${second}` : `${hour}:${minute}`;
}

export function createSetupCharts() {
    const nqContainer = byId('setup-chart-nq');
    const esContainer = byId('setup-chart-es');
    const status = byId('setup-chart-status');
    const timeframeButtons = [...document.querySelectorAll('[data-chart-timeframe]')];
    const lookbackControl = byId('setup-chart-lookback');
    const lookforwardControl = byId('setup-chart-lookforward');

    const state = {
        chartTimeframe: '1m',
        requestedTimeframe: '1m',
        lookback: Number(lookbackControl?.value || 30),
        lookforward: Number(lookforwardControl?.value || 60),
        setup: null,
        version: 0,
        controller: null,
        initialized: false,
        syncingCrosshair: false,
        nqBarsByTime: new Map(),
        esBarsByTime: new Map(),
        nqLines: [],
        esLines: [],
    };

    let nqChart = null;
    let esChart = null;
    let nqSeries = null;
    let esSeries = null;
    let nqMarkers = null;
    let esMarkers = null;
    let resizeObserver = null;

    function chartOptions() {
        return {
            layout: {
                background: { type: 'solid', color: '#0d131f' },
                textColor: '#94a3b8',
                fontSize: 11,
                fontFamily: 'ui-monospace, SFMono-Regular, Consolas, monospace',
                // TradingView's license requires a link to tradingview.com; this option draws it on each chart.
                attributionLogo: true,
            },
            grid: {
                vertLines: { color: '#172033', style: 1 },
                horzLines: { color: '#172033', style: 1 },
            },
            crosshair: {
                mode: window.LightweightCharts.CrosshairMode.Normal,
                vertLine: { color: '#64748b', width: 1, style: 2 },
                horzLine: { color: '#64748b', width: 1, style: 2 },
            },
            timeScale: {
                borderColor: '#1e293b',
                timeVisible: true,
                secondsVisible: false,
                tickMarkFormatter: (time) => shortSgtTime(time, state.chartTimeframe === '1s'),
            },
            localization: { timeFormatter: fullSgtTime },
            rightPriceScale: {
                borderColor: '#1e293b',
                scaleMargins: { top: 0.14, bottom: 0.14 },
            },
        };
    }

    function synchronizeCrosshair(targetChart, targetSeries, barsByTime, time) {
        const bar = barsByTime.get(time);
        if (bar) targetChart.setCrosshairPosition(bar.close, time, targetSeries);
        else targetChart.clearCrosshairPosition();
    }

    function init() {
        if (state.initialized || !nqContainer || !esContainer) return state.initialized;
        if (!window.LightweightCharts) {
            setStatus(status, 'Charts could not start because Lightweight Charts is unavailable.', 'error');
            return false;
        }
        nqChart = window.LightweightCharts.createChart(nqContainer, chartOptions());
        esChart = window.LightweightCharts.createChart(esContainer, chartOptions());
        const seriesOptions = {
            upColor: '#10b981', downColor: '#ef4444',
            borderUpColor: '#10b981', borderDownColor: '#ef4444',
            wickUpColor: '#10b981', wickDownColor: '#ef4444',
        };
        nqSeries = nqChart.addSeries(window.LightweightCharts.CandlestickSeries, seriesOptions);
        esSeries = esChart.addSeries(window.LightweightCharts.CandlestickSeries, seriesOptions);
        nqMarkers = window.LightweightCharts.createSeriesMarkers(nqSeries, []);
        esMarkers = window.LightweightCharts.createSeriesMarkers(esSeries, []);

        nqChart.subscribeCrosshairMove((param) => {
            if (state.syncingCrosshair) return;
            state.syncingCrosshair = true;
            try { synchronizeCrosshair(esChart, esSeries, state.esBarsByTime, param?.time); }
            finally { state.syncingCrosshair = false; }
        });
        esChart.subscribeCrosshairMove((param) => {
            if (state.syncingCrosshair) return;
            state.syncingCrosshair = true;
            try { synchronizeCrosshair(nqChart, nqSeries, state.nqBarsByTime, param?.time); }
            finally { state.syncingCrosshair = false; }
        });

        resizeObserver = new ResizeObserver(() => {
            if (nqContainer.clientWidth && nqContainer.clientHeight) nqChart.resize(nqContainer.clientWidth, nqContainer.clientHeight);
            if (esContainer.clientWidth && esContainer.clientHeight) esChart.resize(esContainer.clientWidth, esContainer.clientHeight);
        });
        resizeObserver.observe(nqContainer);
        resizeObserver.observe(esContainer);
        state.initialized = true;
        return true;
    }

    function removeLines(series, lines) {
        lines.forEach((line) => {
            try { series.removePriceLine(line); } catch (_error) { /* already removed */ }
        });
        lines.length = 0;
    }

    function clearVisuals() {
        if (!state.initialized) return;
        nqSeries.setData([]);
        esSeries.setData([]);
        nqMarkers.setMarkers([]);
        esMarkers.setMarkers([]);
        removeLines(nqSeries, state.nqLines);
        removeLines(esSeries, state.esLines);
        state.nqBarsByTime = new Map();
        state.esBarsByTime = new Map();
    }

    function line(series, list, price, color, title, style = window.LightweightCharts.LineStyle.Dashed) {
        if (!Number.isFinite(price)) return;
        list.push(series.createPriceLine({
            price, color, title, lineWidth: 2, lineStyle: style, axisLabelVisible: true,
        }));
    }

    function applyPriceLines(setup) {
        removeLines(nqSeries, state.nqLines);
        removeLines(esSeries, state.esLines);
        const nqTraded = setup.instrument === 'NQ';
        const entry = Number(setup.entry_price);
        const stop = Number(setup.structural_stop_price);
        const tradedSeries = nqTraded ? nqSeries : esSeries;
        const tradedLines = nqTraded ? state.nqLines : state.esLines;
        line(tradedSeries, tradedLines, entry, '#10b981', 'ENTRY', window.LightweightCharts.LineStyle.Dotted);
        line(tradedSeries, tradedLines, stop, '#f43f5e', 'STRUCTURAL STOP', window.LightweightCharts.LineStyle.Dotted);
    }

    function applyMarkers(setup, markers = {}) {
        const isBuy = String(setup.side).toLowerCase() === 'buy';
        const candidates = [
            markers.signal_time == null ? null : {
                time: markers.signal_time,
                position: isBuy ? 'belowBar' : 'aboveBar',
                color: '#f59e0b', shape: isBuy ? 'arrowUp' : 'arrowDown',
                text: `SIGNAL${markers.exact_signal_sgt ? ` (${markers.exact_signal_sgt})` : ''}`,
            },
            markers.confirm_time == null ? null : {
                time: markers.confirm_time,
                position: isBuy ? 'aboveBar' : 'belowBar',
                color: '#10b981', shape: 'circle',
                text: `CONFIRM${markers.exact_confirm_sgt ? ` (${markers.exact_confirm_sgt})` : ''}`,
            },
            markers.order_time == null ? null : {
                time: markers.order_time,
                position: isBuy ? 'aboveBar' : 'belowBar',
                color: '#a855f7', shape: isBuy ? 'arrowDown' : 'arrowUp',
                text: `ORDER${markers.exact_order_sgt ? ` (${markers.exact_order_sgt})` : ''}`,
            },
        ].filter(Boolean).sort((a, b) => Number(a.time) - Number(b.time));
        if (setup.instrument === 'NQ') {
            nqMarkers.setMarkers(candidates);
            esMarkers.setMarkers([]);
        } else {
            esMarkers.setMarkers(candidates);
            nqMarkers.setMarkers([]);
        }
    }

    function renderHeader(setup) {
        const nqTraded = setup.instrument === 'NQ';
        const nqContract = nqTraded ? setup.instrument_contract : null;
        const esContract = nqTraded ? null : setup.instrument_contract;
        byId('setup-nq-title').textContent = `NQ${nqContract ? ` · ${nqContract}` : ''} · ${state.chartTimeframe}`;
        byId('setup-es-title').textContent = `ES${esContract ? ` · ${esContract}` : ''} · ${state.chartTimeframe}`;
        setBadge(byId('setup-nq-role'), nqTraded ? 'Traded' : 'Other instrument', nqTraded ? 'ambiguous' : '');
        setBadge(byId('setup-es-role'), nqTraded ? 'Other instrument' : 'Traded', nqTraded ? '' : 'ambiguous');
        const oneSecond = timeframeButtons.find((button) => button.dataset.chartTimeframe === '1s');
        if (oneSecond) {
            oneSecond.disabled = !setup.has_1s;
            oneSecond.title = setup.has_1s ? 'Display native one-second bars' : 'One-second bars are unavailable for this setup';
        }
    }

    function commitTimeframe(timeframe) {
        state.chartTimeframe = timeframe;
        timeframeButtons.forEach((button) => {
            const active = button.dataset.chartTimeframe === timeframe;
            button.classList.toggle('active', active);
            button.setAttribute('aria-pressed', String(active));
        });
        byId('setup-resolution-badge').textContent = `Chart ${timeframe}`;
        nqChart.applyOptions({ timeScale: { secondsVisible: timeframe === '1s' } });
        esChart.applyOptions({ timeScale: { secondsVisible: timeframe === '1s' } });
        if (state.setup) renderHeader(state.setup);
    }

    async function load(setup = state.setup, requestedTimeframe = state.chartTimeframe) {
        if (!setup || !init()) return false;
        const version = ++state.version;
        state.controller?.abort();
        state.requestedTimeframe = requestedTimeframe;
        if (requestedTimeframe === '1s' && !setup.has_1s) {
            state.requestedTimeframe = state.chartTimeframe;
            setStatus(status, 'One-second bars are unavailable for this setup. The previous chart timeframe remains active.', 'warning');
            return false;
        }
        const controller = new AbortController();
        state.controller = controller;
        const setupId = setup.setup_id;
        setStatus(status, `Loading ${requestedTimeframe} chart bars…`, 'loading');
        try {
            const data = await fetchBars(setupId, {
                timeframe: requestedTimeframe,
                lookback: state.lookback,
                lookforward: state.lookforward,
            }, controller.signal);
            if (controller.signal.aborted || version !== state.version || state.setup?.setup_id !== setupId) return false;
            if (!data.available) {
                state.requestedTimeframe = state.chartTimeframe;
                setStatus(status, data.message || `${requestedTimeframe} chart bars are unavailable.`, 'warning');
                return false;
            }
            const nqBars = Array.isArray(data.nq) ? data.nq : [];
            const esBars = Array.isArray(data.es) ? data.es : [];
            commitTimeframe(requestedTimeframe);
            state.nqBarsByTime = new Map(nqBars.map((bar) => [bar.time, bar]));
            state.esBarsByTime = new Map(esBars.map((bar) => [bar.time, bar]));
            nqSeries.setData(nqBars);
            esSeries.setData(esBars);
            applyPriceLines(setup);
            applyMarkers(setup, data.markers || {});
            nqChart.timeScale().fitContent();
            esChart.timeScale().fitContent();
            requestAnimationFrame(() => {
                if (version === state.version) {
                    nqChart.timeScale().fitContent();
                    esChart.timeScale().fitContent();
                }
            });
            setStatus(
                status,
                requestedTimeframe === '1m'
                    ? 'Canonical 1-minute chart bars loaded.'
                    : `${requestedTimeframe} display bars loaded. Setup events and numerical replay remain canonical 1m.`,
                'success',
            );
            return true;
        } catch (error) {
            if (isAbortError(error) || version !== state.version) return false;
            state.requestedTimeframe = state.chartTimeframe;
            setStatus(status, `Chart bars could not be loaded: ${error.message}`, 'error');
            return false;
        }
    }

    function setSetup(setup) {
        state.version += 1;
        state.controller?.abort();
        state.setup = setup;
        if (!init()) return;
        clearVisuals();
        renderHeader(setup);
        const timeframe = state.chartTimeframe === '1s' && !setup.has_1s ? '1m' : state.chartTimeframe;
        load(setup, timeframe);
    }

    timeframeButtons.forEach((button) => button.addEventListener('click', () => {
        const timeframe = button.dataset.chartTimeframe;
        if (!state.setup || timeframe === state.requestedTimeframe) return;
        // Deliberately chart-only. Do not invoke or notify the numerical replay controller.
        load(state.setup, timeframe);
    }));
    lookbackControl?.addEventListener('change', () => {
        state.lookback = Number(lookbackControl.value);
        if (state.setup) load(state.setup, state.chartTimeframe);
    });
    lookforwardControl?.addEventListener('change', () => {
        state.lookforward = Number(lookforwardControl.value);
        if (state.setup) load(state.setup, state.chartTimeframe);
    });

    function destroy() {
        state.version += 1;
        state.controller?.abort();
        resizeObserver?.disconnect();
        nqChart?.remove();
        esChart?.remove();
        state.initialized = false;
    }

    return { destroy, load, setSetup, state };
}
