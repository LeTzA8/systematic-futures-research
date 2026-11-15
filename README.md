# Backtesting Research Engine

A Python engine for replaying trade setups bar by bar on futures data under explicit exit rules, then checking the results with out-of-sample splits, randomized baselines and prop-account simulations, with a Flask dashboard on top. It was built for ES / NQ futures research (Databento file format) and is published here as a **sanitised demonstration**: the engineering is real, the trading signal and the market data are not included.

The code is organised around one question: how easily does a backtest fool you? Much of it is about not fooling yourself: no look-ahead, no guessing the order of a bar's high and low, no tuning on the data used for confirmation, and explicit warnings when a result was selected from many tries.

> **Read this first**
> - **Not a strategy.** `src/signals/example.py` is a deliberately plain range-bar rule that exists so the later stages can run. It has no edge, and nothing here claims profitability or live-trading performance.
> - **Parameters are illustrative.** The managed exit used by some studies (target 3R, break-even and trail from +2.25R) and every split date are placeholders, not tuned or recommended values.
> - **Synthetic data only.** No market data, research database or result computed from private data is in this repository. Historical simulation, even on real data, does not establish that a rule would make money live.
> - **Not necessarily compatible with the original private schemas.** This is a cleaned snapshot with a fresh Git history.

![Research run on synthetic data](docs/screenshots/research-run-synthetic.png)

*The Research run page on the repository's synthetic demo data. The numbers are random draws and mean nothing about markets.*

## What it does

| Area | What is implemented | Where |
| --- | --- | --- |
| Market-data ingestion | Streams Databento `.dbn.zst` files, picks front contracts, builds canonical 1m / 1s bars, ES / NQ instrument specs | [src/market_data/](src/market_data/) |
| Chronological replay | Bar-by-bar fixed-R and managed exits (break-even, R trail, previous-bar trail, profit lock), gap fills, ratchet-only stops | [src/replay/](src/replay/) |
| Execution realism | Slippage profiles, fee schedules, tick-based position sizing, per-trade execution rows | [slippage.py](src/replay/slippage.py), [fees.py](src/replay/fees.py), [position_sizing.py](src/replay/position_sizing.py) |
| Ambiguity handling | Bars whose internal order is unknown are booked `AMBIGUOUS`; explicit alternative readings live in the sensitivity studies | [src/sensitivity/](src/sensitivity/) |
| Statistical validation | Discovery / confirmation split, combination search with Wilson intervals and Pareto selection, stability by year, walk-forward, nested walk-forward of the *selection procedure*, random-direction baselines | [src/research/](src/research/), [src/nested_walkforward/](src/nested_walkforward/), [src/baseline/](src/baseline/) |
| Account simulation | Prop-style evaluation accounts (balance, profit target, trailing max loss, daily loss limit) over rolling start dates | [prop_simulator.py](src/research/prop_simulator.py) |
| Storage | Partitioned Parquet for durable data, DuckDB views and result tables for queries | [src/research_db.py](src/research_db.py), [docs/data_schema.md](docs/data_schema.md) |
| Orchestration | Research-to-automation pipeline with cancellable background jobs | [src/workflow/](src/workflow/), [src/automation/](src/automation/) |
| Dashboard | Flask app and plain-JS front end: Setups, Simulate, Research, Automation, Settings | [src/dashboard/](src/dashboard/) |
| Testing | pytest suite over synthetic worlds with hand-derived expected values and an independent oracle | [tests/](tests/) |

## Architecture

```text
Databento files (.dbn.zst)                not included
        │  src/market_data
        ▼
Canonical 1m / 1s bars (Parquet)
        │  src/signals: the setup table (an illustrative example signal is included)
        ▼
Setup table: known-at-entry facts only
        │  src/replay: fixed-R and managed exits, slippage, fees, position sizing
        ▼
Trade outcomes (WIN / LOSS / BREAK_EVEN / AMBIGUOUS / NO_EXIT)
        │  src/research, src/automation, src/baseline, src/nested_walkforward
        ▼
Validation: discovery vs confirmation, walk-forward, random-direction baseline, prop-account paths
        │  src/dashboard (Flask) over DuckDB views
        ▼
Inspection
```

Design rules the code is organised around:

1. **Pure market data.** Canonical bars are exchange data. No bar is altered to suit a simulator.
2. **Known at entry only.** The setup table excludes future outcomes, excursions and forward paths.
3. **No guessing inside a bar.** With only one-minute OHLC the order of the high and the low is unknown. The replay uses completed-bar stop updates, next-bar activation and ratchet-only stops, and books bars it cannot order as `AMBIGUOUS`. The full rule list is the docstring of [src/replay/managed_exit.py](src/replay/managed_exit.py).
4. **Selection never sees confirmation.** Thresholds are frozen from discovery rows; the confirmation period only evaluates frozen candidates, and results are labelled when a period has been examined before.
5. **Inspectable storage.** Durable data is partitioned Parquet queried through DuckDB views.

## Quick start (no data needed)

Tested on Python 3.12 (macOS). DuckDB is pinned below 2.0: an earlier check hit a failure with 2.0.0 that has not been investigated.

```bash
git clone https://github.com/LeTzA8/backtesting-research-engine.git
cd backtesting-research-engine
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements-test.txt
```

**1. A replay you can read.** One synthetic trade, bar by bar:

```bash
python -m examples.next_bar_break_even
```

```text
Synthetic long: entry 5000.00, stop 4990.00 (1R = 10.00), break-even at +1R, target +2R (5020.00)

bar   time      open     high      low    close  stop live in bar  event
  0  10:00   5000.00  5004.00  4998.00  5003.00           4990.00
  1  10:01   5003.00  5012.00  4999.00  5010.00           4990.00  high 5012.00 >= 5010.00: trigger observed after this bar completes; new stop 5000.00 is live from bar 2
  2  10:02   5010.00  5013.00  5006.00  5012.00           5000.00
  3  10:03   5012.00  5013.00  4999.00  5001.00           5000.00  low 4999.00 <= live stop 5000.00: stopped out at break-even, exit 5000.00

Replay result (next-bar break-even): BREAK_EVEN at 5000.00, exit time 10:03, bars examined 4, be_active=True
Same bars, default replay (no resolver): AMBIGUOUS after 2 bar(s). Bar 1 reaches the trigger and the entry price, so the order inside the bar is unknown and the default books it as ambiguous instead of guessing.
```

What to notice: bar 1 reaches the +1R trigger *and* its low (4999) is below the entry, so a one-minute bar cannot say which came first. The break-even stop is calculated when bar 1 completes and is live from bar 2; it does not retroactively stop out bar 1. The default replay refuses to guess and books `AMBIGUOUS`. A regression test fails if the stop is ever applied inside the trigger bar ([tests/replay/test_next_bar_break_even_example.py](tests/replay/test_next_bar_break_even_example.py)).

**2. The dashboard on synthetic research data.** This builds a temporary DuckDB database from the test fixtures, runs the real combination search on it, and serves the real dashboard:

```bash
python -m examples.demo_dashboard          # then open http://127.0.0.1:5000/research
```

The setup chart and replay pages need bars, which the synthetic data does not have, so only the Research pages are meaningful in the demo. A Research run page states that discovery metrics are selection-biased:

![Discovery versus confirmation for one synthetic candidate](docs/screenshots/candidate-discovery-vs-confirmation-synthetic.png)

## Testing

```bash
python scripts/guarded_pytest.py tests
```

`scripts/guarded_pytest.py` makes any test that reaches the default `data/research.duckdb` fail instead of creating it. Plain `pytest` also works on a clean checkout.

**Result of the release check** (fresh Python 3.12 venv from `requirements-test.txt`, macOS, Chromium for Playwright installed):

```text
python scripts/guarded_pytest.py tests -q
2569 passed, 160 skipped, 0 failed in 773 s
```

- The 160 skips all have one reason: tests that need private canonical market data (below). Nothing was deselected, and no test was run with a marker filter.
- Versions: Python 3.12, DuckDB 1.5.6, pandas 3.1.1, NumPy 2.5.4, PyArrow 26.0.1, Flask 3.1.3, pytest 9.2.0, Playwright 1.65.2 with its headless Chromium.

How the tests are split:

- **Synthetic validation (runs anywhere).** Replay and exit logic are tested on hand-built bar paths whose P&L was derived by hand, then checked against an independent re-implementation: the nested walk-forward tests use an account oracle that shares no code with the simulator ([tests/nested_walkforward/world.py](tests/nested_walkforward/world.py)), and the sensitivity tests carry a separate reference replay ([tests/sensitivity/reference_s0/](tests/sensitivity/reference_s0/)). Look-ahead and leakage are tested by mutating future data and asserting that nothing selected or frozen changes ([tests/research/test_walkforward_leakage.py](tests/research/test_walkforward_leakage.py), [tests/nested_walkforward/test_leakage_abc.py](tests/nested_walkforward/test_leakage_abc.py)).
- **Browser tests (Playwright).** They need `playwright install chromium`; without a browser they skip. They exercise the Research and Automation pages against mocked or synthetic data. While preparing this edition one layout test failed at a 430 px viewport (a `nowrap` badge overflowed); that was a real responsive-layout bug and is fixed in [candidate.css](src/dashboard/static/css/candidate.css).
- **Real-market-data tests (not runnable here).** Modules that serve the dashboard over private canonical Parquet are marked `real_data` and skip with an explicit reason. The synthetic tests do not prove the engine is correct on real market data; they show that it implements its stated rules.

Some golden digests in the test suite are regression pins, not independent evidence: they were re-recorded when the illustrative managed-exit parameters were changed for this edition ([test_exit_diagnostic.py](tests/automation/test_exit_diagnostic.py), [test_next_bar_be.py](tests/automation/test_next_bar_be.py)).

## Repository layout

```text
src/
  market_data/       DBN streaming, front-contract selection, bar builder, ES/NQ instrument specs
  signals/           Setup table schema and an illustrative example signal
  replay/            Bar-by-bar replay, exit management, slippage, fees, sizing, stored results
  research/          Setup features, combination search, walk-forward, prop-account simulator
  automation/        Searches exit and deployment configurations over fixed candidates
  baseline/          Original vs reverse vs random-direction comparison
  sensitivity/       Explicit scenarios for bars whose internal order is unknown
  nested_walkforward/  Walk-forward test of the selection procedure
  workflow/          Research-to-automation pipeline orchestration
  perf/              Optional fast kernels and bounded parallel trials
  dashboard/         Flask app and static front end
  research_db.py     DuckDB connection and view setup
  cli.py             Command-line entry points
tests/               pytest suite, mirrored by package
examples/            Runnable examples on synthetic data
docs/                Design notes and screenshots
scripts/             Test runner, benchmark, validation helpers
```

Design notes in [docs/](docs/): [data_schema.md](docs/data_schema.md), [position_sizing.md](docs/position_sizing.md), [fee_simulation.md](docs/fee_simulation.md), [slippage_simulation.md](docs/slippage_simulation.md), [setup_driven_simulation.md](docs/setup_driven_simulation.md), [prop_evaluation.md](docs/prop_evaluation.md), [dashboard_shell.md](docs/dashboard_shell.md), [performance_optimization.md](docs/performance_optimization.md).

## Working with your own data

The market-data and signal steps need your own Databento `ohlcv-1m` (and optionally `ohlcv-1s`) CME files and a data-source JSON that points at them. Neither is included, so no command for those steps is listed here, and this snapshot has not been run against real data. The stages after them read two Parquet datasets, whose layout is in [docs/data_schema.md](docs/data_schema.md):

- `data/setups/canonical_setups.parquet`: the setup table. [src/signals/example.py](src/signals/example.py) shows how to write it from bars; replace it with your own source.
- `data/bars/1m/**/*.parquet`: canonical one-minute bars (and optionally `data/bars/1s/`).

With those in place:

```bash
export PYTHONPATH="src:."          # PowerShell: $env:PYTHONPATH = "src;."

python -m src.cli build-research-db                 # DuckDB views over bars and setups
python -m src.cli build-setup-features              # derived entry-time features (--check validates without writing)
python -m src.cli search-combinations --target-r 2 --check    # plan a discovery/confirmation search
python -m src.cli inspect-setup <setup_id> --lookback 30 --lookforward 60
python -m src.dashboard.app        # http://127.0.0.1:5000
```

The dashboard opens at `http://127.0.0.1:5000` and is organised as **Setups → Simulate → Research**, plus **Automation** and **Settings**; Simulate is at `/simulate`, and legacy pages such as `/system` and `/overview` remain reachable by direct URL. The page map is in [docs/dashboard_shell.md](docs/dashboard_shell.md).

## Limitations

- This is a sanitised demonstration. The proprietary signal logic, strategy-specific features, research parameters, reports and market datasets are excluded.
- The illustrative signal is not a validated strategy, and the managed-exit and split-date defaults are placeholders.
- The snapshot is not guaranteed to work with the original private data schemas; it has only been exercised on synthetic data.
- Historical simulation does not establish live profitability. Fills are modelled from one-minute (optionally one-second) bars with assumed slippage and fees.
- Several features are heavier than a learning project needs (a prop-account simulator, a nested walk-forward, an automation pipeline). They are here because they were built and used, not because each is essential.
- Some scaffolding is vestigial after the removal of private research modules (for example nullable parent-candidate columns that nothing populates).

## Third-party code

The dashboard's charts use [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/) v5.2.1, unmodified, under the Apache License 2.0. The bundle, its license and notice files, and the notices for the components compiled into it are in [src/dashboard/static/js/vendor/](src/dashboard/static/js/vendor/). The dashboard shows the TradingView attribution and a link to <https://www.tradingview.com/> under every chart. These notices cover that library only; they are not the license of this repository's own code. Python dependencies (Flask, DuckDB, pandas, NumPy, PyArrow, the Databento client, pytest, Playwright) are installed from PyPI under their own licenses and are not redistributed here.

## License

No license has been chosen for this repository's own code, so by default all rights are reserved.

## AI-assisted development

This project was built with AI coding assistants (Claude Code and Codex), which wrote most of the code and documentation. The repository owner directed the work and is responsible for the project. This public edition was sanitised and re-verified with Claude Code; its history starts from a clean snapshot, so earlier private history is not published.
