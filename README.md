# Systematic Futures Research

A Python-based quantitative research and simulation platform for systematic futures strategies, focused on execution modelling, computational performance and statistical validation.

This public repository is a **sanitised, self-contained subset** extracted from a larger private quantitative research platform. It demonstrates the core engineering, mathematical modelling, and validation methodology on synthetic data only.

> **Scope notice**
> - **Synthetic data only.** No exchange market data, broker records, trading logs, or private research databases are included.
> - **No proprietary strategy.** `src/signals/example.py` is a plain illustrative rule with no claimed edge; private signal definitions, fitted model weights, and live/paper execution code are excluded.
> - **No profitability claims.** Nothing in this repository reproduces private research outcomes or establishes live trading profitability.

![Research run on synthetic data](docs/screenshots/research-run-synthetic.png)

*Interactive Flask dashboard running on synthetic demo data.*

## Architecture

```text
OHLC / tick bars (synthetic or user-supplied Parquet)
        │  src/market_data   (DBN streaming, canonical 1m/1s bars, tick specs)
        ▼
Setup table (known-at-entry facts only)
        │  src/replay        (chronological fixed-R / managed exits, fees, slippage, sizing)
        │  src/bounds        (Numba admissible-path OHLC bounds + CSR grid scanner)
        ▼
Trade / path outcomes (explicit AMBIGUOUS booking, exact tick-print comparison)
        │  src/stochastic_barriers  (first-passage theory, exact DP, CRN Monte Carlo)
        │  src/validation           (block bootstrap, ESS, White RC, Hansen SPA, RW, PBO, DSR, leakage)
        │  src/nested_walkforward   (procedure-level walk-forward + leaky-engine mutation tests)
        │  src/perf                 (exact-parity fast kernel + resource-aware spawn pool)
        ▼
DuckDB SQL views + optional Flask dashboard (src/research_db.py, src/dashboard/)
```

| Area | What it implements | Where |
| --- | --- | --- |
| Stochastic barrier modelling | Closed-form static & trailing first-passage formulas, eigenfunction/Girsanov finite-horizon exit series, Lundberg overshoot bounds, exact discrete DP, CRN Monte Carlo, Wald payout identity | [src/stochastic_barriers/](src/stochastic_barriers/) |
| Intrabar execution bounds | Numba `@njit` canonical vs exact admissible-path OHLC trailing-stop bounds, ordered tick-print walker, parallel CSR batch scanner, brute-force micro-path oracles | [src/bounds/](src/bounds/) |
| Statistical validation | Politis-Romano stationary block bootstrap, Bartlett ESS, spectral effective trials, White RC, Hansen SPA, Romano-Wolf stepwise FWER, CSCV PBO, Deflated Sharpe, dual-control future-mutation leakage test | [src/validation/](src/validation/) |
| Chronological replay & costs | Bar-by-bar fixed-R and managed exits, gap fills, ratchet-only stops, slippage, fees, discrete tick sizing, explicit `AMBIGUOUS` outcomes | [src/replay/](src/replay/), [src/sensitivity/](src/sensitivity/) |
| Nested walk-forward | Procedure-level expanding walk-forward with independent verification and leaky-variant rejection tests | [src/nested_walkforward/](src/nested_walkforward/), [src/baseline/](src/baseline/) |
| Performance infrastructure | Opt-in exact-parity account kernel, bounded spawn-only worker pool, soft CPU / hard RAM admission controller | [src/perf/](src/perf/) |
| Data & storage | Databento `.dbn.zst` ingestion, partitioned Parquet, DuckDB views with concurrency-safe catalog initialization | [src/market_data/](src/market_data/), [src/research_db.py](src/research_db.py) |
| Dashboard (optional) | Flask + plain-JS workspace (`Setups -> Simulate -> Research -> Automation -> Settings`) served at `http://127.0.0.1:5000` (e.g. `/simulate`, legacy `/system`) | [src/dashboard/](src/dashboard/) |

## Quickstart & Synthetic Demonstrations

The CI target is **Python 3.12**; local verification was run on **Python 3.13.15**. Core dependency bounds preserve `duckdb>=1.5,<2` and `pyarrow>=18,<26`.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   POSIX: source .venv/bin/activate
pip install -e ".[dev]"
```

Four self-contained examples run in a few seconds with no external data:

```bash
python -m examples.next_bar_break_even
python -m examples.stochastic_barriers_demo
python -m examples.trailing_stop_artifact
python -m examples.multiple_testing_demo
```

Representative output highlights (deterministic seeds, synthetic data only):

- **`next_bar_break_even`**: Shows completed-bar stop updates applied from the *next* bar (`BREAK_EVEN`) vs conservative default booking (`AMBIGUOUS`) when an OHLC bar touches both trigger and entry.
- **`stochastic_barriers_demo`**: Verifies static (`0.4000`) vs locked trailing (`0.2453 = exp(-1) * L/U`) vs unlocked trailing (`0.2231`) driftless pass probabilities, exact discrete DP outperforming a fixed fractional heuristic at negative expectancy (`m = -0.05`), and the stopped-martingale payout identity.
- **`trailing_stop_artifact`**: Gives a single-bar counterexample where canonical `[LF, HF]` bounds (`[+2.0, +2.0]`) miss a valid tick-path exit (`+0.0`) that exact admissible-path bounds (`[-1.0, +2.0]`) cover; across 1,000 synthetic random walks, canonical bounds cover only **71.0%** of tick outcomes while admissible bounds cover **100.0%**.
- **`multiple_testing_demo`**: Shows Bartlett ESS collapsing from `581` overlapping rows to `109.3` (block-25 CI width `0.507` vs naive `0.173`); across 50 pure-noise series, the best column has annualised SR `+1.94` (raw `p = 0.0100`), which formal hypothesis tests fail to reject (**Romano-Wolf `p = 0.1925`, White RC `p = 0.1459`, Hansen SPA `p = 0.1872`**) and separate overfitting diagnostics flag (**CSCV PBO `0.51`**, Deflated Sharpe probability dropping from `0.997` at `N=1` to `0.674` at `N=50`); and `future_mutation_check` catches a centered look-ahead bug (`leak = 2.40`) while passing a causal rolling mean (`0.00`).

## Reproducible Benchmarks

```bash
python scripts/benchmark_csr_scan.py --events 2000 --configs 500 --bars 30
python scripts/benchmark_accounts.py --preset baseline --trials 120 --workers 1 2 4
```

Measured locally on Windows / Python 3.13.15 (post-JIT warmup, synthetic zero-edge random walks; results vary by CPU and OS):

- **`benchmark_csr_scan.py`**: `2,000 events × 500 configs` (`1,000,000` config-event pairs, 30 bars/event, running both admissible and canonical bound kernels) in **`0.112 s`** (~**8.9M config-event sims/s**).
- See [docs/performance_optimization.md](docs/performance_optimization.md) for the exact-parity account kernel design and synthetic reference-vs-fast-vs-parallel scaling methodology.

## Testing & CI

```bash
# Targeted verification of the three core methodology packages
pytest -p no:cacheprovider tests/stochastic_barriers tests/bounds tests/validation -v

# Parallel synthetic unit & integration suite (excludes browser UI & real_data tests)
python scripts/test.py parallel -n 4

# Complete serial run (includes browser tests when playwright is installed)
python scripts/test.py full
```

GitHub Actions (`.github/workflows/ci.yml`) targets Python 3.12 on `ubuntu-latest`, runs the non-browser synthetic test suite, and executes all four example scripts.

Note: Browser tests (`tests/automation/test_*_ui.py`, `tests/nested_walkforward/test_ui.py`) require the optional `[browser]` extra (Playwright).

## Design Notes

- [docs/stochastic_barriers.md](docs/stochastic_barriers.md) — First-passage theory, exact DP, CRN MC, and SciPy verification
- [docs/intrabar_bounds.md](docs/intrabar_bounds.md) — Why canonical OHLC bounds fail for trailing stops and how admissible bounds work
- [docs/statistical_validation.md](docs/statistical_validation.md) — Block bootstrap, multiplicity, PBO/DSR, and mutation leakage checks
- [docs/performance_optimization.md](docs/performance_optimization.md) — Exact-parity kernel, bounded parallelism, and resource profiles
- [docs/data_schema.md](docs/data_schema.md), [docs/position_sizing.md](docs/position_sizing.md), [docs/fee_simulation.md](docs/fee_simulation.md), [docs/slippage_simulation.md](docs/slippage_simulation.md), [docs/setup_driven_simulation.md](docs/setup_driven_simulation.md), [docs/prop_evaluation.md](docs/prop_evaluation.md), [docs/dashboard_shell.md](docs/dashboard_shell.md)

## Limitations & Relationship to the Private Platform

- This repository is an **independent, sanitised public edition** with a separate Git history. The private research workspace additionally contains licensed historical market data, proprietary signal research, empirical study registries, and simulated/paper execution adapters, none of which are distributed or reproduced here.
- No retrospective statistical test establishes live profitability. Historical simulations rely on OHLC bars (or optional 1s bars) with assumed slippage and fee models and omit queue position and market impact.
- The Flask dashboard and legacy workflow scaffolding are retained as optional components without major refactoring; some nullable schema columns remain vestigial after removing private research modules.

## Third-party code

The dashboard's charts use [TradingView Lightweight Charts](https://www.tradingview.com/lightweight-charts/) v5.2.1, unmodified, under the Apache License 2.0. The bundle, its license and notice files, and the notices for the components compiled into it are in [src/dashboard/static/js/vendor/](src/dashboard/static/js/vendor/). The dashboard shows the TradingView attribution and a link to <https://www.tradingview.com/> under every chart. These notices cover that library only; they are not the license of this repository's own code. Python dependencies (Flask, DuckDB, pandas, NumPy, PyArrow, SciPy, Numba, the Databento client, pytest, Playwright) are installed from PyPI under their own licenses and are not redistributed here.

## License

No license has been chosen for this repository's own code, so by default all rights are reserved.

## AI-assisted development

Developed with substantial AI assistance, including implementation, mathematical modelling, testing and documentation. I directed the research objectives, system architecture, validation requirements and public release. This public edition starts from a clean history separate from the private research repository.
