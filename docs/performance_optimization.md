# Performance infrastructure: fast kernel, bounded parallelism, resource profiles, test tooling

Everything here is **opt-in and off by default**. With no configuration the engines run exactly the code they ran before
`src/perf/` existed, and no result, identity (`BASE-`, `EXIT-`, `SENS-`, `NBBE-`, `AUT-`, `RV2-`), export or fingerprint changes.
Nothing in this document changes a trading rule, an account rule, a Random assignment or a trial index.

The DuckDB concurrency defect (`v_all_execution_outcomes`) is a **separate correctness fix** (`src/replay/results.py`), not part of this change.

## 1. Choosing a mode

Performance settings are process configuration, never part of a study request (a request's digest is its identity).

| Variable | Values | Default |
|---|---|---|
| `BACKTEST_PERF_MODE` | `reference` · `fast` · `parallel` | `reference` |
| `BACKTEST_PERF_WORKERS` | integer ≥ 1 (upper bound for `parallel`; the profile may lower it) | chosen by the controller |
| `BACKTEST_RESOURCE_PROFILE` | `quiet` · `balanced` · `maximum` | `balanced` |

* `reference` — the authoritative serial code.
* `fast` — same studies; the account loop uses the exact-parity kernel (`src/perf/account_fast.py`).
* `parallel` — `fast` plus bounded worker processes over independent random trials (Baseline, Exit Diagnostic, Sensitivity S0/S1/S2,
  S3). Research V2's existing `workers` option is additionally capped by the profile and taken from the shared budget.

A bad value raises `PerfConfigError`; there is no silent fallback that would hide which implementation produced a result.
`maximum` is never selected automatically. Set the variables for the dashboard process before it starts, e.g. PowerShell:
`$env:BACKTEST_PERF_MODE="parallel"; $env:BACKTEST_RESOURCE_PROFILE="balanced"`.

## 2. The exact-parity account kernel

`simulate_prop_evaluation` (S0) is untouched. `FastAccountSimulator` replays the same chronological state machine over plain numbers.

*Computed once per trade* (account-independent, derived by calling the authoritative `size_position` and `FeeProfile`):
risk per contract / geometry validity, fee per side and sides, priced-outcome flag, price move, point value, session/exit session,
timestamps as integer nanoseconds.

*Never precomputed* (inside the loop, original order, original arithmetic): balance, buffer, risk budget, contracts, trailing
threshold, DLL lockout, minimum trading days, which later trades are taken, settlement order, terminal status.

Books it cannot compile exactly (mixed timestamp awareness, non-`Timestamp` instants) and every non-aggregate request (audit rows,
curves) go to the authoritative function. Equality of **every field of every `PropPathResult`** is enforced by `tests/perf`
(random worlds with NaN prices, ties, NaT/None exits, inconsistent session dates, the 18:00 roll, all trailing modes with/without a
lock, DLL, minimum days, one trade per session, inexact-decimal fees, plus directed float-boundary cases); 23 deliberately broken
variants of the kernel are each rejected by that suite.

## 3. Bounded parallelism (`parallel`)

Unit of work: a few consecutive whole trials. A trial is `f(immutable context, trial index)`; the only randomness is
`random_side(seed, trial, opportunity_id)`, so no worker-local state exists and completion order cannot matter.

* **Order:** results are yielded in trial order; a missing/duplicate result is an error.
* **Windows `spawn`:** nothing relies on `fork`. The context is pickled once per worker, the kernel is named `"module:function"`
  and imported inside the worker, pools are created from a job thread (never at import). S3's read-only `mappingproxy` is made
  picklable (`copyreg`) without changing the books.
* **Bounded:** ≤ `workers` processes spawned lazily as the controller's target grows, bounded task queue, bounded look-ahead.
* **Lifecycle:** cancellation terminates workers immediately (engine raises its own cancellation error); a crashed worker or a
  kernel error stops the study with the traceback — a trial is never skipped or silently recomputed.
* **Tiny jobs stay serial:** trial 0 is timed in-process; if the remainder is estimated below `DEFAULT_MIN_PARALLEL_SECONDS` (4 s)
  the rest also runs in-process.
* **No `psutil`:** falls back to serial, reason recorded in the result's `performance` block.

## 4. Resource profiles and the controller (`src/perf/resources.py`)

| | QUIET | **BALANCED (default)** | MAXIMUM (explicit opt-in) |
|---|---|---|---|
| System CPU target / sustained ceiling | 50% / 65% | **70% / 80%** | 90% / 95% |
| RAM: no new workers above / emergency | 65% / 75% | **75% / 80%** | 85% / 90% |
| Available RAM that must remain | ≥ 20 GiB | **≥ 16 GiB** | ≥ 6 GiB |
| Worker priority | idle | **below normal** | below normal |
| Provisional worker cap | 4 | **8** | derived from CPU (90% of logical − 1) |
| Concurrent heavy studies | 1 | **1** | 2 |
| Lower CPU target while the user is typing | 35% | 55% | off |

How it behaves: it samples **whole-system** CPU and memory about once a second, smooths CPU, and moves a *target worker count*.
It starts with at most 2 workers, adds one per cooldown while system CPU is under the target and RAM has room for another worker
(planning allowance replaced by measured worker RSS), and sheds workers only after CPU has stayed above the ceiling for
`sustain_seconds`, never faster than one step per cooldown (no oscillation). A short spike is tolerated. Running chunks are never
killed for CPU. Memory is the only hard rule: below the available-RAM reserve (or above the RAM ceiling) the target drops to one
worker and nothing larger is started; it ramps again when pressure clears.

**Limits of enforcement (soft):** the limit is cooperative. A chunk already running keeps its core until it finishes (chunks are
about a second long), other applications can raise system CPU on their own, and one worker is not a fixed share of the machine.
Do not read "70%" as a guarantee; read it as the point the controller steers towards and backs off from.

**Hybrid cores (i9-14900K: 8 P + 16 E, 32 logical):** worker count is adjusted from measured utilisation, not computed from the
logical-processor count; core indices are not assumed and **CPU affinity is not changed** (forcing workers onto efficiency cores
needs a benchmark that has not been made). The caps above (4/8) are provisional until Windows scaling is measured (checklist B).

**Priority:** workers lower their own priority (Windows: priority class; POSIX: niceness, on the Mac only so the call path runs).
The `parallel` test runner lowers its own priority so xdist workers inherit it. The user-idle probe is Windows-only
(`GetLastInputInfo`) and is **not validated** from the Mac.

**Shared admission:** `capacity()` is one process-wide manager. A `parallel` study takes a lease (workers ≤ budget); a second heavy
study waits in a cancellable queue, so S3 + Automation + Research cannot each take a full allocation. Serial (`reference`/`fast`)
studies use one thread and take no lease. Research V2 keeps its fixed-size pool (no live throttling) but is capped and leased.

## 5. Telemetry

When a non-reference mode produced a study, the result carries `performance`: mode, profile, account evaluations, wall seconds,
main-process CPU, evaluations/s, phase seconds (preparation, random trials), main-process memory, and for pooled runs the worker
count, worker CPU and busy seconds, evaluations per CPU-second, worker start-up and peak RSS, out-of-order chunks, cancel latency,
and the controller's state (peak target, CPU back-offs, memory-pressure events, min available RAM seen, peak system CPU).
Nothing is logged per account. The block is absent in `reference` mode and excluded from all parity comparisons.

## 6. Test tooling

`python scripts/test.py {fast|integration|browser|parallel|full}` — only **`full`** is the certification (serial, complete, no
deselection, nothing shared). Tiers (`tests/tiering.py`, automatic): tier1 pure logic, tier2 synthetic DuckDB / Flask client /
job managers, tier3 Playwright. `python scripts/test_inventory.py [--files]` prints counts. `--browser-reuse` (off by default)
shares one Chromium per pytest process with an isolated context per test. `scripts/guarded_pytest.py` refuses any open of the
default `data/research.duckdb` (Mac). xdist rule: no two workers may write one on-disk database file.

## 7. GPU

Not built. The account loop is a chronological, branch-heavy state machine (dynamic position sizing from the running balance,
DLL lockouts, early termination at pass/fail, variable trade counts, settlement through a priority queue) — the opposite of regular
data-parallel work — and any kernel would have to reproduce Python float rounding bit-for-bit. Measured shares (Mac, baseline-shaped
synthetic study): ~91% account loop (per-account control flow), ~6% aggregation (small arrays), <3% everything else. Nothing is
large and regular enough to repay transfer cost, a CUDA dependency and a second implementation to keep in parity. CPU processes
are the right platform for now.
