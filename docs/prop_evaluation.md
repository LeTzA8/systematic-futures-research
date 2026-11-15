# Prop Evaluation Simulation (Candidate → 30-Day Paths)

A **post-selection, descriptive** analysis of a frozen Combination Research candidate. It answers:

> If I had started a prop-style evaluation on each of these historical dates, with this account
> rulebook and this risk policy, how often would it have passed, failed, or expired?

It never feeds back into candidate selection, Pareto, discovery/confirmation, stability or
walk-forward, and nothing on Overview or System ranks candidates by pass rate. Everything is computed on
request and read-only: no table is written.

Code: `src/research/prop_simulator.py` (domain logic, testable without Flask),
`src/research/mode_stats.py`, API in `src/dashboard/app.py`, UI in
`static/js/pages/candidate/prop.js` and the Paths template.

The simulation core is `simulate_universe_prop_paths`, which takes already-resolved matches (a `WindowUniverse`) and is shared by
this candidate page and the generic Simulate page (`/simulate?setup=<id>`, `POST /api/simulations`); see
[setup_driven_simulation.md](setup_driven_simulation.md). Result renderers are shared (`pages/candidate/prop-render.js`).

## Strategy paths vs Prop paths

| | Strategy | Prop Evaluation |
| --- | --- | --- |
| Question | How did the candidate perform over each historical 30-day window? | What would a prop-style account have done over the same windows? |
| Sizing | One fixed `risk_budget_usd` (Net lens) | Re-derived from the account state before **every** trade |
| Result | Terminal / drawdown / run-up in R | PASSED / FAILED / EXPIRED, dollar P&L, drawdown, risk diagnostics |
| Lenses | Gross: every lens. Net: Original / BE Off | Original and Reverse, break-even Off |

Both use the same window universe: `EVALUATION_WINDOW_DAYS = 30`, half-open `[D, D + 30 calendar days)`,
eligible starts from the CME session calendar bounded by the selected period and actual bar coverage,
zero-trade windows included, and the same deterministic start sampling (All / 250 / 100 / 50 / custom).
`build_window_universe` in `path_simulator.py` is the single implementation both modes call (`resolve_window_universe` is the candidate adapter in front of it).

### Direction: Original and Reverse

Prop Evaluation simulates **Original** and **Reverse** with break-even Off. Reverse changes only the stored trade
outcome the account trades: the opposite side, the stop reflected through the entry reference
(`build_reversed_trade_geometry`) and its own replay. It does not change setup matching, opportunity
timestamps, the risk policy, the rulebook, the DLL, the MLL or the trading policy; sizing uses the same
`size_position` on the reversed stop distance (the same ticks) and the dollars the same `slipped_trade_dollars`.

The account reads the stored results of the chosen direction and never substitutes the other:

| | Original | Reverse |
| --- | --- | --- |
| Zero penalty (gross) | `fixed_r_results` | `reverse_fixed_r_results` |
| Execution penalty (light / moderate / heavy / stress) | `slipped_fixed_r_results` | `reverse_slipped_fixed_r_results` |

`reverse_slipped_fixed_r_results` is additive and is produced by the existing replay engine on the mirrored
geometry (`batch_run_slipped_fixed_r(direction_mode="reverse")`, `python -m src.cli build-reverse-execution --target-r 2`);
it has the schema of `slipped_fixed_r_results`. A missing Reverse result is an explicit error (HTTP 409
`replay_coverage_missing`, naming the table, the target, the profile and this command), never a fallback to Original, never
synthesised and never a silent drop; a partly stored table runs and is reported `partial` with counts.

**Break-even stays unavailable** (Original and Reverse): managed results store no fee- and penalty-adjusted dollar
outcomes, so the Prop mode shows the notice *Prop-account simulation is available for Original and Reverse with
break-even Off…* and disables Run. Strategy Net R remains Original / BE Off.

## Rulebook (`PropRuleBook`)

Only rules that are actually simulated:

| Field | Meaning |
| --- | --- |
| `starting_balance_usd`, `profit_target_usd` | PASS when realised balance ≥ balance + target |
| `max_loss_usd` | Initial failure threshold = balance − max loss; FAIL (MLL) when realised balance ≤ threshold |
| `trailing_mode` | `static`, `eod`, or `realized` (below) |
| `trailing_lock_threshold_usd` | A trailing threshold stops rising once it reaches this level (optional) |
| `daily_loss_limit_usd` | **Session lockout** when the session's realised P&L ≤ −limit (optional; off by default). Never a failure: see [Daily loss limit](#daily-loss-limit-a-lockout-not-a-failure) |
| `minimum_trading_days` | PASS also needs this many distinct sessions with a settled trade (default 0) |

Trailing modes:

* **static** — the threshold never moves.
* **eod** — the peak is the highest end-of-session realised balance; the threshold updates at the session
  boundary (the CME session date, 18:00 America/New_York roll), never mid-session.
* **realized** — the peak updates after every closed trade.

**Unsupported, rejected rather than approximated:** intraday / unrealised-equity trailing. The stored results
are trade-based, so intratrade unrealised equity cannot be reconstructed. All balances are *realised* balances.

### Presets are placeholders

`Custom 50K / 100K / 150K` are complete, editable local research presets (target / max loss: $3,000 / $2,000,
$6,000 / $3,000, $9,000 / $4,500; EOD trailing locked at the starting balance). They are **not** official
provider rules and are not claimed to be current. Edit any field and the account becomes "custom". Rulebook
results are only as accurate as the configured rules. Account-size comparison is available only because each
size is a complete rulebook, not just a different starting balance.

Account profiles from earlier versions of this project used a different multiplicity and sizing model and are
deliberately not reused.

## Risk policy (`RiskPolicy`)

Separate from the rulebook. At every trade the policy receives the current remaining buffer and returns a
risk budget.

* **Fixed Dollar** — `risk_usd` every trade.
* **Remaining Buffer / Divisor + Floor** — `max(remaining_buffer / divisor, floor_usd)`.
  Preset **Current · Buffer / 3 · $300 floor** is `divisor = 3`, `floor = 300`.

`remaining_buffer = realised balance − active failure threshold`, where the threshold follows the rulebook's
trailing mode. The floor is **intentionally not clamped**: with $450 of buffer the budget is $300 (two thirds of
the buffer); with $200 left it is still $300. "At floor" means the floor is strictly larger than
buffer / divisor (exactly equal is not floor-controlled).

## Account simulation

State machine `ACTIVE → PASSED | FAILED | EXPIRED` (`PropAccountState`); a daily-loss lockout is state *attached to an
ACTIVE account*, not a status. For each historical start date the simulator processes the window's trades event by event:

1. Settle every trade whose stored exit time is at or before this trade's order time.
2. If the evaluation has ended, stop; no later hypothetical trades are taken.
3. Roll the session (EOD trailing; the daily P&L and the daily-loss lockout reset). If a one-trade-per-session policy or a
   daily-loss lockout applies, record the opportunity as skipped and stop here; otherwise compute the remaining buffer and the
   policy's budget.
4. Size with the authoritative `size_position` (integer contracts from the trade's structural stop).
   `contracts = 0` → the trade is skipped and counted (`skipped_zero_contracts`); it is never forced to one
   contract.
5. Dollars come from `slipped_trade_dollars` — the same function the Candidate Execution engine uses for fees
   and the deterministic execution penalty. No sizing, fee or penalty formula is reimplemented in the
   simulator; tests prove trade-for-trade equality with the engine.
6. The trade settles at its stored exit time, in this fixed order: (1) realised P&L is applied to the balance and the session
   P&L; (2) the trailing threshold is updated; (3) **FAIL** if the balance is at or below the MLL threshold; (4) **PASS** if the
   target (and any minimum trading days) is reached; (5) only if the account is still ACTIVE, **lock the session** when the
   session's realised P&L has reached the daily loss limit.

Overlapping trades are sized from the **settled** balance at their order time; an open trade's unrealised
result is never visible to a later sizing decision (point-in-time safe). Trades still open when the evaluation
ends (pass, fail, or window end) are not settled and are reported as `trades_open_at_end`. Reaching the end of
the 30 calendar days without PASS or FAIL is EXPIRED. Zero-trade windows are EXPIRED with $0 P&L.

Trades with unusable stored prices are skipped as invalid. The account also takes AMBIGUOUS and NO_EXIT setups
as Candidate Execution does (zero P&L, fees charged), so its zero-trade window count can be lower than
Strategy's, which counts decided WIN/LOSS trades only.

## Daily loss limit: a lockout, not a failure

The rule is a **daily lockout**: reaching the daily loss limit does **not** fail the evaluation.

```
DLL reached  ->  account stays ACTIVE  ->  no more trades for the rest of that session
             ->  next session: the lockout and the session P&L reset  ->  the evaluation continues
```

* **Trigger.** Unchanged threshold: after a settled trade, `session_realised_pnl <= -daily_loss_limit_usd`. The session is the
  CME session date (18:00 America/New_York roll), the same convention as EOD trailing; no new timezone or roll time exists.
* **State.** `PropAccountState.dll_locked` (plus `dll_lockout_sessions`). The terminal states remain ACTIVE / PASSED / FAILED /
  EXPIRED; there is no `FAILED_DLL`, and `FAIL_DLL` no longer exists. `failure_reasons` therefore only ever holds `MLL`.
* **Order of checks** (step 6 above): a trade that breaches both the DLL and the MLL is a **FAILED (MLL)** account, never
  ACTIVE + locked; a trade that reaches the target on the same settlement is **PASSED**. The lockout only applies to an
  account that is still ACTIVE after those checks. Trailing and MLL state are untouched by a lockout.
* **While locked.** Matching opportunities of the same session are recorded as `SKIPPED_DLL_LOCKOUT` and never reach sizing, so
  they are not risk attempts. Trades already open when the lock is reached still settle (their results are real, and
  unrealised equity is not modelled).
* **Separate from one-trade-per-session.** The trading policy is a *TradingPolicy*, the lockout is an *account rule*, and their
  skips have distinct reasons (`SKIPPED_TRADING_POLICY`, `SKIPPED_DLL_LOCKOUT`). When both apply the trading policy is the
  reason reported, so the DLL skip count is exactly the number of opportunities the lockout itself denied.
* **Zero-contract skips** realise no P&L, so they neither trigger nor extend a lockout and do not use the policy's slot.
* **Diagnostics** (`summary.dll`, per-path `dll_lockouts` / `skipped_dll_lockout`): paths with at least one lockout, total lockout
  events, mean / median / max lockouts per path, opportunities skipped, and the lockouts that actually cost an opportunity.

Historical Prop results with a daily loss limit changed with this rule (`PROP_SIMULATOR_VERSION` is `"2"` and is part of the Prop
simulation identity); results without a limit, and every Strategy result, are unchanged.

## Statistics

Per evaluation set: outcome counts and rates; **most common outcome** (categorical mode; ties are listed,
never broken arbitrarily); terminal P&L mean / median / p10 / p90; max drawdown and run-up; calendar days and
trades to pass and fail; failure reasons (only rules the rulebook enables); and risk diagnostics (starting,
mean, median, p10/p90, min/max budget, share of trades at the floor, share of evaluations that hit the floor,
median buffer when the floor first binds, contract distribution, zero-contract skips). Histogram bin widths are
always shown.

**Ending balance distribution** (`summary.terminal_balance_distribution`): the terminal balance of *every* start path, with
**N**, mean, median, standard deviation, skewness and excess kurtosis. Definitions are population moments (`ddof = 0`):
`skewness = m3 / m2^1.5`, `excess kurtosis = m4 / m2^2 - 3`; skewness and kurtosis are `null` when undefined (fewer than three
values or no spread). The histogram bins are deterministic and automatic: Freedman-Diaconis width `2*IQR*n^(-1/3)`, Scott's
rule when the IQR is zero, one bin for a constant sample, with equal widths from the minimum to the maximum, clamped to 100
bins (a rendering bound, reported as `capped`). Per-bin counts are also split by outcome (passed / failed / expired), so the
bars can be coloured without changing the total, which always equals the number of evaluations. `fitted_normal` is a normal
density built from the observed mean and standard deviation (expected count per bin), a reference curve only: nothing here
declares the distribution normal, and a bounded process (target, MLL, lockout, expiry) is expected to be skewed, truncated or
multimodal. Code: `src/research/distribution_stats.py`.

Strategy mode gained the matching statistics: most common profitable / breakeven / losing outcome, plus an
exact terminal-R mode only when a value genuinely repeats (rounded to 3 decimals for Gross); for the effectively
continuous Net value only a repeating zero is reported. Zero-trade windows stay visible beside it
(`mode_stats.py`).

## API

* `GET /api/research/prop/presets` — editable rulebooks, risk presets, supported / unsupported trailing modes.
* `GET /api/research/combinations/runs/<run>/candidates/<candidate>/prop-paths` — aggregate + per-window rows.
  Shared lens parameters: `period`, `paths`, `direction`, `be`, `fee_profile`, `penalty_profile`. Rulebook:
  `rulebook`, `starting_balance_usd`, `profit_target_usd`, `max_loss_usd`, `trailing_mode`, `trailing_lock_usd`,
  `daily_loss_limit_usd`, `minimum_trading_days`. Risk: `risk_policy` (`buffer_divisor` | `fixed`), `divisor`,
  `floor_usd`, `risk_usd`. `compare=accounts` adds a 50K / 100K / 150K comparison; `start_date=<eligible start>`
  returns that single window's trade-by-trade trajectory (with `dll_lockout_dates`) instead.

### Account paths payload

`account_paths` carries **every** evaluation's curve for the chart; no path is sampled or dropped, and the client never
re-derives an account (the simulator records a point at each settlement). The format `step_points_csr_v2` stores all paths back
to back: `x` / `y` are the step points, path `i` owns `[row_offsets[i], row_offsets[i + 1])`, and `path_ids` / `end_x` are per
path (the rows of `paths` are in the same order). `x` is the position on the evaluation's calendar-day axis: the session's day
offset from the start date plus the fraction of that session elapsed (`session_day_position`), in `[0, window_days]`; a weekend
is two empty days, as in the window definition. A path has a point at its start, one per settled trade, and for an expired
evaluation one at `window_days`; the balance holds between points, and an ended (passed / failed) evaluation holds its terminal
balance up to the right edge (`end_x` marks where it ended). `percentile_bands` are cross-sectional percentiles (10 / 25 / 50 /
75 / 90) of the balance at each day boundary over all evaluations, and `reference_lines` give the starting balance, profit
target, initial failure threshold and trailing lock. `include_paths=false` omits `paths` and `account_paths`; the summary
distribution remains. On the Current setup over 4,141 starts the payload is about 29,000 points (roughly 0.6 MB of a 3.2 MB
response).

Results are deterministic and recomputed per request (about one second for ~900 windows), so there is no cache
to invalidate.

## UI

On the 30-Day Paths tab a **Strategy | Prop Evaluation** switch (`?analysis=prop`; Strategy is the default and
behaves as before). Period, start-point selection, fee schedule and execution penalty are shared. Prop runs only
on **Run Prop Simulation**; changing any setting marks results stale; `run=1` in the URL re-runs on reload.
Configuration is stored compactly (only values that differ from the preset). Individual evaluations open on
demand in an inspection panel with the full per-trade account trajectory.

**Account Paths & Ending Balance** (`pages/candidate/prop-account-chart.js`, shared by both pages): every simulated path on a
`<canvas>`, one faint stroke each so overlap accumulates into density (coloured by outcome by default, with an icon + label
legend as the non-colour channel). Reference lines: starting balance, profit target, initial failure threshold. The
ending-balance histogram sits to its right with the **same balance scale and plot area** (its gridlines are the chart's), so bars
line up with the path endpoints; bars can be coloured by outcome without changing the total. Optional overlays, off by default:
percentile lines (median and quartiles, optionally 10th / 90th) and a **fitted normal reference** (labelled as such). Hovering
shows the nearest path (exact distance to every step line); clicking selects it and opens the same inspector as the table's
Inspect button, which now also lists terminal balance, max drawdown, trades, DLL lockouts and the pass / failure date. The
representative paths (Fastest pass, Weak / Median / Strong P&L, Fastest fail) remain as optional highlight chips. The "Histogram
as a table" view and the All Evaluations table are the non-visual twins of the chart.

## Reading the results

Historical 30-day windows overlap and are not independent trials. Pass / fail / expire frequencies are
descriptive history for a frozen candidate, not a probability of passing. Candidate selection was performed
separately and may carry multiple-testing / selection bias. Execution penalties are deterministic sensitivity
assumptions, not measured bid/ask slippage.

## Not built (deliberately)

Payout / funded-account simulation, intraday trailing, consistency rules, managed (Reverse / break-even)
dollar outcomes, other risk policies (percentage of balance, caps, stage-dependent risk). The `RiskPolicy`
interface is small so these can be added without touching the account state machine.
