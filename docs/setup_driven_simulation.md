# Setup-Driven Simulation

The workflow is **"for this setup, simulate it"**:

```text
SetupDefinition                      WHEN does an opportunity qualify?        saved, immutable
   ↓ resolve_setup_matches
Match legacy opportunities           ordered, chronological, never renumbered
   ↓
TradingPolicy                        GIVEN a qualifying opportunity, may I trade it?   (stateful)
   ↓
ExecutionPolicy                      HOW is it executed?  direction, break-even, fees, execution penalty
   ↓
RiskPolicy                           HOW MUCH is risked?                                (saved presets)
   ↓
AccountRulebook                      WHAT account constraints apply?                    (Prop Evaluation)
   ↓
All-path simulation                  every eligible 30-calendar-day start, [D, D+30)
```

These are separate concepts on purpose:

* **Setup ≠ Trading Policy.** "Traded on ES AND risk at least 8 ticks" is a setup. "One trade per
  session" is not: whether a later signal is tradeable depends on what was already traded.
* **Setup ≠ Risk Policy.** Risk never changes a setup's matches or its deployability.
* **Setup ≠ Account Rulebook.** Balance, MLL buffer, pass/fail status are simulation *state*, never configuration.

Research stays a separate discovery workflow. A research candidate may be *promoted* into a SetupDefinition; once
saved it behaves exactly like any other setup.

## Universe limitation (read this first)

Every setup is matched within **`canonical_setups_v1`** (shown as *Canonical Setups v1*): the events in the
canonical setup table. A simulation can trade only opportunities in that table. It cannot simulate an event the table
does not contain; a different event source needs a new universe/version, not a reinterpretation of this one.

## Code map

| Concept | Module |
| --- | --- |
| `SetupDefinition`, persistence, the match query (`build_match_query`) | `src/research/setup_definitions.py` |
| **Setup match resolver** `resolve_setup_matches(con, setup, period=None)` | `src/research/setup_matches.py` |
| `RiskPolicyDefinition`, presets, immutable store | `src/research/risk_policies.py` |
| `TradingPolicy`, `ExecutionPolicy`, `ReplayPolicy`, `PeriodSpec`, `StartsSpec`, `SimulationRequest`, identity | `src/research/simulation_request.py` |
| The service `simulate_setup(con, request)`, replay coverage, provenance | `src/research/setup_simulation.py` |
| **Strategy core** `simulate_universe_start_paths` + `WindowUniverse` / `build_window_universe` | `src/research/path_simulator.py` |
| **Prop core** `simulate_universe_prop_paths`, `PropRuleBook` (the `AccountRulebook`), account state machine | `src/research/prop_simulator.py` |

### One simulation path

There are exactly two cores, one per mode, and both take *resolved matches + configuration* through a `WindowUniverse`.
They know nothing about where the matches came from.

```text
saved SetupDefinition ─ resolve_setup_matches ─┐
                                               ├─► WindowUniverse ─► simulate_universe_start_paths   (Strategy)
frozen candidate ─ reconstruct_candidate_mask ─┘                  └► simulate_universe_prop_paths    (Prop)
```

`simulate_candidate_start_paths` and `simulate_candidate_prop_paths` are thin compatibility adapters: they resolve a
candidate's matches and period into a `WindowUniverse` and call the same core. They contain no simulation logic and their
output is byte-for-byte what it was (verified by the parity tests below). A candidate's matches come from its stored mask;
the saved setup's come from the SQL resolver; `test_the_setup_resolver_reproduces_the_candidate_population_exactly`
proves the two are the same population on real data.

## Match resolver

`resolve_setup_matches(con, setup, period=None) -> SetupMatchSet`

* server-side and deterministic; predicates compile only from catalog-validated `Predicate` objects (no caller SQL);
* order `session_date, order_creation_ts, setup_id` — the order that defines the legacy `setup_sequence`;
* `legacy_setup_sequence` is the master-stream number and is never renumbered after filtering;
* returns `opportunity_id`, `session_date`, `order_creation_ts`, `direction`, `instrument`, `entry_ticks`, `stop_ticks`,
  `legacy_setup_sequence` and `replay_key` (= `opportunity_id`, the key into the stored replay tables);
* read-only: it never detects, builds a feature or replays;
* the **match count is the raw population before any stateful rule.**

## Trading policy

`TradingPolicy(one_trade_per_session: bool = False)`.

> **Audit finding.** The existing candidate 30-Day Paths and Prop Evaluation have never had a one-trade-per-session
> rule: they traded every matched opportunity (`setup_sequence` was only ever a *feature* a candidate could filter on,
> counting all canonical events). The brief assumed the rule existed; it did not. It is therefore implemented as an
> explicit, **opt-in** policy that defaults to **off**, so every existing result is unchanged.

When on, the first trade *taken* in each `session_date` is the only one; later matches that session are skipped.

* The slot is consumed by a trade that is actually taken. An opportunity skipped for sizing (zero contracts) does not use it.
* Strategy: applied to decided trades (WIN / LOSS / BREAK_EVEN) before windows are cut.
* Prop: applied inside the account loop, so it depends on prior trades. Skipped opportunities never reach sizing, are not
  risk attempts, and appear in the path inspector as `SKIPPED_TRADING_POLICY`.
* It is labelled **Trading policy** in code and UI and can never be saved as a setup condition (it is not a catalog feature).

## Execution, risk, rulebook

* **Execution** reuses the existing infrastructure unchanged: direction (Original / Reverse), break-even (Off, +0.5R, +0.75R,
  +1R, +1.25R, +1.5R — strictly below the target), fee profile (`zero_fee`, `retail_standard`, `prop_firm_standard`),
  execution penalty (zero, light 1t, moderate 2t, heavy 4t, stress 8t). Net R is modelled for Original / BE-off. Prop Evaluation
  simulates **Original and Reverse** with break-even off (break-even keeps a notice and a disabled Run). Reverse reads the stored
  reversed replay (`reverse_fixed_r_results` and, for a non-zero penalty, `reverse_slipped_fixed_r_results`); see
  [prop_evaluation.md](prop_evaluation.md#direction-original-and-reverse).
* **Risk** is a first-class, setup-independent concept: `RiskPolicyDefinition(id, name, type, parameters, provenance, version)`
  wrapping the existing `FixedDollarRiskPolicy` / `RemainingBufferRiskPolicy`. Validation is the existing runtime
  validation; sizing is the existing `size_position`. Strategy sizes net-R with a **Fixed Dollar** policy; a buffer-based
  policy needs an account and is Prop-only (the API refuses it in Strategy mode rather than ignoring it).
* **Rulebook** is the existing `PropRuleBook`: profit target, MLL, trailing, lock, DLL, minimum days. `custom_50k/100k/150k` are
  built-in **templates**; every field is editable inline (Simulate and New Research share one editor), a rulebook that differs
  from its template is shown as *Modified* with a *Reset to preset*, and a rulebook can optionally be saved as a reusable
  definition (see below). A request always carries the FULL values, never a reference to a template.
  They are local research presets, **not** official provider rules, and are labelled so in every result. The daily loss limit is a
  **session lockout** (the account stays active; trading resumes next session), never a failure: see
  [prop_evaluation.md](prop_evaluation.md#daily-loss-limit-a-lockout-not-a-failure). A Prop result also carries every account
  path and the ending-balance distribution for the chart.

### Reusable Prop rulebooks

`PropRulebookDefinition(id, name, values, notes, provenance)` wraps the existing `PropRuleBook` (its own validation; no new
account semantics). Identity is `PR-` + hash of the canonical rule values (balance, target, MLL, trailing mode, lock, DLL,
minimum days), never the name, so equal values are one rulebook however spelled and saving them again returns the first
record. Built-in templates are code and are never mutated; user rulebooks live in the additive
`prop_rulebook_definitions_v1` (created by the first save, never by a read). A saved rulebook is never edited: *Clone* copies it
into a draft and *Save* stores a new definition. Because a run carries the full values, a saved ID is only a convenience, so
creating or cloning a rulebook later cannot change what an earlier simulation or Research run meant. They are managed under
**Settings > Prop Rulebooks** and offered inline in Simulate and New Research (*Save as reusable rulebook*, optional).

### Risk policy presets

Identity is `RP-` + hash of `type` and canonical `parameters` — never the name. Equal parameters are one policy, however
spelled (`3`, `3.0`, `"3"`). Built-ins are code-registered: **Current · Buffer / 3 · $300 floor** and **Fixed $300**
(the existing `RISK_POLICY_PRESETS`, same numbers). User presets live in `risk_policy_definitions_v1`
(`risk_policy_id, name, policy_type, parameters_json, provenance_json, version, created_at`). A saved preset is **never
edited**: *Edit Draft* copies it into editable fields and *Save New Preset* stores a new definition; saving parameters that
already exist returns the original record. No arbitrary code or SQL is stored.

## SimulationRequest and identity

```text
SimulationRequest(setup_definition_id, mode, period, starts, trading_policy, execution_policy,
                  replay_policy{target_r, execution_model_version, resolution}, risk_policy, rulebook)
```

`mode` is `strategy` or `prop`. A setup has no target, so the replay target is part of the request (default +2R).

`simulation_id = "SIM-" + sha256(canonical configuration + resolved period)[:16]`. Names, aliases and equal parameter
spellings do not change it; every simulation-affecting input does (setup, mode, starts, trading policy, direction, break-even,
fee, penalty, target, risk parameters, rulebook, account comparison, resolved period). Detail views and display options do not.
It is returned in every result so a result is reproducible.

**Caching: deliberately not implemented.** All-path runs take about 1–3 s (below), nothing is persisted, and a cache keyed on
the identity above would add invalidation surface (data coverage, replay re-runs) for no measurable benefit. The identity
exists so a cache can be added safely later; it already includes the resolved period so extended market data changes it.

## All eligible paths is the default

Unspecified `starts_mode` means **ALL eligible starts** in the backend (`StartsSpec`), not just in the UI. Sampling
(`starts_mode: "sample"`, 250 / 100 / 50 / custom) is an explicit speed choice and picks deterministic evenly spaced starts.
Windows are fixed 30 calendar days `[D, D+30)`; eligible starts are the CME session calendar ∩ requested period ∩ actual bar
coverage; zero-trade windows are included. "Full available period" means the full bar coverage.

## Replay coverage

A simulation never replays. For every configuration it reports, per layer, how many matched opportunities have stored results
(`outcomes`, and `execution_penalty` for non-zero penalties), with counts and a sample of missing IDs:

* a layer that the mode cannot run without and that has **no** results (e.g. break-even at an unstored target) is a **409**
  `replay_coverage_missing` with the coverage payload; a result table that does not exist counts as no results;
* partial coverage runs and is flagged `partial` in the result and the UI; nothing is silently dropped;
* Prop with break-even is unsupported and returns the existing notice (no coverage needed). Prop with Reverse needs the
  reversed outcomes and, for a non-zero penalty, the reversed penalty outcomes: a missing layer is a 409 whose message names
  `python -m src.cli build-reverse-execution`; Original is never used in its place.

## API

| Endpoint | Purpose |
| --- | --- |
| `GET/POST /api/strategies/setups`, `GET .../<id>`, `.../<id>/matches`, `POST .../<id>/clone` | Setup Library (existing). `?include_match_counts=1` adds raw match counts; `clone_of` on save records clone provenance. |
| `GET .../<id>/simulation-handoff` | `simulate_url` for every setup; a promoted candidate keeps a link to its source workspace. |
| `GET/POST /api/risk-policies`, `GET /<id>`, `POST /<id>/clone` | Risk policy presets (clone returns an unsaved draft). |
| `GET /api/simulations/options` | Targets, profiles, break-even choices, risk presets, rulebooks, defaults — from the repo's registries. |
| `POST /api/simulations` | Run one simulation. 404 unknown setup, 400 invalid configuration, 409 missing replay coverage, 422 no eligible start paths. |

`GET /api/simulations/<id>` is not provided because results are not persisted.

### Errors

Unknown setup, unavailable universe, invalid risk policy, invalid rulebook, invalid break-even/direction, unsupported mode,
too many requested starts, missing replay coverage and no eligible starts are all 4xx with a message; 500 is for genuine faults.

## Frontend

```text
Setups         /strategies/setups            create · clone · view · browse matches · simulate
Setup detail   /strategies/setups/<id>       conditions · matches · Browse Matches · Clone · Simulate
Simulate       /simulate?setup=<id>          Setup Dataset picker → configure → Run → results
```

The Setup Dataset is chosen on the page (a dropdown above the simulator; nothing else appears until one is chosen) and is the
`setup` query parameter, so reload / Back / Forward restore it. Changing it keeps the configuration and clears the previous
results. `/strategies/setups/<id>/simulate` remains valid as a single redirect to `/simulate?setup=<id>` that keeps the whole
query. Configuration is compact and omits defaults:
`mode, one_trade, direction, break_even, fee_profile, penalty_profile, target_r, risk_policy (RP id | draft + risk_type,
risk_usd, divisor, floor), rulebook, balance, target, max_loss, trailing, trail_lock, dll, min_days, compare, period
(full | START..END), starts, run`. A Run adds a history entry (`run=1` re-runs on reload); the first edit after a run adds one
too so Back returns to the earlier run; Back/Forward restore configuration and re-run. Changing any control after a run marks
the results **stale** until Run is pressed again.

Results reuse the existing Strategy and Prop views through shared renderers (`pages/candidate/paths-render.js`,
`pages/candidate/prop-render.js`) and shared templates (`templates/shared/_paths_results.html`, `_prop_results.html`); there
is no reduced results format. Each result starts with provenance (setup, trading/execution/risk policy, rulebook, replay,
period, starts, simulation ID) and the opportunity layers: **Setup matches** (raw population) → replay covered → tradeable →
**trades taken** (after trading policy / the account's own rules), plus attempts and zero-contract skips for Prop.

### Candidate pages

The candidate header shows the candidate as a setup: *Save as Setup*, *Open as Setup*, *Simulate*; when already promoted it
links to the saved setup. They act only on the exact candidate ID of the route. Server-side, the open/promote/setup-link/detail
routes reject a partial ID (`400 exact_candidate_id_required`, reporting how many candidates the text could mean) and never
pick one of several prefix matches; search still accepts partial text.

### Research hand-off

A Research result opens in Simulate (`/simulate?setup=<id>&from_run=…&from_result=…&mode=prop&…`) with every frozen value in the
query: risk policy (as an exact draft), direction, rulebook (the full values; a template is named only while the values still
equal it), target R, fees, execution penalty, DLL (`dll=off` or the amount), trail lock (`trail_lock=none` or the amount), one trade
per session, period and starts. Simulate lists them in an **import banner**, shows them in the controls, and reports any value it
cannot apply (unknown fee/penalty/trailing/rulebook, a target with no stored results) instead of silently substituting.

### Navigation

The primary navigation is **Setups · Simulate · Research · Settings**. *Setups* stays highlighted on the Setup pages and the
Opportunity detail, which hangs off a Setup's matches (Setups › Setup › Matches › Opportunity, with a link back via
`?from_setup=`). The Feature Catalog is linked from the Setup builder.

## Not done (by design)

No archive/hide of setups (the persistence has no archive field and the brief made it optional); no result caching; no
multi-setup comparison, batch runs, optimizer, risk sweeps, Research V2 or broader opportunity universe.
