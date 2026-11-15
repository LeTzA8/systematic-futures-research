# Dashboard architecture

The dashboard is a multi-page Flask application. Every page is a server-rendered Jinja
template extending `templates/base.html` (the shared shell: primary navigation and the
global job indicator) with one page-local ES module and, where needed, one stylesheet.
There is no build step and no package manager.

`/` redirects to **Setups**, the start of the product. The original single-page dashboard is
retired; the compatibility behavior of `/classic` is described [below](#classic-retirement).

## The workflow

The product is one pipeline plus supporting configuration:

```text
SETUPS      "What situations am I studying?"            immutable Setup Datasets (SetupDefinitions)
   ↓
SIMULATE    "What happens if I trade them under these rules?"   trading, execution, risk, account, period, starts
   ↓
RESEARCH    "Which setup / risk / direction combinations are worth investigating?"
                                                         a result opens in Simulate with every frozen value
   ↓
AUTOMATION  "How does ONE setup behave across trading, risk and account-rule configurations?"
                                                         a result opens in Simulate with every frozen value

SETTINGS    "What reusable account / risk / execution definitions do I use?"
```

The primary navigation is exactly **Setups, Simulate, Research, Automation, Settings**. Nothing else is
linked from it; everything that is not part of the five is a hidden legacy page (below).

## Page structure

| Route | Page | Answers |
| --- | --- | --- |
| `/` | (redirect) | One hop to `/strategies/setups`. |
| `/strategies/setups`, `/strategies/setups/<id>` | **Setups** | Saved Setups: Conditions, Matches, date coverage, Create / Clone / Browse Matches / Simulate. "Editing" is Clone, change the draft, save a new immutable Setup. |
| `/setups/<opportunity_id>` | Opportunity detail | One match: chart, features, stored replay, review. Reached from a Setup's matches (`?from_setup=<id>` leads back); also directly. |
| `/simulate` | **Simulate** | Pick a Setup Dataset, then the one generic simulator. `/simulate?setup=<id>` preselects it; `/strategies/setups/<id>/simulate` is a single redirect here (see [setup_driven_simulation.md](setup_driven_simulation.md)). |
| `/research` (redirect), `/research/v2`, `/research/v2/new`, `/research/v2/runs/<run>`, `/research/v2/runs/<run>/results/<result>` | **Research** | Runs and New Research: the joint Setup + Risk + Direction search. A run page shows the **Risk Search** (the exact fixed-dollar values, buffer divisors and floors, and policy count) and the **Run Conditions** (direction, target, rulebook, DLL, fees, penalty, periods, …) it searched under, read from that run's own record and never from today's defaults (a value the record lacks reads "Not recorded"). A result shows its own exact **Risk Policy** and opens in Simulate. |
| `/automation` (redirect), `/automation/runs`, `/automation/new`, `/automation/runs/<run>`, `/automation/runs/<run>/results/<result>` | **Automation** | Runs and New Automation: takes FIXED Research candidates (Setup + Risk Policy + Direction; from a Research run's Pareto / all retained / selected candidates, a single Research result, or an explicit manual choice) and exhaustively tests how to deploy them: target R and exit management (fixed target, break-even, R trail, previous-1m-bar trail, BE → trail, profit lock) with their arming thresholds, plus Daily Loss Limit, One Trade / Session and Minimum Trading Days. Automation never searches Risk Policy or Direction. The account rulebook, one fee and one execution-penalty profile, the replay resolution and the periods are frozen. Replay coverage is checked exactly per candidate and configuration first: a missing combination is reported and blocks the run (nothing is substituted). A run page shows the exact frozen candidates and search space, filters, groups by Research candidate and pages results on the server (Discovery pass rate is the default order); a result shows its source Research candidate and frozen deployment, re-simulates Discovery and Confirmation through the same Prop simulator and renderer as Simulate, links back to the Research candidate and run, and opens in Simulate with every value (without running it). Rows are exploratory historical results, not winners. |
| `/settings` | **Settings** | Prop Rulebooks, Risk Policies, Execution Profiles, Data / Signal (read-only), System. Sections are addressed by hash (`/settings#risk`). |

### Hidden legacy pages

Reachable by direct URL, absent from every navigation, and clearly labelled where they render:

| Route | Page |
| --- | --- |
| `/overview` | The old Overview (its System details now live in Settings). |
| `/explorer` | Results Explorer (`replay.slicing.FILTER_DEFINITIONS` is core and stays; only the page is hidden). |
| `/execution` | Execution Cost Analysis (`replay/execution_analysis.py` is core and stays; the simulators use it). |
| `/system` | System status (also Settings > System; one shared partial and script). |
| `/research/legacy`, `/research/new`, `/research/runs/<run>`, `/research/walkforward`, `/research/runs/<run>/candidates/<candidate>/<tab>` | Legacy Combination Research, candidates, stability and walk-forward. |
| `/research/features` | The full Feature Catalog (linked from the Setup builder). |
| `/classic` | Retired (410). |

```text
Setups ──▶ Setup ──▶ Matches ──▶ Opportunity detail
  │          └────────▶ Simulate ◀──────────── Research result
  └ Create / Clone                                  ▲
Settings (rulebooks · risk · execution · data · system)    New Research
```

## Frontend boundaries

Shared, dependency-free browser helpers live under `static/js/core/`:

| Module | Role |
| --- | --- |
| `api.js` | `fetchJson` and `ApiError`. |
| `context.js`, `url.js`, `population.js` | The URL context contract and population links (below). |
| `jobs.js` | Polls the six job status endpoints (Research, legacy Combination Research, stability, walk-forward, managed replay and fixed-R replay); `describeJob` normalizes any job for display. |
| `rulebook.js`, `rulebook-editor.js` | The Prop rulebook values and the one editor shared by Simulate, New Research and Settings. |
| `status-view.js` | DOM helpers shared by Overview and System (tiles, tables, health checks, job cards). They build nodes with `textContent`, never `innerHTML`. |
| `format.js` | Number, duration, byte and date formatting. |

Page entry modules live under `static/js/pages/` and must guard their own root element
before initializing. Pages that load data keep a version counter (and an `AbortController`)
so a slow response can never overwrite a newer one.

## Overview and System

Both pages are static shells; their data arrives from read-only APIs, section by section.
A failing section renders "Unavailable" in place and never blanks the page.

| Endpoint | Used by | Content |
| --- | --- | --- |
| `GET /api/overview` | Overview | `dataset` counts, `activity` (latest run of each kind), `recent_runs`, `health`. |
| `GET /api/system/status` | System | `database`, `datasets`, `derived`, `replay`, `research`, `versions`, `jobs`, `health`, `warnings`, `environment`, plus `status`. |
| `GET /api/system/status?sections=jobs` | System | Only the named sections (comma separated). `jobs` touches no database. |

### Read-only guarantee

The status code issues `SELECT` and `PRAGMA database_size` only; `StatusSnapshot` refuses any
other statement. It never calls the `init_*` / `list_*` helpers that create tables on first
use, never starts or cancels a job, and never replays. It uses `COUNT`, `MIN`/`MAX`, grouped
counts of stored results and persisted build metadata, so a request takes a fraction of a second on
the full 2 GB database (about 0.15-0.3 s over HTTP; the first request after a server start also pays
a one-time import cost). Tests run it against a genuinely read-only DuckDB connection.

### Metrics and health

A metric the server could not determine is `null` and shown as **Unavailable**. A real zero
stays `0`. A research store that has never been created (for example walk-forward before the
first run) holds zero runs: its tables are created lazily on first use, so this is expected.

Health checks are conclusions drawn from simple facts, never from a table merely existing:

| Check | "Healthy" / "Available" means |
| --- | --- |
| Research database | A query succeeds and every required relation is present. |
| Canonical setups | Rows exist, session dates exist, one signal version is recorded. |
| Market bars | The 1m bars are non-empty and cover both NQ and ES. |
| Fixed-R results | Rows exist, every default-resolution target covers every canonical setup, and no stored result refers to a setup that no longer exists. |
| Setup features | Current-version rows cover every setup and were built for the current setup count. |
| Managed results | Every cached configuration covers every setup ("None generated" is expected: they are created on demand). |

Findings feed two views: the health checks and the System **Diagnostics** list, so they cannot
disagree. Levels are `error` (a required relation is missing), `warning` (something stale,
partial or unreadable) and `info` (expected conditions, such as 1s bars starting later than
1m bars). The overall `status` follows the worst warning or error.

### Versions

The System page compares versions defined in code (setup features, Combination Research engine, stability audit, walk-forward) with the values stored
beside the data, and lists the stored signal, dataset and execution-model versions. A
version that is not stored shows "Not recorded"; none is ever invented. The project has no
schema-migration table, so none is shown.

### Jobs

`system_status.job_status(kind)` is the one reading of a job manager. The six `.../status`
endpoints (Research, legacy Combination Research, Stability, Walk-Forward, managed replay,
fixed-R replay) return the manager's payload plus additive fields. Research leads the list, so the
shell indicator names it ("Research · 42.0%") when it runs; the Research landing page shows the same
job with a cancel control:

| Field | Meaning |
| --- | --- |
| `job_state` | `idle`, `running`, `cancelling`, `failed`, `complete` or `cancelled`. |
| `cancelling` | Cancellation was requested for the job that is still running. |
| `elapsed_seconds` | Seconds running or taken; `null` when idle. |
| `workspace_href` | The most relevant workspace: the progress view while running, the run page once finished. |

The shell indicator, the Overview job list and the System page all render this payload. The
pages never launch or cancel jobs; that stays in the owning workspace.

## Reusable configuration (Settings)

Settings holds supporting definitions; none is a required detour, because Simulate and Research accept
the same choices inline.

| Section | Source | Notes |
| --- | --- | --- |
| Prop Rulebooks | `prop_rulebook_definitions_v1` + the built-in templates (`PROP_RULEBOOK_PRESETS`) | A saved rulebook is immutable and identified by its values (`PR-` + hash, name-free). Built-ins are code and never mutated. A run always carries the FULL rulebook values; a saved ID is only a convenience, so creating or cloning a rulebook later cannot change what an earlier run meant. |
| Risk Policies | `risk_policy_definitions_v1` + built-ins | List, inspect, clone, save. Sizing maths is the simulator's own. |
| Execution Profiles | `/api/replay/fee-profiles`, `/api/replay/slippage-profiles` | Inspection only (code-defined). |
| Data / Signal | `GET /api/settings/data` | **Read-only.** The product has one opportunity universe (`canonical_setups_v1`); changing a signal parameter would redefine it and require rebuilding setups, features and replay, so there is no control and no write route. |
| System | `/api/system/status` | The existing status sections and `system.js`, included once. |

## Read-only GETs

A GET endpoint reads. It does not create a table or view and does not insert a row; only an explicit
POST creates its store (`tests/dashboard/test_get_endpoints_read_only.py` pins this on a database that has
never saved anything). Concretely: setup definitions, risk policies, prop rulebooks and Research runs are
read through `store_utils.table_exists` and treated as empty when never written; the version-controlled
current setup is listed from code until something saves it (and whichever route saves it first stores the
canonical record).

Remaining legacy GET side effects (documented, not changed here): the Combination Research,
stability, walk-forward and managed-replay read endpoints still call their `init_*` helpers
(`CREATE TABLE IF NOT EXISTS`), and `build_match_query` still creates an empty `setup_features` table
when it is absent (it always exist on an initialised dashboard
database, created once by `get_dashboard_db` / `init_research_db`, so on a real database these are
no-ops).

## URL context contract

New pages may exchange context through query parameters using these canonical keys:

| Key | Value |
| --- | --- |
| `run_id` | Combination Research run identifier |
| `candidate_id` | Candidate identifier within a run |
| `target_r` | Numeric fixed-R target |
| `direction` | Direction mode, such as original or reverse |
| `break_even` | Numeric break-even trigger in R |
| `period` | Named or encoded evaluation period |
| `fee_profile` | Fee-profile identifier |
| `execution_penalty` | Execution-penalty profile identifier |
| `risk_budget` | Numeric risk budget in USD |

`core/context.js` is the canonical parser and serializer. Unknown keys are ignored,
invalid numeric values are omitted, and absent values are not serialized.

## Candidate Workspace

A frozen candidate is addressed by path:
`/research/runs/<run_id>/candidates/<candidate_id>/<tab>`, where `<tab>` is
`summary`, `population`, `stability`, `execution` or `paths`. The bare candidate
path redirects to `summary` and keeps its query string.

The candidate lens is global to the workspace and carried between tabs:

| Key | Value |
| --- | --- |
| `direction` | `reverse`, absent for original |
| `be` | Break-even trigger in R (`0.5`, `0.75`, `1.0`, ...), absent for off. Only triggers strictly below the run target are accepted; anything else is reported and ignored. |

`period`, `risk_budget_usd`, `fee_profile` and `penalty_profile` are shared between
Execution and 30-Day Paths. Paths also stores `paths` (`all`, 250, 100, 50 or a valid custom
count). An old `horizon` query still loads but is removed from the URL and never affects the
fixed 30-calendar-day calculation. `view` remains local to Stability (`rolling` or absent for annual).

Paths also carries `analysis=prop` for the Prop Evaluation mode (absent for Strategy). Prop adds compact,
diff-only account and risk keys (`rulebook`, `balance`, `target`, `max_loss`, `trailing`, `trail_lock`, `dll`,
`min_days`, `risk_policy`, `divisor`, `floor`, `risk_usd`, `compare`) and `run=1` when results should be re-run
on reload. Switching back to Strategy removes them. See [prop_evaluation.md](prop_evaluation.md).

The lens changes outcome evaluation only, never membership. Each tab declares what
its backend supports (`CANDIDATE_TABS` in `app.py`); a tab that cannot apply the
active lens says so and shows which semantics it displays:

| Tab | Direction | Break-even |
| --- | --- | --- |
| Summary | yes | yes |
| Population | yes | no (unmanaged slice) |
| Stability | no | no (stored original, unmanaged audits) |
| Execution | no | no (original, unmanaged outcomes) |
| 30-Day Paths (gross) | yes | yes |
| 30-Day Paths (net) | original only | break-even off only |
| 30-Day Paths (Prop Evaluation) | original only | break-even off only |

Setups open at `/setups/<setup_id>`, an Explorer population at `/explorer?state=...`, and a candidate's Population tab hands its
rule to both.

## Classic retirement

Stage 7 completed the migration. Fixed-R generation now belongs to Explorer, Research New and Setup Detail,
and the Setups navigator owns review filtering and Random. Numeric jump was intentionally
dropped; jump by setup ID, Previous/Next and Random cover the supported navigation model.

The old `templates/index.html` and `static/js/dashboard.js` no longer exist. `/classic`
returns a minimal `410 Gone` retirement page with links to Setups, Simulate and Research.
For the common setup bookmark case, `/classic?setup_id=<id>` redirects to `/setups/<id>`.
Hash-only `#slice=...` bookmarks are retired because fragments never reach the server.

The endpoint audit after `dashboard.js` was deleted:

- Retained: `POST /api/analysis/slice/setups` (bounded Explorer/candidate populations),
  `GET /api/setups/navigation`, `GET /api/setups/random` and `POST /api/analysis/slice/random`
  (Setups navigator), and `POST /api/replay/fixed-r/generate` with `GET .../status` and
  `POST .../cancel` (the explicit generation workflow used by Explorer, Research New and Setup Detail).
- Removed (Classic-only, no remaining caller): the unbounded `GET /api/setups` list, its
  `get_filtered_setups` query, and the `POST /api/replay/fixed-r/run` blocking alias.
