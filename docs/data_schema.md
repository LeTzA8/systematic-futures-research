# Canonical Data Architecture & Schemas

The backtesting repository follows a simple, transparent, inspectable storage model:

```text
Immutable Raw Archives (.dbn.zst)
        ↓
Canonical Market Bars (Parquet: 1s and 1m)
        ↓
Canonical Setups (Parquet: known-at-entry facts only)
        ↓
DuckDB Research & Query Layer (Views over Parquet)
```

---

## 1. Canonical Market Bars (Parquet)

All market bars represent true exchange data. **No simulator-specific mutations or 15:10 CT bar flattening exist in canonical data.**

- **File Layout**:
  - `data/bars/1s/instrument={NQ,ES}/year={YYYY}/bars.parquet`
  - `data/bars/1m/instrument={NQ,ES}/year={YYYY}/bars.parquet`

- **Column Schema**:
  | Field | Type | Description |
  |---|---|---|
  | `ts_event` | Timestamp (UTC) | Left-labeled start of the bar interval |
  | `instrument` | string | Instrument root (`NQ` or `ES`) |
  | `contract` | string | Selected front-month contract code (e.g. `NQM5`, `ESH6`) |
  | `open` | float64 | Tick-exact open price |
  | `high` | float64 | Tick-exact high price |
  | `low` | float64 | Tick-exact low price |
  | `close` | float64 | Tick-exact close price |
  | `volume` | float64 | Summed contract volume across the interval |

---

## 2. Canonical Setup Dataset (Parquet)

The setup dataset holds one row per order the replay layer will simulate, with only values known at or before order creation. Any signal source can feed the engine by writing this table; the bundled example source is `src/signals/example.py`.

- **File Layout**: `data/setups/canonical_setups.parquet`
- **Zero Future Fields**: Excludes MFE, MAE, realized outcome, future path duration, or eventual fills.

- **Column Schema**:
  | Field | Type | Description |
  |---|---|---|
  | `setup_id` | string | Unique deterministic setup identifier (e.g. `SIG-20240102-0001`) |
  | `session_date` | date | Trading session date (`YYYY-MM-DD`) |
  | `side` | string | Setup direction (`buy` for long, `sell` for short) |
  | `instrument` | string | Traded instrument (`NQ` or `ES`) |
  | `instrument_contract` | string | Traded instrument outright contract at time of event |
  | `signal_ts` | timestamp | Timestamp of the 1-minute bar in which the signal condition was first observed (UTC) |
  | `confirm_ts` | timestamp | Timestamp of the 1-minute bar whose completion confirmed it (UTC) |
  | `order_creation_ts` | timestamp | Earliest knowable order placement timestamp (`confirm_ts + 1m`, UTC) |
  | `entry_price` | float64 | Reference entry price, known at order creation |
  | `structural_stop_price` | float64 | Structural stop price, known at order creation |
  | `risk_points` | float64 | $\lvert\text{entry\_price} - \text{structural\_stop\_price}\rvert$ |
  | `entry_ticks` | int32 | Entry price expressed in ticks (0.25 pt) |
  | `structural_stop_ticks` | int32 | Stop price expressed in ticks (0.25 pt) |
  | `risk_ticks` | int32 | Initial risk distance in ticks |
  | `is_roll_date` | boolean | True if the instrument changed front contract on this session |
  | `is_roll_adjacent` | boolean | True if within $\pm 1$ session of a roll date |
  | `signal_version` | string | Identifier of the signal source and version that wrote the row |
  | `dataset_version` | string | Version tag for the dataset output (`v1.0-canonical`) |

---

## 3. DuckDB Research / Query Layer

DuckDB provides high-performance, interactive SQL views over the canonical Parquet files without requiring data duplication.

- **Available Views**:
  - `setups`: Maps directly to `data/setups/canonical_setups.parquet`.
  - `setups_sequenced`: `setups` plus a per-session `setup_sequence` column.
  - `bars_1m`: Maps to `data/bars/1m/**/*.parquet`.
  - `bars_1s`: Maps to `data/bars/1s/**/*.parquet`.

- **Derived Tables** (rebuildable research data, never canonical truth):
  - `fixed_r_results`: stored Fixed-R replay outcomes (one row per setup, target, model version, resolution).
  - `setup_features`: Phase-1 entry-time setup features, one row per canonical `setup_id`
    (`python -m src.cli build-setup-features`).

    | Field | Type | Unit |
    |---|---|---|
    | `setup_id` | VARCHAR (PK) | |
    | `feature_version` | VARCHAR | readers join only the current version |
    | `minutes_since_open` | INTEGER | minutes after 09:30 NY |
    | `return_30m` | DOUBLE | decimal proportion |
    | `range_60m_ticks` | INTEGER | ticks |

    `risk_ticks` is intentionally not duplicated here; it is read from the canonical setups.
  - `setup_features_build`: metadata of the last feature build (version, time, canonical SHA-256, report).
  - `combination_runs`, `combination_predicates`, `combination_results`: combination-search
    output (`python -m src.cli search-combinations`). One row per run (configuration, split,
    baselines, counts, timings), per frozen predicate, and per evaluated candidate (discovery
    metrics for all, confirmation metrics for the selected rules). Search output, never
    canonical truth.

- **Example Queries**:
  ```sql
  -- Inspect distribution of setups across instruments and sides:
  SELECT instrument, side, COUNT(*) AS count, AVG(risk_points) AS avg_risk
  FROM setups
  GROUP BY instrument, side
  ORDER BY count DESC;
  ```

  ```sql
  -- Inspect surrounding market bars around a specific setup:
  SELECT b.ts_event, b.instrument, b.open, b.high, b.low, b.close, b.volume
  FROM bars_1m b
  JOIN setups s ON b.instrument = s.instrument
  WHERE s.setup_id = 'SIG-20240102-0001'
    AND b.ts_event BETWEEN s.signal_ts - INTERVAL 30 MINUTE AND s.order_creation_ts + INTERVAL 120 MINUTE
  ORDER BY b.ts_event;
  ```
