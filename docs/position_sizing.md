# USD Risk Budget & Futures Position Sizing Layer

This document describes the design, semantics, mathematical formulations, and point-in-time invariants of the USD risk-budget and futures position-sizing layer in `src/replay/position_sizing.py` and `src/market_data/instruments.py`.

---

## Architectural Context

Position sizing sits between upstream risk policy and downstream execution/fee accounting:

```text
Account / Risk Policy [future subsystem]
        ↓ produces
  risk_budget_usd
        ↓ consumes
  Position Sizer (src/replay/position_sizing.py)
        ↓ produces
  PositionSizingResult (contracts, planned risk, unused budget, actual risk)
        ↓ consumes
  Execution Replay & Fill
        ↓ consumes
  Fee Model & Slippage [future subsystem]
        ↓ produces
  Net P&L / Net Realized R [future subsystem]
```

### Decoupling Invariants

1. **Decoupled from Nominal Account Size**:
   - Nominal account size (e.g., $50,000, $100,000) is **NOT** part of this layer.
   - Account simulators (prop-firm trailing drawdown, MLL buffer, risk policy) derive `risk_budget_usd` before invoking the position sizer. The prop-evaluation simulator in `src/research/prop_simulator.py` does exactly this, once per trade (see [prop_evaluation.md](prop_evaluation.md)); personal cash-account and payout policies remain future work.
   - The position sizer consumes only `risk_budget_usd` and trade geometry.

2. **Decoupled from Gross R Research**:
   - Existing fixed-R replay (+1R, +1.5R, +2R, +3R), setup generation, and Combination Research remain completely unchanged when this layer is not invoked.
   - Position sizing is purely additive and opt-in.

---

## Point-in-Time Safety Invariant

> [!IMPORTANT]
> **Position sizing must NEVER use future actual-fill information.**
>
> At the moment an order is created (`order_creation_ts = confirm_ts + 1m`), the actual next-bar fill is unknown. Therefore, the discrete contract quantity must be decided strictly before execution using the setup's known sizing reference price.

### Sizing Reference vs Actual Fill

1. **`sizing_reference_price`**:
   The canonical setup's `entry_price`, known at order creation time.

2. **`stop_price`**:
   The canonical setup's `structural_stop_price`.

3. **`actual_fill_price`**:
   The simulated or real execution fill obtained during replay (typically the open of the bar at/after `order_creation_ts`).

---

## Three Core Risk Metrics

The system strictly distinguishes between three risk concepts:

| Metric | Field Name | Description | Formula |
| :--- | :--- | :--- | :--- |
| **1. Requested Budget** | `risk_budget_usd` | Maximum dollar risk budget requested by risk policy or manual input. | Input value |
| **2. Planned Position Risk** | `planned_position_risk_usd` | Discrete-contract risk committed before execution, based on known sizing reference. | $\text{contracts} \times \text{sizing\_risk\_per\_contract\_usd}$ |
| **3. Realized Initial Risk** | `actual_position_risk_usd` | Realized initial risk exposure based on actual replay fill. | $\text{contracts} \times \text{actual\_risk\_per\_contract\_usd}$ |

### Unused Budget & Actual Risk Variance

- **`unused_risk_budget_usd`**:
  $$\text{unused\_risk\_budget\_usd} = \text{risk\_budget\_usd} - \text{planned\_position\_risk\_usd}$$
  Represents budget unallocated due to integer contract indivisibility. Always $\ge 0$.

- **`actual_risk_minus_budget_usd`**:
  $$\text{actual\_risk\_minus\_budget\_usd} = \text{actual\_position\_risk\_usd} - \text{risk\_budget\_usd}$$
  Measures execution slippage / fill gap against the requested budget. Can be positive (fill worse than reference) or negative (fill better than reference). **Actual risk is NEVER clamped to the budget.**

---

## Mathematical Formulations

### 1. Sizing Geometry (Known at Entry)

$$\text{sizing\_risk\_ticks} = \left| \text{to\_ticks}(\text{sizing\_reference\_price}) - \text{to\_ticks}(\text{stop\_price}) \right|$$

$$\text{sizing\_risk\_per\_contract\_usd} = \text{sizing\_risk\_ticks} \times \text{tick\_value\_usd}$$

### 2. Discrete Contract Quantity

$$\text{contracts} = \left\lfloor \frac{\text{risk\_budget\_usd}}{\text{sizing\_risk\_per\_contract\_usd}} \right\rfloor$$

> [!NOTE]
> Futures contracts are discrete whole units. Contract quantity **always rounds DOWN (floor)**.
> If $\text{risk\_budget\_usd} < \text{sizing\_risk\_per\_contract\_usd}$, then:
> - $\text{contracts} = 0$
> - $\text{planned\_position\_risk\_usd} = \$0.00$
> - $\text{unused\_risk\_budget\_usd} = \text{risk\_budget\_usd}$
> - $\text{is\_tradeable} = \text{False}$
>
> We **NEVER** round up to 1 contract.

### 3. Actual Replay Fill Metrics (Post-Execution)

$$\text{actual\_risk\_ticks} = \left| \text{to\_ticks}(\text{actual\_fill\_price}) - \text{to\_ticks}(\text{stop\_price}) \right|$$

$$\text{actual\_risk\_per\_contract\_usd} = \text{actual\_risk\_ticks} \times \text{tick\_value\_usd}$$

$$\text{actual\_position\_risk\_usd} = \text{contracts} \times \text{actual\_risk\_per\_contract\_usd}$$

$$\text{actual\_risk\_minus\_budget\_usd} = \text{actual\_position\_risk\_usd} - \text{risk\_budget\_usd}$$

> [!WARNING]
> Contract quantity is **NEVER** resized after seeing the actual fill. Real execution risk may legitimately exceed the planned budget when market gap or slippage occurs.

---

## Authoritative Instrument Specifications

Centralized in `src/market_data/instruments.py`:

| Instrument | Description | Tick Size | Tick Value (USD) | Point Value (USD) |
| :--- | :--- | :--- | :--- | :--- |
| **ES** | E-mini S&P 500 Futures | 0.25 | $12.50 | $50.00 |
| **NQ** | E-mini Nasdaq-100 Futures | 0.25 | $5.00 | $20.00 |

### Canonical Conversions

```python
to_ticks(price: float, tick_size: float = 0.25) -> int:
    return int(round(price / tick_size))

to_price(ticks: int, tick_size: float = 0.25) -> float:
    return round(ticks * tick_size, 2)
```

---

## Python API Reference

### `size_position`

```python
from src.replay.position_sizing import size_position

result = size_position(
    instrument="NQ",
    risk_budget_usd=300.0,
    sizing_reference_price=21000.00,
    stop_price=20995.00,
    actual_fill_price=21002.50,  # optional
)
```

### `size_position_from_setup`

```python
from src.replay.position_sizing import size_position_from_setup

result = size_position_from_setup(
    setup=setup_row_or_dict,
    risk_budget_usd=300.0,
    actual_fill_price=fill_price,  # optional
)
```

---

## REST API Endpoints

1. **Replay outcome with optional sizing**:
   `GET /api/replay/fixed-r/<setup_id>?target_r=2.0&risk_budget_usd=300.0`
   - If `risk_budget_usd` is provided, response includes `position_sizing: {...}`.
   - If omitted, `position_sizing: null`, maintaining 100% backward compatibility.

2. **Standalone position sizing**:
   `GET /api/replay/position-size?instrument=ES&risk_budget_usd=300&sizing_reference_price=5005&stop_price=5000&actual_fill_price=5006`
   `POST /api/replay/position-size` (JSON body)
