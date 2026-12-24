# Deterministic Slippage Simulation & Execution Modeling Layer

This document details the architecture, point-in-time semantics, mathematical formulas, and 4-quadrant side-by-side evaluation of the deterministic slippage simulation layer in [`src/replay/slippage.py`](../src/replay/slippage.py).

---

## Architectural Context

The slippage layer sits between point-in-time position sizing and execution fee evaluation:

```text
Risk Policy
        ↓ produces
  risk_budget_usd
        ↓ consumes
  Position Sizing (src/replay/position_sizing.py)
        ↓ produces
  contracts (integer floored) & planned_position_risk_usd [FROZEN]
        ↓ consumes
  Deterministic Slippage & Market Replay (src/replay/slippage.py & src/replay/fixed_r.py)
        ↓
  1. Apply entry_slippage_ticks to market/marketable entry fill
  2. Preserve canonical structural_stop_price as the stop trigger
  3. Recalculate actual risk: |executed_fill - structural_stop|
  4. Recalculate target geometry: target_distance = ceil(target_r * new_risk_ticks)
  5. Replay future path using new target trigger + unchanged structural stop trigger
  6. Apply stop_slippage_ticks or target_slippage_ticks to executed exit fill
        ↓ produces
  Execution Fills (executed fill_price, exit_price, outcome)
        ↓ consumes
  Fee Simulation (src/replay/fees.py)
        ↓ produces
  4-Quadrant Side-by-Side Evaluation:
    1. Ideal Gross (0 slippage, 0 fees)
    2. Fee-Adjusted (0 slippage, with fees)
    3. Slippage-Adjusted (slipped execution, 0 fees)
    4. Net Fee + Slippage (slipped execution, with fees)
```

---

## Core Invariants & Locked Design Decisions

1. **Trigger Prices and Execution Prices Are Strictly Separated**:
   - **Stop Trigger**: Structural stop remains the canonical stop trigger. Stop slippage modifies **only** the executed fill obtained *after* that stop triggers.
     $$\text{stop\_trigger\_price} = \text{structural\_stop\_price} \quad (\text{UNCHANGED})$$
     - Long stop fill: $\text{executed\_stop\_price} = \text{structural\_stop\_price} - (\text{stop\_slippage\_ticks} \times \text{tick\_size})$
     - Short stop fill: $\text{executed\_stop\_price} = \text{structural\_stop\_price} + (\text{stop\_slippage\_ticks} \times \text{tick\_size})$
   - **Target Trigger**: Target trigger geometry and target execution fill are conceptually separate.

2. **Entry Slippage Recalculates Target Geometry**:
   - The fixed-R engine defines risk from actual entry fill $\to$ structural stop, deriving target ticks from that risk.
   - When entry suffers adverse slippage, initial risk expands. To preserve a genuine $+2\text{R}$ trade:
     $$\text{executed\_entry\_ticks} = \text{raw\_entry\_ticks} \pm \text{entry\_slippage\_ticks}$$
     $$\text{new\_risk\_ticks} = |\text{executed\_entry\_ticks} - \text{structural\_stop\_ticks}|$$
     $$\text{target\_distance\_ticks} = \lceil\text{target\_r} \times \text{new\_risk\_ticks}\rceil$$
     $$\text{new\_target\_trigger\_ticks} = \text{executed\_entry\_ticks} \pm \text{target\_distance\_ticks}$$
   - *Consequence*: Entry slippage moves the target trigger further away. Price can miss the expanded target and hit the structural stop instead, causing classification shifts ($\text{WIN} \to \text{LOSS}$ or $\text{WIN} \to \text{AMBIGUOUS}$).

3. **Contract Quantity Remains Strictly Frozen**:
   - Contract quantity ($\text{contracts}$) is determined strictly from the point-in-time sizing reference before execution fill.
   - Slippage causes realized initial risk to differ from planned risk, but **never retroactively resizes the position**.

4. **Net R Anchored Strictly to Planned Position Risk**:
   $$\text{r\_denominator\_usd} = \text{planned\_position\_risk\_usd}$$
   $$\text{net\_r} = \frac{\text{net\_pnl\_usd}}{\text{planned\_position\_risk\_usd}}$$
   Adverse execution appears as execution drag rather than disappearing into an inflated R denominator.

5. **Target Limit Exits Have Zero Adverse Slippage by Default**:
   - Modeled as passive limit orders resting in the queue (`target_slippage_ticks = 0`).

---

## Pre-Configured v1 Deterministic Scenarios

> [!NOTE]
> All non-zero profiles represent **research sensitivity scenarios and assumptions**, not empirically estimated historical slippage from order-book micro-depth. Volume, volatility, and ML models are intentionally deferred.

| Profile Name | Description | Entry Slippage | Stop Slippage | Target Slippage | Sensitivity Scenario? |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`zero`** / **`ideal`** | Ideal baseline execution parity | 0 ticks | 0 ticks | 0 ticks | No |
| **`light`** | Light execution drag (1 tick entry/stop) | 1 tick | 1 tick | 0 ticks | Yes |
| **`moderate`** | Moderate execution drag (2 ticks entry/stop) | 2 ticks | 2 ticks | 0 ticks | Yes |
| **`heavy`** | Heavy execution drag (4 ticks entry/stop) | 4 ticks | 4 ticks | 0 ticks | Yes |
| **`stress`** | Stress sensitivity (8 ticks entry/stop) | 8 ticks | 8 ticks | 0 ticks | Yes |

*Tick values in USD:*
- **ES** ($0.25\text{ pt} = \$12.50/\text{tick}$): 1 tick = $\$12.50$, 2 ticks = $\$25.00$, 4 ticks = $\$50.00$, 8 ticks = $\$100.00$.
- **NQ** ($0.25\text{ pt} = \$5.00/\text{tick}$): 1 tick = $\$5.00$, 2 ticks = $\$10.00$, 4 ticks = $\$20.00$, 8 ticks = $\$40.00$.

---

## 4-Quadrant Side-by-Side Evaluation

Given any trade setup, [`evaluate_trade_side_by_side`](../src/replay/slippage.py#L226-L345) produces four quadrants simultaneously:

| Quadrant | Execution Fills | Fee Schedule | Purpose |
| :--- | :--- | :--- | :--- |
| **1. Ideal Gross** | 0 slippage | Zero fees | Theoretical baseline parity |
| **2. Fee-Adjusted** | 0 slippage | Configured fee profile | Isolate fee drag |
| **3. Slippage-Adjusted** | Slipped entry/exit | Zero fees | Isolate execution/target drag |
| **4. Net Fee + Slippage** | Slipped entry/exit | Configured fee profile | Realistic bottom-line net |

---

## Python API Usage

```python
from src.replay.slippage import (
    evaluate_trade_side_by_side,
    MODERATE_SLIPPAGE_PROFILE,
)
from src.replay.fees import RETAIL_STANDARD_PROFILE
from src.replay.position_sizing import size_position

# 1. Size position from point-in-time reference
sz = size_position("NQ", risk_budget_usd=300.0, sizing_reference_price=20010.0, stop_price=20000.0)

# 2. Evaluate all 4 quadrants side-by-side
sbs = evaluate_trade_side_by_side(
    setup=setup_row,
    bars=bars,
    contracts=sz.contracts,
    planned_position_risk_usd=sz.planned_position_risk_usd,
    fee_profile=RETAIL_STANDARD_PROFILE,
    slippage_profile=MODERATE_SLIPPAGE_PROFILE,
    target_r=2.0,
)

print(sbs.ideal_gross.gross_r)      # e.g. +2.000R
print(sbs.fee_adjusted.net_r)       # e.g. +1.958R
print(sbs.slippage_adjusted.net_r)  # e.g. +2.100R (or LOSS if target missed)
print(sbs.net_fee_slippage.net_r)   # e.g. +2.058R
print(sbs.outcome_changed_by_slippage)  # True / False
```
