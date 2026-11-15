# Execution Fee Simulation & Net R Accounting Layer

This document describes the design, semantics, mathematical formulations, and point-in-time invariants of the execution fee simulation layer in `src/replay/fees.py`.

---

## Architectural Context

Fee simulation consumes discrete contract quantity from position sizing, execution fill/exit prices from market replay, and a configurable fee profile:

```text
Risk Policy
        ↓ produces
  risk_budget_usd
        ↓ consumes
  Position Sizing (src/replay/position_sizing.py)
        ↓ produces
  contracts (integer floored) & planned_position_risk_usd
        ↓ consumes
  Market Replay (src/replay/fixed_r.py)
        ↓ produces
  Execution Fills (entry fill_price, exit_price, outcome)
        ↓ consumes
  Fee Simulation (src/replay/fees.py)
        ↓ produces
  FeeCalculationResult (gross_pnl_usd, total_fee_usd, net_pnl_usd, gross_r, fee_cost_r, net_r)
        ↓ consumes
  Slippage & Prop Account Simulation [future subsystems]
```

---

## Core Invariants & Locked Design Decisions

1. **Fees Are Modeled Per Side, Per Contract**:
   - Entry and exit are distinct executions.
   - The system does not collapse commissions into an opaque round-turn scalar.

2. **Internal Component Separation**:
   Each side supports granular components:
   - `broker_commission_usd_per_contract_side`
   - `exchange_fee_usd_per_contract_side`
   - `clearing_fee_usd_per_contract_side`
   - `regulatory_fee_usd_per_contract_side`
   - `other_fee_usd_per_contract_side`
   Summed into `total_per_contract_side_usd`.

3. **Net R Anchored Strictly to Planned Position Risk**:
   $$\text{r\_denominator\_usd} = \text{planned\_position\_risk\_usd}$$
   $$\text{gross\_r} = \frac{\text{gross\_pnl\_usd}}{\text{planned\_position\_risk\_usd}}$$
   $$\text{fee\_cost\_r} = \frac{\text{total\_fee\_usd}}{\text{planned\_position\_risk\_usd}}$$
   $$\text{net\_r} = \frac{\text{net\_pnl\_usd}}{\text{planned\_position\_risk\_usd}} = \text{gross\_r} - \text{fee\_cost\_r}$$

   > [!IMPORTANT]
   > We do **NOT** redefine 1R using actual fill risk. Adverse execution fill appears as execution drag rather than disappearing into an inflated R denominator.

4. **Zero-Contract Setups Are Skipped / Untradeable**:
   - Setups that cannot afford 1 contract are **not** $0 trades.
   - They do not enter trade counts, win-rate denominators, or expectancy calculations.
   - Tracked explicitly via `TradeabilitySummary`:
     - `eligible_setups`
     - `tradeable_setups`
     - `untradeable_setups`
     - `tradeability_rate`
   - Generate exactly **$0 fees**.

5. **Fees Attach to Executions, Not Theoretical Setups**:
   - `NO_DATA` / `INVALID_AT_ENTRY`: Order never filled $\to$ **$0 fees**.
   - `WIN` / `LOSS`: Entry and exit fills occurred $\to$ **both sides charged**.
   - `NO_EXIT`: Position entered (`fill_price` known), but session cutoff reached before target or stop $\to$ **entry-side fee charged only**; exit fee is $0.
   - `AMBIGUOUS`: Entry filled; exit occurred within the same unresolved bar $\to$ **both sides charged**.

   > [!WARNING]
   > **NO_EXIT Incomplete Policy for Future Account Simulation**:
   > In the present fixed-R replay engine, `NO_EXIT` indicates that a position was entered at `first_bar.open`, but bars exhausted before hitting target or stop. No synthetic liquidation price is recorded (`exit_price = None`). In current fee simulation, entry-side fees are charged, exit fees are $0, and unrealized P&L remains unresolved.
   > While internally consistent with the current replay engine, **an account simulator or equity curve engine cannot leave an open trade economically unresolved**. Before full prop-account/equity simulation, we will implement an explicit policy, such as:
   > 1. **Mark to Market at Cutoff**: Value the trade at the final bar's close price, charging exit fees.
   > 2. **Forced Liquidation at Cutoff**: Execute a synthetic market order at the final bar's close (or executable bid/ask) with exit fee and adverse slippage charged.

---

## Pre-Configured Fee Profiles (Provisional Configuration Assumptions)

> [!NOTE]
> The schedules below are **provisional configuration examples and research assumptions**, not authoritative or verified real-world broker/prop-firm costs. We will separately research actual fee schedules for specific brokers and prop firms. The underlying `FeeProfile` architecture supports arbitrary schedules and components.

Profiles support instrument-specific schedules (`profile + instrument`):

| Profile Name | Description | ES All-in Fee (per side) | NQ All-in Fee (per side) | Provisional? |
| :--- | :--- | :--- | :--- | :--- |
| **`zero_fee`** | Zero fees (exact gross parity baseline) | $0.00 | $0.00 | No |
| **`retail_standard`** | Provisional retail assumption ($0.50 broker + $1.38 CME + $0.20 clearing + $0.02 NFA) | $2.10 | $2.10 | Yes |
| **`prop_firm_standard`** | Provisional prop-firm assumption ($0.65 broker + $1.38 CME + $0.20 clearing + $0.02 NFA) | $2.25 | $2.25 | Yes |

---

## Exact Formulas

### 1. Fee Totals

$$\text{entry\_fee\_usd} = \text{contracts} \times \text{total\_per\_contract\_side\_usd} \quad (\text{if entry executed})$$

$$\text{exit\_fee\_usd} = \text{contracts} \times \text{total\_per\_contract\_side\_usd} \quad (\text{if exit executed})$$

$$\text{total\_fee\_usd} = \text{entry\_fee\_usd} + \text{exit\_fee\_usd}$$

### 2. Dollar P&L

$$\text{pnl\_ticks} = \begin{cases}
\text{exit\_ticks} - \text{fill\_ticks} & \text{if Long (buy)} \\
\text{fill\_ticks} - \text{exit\_ticks} & \text{if Short (sell)}
\end{cases}$$

$$\text{gross\_pnl\_usd} = \text{contracts} \times \text{pnl\_ticks} \times \text{tick\_value\_usd}$$

$$\text{net\_pnl\_usd} = \text{gross\_pnl\_usd} - \text{total\_fee\_usd}$$

### 3. R Multiples

$$\text{gross\_r} = \frac{\text{gross\_pnl\_usd}}{\text{planned\_position\_risk\_usd}}$$

$$\text{fee\_cost\_r} = \frac{\text{total\_fee\_usd}}{\text{planned\_position\_risk\_usd}}$$

$$\text{net\_r} = \frac{\text{net\_pnl\_usd}}{\text{planned\_position\_risk\_usd}} = \text{gross\_r} - \text{fee\_cost\_r}$$

---

## Python API Usage

```python
from src.replay.fees import (
    calculate_trade_fees,
    get_fee_profile,
    RETAIL_STANDARD_PROFILE,
)
from src.replay.position_sizing import size_position

# 1. Size position
sizing = size_position("NQ", risk_budget_usd=300.0, sizing_reference_price=21000.0, stop_price=20995.0)

# 2. Evaluate fees post-replay
fee_result = calculate_trade_fees(
    instrument="NQ",
    contracts=sizing.contracts,
    planned_position_risk_usd=sizing.planned_position_risk_usd,
    fee_profile=RETAIL_STANDARD_PROFILE,
    side="buy",
    fill_price=21000.0,
    exit_price=21010.0,
    outcome="WIN",
)

print(fee_result.gross_pnl_usd)  # +$600.00
print(fee_result.total_fee_usd)  # $12.60 (3 contracts * 2 sides * $2.10)
print(fee_result.net_pnl_usd)    # +$587.40
print(fee_result.gross_r)        # +2.000R
print(fee_result.fee_cost_r)     # 0.042R
print(fee_result.net_r)          # +1.958R
```
