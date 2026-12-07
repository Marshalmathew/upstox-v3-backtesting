# NSE Cash & Futures Transaction Costs, Slippage & Roll Mechanics

Implemented in `scripts/nse_costs_and_rolls.py` and `scripts/nse_calendar.py`.
For NSE options (`Segment.OPTIONS`, 0.15% sell/exercise STT, moneyness slippage,
and expiry settlement), see `references/options-mechanics.md`.

## 1. Upstox + Indian Statutory Cost Schedule (Effective April 1, 2026)

All backtests default to `CostRegime.CURRENT_2026` to measure forward live
viability (`CostRegime.PRE_APRIL_2026` is supported for historical attribution).
Verify periodically after circulars or Union Budgets via `scripts/calibrate_broker.py`.

| Charge Component | Equity Delivery (NSE) | Equity Intraday (NSE) | Equity & Index Futures (NSE) | Base / Side |
|---|---|---|---|---|
| **Upstox Brokerage** | ₹20 per executed order | `min(₹20, 0.10% of turnover)` per order | `min(₹20, 0.05% of turnover)` per order | Both buy & sell orders |
| **STT** (from Apr 1, 2026) | `0.10%` | `0.025%` | **`0.05%`** *(was `0.02%` Oct 2024–Mar 2026)* | Delivery: Buy + Sell; Intraday & Futures: **Sell only** (`ROUND_HALF_UP` nearest rupee) |
| **NSE Exchange Txn** *(transaction charge + IPFT; total unchanged by the 1 Mar 2026 circular)* | `0.00307%` | `0.00307%` | **`0.00183%`** *(total unchanged on 1 Mar 2026: NSE/FA/73061 only moved ₹10/Cr between transaction charge and IPFT)* | Both buy & sell turnover |
| **SEBI Turnover Fee** | `0.0001%` (₹10/Cr) | `0.0001%` (₹10/Cr) | `0.0001%` (₹10/Cr) | Both buy & sell turnover |
| **Stamp Duty** | `0.015%` (₹1,500/Cr) | `0.003%` (₹300/Cr) | `0.002%` (₹200/Cr) | **Buy side only** |
| **DP Charges** | ₹20 per scrip/day | ₹0 | ₹0 | Sell side only (delivery) |
| **GST** | `18%` | `18%` | `18%` | Applied to `(Brokerage + Exchange Txn + SEBI + DP)` |

### Verified Round-Trip Statutory Benchmarks (₹10,00,000 Notional, 0 bps Slippage)
- **NSE Futures (`Segment.FUTURES`):** **₹612.75** round-trip (**6.13 bps**; ₹500 from sell-side STT).
- **NSE Equity Intraday (`Segment.EQ_INTRADAY`):** **₹402.01** round-trip (**4.02 bps**).
- **NSE Equity Delivery (`Segment.EQ_DELIVERY`):** **₹2,295.61** round-trip (**22.96 bps**).

Flag any strategy whose average gross return per trade is below `2x` total
round-trip statutory cost + slippage as **cost-fragile**.

## 2. Pluggable Slippage & Liquidity Guards

`NSECostCalculator` accepts pluggable `SlippageModel` implementations scaled by
`slippage_multiplier` (leaving statutory taxes untouched during stress tests):

- **`FixedBpsSlippage`:** Baseline fixed bps per side (`2–3 bps` index futures, `5–8 bps` liquid F&O stocks / Nifty 50 cash, `10–15 bps` Midcap / Next 50 cash).
- **`ATRImpactSlippage`:** `max(min_ticks * tick_size, k * ATR_14 * sqrt(order_notional / ADV_20))` with configurable fallback bps.
- **`OptionMoneynessSlippage`:** Tick-floored, moneyness-scaled spread model for options (documented in `references/options-mechanics.md`).
- **`MicrostructuralQueueSlippage` & `ExecutionStyle`:**
  - **U-Shaped Time-of-Day Multiplier $\Phi_{\text{TOD}}(t)$:**
    * `09:15–09:30 IST`: `2.2x` (Open price discovery / gap resolution)
    * `09:30–10:00 IST`: `1.4x` (Morning settling)
    * `10:00–14:45 IST`: `1.0x` (Midday liquid core)
    * `14:45–15:15 IST`: `1.2x` (Pre-close repositioning)
    * `15:15–15:30 IST`: `1.8x` (Expiry settlement / intraday squaring-off rush)
  - **Execution Styles:**
    * `ExecutionStyle.AGGRESSIVE_CROSS`: crosses half-spread immediately, full market impact $\kappa \cdot \text{ATR} \cdot \sqrt{\text{order\_notional}/\text{bar\_notional}}$.
    * `ExecutionStyle.MIDPOINT_PEG`: crosses at midpoint ($0$ spread), $0.5\times$ market impact.
    * `ExecutionStyle.PASSIVE_JOIN`: joins BBO queue ($0$ spread cross), $0.25\times$ adverse selection queue drag.
- **Engine liquidity guards (`backtest_engine.py`):**
  - `defer_circuit_locked_fills=True`: defers cash-equity fills on circuit-locked bars (`O == H == L == C` with `volume <= 0`) to the next unlocked session.
  - `max_adv_participation=0.01`: caps simulated order notional at 1% of strictly causal trailing `ADV_20`.

## 3. Continuous Futures Stitching & Explicit Roll Protocol

Implemented via `stitch_continuous_futures()` and `generate_explicit_roll_legs()`.
Use `NSECalendar.get_roll_date(expiry, days_before_expiry=3)` for exact holiday-aware
NSE trading-day roll math.

### Roll Trigger Rules (`RollRule`)
1. **`RollRule.CALENDAR`:** Roll `T - N` trading days prior to expiry (default `N = 3` for index futures; `N = 4` recommended for physically settled stock futures to avoid escalated expiry margins).
2. **`RollRule.OI_CROSSOVER`:** Strictly causal—observe `next_month_OI(t) > near_month_OI(t)` at close `t`, execute roll at open `t + 1`, with a hard fallback at `T - N`.

### Dual-Series Separation (Mandatory)
1. **Signal Series (`stitched.signal_df`, `anchor="forward"` default):**
   - Fixes segment 0 multiplier at `1.0` and scales subsequent contracts forward by cumulative `old_price / new_price`.
   - Preserves exact percentage returns across rolls **and** guarantees bit-for-bit prefix invariance (unlike backward Panama adjustment, which retroactively rescales past price levels whenever new expiries arrive).
2. **Execution Series (`stitched.execution_df` + `stitched.rolls`):**
   - Retains raw contract prices, `instrument_key`, and historical `lot_size`.
   - On `roll_date` open, `EventDrivenEngine` emits an explicit `roll_exit` on the expiring contract and `roll_entry` on the next-month contract, paying full 2026 statutory charges + slippage and rescaling integer lots when SEBI revises contract `lot_size`.

## 4. Equity Corporate Actions & Split Verification
- Never assume multi-year cash equity histories are completely split-adjusted.
- `audit_causality.py` runs `detect_corporate_action_jumps()` automatically, flagging any single-day close-to-close move `< -35%` or `> +50%` for manual split/bonus/demerger verification.
