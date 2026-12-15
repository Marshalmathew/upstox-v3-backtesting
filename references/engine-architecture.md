# Backtest Engine Architecture (GS Quant Patterns Adapted for NSE)

Implemented in `scripts/backtest_engine.py`. Adapts five high-value design
patterns from Goldman Sachs' `gs-quant` backtesting framework to local NSE
equities, futures, and multi-leg options with zero institutional API lock-in.

## 1. Patterns Borrowed from GS Quant

| GS Quant Concept | Local Implementation (`scripts/backtest_engine.py`) | NSE-Specific Purpose |
|---|---|---|
| `Trigger` + `Action` -> `Strategy` | `PeriodicTrigger`, `MarketConditionTrigger`, `RiskTrigger` + `RebalanceTargetWeightsAction`, `MultiLegOptionOrderAction`, `FlattenAllAction` | Keeps rebalance cadence, contract rolls, option leg entries, and drawdown stops modular |
| Clock-gated `DataHandler` | `ClockGatedDataHandler` (daily `date` & intraday `timestamp` in IST, `open` / `close` phases, `timeline_from_signal_only`) | Structurally prevents look-ahead bias (raises `LookaheadAccessError` on premature H/L/C reads or backward clock steps) and isolates the clock from off-grid contract bars |
| `TransactionModel` vs. `CashAccrualModel` | `NSECostCalculator` + `CashAccrualModel` + `NSEMarginModel` | Separates 2026 fees/slippage from pledged liquid-ETF collateral yield (~6% p.a.), daily futures MTM cash sweeps, and SPAN + hedged-spread margins |
| `GenericEngine` vs. `GenericPriceEngine` | `EventDrivenEngine` vs. `ScreeningEngine` | Runs the exact same `Strategy` object through fast fractional screening and strict integer-lot, raw-contract production simulation |
| Unified trade & risk ledger | `TradeLedger` + contract-keyed `PortfolioState` + `reconciliation` | Reconciles `Initial Capital + Gross P&L + Cash Accrual - Statutory Fees - Slippage == Ending Equity` down to `₹0.0000` |

## 2. Two-Phase Bar Simulation Clock

Every trading bar `ts` (daily date or intraday IST bar) runs in two strict phases:

1. **`open` phase (`09:15 IST` daily / bar open intraday):**
   - `get_signal_history()` exposes only timestamps `< ts`.
   - `get_execution_price()`, `get_contract_price()`, and `get_spot_price()` allow `"open"` only; reading `"high"`, `"low"`, or `"close"` raises `LookaheadAccessError`. `get_option_chain()` strips H/L/C/volume/OI.
   - Executes scheduled futures rolls (`roll_exit` on expiring contract, `roll_entry` on next-month contract, rescaling integer lots on lot-size changes).
   - Executes pending `OrderIntent` objects queued at prior bar close in deterministic priority order: exits first, long option wings second (unlocking hedged spread margin), other entries third. Orders sharing an `atomic_group` are pre-validated all-or-nothing for bar availability and total basket margin (including entry friction) before any leg executes.
   - Applies liquidity guards: defers circuit-locked cash-equity fills (`defer_circuit_locked_fills=True`) and enforces causal trailing `ADV_20` caps (`max_adv_participation`).
2. **`close` phase (`15:30 IST` daily / bar close intraday):**
   - Evaluates bar-level `ProtectiveOrder` stops/targets (static SL, TP, and causal trailing stops) with gap-through open fills and a **worst-case tie-breaker** (if both SL and TP fall inside `[low, high]`, SL fills first).
   - Processes expiring option contracts (`square_off` at `expiry_square_off_time` or `hold_to_expiry` settlement at final bar of expiry day).
   - Marks remaining open contracts to close; settles futures variation margin into cash.
   - Accrues collateral yield once per trading day at the session's final bar (excluding short-option credit liability by default).
   - Evaluates all `Strategy.triggers` and queues resulting `OrderIntent` objects for the next bar's `open`.

## 3. Dual-Engine Research Protocol

1. **Rapid Screening (`ScreeningEngine`):** Use for initial signal prototyping, `±20%` parameter plateau sweeps, and walk-forward fold tuning.
2. **Production Validation (`EventDrivenEngine`):** Required before reporting final metrics. Always assert:
   - `abs(result.reconciliation["reconciliation_gap_inr"]) < 1e-6`
   - `audit_signal_fill_alignment(result.ledger).passed`

## 4. Intentionally Omitted from GS Quant

- Remote Marquee session auth (`GsSession`) and cloud Security Master lookups.
- OTC derivative pricing contexts (`HistoricalPricingContext`, Greeks, `HedgeAction`). NSE cash equities, futures, and listed options mark directly to Upstox OHLCV bars.
