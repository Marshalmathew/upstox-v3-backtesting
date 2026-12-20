# NSE Options Backtesting Mechanics (Upstox V2 Expired API & 2026 Costs)

Implemented across `scripts/fetch_candles.py`, `scripts/nse_costs_and_rolls.py`,
`scripts/backtest_engine.py`, `scripts/archive_expired_fo.py`, and
`templates/nse_options_iron_condor.py`.

## 1. Upstox Expired Options API Limits & Quota Hygiene

All expired option endpoints require an **Upstox Plus** subscription (`UDAPI1149`
otherwise) and share standard `50/s`, `500/min`, `2,000/30 min` rate budgets.

- **Rolling Lookback Ceiling (doc ~6m / live up to ~2y):**
  Documented as ~6 months, but empirically check `/v2/expired-instruments/expiries`
  — live depth can reach ~2 years, with occasional empty or dirty older strikes.
  Run `scripts/archive_expired_fo.py` weekly (e.g., Sunday 04:30 IST via cron) to
  accumulate multi-year local Parquet history before contracts age out.
- **Intraday Intervals & `UDAPI1020` Resampling Fallback:**
  `fetch_candles.py` supports `1minute`, `3minute`, `5minute`, `15minute`,
  `30minute`, and `day`. If Upstox returns `UDAPI1020` on `3minute`/`5minute`/
  `15minute`/`30minute`, `fetch_v2_expired_contract()` automatically falls back
  to `1minute` and aggregates via `resample_ist_candles()` anchored to `09:15 IST`.
- **Spot-Anchored ATM-Band Fetching (`fetch_expired_option_chain`):**
  Never bulk-fetch every listed strike in an expiry chain. Always anchor each
  expiry to the underlying's `[min_low, max_high]` over its trading window,
  infer the strike step (`infer_strike_step`), filter to `ATM ± N` strikes
  (`filter_contracts_atm_band`, default `N = 10`), and use `max_contracts_this_run`
  for resumable batching.
- **Upstox V2 Expired Quirks (Off-Grid Timestamps & Paise `tick_size`):**
  - Upstox V2 `5minute` (and other intraday) expired option candles occasionally
    anchor buckets to the contract's first trade minute (e.g., `09:16, 09:21, 09:26`).
    `fetch_v2_expired_contract()` causally shifts off-grid bars forward to the
    next standard NSE `09:15`-anchored bar at or after `ts + N` via
    `align_offgrid_intraday_timestamps()` (e.g., `09:16 -> 09:25` for `5minute`,
    avoiding 1-minute lookahead on `[09:16, 09:21)` close).
  - Upstox V2 expired metadata reports `tick_size` in paise (`5.0` instead of
    `0.05` INR). Both `resolve_contracts.py` and `fetch_candles.py` normalize
    `tick_size > 1.0` by dividing by `100.0` so `OptionMoneynessSlippage`
    applies `₹0.05` ticks rather than `₹5.00`.

## 2. Upstox + NSE Options Cost Schedule (Effective April 1, 2026)

Encoded under `Segment.OPTIONS` in `scripts/nse_costs_and_rolls.py`:

| Charge Component | Post-Apr 1, 2026 (`CURRENT_2026`) | Historical (`PRE_APRIL_2026`) | Base / Side |
|---|---|---|---|
| **Upstox Brokerage** | Flat **₹20** per executed order | Flat ₹20 per order | Both buy & sell orders |
| **STT (Sale of Option)** | **`0.15%`** | `0.10%` | **Sell side only**, on **premium** (`ROUND_HALF_UP`) |
| **STT (Exercised ITM Option)** | **`0.15%`** | `0.125%` | **Buyer only**, on **intrinsic value** at expiry |
| **NSE Exchange Txn** *(transaction charge + IPFT; total unchanged by the 1 Mar 2026 circular)* | **`0.03553%`** | `0.03553%` | Both buy & sell, on **premium** |
| **SEBI Turnover Fee** | `0.0001%` (₹10/Cr) | `0.0001%` | Both buy & sell, on **premium** |
| **Stamp Duty** | `0.003%` (₹300/Cr) | `0.003%` | **Buy side only**, on **premium** |
| **GST** | `18%` | `18%` | Applied to `(Brokerage + Exchange Txn + SEBI)` |

Use `calculate_basket_costs()` to inspect itemized entry/exit costs across
multi-leg structures (straddles, spreads, iron condors).

## 3. Moneyness-Aware Slippage (`OptionMoneynessSlippage`)

A flat `2–3 bps` notional slippage model severely understates real NSE option
spreads on cheap OTM wings. Default option strategies to `OptionMoneynessSlippage`:

```text
slippage_per_unit = max(
    min_ticks * tick_size,          # default 2 * Rs 0.05 = Rs 0.10 floor
    premium * spread_pct(moneyness) # 0.35% ATM, 0.75% near-OTM, 1.50% deep-OTM, 0.50% ITM
)
```

Always stress-test option strategies at `1.0x`, `1.5x`, and `2.0x` slippage via
`run_cost_stress_matrix()`.

## 4. Multi-Leg Accounting & Hedged Margin Rules (`backtest_engine.py`)

- **Contract-Keyed Positions:** `PortfolioState.positions` is keyed strictly by
  `contract` (`instrument_key`), allowing concurrent multi-leg books on the same
  underlying.
- **Cash Flows vs. Futures:**
  - Long options debit full premium upfront (`0` ongoing SPAN margin) and carry positive mark-to-market `holdings_value`.
  - Short options credit premium to cash, carry negative `holdings_value` liability, and are excluded from pledged collateral yield (`CashAccrualModel(exclude_short_option_proceeds=True)`).
- **Hedged Spread Margin Relief (`NSEMarginModel`):**
  Pairs short options with long wings sharing `(symbol, option_type)` where
  `long.expiry >= short.expiry` (longest-dated long wings paired first), so
  vertical, calendar, and diagonal spreads receive configurable hedged SPAN
  reduction (default `hedged_spread_margin_credit=0.65`). Unmatched long-wing
  quantity (`long_qty - already_matched_short_qty`) is tracked per contract so a
  second short leg is never over-credited against an already-paired long leg.
  Inside a multi-leg batch, `EventDrivenEngine` executes exits first, long wings
  second, and short legs third so hedge margin relief applies immediately.
- **Atomic Multi-Leg Execution (`OrderIntent.atomic_group`):**
  Set `atomic_group="<group_id>"` on all legs of a spread, strangle, iron condor,
  or double diagonal. `EventDrivenEngine` pre-validates fill-time bar availability
  (`raw_open > 0` for every leg) and total post-basket margin utilization
  (including estimated entry friction) before executing any leg—eliminating
  partial fills and orphan legs.
- **Intraday Signal Clock (`timeline_from_signal_only=True`) & Expiry Fallbacks:**
  Pass `timeline_from_signal_only=True` to `ClockGatedDataHandler` for intraday
  options strategies so stray off-grid contract bars cannot inject phantom ticks
  into the simulation clock. Inspect `result.stats_counters["expiry_square_off_fallbacks"]`
  (or `result.expiry_square_off_fallbacks`) to verify whether `15:20` expiry exits
  used live quotes or `last_mark_price`.

## 5. Expiry Settlement & Physical-Delivery Guard

Set `Strategy.option_expiry_mode` explicitly:
1. **`"square_off"` (Recommended default):** Closes all expiring legs at
   `expiry_square_off_time` (default `"15:20"` IST) with standard `0.15%` sell
   STT and slippage (zero exercise or auto-square-off penalty risk).
2. **`"hold_to_expiry"` (Cash-settled index options only):**
   - **OTM (`intrinsic == 0`):** Expires worthless at `₹0.00` with `₹0` brokerage, `₹0` STT, and `₹0` slippage (`reason="expiry_otm_worthless"`).
   - **ITM (`intrinsic > 0`):** Uses `calculate_option_exercise()` against expiry closing spot `S` (`reason="expiry_itm_exercise"`): long ITM receives `intrinsic * qty` minus `0.15%` exercise STT; short ITM pays `intrinsic * qty` with `₹0` STT.
- **Stock Option Guard:** If `is_stock_option=True` and `allow_stock_option_expiry_hold=False` (default), `EventDrivenEngine` automatically enforces `"square_off"` to prevent physical delivery assignment.

## 6. Black-76 Greeks & Implied Volatility (`scripts/option_greeks.py`)

Upstox expired option chains provide OHLCV prices and open interest, **not** implied volatility or Greeks. Use `scripts/option_greeks.py` when computing IV or Greeks:
- **`black76_price()` / `black76_greeks()`**: Black-76 option pricing and delta/gamma/vega/theta using forward price `F`.
- **`forward_from_spot()` / `implied_forward_from_parity()`**: Compute `F` from spot + carry or directly from put-call parity (`C - P`) on matched strikes.
- **`implied_vol()` / `implied_vol_frame()`**: Solves for Black-76 IV and returns `NaN` on arbitrage-violating quotes (never clips invalid quotes to `0` or `1`).

## 7. Gatheral Quasi-Explicit SVI Volatility Smile & Skew Greeks (`scripts/option_greeks.py`)

- **Quasi-Explicit SVI Formulation:** Parametrizes total implied variance slice $w(k) = \sigma^2(k) \cdot T$ as:
  $$w(k) = a + b \left( \rho (k - m) + \sqrt{(k - m)^2 + \sigma^2} \right), \quad k = \ln(K / F)$$
  Given $(m, \sigma)$, the remaining parameters $(a, b, \rho)$ are solved explicitly via non-negative linear least squares (`lsq_linear`), avoiding local Nelder-Mead traps and converging in under 50ms.
- **`fit_svi_slice(strikes, ivs, forward, t_years)`**: Fits arbitrage-free SVI parameters with strict bounds ($b \ge 0$, $|\rho| < 1$, $\sigma > 0$, $a + b \sigma \sqrt{1 - \rho^2} \ge 0$). Discards strikes with zero open interest and falls back to flat ATM IV if $T < 10^{-4}$ years (~52 min).
- **Durrleman Butterfly Arbitrage Check (`durrleman_g(k, params)`):**
  $$g(k) = \left( 1 - \frac{k w'(k)}{2 w(k)} \right)^2 - \frac{w'(k)^2}{4} \left( \frac{1}{w(k)} + \frac{1}{4} \right) + \frac{w''(k)}{2} \ge 0$$
  Guarantees non-negative risk-neutral probability density across strikes.
- **Skew-Adjusted Greeks (`black76_smile_greeks(...)`):**
  Accounts for volatility skew slope $\partial \sigma_{\text{SVI}} / \partial F$:
  $$\Delta_{\text{skew}} = \Delta_{\text{BS}} + \mathcal{V}_{\text{BS}} \cdot \frac{\partial \sigma}{\partial F}$$

## 8. Common Options Research Traps

- **Realized-Vol vs. IV Trap:** Predicting next-day realized range ≠ predicting short-vol P&L. A feature can strongly forecast realized range (e.g., `p = 0.0015`) yet show zero short-straddle edge (`p ≥ 0.107`) if option IV already prices it in. Always evaluate volatility signals against the **implied straddle width** (or IV-adjusted return), not raw realized range alone.
- **Zero-Volume Spot Index Trap:** Spot index candles such as `NSE_INDEX|Nifty 50` carry **no volume or delivery data**. Any volume, VWAP, order-flow, or delivery-based signal must use the corresponding **futures** (or synthetic futures) series.

