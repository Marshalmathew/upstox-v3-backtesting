# Total Return and Position Sizing

## Total return (dividends)
A price-only series omits dividends. For equities that understates both the strategy's holdings and
the buy-and-hold benchmark, and the error compounds over years. Prefer:
- a published **total-return index** (e.g. a Nifty 50 TRI series from NSE) as the benchmark; or
- `returns_and_sizing.total_return_index(close, dividends)` with split-adjusted closes and cash dividends
  on the same adjusted basis; or
- `scripts/corporate_actions.py`:
  * `CorporateActionLedger`: Parsed cash dividends, bonuses, and stock splits from NSE Bhavcopy / Corporate Actions feeds.
  * `compute_benchmark_tri(price_series, actions, reinvestment_drag=0.0)`: Builds exact daily Total Return Index (TRI) series reinvesting cash dividends on ex-date, supporting optional dividend withholding/tax drag.
  * `EventDrivenEngine`: Realizes cash dividend inflows directly into `portfolio.cash` and `portfolio.cumulative_dividends` on ex-date for currently held equity positions, preserving zero mark-to-market reconciliation gap (`abs(reconciliation_gap_inr) < 1e-6`).

Unverified here: whether Upstox daily candles are adjusted for splits/bonuses and how. Check a few known
events (e.g. a bonus or split date) against NSE data before trusting long equity histories; the corporate-
action jump detector in `audit_causality.py` flags suspects but does not repair them. For ETFs, check
whether the fund distributes or reinvests dividends before comparing price returns.

## Position sizing
Sizing often matters as much as the signal. In order of simplicity:
1. **Equal weight / fixed fraction:** `fixed_fractional_shares(equity, price, fraction, lot=...)`. Always floors
   to whole shares or lots; never round up into margin you do not have.
2. **Volatility targeting:** `vol_target_weight(returns, target_vol=0.10, window=20, max_weight=1.0)` scales
   exposure down when markets are volatile. It uses returns through the current bar only, so it is safe with
   next-bar-open fills. Always cap leverage and include the extra turnover in your cost test.
3. **Kelly-style sizing:** avoid for beginners. Estimated edge and variance are noisy, and full Kelly is
   extremely aggressive. If you use it, use a small fraction and treat it as an upper bound.

For futures and options, size in **lots** (`lots_for_notional`), respect SPAN/exposure margin, and remember that
lot sizes are coarse: one Nifty lot may be a large share of a small account. A strategy that only works
at fractional lots does not exist.

Report sizing as an assumption: "5 equal-weight positions at 95% invested" is part of the result, and
changing it is another trial (log it in the trial registry).
