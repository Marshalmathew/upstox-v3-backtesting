# Glossary (plain English)

**Alpha** - return not explained by simply being exposed to the market. Positive alpha after costs is what you are looking for.
**Backtest** - replaying a rule on past data to see what it would have done. Evidence, never proof.
**Benchmark** - what you could have earned by doing nothing clever (e.g. holding Nifty 50). A strategy that does not beat it adds no value.
**Beta** - how much the strategy moves when the benchmark moves. Beta 1.5 means 50% more swing; high beta is leverage, not skill.
**Buy-and-hold** - buy at the start, never trade. The baseline every strategy must beat.
**CAGR** - compound annual growth rate: the steady yearly return that would give the same end result.
**Corporate action** - split, bonus, demerger, dividend. Unadjusted prices show fake crashes; the audit flags big one-day jumps.
**Deflated Sharpe Ratio (DSR)** - probability that your Sharpe is real after allowing for how many variants you tried. Needs an honest trial count.
**Drawdown** - fall from a previous peak. Max drawdown is the worst such fall; its duration is how long recovery took.
**Embargo / purging** - gaps left between training and test data so overlapping labels cannot leak the answer.
**Friction** - everything trading costs: brokerage, STT, exchange fees, stamp duty, GST, slippage.
**Gross vs net** - before vs after costs. Always judge on net.
**HAC t-stat** - a significance test for IC that allows for overlapping, autocorrelated data. Above about 2 is the usual bar.
**IC (information coefficient) / Rank IC** - correlation between your signal and the next return across stocks. 0.02-0.05 is useful if stable.
**ICIR** - mean IC divided by its volatility: how stable the signal is. Above about 0.3 is good.
**Lookahead bias** - using information that was not available at decision time. The most common way backtests lie. The audit tests for it.
**Lot size** - the minimum contract quantity for futures and options (e.g. 65 Nifty units since Jan 2026; historical lot sizes vary). It changes over time.
**Monotonic quintiles** - sorting stocks by signal into five groups, returns should rise steadily from the worst to the best group.
**N_trials** - how many variants you tried. Every one counts, including the ones you discarded.
**Out-of-sample (OOS)** - data the strategy was never tuned on. Only OOS results are close to honest.
**Overfitting** - a rule that fits the past noise and fails afterwards. Signs: narrow parameter peaks, many tried variants, a perfect-looking curve.
**Point-in-time** - using only what was known on each date, including which stocks were in the index then.
**Rebalance** - periodically resetting holdings to target weights.
**Regime** - a market period with a distinct character (bull, crash, chop). Results confined to one regime are weak evidence.
**Roll** - moving a futures position from the expiring contract to the next one; it has costs and a price gap.
**Sharpe ratio** - excess return divided by volatility, annualised. Needs years of data to be meaningful: one year of Sharpe 1 is mostly noise.
**Slippage** - the gap between the price you assumed and the price you got.
**Sortino / Calmar** - Sharpe that only counts downside swings / CAGR divided by max drawdown.
**STT** - Securities Transaction Tax, charged on NSE trades. Rates differ by instrument and have changed over time.
**Survivorship bias** - testing only stocks that still exist today, which flatters results because failures are missing.
**T+1 fill** - the order fills at the next bar's open after the signal, not at the price you saw.
**Turnover** - how much you trade per year relative to capital. High turnover multiplies costs.
**Walk-forward efficiency (WFE)** - out-of-sample Sharpe divided by in-sample Sharpe. Below about 0.5 suggests overfitting.
