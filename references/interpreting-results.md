# Interpreting Backtest Results (Verdicts, Red Flags, Reporting)

A tearsheet is evidence, not a verdict. Read it in the order below and stop at the
first failing gate. Report the verdict, the five numbers that justify it, and the
caveats that could overturn it.

## 1. Read order (stop at the first failure)

1. **Integrity gates — any failure means the numbers are unusable**
   - Phase A causality audit: `[PASS]`. A `[FAIL]` means lookahead; discard all metrics.
   - Rupee reconciliation gap ≈ 0 (`|gap| < ₹1`). Anything else is an accounting bug.
   - Data hygiene clean, corporate-action jumps reviewed.
2. **Disclosures that cap how much the result can be trusted**
   - Survivorship line. "Live constituent list" caps the verdict at *Inconclusive* for any
     multi-year equity-universe test (see §4).
   - `N_trials`: must count every variant, parameter set and feature subset tried, not only
     the one reported. Under-counting makes DSR look better than it is.
3. **Benchmark** — did it beat buying and holding the same universe or index (ideally total return)? If not, stop: it adds no value, whatever its Sharpe.
4. **Cost viability** — gross vs net, friction as % of gross profit, the 1.5x stress Sharpe.
5. **Signal quality** (cross-sectional strategies) — Rank IC, HAC t-stat, ICIR, monotonicity.
6. **Robustness** — walk-forward efficiency, parameter plateau, DSR.
7. **Regimes and shape** — does the result depend on one year or one regime? Is the return
   profile smooth-then-cliff (short volatility, selling tails)?

## 2. Verdict ladder

| Verdict | Requires |
|---|---|
| **Reject** | Any integrity gate failed, **or** net Sharpe < 0.5 at 1.5x slippage ("UNVIABLE"), **or** friction > ~50% of gross profit with weak signal quality |
| **Inconclusive** | Integrity passes, but survivorship-exposed universe, **or** < ~3 years / < ~100 independent trades, **or** `N_trials` not honestly counted, **or** options history limited to the unarchived expired API window (doc ~6m / live up to ~2y) |
| **Promising — needs more evidence** | Passes cost viability; IC t-stat > 2 or monotonic buckets; WFE ≥ 0.5; plateau (not a spike); but only one regime or a short sample |
| **Paper-trade candidate** | All of the above plus DSR probability ≥ ~0.95 at honest `N_trials`, positive in ≥ 2 distinct regimes, survivorship handled with point-in-time constituents, capacity checked. Still only a candidate: paper-trade before real money |

Never output "this strategy works". The strongest honest claim from a backtest is
"survived these tests under these assumptions".

## 3. Thresholds and how to read them

| Metric | Healthy | Suspicious / failing |
|---|---|---|
| Excess CAGR vs benchmark | > 0 with higher Sharpe | negative, or only high beta (up/down capture both > 1) |
| Net Sharpe @ 1.0x | > 0.7 after costs | < 0.5, or gross-to-net drop > 50% |
| Net Sortino @ 1.0x | > 0.8 and >= Net Sharpe | < Sharpe (signals left-tail / negative skew risk) |
| Net Calmar @ 1.0x | > 0.7 | < 0.4 (drawdown too deep for the CAGR) |
| Treynor Ratio (beta > 0.05) | > benchmark excess CAGR | < 0 or below index excess return per unit beta |
| Net Sharpe @ 1.5x slippage | ≥ 0.5 | < 0.5 → `UNVIABLE` |
| Friction ÷ gross profit | < 30% | > 50% — the strategy is mostly paying the market |
| Mean Rank IC (multi-day) | > 0.02 | ≤ 0.01 |
| IC HAC t-stat | > 2.0 | < 1.5 |
| ICIR | > 0.30 | < 0.15 |
| Quintile buckets | Q1 < Q2 < … < Q5 | non-monotonic, or spread dominated by Q5 and Q1 only |
| Walk-forward efficiency | ≥ 0.5 | < 0.5 |
| DSR probability | ≥ 0.95 | < 0.5 (note: meaningless when observed Sharpe ≈ 0) |
| Parameter ±20% | similar Sharpe (plateau) | one narrow peak |

**Sample size.** The standard error of an annualised Sharpe from `Y` years of iid returns
is about `sqrt((1 + 0.5·SR²) / Y)` (Lo 2002). A Sharpe of 1.0 over 3 years has SE ≈ 0.7,
so the 95% interval is roughly −0.4 to 2.4. Say so when the sample is short.

**Cost arithmetic.** Break-even edge per one-way trade ≈ cost in bps. If annualised
turnover is 16x and all-in cost is ~35 bps round trip, friction costs ≈ 16 × 17.5 bps
≈ 2.8% of capital a year before any alpha. High turnover with low IC fails.

## 4. Red flags

- **Too good.** Sharpe > 3 on daily NSE data, a near-zero drawdown, or a win rate > 80% almost
  always means lookahead, survivorship, or a short-volatility profile that hasn't met its tail.
- **Smooth-then-cliff.** Negative skew, high kurtosis, many small wins: re-run with the cost
  stress matrix and a gap-day shock before believing it. This is the default shape of
  option-selling.
- **Gross ≫ net.** If net Sharpe is far below gross, the signal may be real but untradeable
  at this cadence. The fix is slower rebalancing or a liquidity filter, not parameter tuning.
- **One-year or one-regime result.** Check §7 of the tearsheet. If all profit comes from one
  regime, the verdict is at most *Inconclusive*.
- **Spike in the parameter plateau.** Perturb the winner by ±20%; if Sharpe collapses it was fitted.
- **Survivorship.** Today's index members are survivors. For Nifty 500/750 mean reversion the
  bias can exceed the effect being tested, because it flatters buying losers that recovered
  and omits those that were delisted. Without point-in-time constituents, say so in the headline.
- **Option history.** Upstox expired-option data covers about six months. Do not extrapolate a
  six-month option result into a multi-year claim.
- **Tiny trade counts.** Fewer than ~100 independent trades gives intervals too wide to act on.
- **Untested fills.** Daily bars fill at next open. Do not infer an intraday edge from them.
- **Counting trials.** If you tried 40 parameter sets and report one, `N_trials` is 40.

## 5. Reporting template (final answer to the user)

1. **Verdict line:** Reject / Inconclusive / Promising / Paper-trade candidate, one clause why.
2. **Five numbers:** net CAGR and Sharpe (plus Sortino/Calmar), 1.5x-stress Sharpe, friction % of gross, max drawdown,
   and one signal-quality figure (IC t-stat or DSR).
3. **Three caveats that could overturn it** (survivorship, sample length, cost assumptions).
4. **Next step:** one concrete action (e.g. "slow rebalance to 10 days and re-test costs").
5. Link the generated tearsheet files. Do not paste whole tables.

## 6. Worked example (synthetic demo — see `references/examples/demo_equity_momentum_tearsheet.md`)

`nse_equity_momentum.py --demo`: top-5 momentum, 5-day rebalance, 20 synthetic stocks.

| Check | Value | Reading |
|---|---|---|
| Phase A / reconciliation | PASS / gap −0.00 | Numbers usable |
| Survivorship | live list | Would cap any real result at Inconclusive |
| Gross → net Sharpe | 0.67 → 0.00 | Costs erase the edge |
| Benchmark (equal-weight universe) | 12.0% vs 6.3% CAGR, alpha −4.6% | Holding every stock would have done better: no value added |
| Friction ÷ gross profit | 53.6% | Over the 50% line |
| Turnover | 15.9x per year | High for the signal strength |
| 1.5x stress Sharpe | −0.10 | `UNVIABLE` gate trips |
| Rank IC / HAC t / ICIR | 0.027 / 1.47 / 0.12 | IC passes the 0.02 bar, but t < 2 and ICIR < 0.3 |
| Quintiles | non-monotonic (corr 0.70) | Q5 > Q1 by 0.33% per 5 days, middle buckets noisy |
| DSR | 0.501 at 1 trial | Uninformative because observed Sharpe ≈ 0 |

**Verdict: Reject** — a weak, noisy signal traded too often; costs consume more than half of
gross profit and the strategy fails the 1.5x gate.
**Next step:** it is not worth tuning. If the signal is to be pursued, test a 10–20 day
rebalance with a liquidity filter and see whether the IC t-stat clears 2 before returning to costs.
(On real data the same table would also need point-in-time constituents before it
could rise above Inconclusive.)
