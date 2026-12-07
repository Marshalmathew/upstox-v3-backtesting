# Learning Path: from first backtest to an honest verdict

Do these in order with `templates/quickstart_trend_filter.py`. Each takes under an hour. The point is
what you learn about backtesting, not the returns of the strategy.

1. **Run the demo and read the report.** `python templates/quickstart_trend_filter.py --demo`.
   Find: net vs gross CAGR, the benchmark panel, the suggested verdict. *Question:* why is a Sharpe of
   0.7 from one year of data weak evidence? (Hint: the uncertainty line in the summary.)
2. **Use real data.** Export daily OHLCV for one liquid ETF or stock to CSV and run `--csv`. Check the
   price series is split/bonus adjusted first. *Learn:* the benchmark is the hardest part of the test.
3. **Feel the cost.** Change `--sma` from 200 to 10 and compare friction as a share of gross profit.
   *Learn:* faster trading multiplies costs; many "edges" disappear net of STT and slippage.
4. **Feel the overfitting.** Try 10 values of `--sma`. Open `trial_registry.jsonl` and watch `N_trials`
   rise and the Deflated Sharpe fall. *Learn:* the best of ten variants is expected to look good by luck.
5. **Break it on purpose.** In `signal_on()` replace `rolling(...)` with `rolling(..., center=True)` and
   re-run. The lookahead audit should refuse. *Learn:* what leakage looks like and why the audit exists.
6. **Beat the baseline or say you didn't.** Write your own `signal_on()` idea. Report with the template in
   `references/interpreting-results.md`: verdict, five numbers, three caveats, one next step.

Next: `templates/nse_equity_momentum.py` (many stocks, rank IC), then futures and options, which need
the extra care described in `references/nse-costs-and-rolls.md` and `references/options-mechanics.md`.

Rule of thumb throughout: an idea earns trust by surviving attempts to break it, not by looking good.
