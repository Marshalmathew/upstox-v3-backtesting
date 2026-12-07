# Real-data runbook (what only you can do, with your Upstox token)

Nothing in this skill has been validated on live Upstox data yet. These steps close that gap, in order.
Each is cheap; send the outputs back for review. Never paste or commit your token.

## 0. Setup
```
pip install -e .            # or: pip install pandas numpy scipy requests pytest
export UPSTOX_ANALYTICS_TOKEN=...   # read-only analytics token is enough for data
PYTHONPATH=scripts python -m pytest tests -q     # should be all green before you touch real data
```

## 1. Verify the data (about 5 minutes)
```
python scripts/verify_real_data.py --from-date 2019-01-01 --symbols RELIANCE INFY TCS \
    --bhavcopy-dir ~/nse_bhavcopy --output-dir reports/verify
```
Bhavcopy is optional but is the only independent check. Download daily NSE cash bhavcopy CSVs
(any of the three layouts) for a few months into one folder; the more history, the more adjustment
steps you can see. Read `reports/verify/verify_report.md`:

| Finding | Meaning | Action |
|---|---|---|
| FAIL fetch | token, key or API problem | fix before anything else |
| FAIL recent closes match | Upstox and NSE disagree on current prices | stop; report |
| INFO ratio changes N times | Upstox appears split/bonus adjusted | check each date against a known event; adjusted history is what you want for signals, but the dividend treatment is unknown, so use total-return logic from `returns_and_sizing.py` |
| INFO closes equal NSE | prices are unadjusted | you must adjust for splits/bonuses yourself before any backtest |
| WARN jumps | unadjusted split/bonus/demerger or a real crash | inspect each date |
| FAIL missing trading days | gaps; or stale holiday calendar | refresh calendar sync; re-fetch |

## 2. Smoke-run the quickstart on real data
```
python templates/quickstart_trend_filter.py --csv reports/verify/RELIANCE_daily.csv --symbol RELIANCE --sma 100
```
Expect a causality audit PASS and a plain-English summary. If the verdict is "Promising", that is
a hypothesis only: it is one symbol and one parameter.

## 3. Calibrate costs against your own contract notes
```
python scripts/calibrate_broker.py --instrument-key "NSE_EQ|INE002A01018" --segment eq_delivery \
    --side BUY --price 2900 --quantity 100
```
Compare against the charges on a real contract note for the same trade (brokerage, STT, exchange,
GST, stamp, SEBI, DP). Report any line that differs by more than a rupee. This is how the
"unverified" constants in `references/verified-constants.md` get promoted.

## 4. Start the archiver now (options history is only about six months)
```
python scripts/archive_expired_fo.py --underlyings 'NSE_INDEX|Nifty 50' --dry-run
python scripts/archive_expired_fo.py --underlyings 'NSE_INDEX|Nifty 50'
```
Run it on a schedule (cron or a container). Every week you wait is options history you permanently
lose. Re-run `--dry-run` first after any change.

## 5. What to send back
`verify_report.md`, the calibrate output with the real contract-note charges, and any WARN/FAIL
detail. Do not send tokens, account numbers, or full contract notes.

## Still unknown until you do this
Whether Upstox adjusts for dividends, how far back each instrument goes, whether intraday history
has gaps, and whether delisted symbols are present (survivorship). The verify report answers the first
three for the symbols you test; survivorship needs a point-in-time constituent list from NSE.
