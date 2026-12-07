"""Quickstart: your FIRST honest backtest (one NSE stock/ETF, daily, long-only).

Rule: hold the instrument while its close is above its N-day average, otherwise sit in cash.
Signals use today's close; trades fill at the NEXT open, with 2026-aware NSE delivery costs.

    python templates/quickstart_trend_filter.py --demo                       # synthetic data
    python templates/quickstart_trend_filter.py --csv NIFTYBEES.csv --sma 200 # your own data

CSV columns: date, open, high, low, close, volume  (optional: symbol). Daily bars, any length.

Edit ONLY `signal_on()` to try your own idea; everything else (costs, lookahead audit, benchmark,
trial logging, verdict) is handled for you. Read `references/glossary.md` if a term is unfamiliar.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from audit_causality import audit_signal_fill_alignment, run_phase_a_audit
from backtest_engine import (
    CashAccrualModel,
    ClockGatedDataHandler,
    EventDrivenEngine,
    PeriodicTrigger,
    RebalanceTargetWeightsAction,
    Strategy,
)
from nse_calendar import NSECalendar
from nse_costs_and_rolls import CostRegime, NSECostCalculator, Segment
from nse_equity_momentum import build_demo_equity_panel
from tearsheet import TearsheetMetadata, export_tearsheet, plain_english_summary
from trial_registry import TrialRegistry
from validation_suite import compute_equity_metrics


def signal_on(df: pd.DataFrame, sma_days: int) -> pd.DataFrame:
    """YOUR IDEA GOES HERE. Return date, symbol, on (1.0 = hold, 0.0 = cash). Use only past/today data."""
    out = df.sort_values("date").copy()
    sma = out["close"].rolling(sma_days, min_periods=sma_days).mean()
    out["on"] = (out["close"] > sma).astype(float).where(sma.notna(), 0.0)
    return out[["date", "symbol", "on"]]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--demo", action="store_true", help="synthetic data (pipeline check only)")
    p.add_argument("--csv", help="daily OHLCV CSV for one instrument")
    p.add_argument("--symbol", default="MYSTOCK")
    p.add_argument("--sma", type=int, default=100)
    p.add_argument("--capital", type=float, default=1_000_000.0)
    p.add_argument("--output-dir", default="reports/quickstart")
    a = p.parse_args()
    if a.demo == bool(a.csv):
        p.error("choose exactly one of --demo or --csv FILE")

    if a.demo:
        print("\n*** SYNTHETIC DEMO DATA - results below are NOT evidence of any edge. ***\n")
        panel = build_demo_equity_panel(n_symbols=1, start_date="2020-01-01", n_days=900)
        label = "Synthetic single instrument"
    else:
        panel = pd.read_csv(a.csv, parse_dates=["date"])
        panel["symbol"] = panel["symbol"] if "symbol" in panel else a.symbol
        label = f"{panel['symbol'].iloc[0]} (your CSV; check it is split/bonus adjusted)"
    panel = panel[["date", "symbol", "open", "high", "low", "close", "volume"]]

    clean, _ = NSECalendar(load_cached_syncs=False).align_panel_to_calendar(panel)
    signal = lambda d: signal_on(d, a.sma)
    audit = run_phase_a_audit(clean, signal, using_current_constituents_only=False, raise_on_failure=True)
    sym = str(clean["symbol"].iloc[0])
    sig = pd.merge(clean, signal(clean), on=["date", "symbol"])

    def weights(ts, dh, _port):
        h = dh.get_signal_history(lookback_bars=1)
        return {sym: 0.95} if (not h.empty and float(h["on"].iloc[-1]) > 0) else {}

    strategy = Strategy(
        name=f"TrendFilter_SMA{a.sma}",
        triggers=[PeriodicTrigger(cadence=1, actions=[RebalanceTargetWeightsAction(weights, segment=Segment.EQ_DELIVERY)])],
        initial_capital=a.capital,
        cost_calculator=NSECostCalculator(regime=CostRegime.DATED, default_slippage_bps=5.0),
        cash_accrual_model=CashAccrualModel(annual_rate=0.05, eligible_pledge_fraction=0.50),
    )
    res = EventDrivenEngine().run(strategy, ClockGatedDataHandler(signal_df=sig, execution_df=clean))
    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6, "rupee accounting does not reconcile"
    assert audit_signal_fill_alignment(res.ledger).passed

    out = Path(a.output_dir)
    reg = TrialRegistry(out / "trial_registry.jsonl")
    family = f"quickstart_trend_filter|{label}"
    n = reg.log_trial(family, {"sma": a.sma}, metrics={"net_sharpe": compute_equity_metrics(res.equity_curve)["sharpe"]})
    bench = clean[["date", "close"]]  # buy-and-hold of the same instrument (price only: omits dividends)
    meta = TearsheetMetadata(
        strategy_name=strategy.name, universe=label, rebalance_cadence="Daily check", fill_rule="T+1 Open",
        cost_regime="dated", survivorship_status="N/A (single instrument)",
        n_trials=n, n_trials_source=reg.describe(family), causality_audit_passed=audit.passed,
    )
    paths = export_tearsheet(out, "quickstart", res.equity_curve, res.ledger, res.reconciliation, meta,
                             benchmark=bench, benchmark_name=f"buy-and-hold {sym}")
    print(plain_english_summary(res.equity_curve, res.ledger, res.reconciliation, meta,
                                benchmark=bench, benchmark_name=f"buy-and-hold {sym}"))
    print("\nFull report:", paths["md"], "\nTip: change --sma and re-run. Every variant you try is counted against you.")


if __name__ == "__main__":
    main()
