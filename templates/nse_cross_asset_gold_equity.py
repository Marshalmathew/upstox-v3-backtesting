"""NSE Cross-Asset Macro Strategy Cookbook: Gold & Equities Co-Movement & Filter.

Demonstrates:
1. Cross-asset synchronization: Aligns commodity ETF (GOLDBEES) with Equity Index ETF (NIFTYBEES).
2. Empirical Co-Movement Audit: Tests whether equities fall harder when gold falls (downside beta).
3. Causal Event-Driven Simulation: Observes day-t close gold signal, executes at day-t+1 open.
4. Post-April 2026 delivery charges (0.1% STT on sell) + collateral yield on idle cash.
5. Benchmark comparison against buy-and-hold NIFTYBEES and TrialRegistry variant tracking.

Usage:
    python templates/nse_cross_asset_gold_equity.py --demo
    python templates/nse_cross_asset_gold_equity.py --live --from-date 2021-01-01 --capital 100000
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
import pandas as pd
from audit_causality import audit_signal_fill_alignment
from backtest_engine import (
    CashAccrualModel,
    ClockGatedDataHandler,
    EventDrivenEngine,
    PeriodicTrigger,
    RebalanceTargetWeightsAction,
    Strategy,
)
from dotenv import load_dotenv
from fetch_candles import UpstoxCandleFetcher
from nse_costs_and_rolls import CostRegime, NSECostCalculator, Segment
from resolve_contracts import UpstoxHTTPClient, load_upstox_token
from tearsheet import TearsheetMetadata, export_tearsheet, plain_english_summary
from trial_registry import TrialRegistry
from validation_suite import compute_equity_metrics


def build_synthetic_cross_asset_panel(
    start_date: str = "2021-01-01",
    n_days: int = 1200,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate synthetic daily candles for GOLDBEES and NIFTYBEES for offline testing."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start_date, periods=n_days, freq="B")

    # Mild positive correlation with independent shocks
    cov = [[0.00010, 0.00002], [0.00002, 0.00020]]
    returns = rng.multivariate_normal([0.0003, 0.0004], cov, size=n_days)

    gold_p = 40.0 * np.cumprod(1.0 + returns[:, 0])
    nifty_p = 150.0 * np.cumprod(1.0 + returns[:, 1])

    gold_rows, nifty_rows = [], []
    for dt, gp, np_px in zip(dates, gold_p, nifty_p):
        gold_rows.append({
            "timestamp": dt,
            "open": gp * (1.0 - rng.uniform(0, 0.003)),
            "high": gp * (1.0 + rng.uniform(0.001, 0.008)),
            "low": gp * (1.0 - rng.uniform(0.001, 0.008)),
            "close": gp,
            "volume": rng.integers(100_000, 500_000),
        })
        nifty_rows.append({
            "timestamp": dt,
            "open": np_px * (1.0 - rng.uniform(0, 0.003)),
            "high": np_px * (1.0 + rng.uniform(0.001, 0.008)),
            "low": np_px * (1.0 - rng.uniform(0.001, 0.008)),
            "close": np_px,
            "volume": rng.integers(200_000, 1_000_000),
        })

    return pd.DataFrame(gold_rows), pd.DataFrame(nifty_rows)


def run_empirical_comovement(gold_df: pd.DataFrame, nifty_df: pd.DataFrame) -> dict[str, float]:
    """Computes correlation, downside beta, and conditional probability."""
    g = gold_df[["timestamp", "close"]].rename(columns={"close": "gold_close"})
    n = nifty_df[["timestamp", "close"]].rename(columns={"close": "nifty_close"})
    merged = pd.merge(g, n, on="timestamp").sort_values("timestamp").reset_index(drop=True)

    merged["gold_ret"] = merged["gold_close"].pct_change()
    merged["nifty_ret"] = merged["nifty_close"].pct_change()
    df = merged.dropna().copy()

    corr = float(df["gold_ret"].corr(df["nifty_ret"]))
    overall_beta = float(df["nifty_ret"].cov(df["gold_ret"]) / df["gold_ret"].var())

    gold_down = df[df["gold_ret"] < 0].copy()
    down_pct = float((gold_down["nifty_ret"] < 0).mean() * 100.0)
    cov_d = float(np.cov(gold_down["nifty_ret"], gold_down["gold_ret"])[0, 1])
    var_d = float(np.var(gold_down["gold_ret"], ddof=1))
    beta_down = float(cov_d / var_d) if var_d > 0 else 0.0

    print("\n" + "=" * 65)
    print("  EMPIRICAL CONTEMPORANEOUS CO-MOVEMENT AUDIT")
    print("=" * 65)
    print(f"Total Trading Days               : {len(df)}")
    print(f"Gold vs Nifty Correlation        : {corr:+.4f}")
    print(f"Overall Beta w.r.t Gold          : {overall_beta:+.4f}")
    print(f"Days Gold Fell                   : {len(gold_down)} ({len(gold_down)/len(df)*100:.1f}%)")
    print(f"Average Nifty Return (Gold Down) : {gold_down['nifty_ret'].mean()*100:+.2f}%")
    print(f"Downside Beta (Beta_down)        : {beta_down:+.4f}")
    print(f"Probability Nifty Also Falls     : {down_pct:.1f}%")
    print("=" * 65 + "\n")

    return {
        "corr": corr,
        "overall_beta": overall_beta,
        "beta_down": beta_down,
        "down_pct": down_pct,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Cross-Asset Gold & Equities Strategy")
    parser.add_argument("--demo", action="store_true", help="Run on synthetic demo data (no Upstox API token needed)")
    parser.add_argument("--live", action="store_true", help="Run on live/cached Upstox data")
    parser.add_argument("--from-date", default="2021-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--to-date", default=date.today().isoformat(), help="End date (YYYY-MM-DD)")
    parser.add_argument("--capital", type=float, default=100_000.0, help="Initial capital in INR")
    parser.add_argument("--output-dir", default="reports/gold_equity_strategy", help="Output directory")
    args = parser.parse_args()

    if not (args.demo or args.live):
        parser.error("Specify either --demo or --live")

    if args.demo:
        print("\n" + "=" * 65)
        print("  SYNTHETIC DEMO DATA - metrics below are NOT evidence of any edge.")
        print("  This run only demonstrates the cross-asset pipeline wiring.")
        print("=" * 65 + "\n")
        gold_df, nifty_df = build_synthetic_cross_asset_panel(start_date=args.from_date)
        universe_label = "Synthetic Cross-Asset Panel (Demo)"
    else:
        load_dotenv()
        token = load_upstox_token()
        client = UpstoxHTTPClient(token=token)
        fetcher = UpstoxCandleFetcher(client=client, data_root="data/raw")
        print(f"Fetching live historical candles for GOLDBEES & NIFTYBEES from {args.from_date}...")
        gold_df = fetcher.fetch_v3_historical(
            "NSE_EQ|INF204KB17I5", unit="days", interval=1, from_date=args.from_date, to_date=args.to_date
        )
        nifty_df = fetcher.fetch_v3_historical(
            "NSE_EQ|INF204KB14I2", unit="days", interval=1, from_date=args.from_date, to_date=args.to_date
        )
        universe_label = "NSE GOLDBEES + NIFTYBEES"

    # 1. Run Empirical Co-movement Audit
    run_empirical_comovement(gold_df, nifty_df)

    # 2. Causal Data Preparation
    g = gold_df[["timestamp", "close"]].rename(columns={"close": "gold_close"})
    n = nifty_df[["timestamp", "open", "high", "low", "close", "volume"]].copy()

    g["gold_ret"] = g["gold_close"].pct_change()
    g["gold_signal"] = np.where(g["gold_ret"] < 0, -1.0, 1.0)

    merged = pd.merge(n, g[["timestamp", "gold_signal"]], on="timestamp").sort_values("timestamp").reset_index(drop=True)
    merged = merged.dropna().reset_index(drop=True)

    ts_series = pd.to_datetime(merged["timestamp"])
    merged["date"] = pd.to_datetime(ts_series.dt.date)
    merged["symbol"] = "NIFTYBEES"
    merged["contract"] = "NIFTYBEES"

    clean = merged[["date", "symbol", "open", "high", "low", "close", "volume"]].copy()
    sig = merged[["date", "symbol", "open", "high", "low", "close", "volume", "gold_signal"]].copy()

    sym = "NIFTYBEES"

    def weight_fn(ts: pd.Timestamp, dh: ClockGatedDataHandler, _port: object) -> dict[str, float]:
        h = dh.get_signal_history(lookback_bars=1)
        if not h.empty and "gold_signal" in h:
            sig_val = float(h["gold_signal"].iloc[-1])
            return {sym: 0.95} if sig_val > 0 else {}
        return {}

    strategy = Strategy(
        name="Gold_Down_Equities_Filter",
        triggers=[
            PeriodicTrigger(
                cadence=1,
                actions=[RebalanceTargetWeightsAction(weight_fn, segment=Segment.EQ_DELIVERY)],
            )
        ],
        initial_capital=args.capital,
        cost_calculator=NSECostCalculator(regime=CostRegime.CURRENT_2026, default_slippage_bps=5.0),
        cash_accrual_model=CashAccrualModel(annual_rate=0.06, eligible_pledge_fraction=1.0),
    )

    dh = ClockGatedDataHandler(signal_df=sig, execution_df=clean, date_col="date")
    engine = EventDrivenEngine()
    res = engine.run(strategy, dh)

    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6, "Rupee reconciliation failed"
    align_audit = audit_signal_fill_alignment(res.ledger)
    assert align_audit.passed, "Signal-to-fill alignment audit failed"

    bench = clean[["date", "close"]].copy()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    registry = TrialRegistry(out_dir / "trial_registry.jsonl")
    family = "gold_equity_cross_asset"
    metrics = compute_equity_metrics(res.equity_curve)
    n_trials = registry.log_trial(
        family,
        {"rule": "gold_1d_down_go_cash", "capital": args.capital, "demo": args.demo},
        metrics={"net_sharpe": metrics["sharpe"]},
    )

    meta = TearsheetMetadata(
        strategy_name=strategy.name,
        universe=universe_label,
        rebalance_cadence="Daily (next open)",
        fill_rule="T+1 Open",
        cost_regime="current_2026",
        survivorship_status="N/A (single ETF pair)",
        n_trials=n_trials,
        n_trials_source=registry.describe(family),
        causality_audit_passed=True,
    )

    paths = export_tearsheet(
        out_dir,
        "cross_asset_gold_equity",
        res.equity_curve,
        res.ledger,
        res.reconciliation,
        meta,
        benchmark=bench,
        benchmark_name="NIFTYBEES Buy-and-Hold",
    )

    print("\n" + "=" * 65)
    print("  CAUSAL TRADABLE STRATEGY RESULTS (NIFTYBEES Long/Flat)")
    print("=" * 65)
    print(f"Initial Capital             : Rs {args.capital:,.2f}")
    print(f"Ending Portfolio Equity     : Rs {res.reconciliation['ending_equity_inr']:,.2f}")
    print(f"Strategy CAGR               : {metrics['cagr_pct']:.2f}%")
    print(f"Strategy Sharpe Ratio       : {metrics['sharpe']:.3f}")
    print(f"Strategy Max Drawdown       : {metrics['max_drawdown_pct']:.2f}%")
    print(f"Total Trades Executed       : {len(res.ledger)}")
    print(f"Total Friction (Taxes+Slip) : Rs {res.reconciliation['total_friction_inr']:,.2f}")
    print(f"Reconciliation Gap          : Rs {res.reconciliation['reconciliation_gap_inr']:.6f}")
    print("=" * 65 + "\n")

    summary_str = plain_english_summary(
        res.equity_curve,
        res.ledger,
        res.reconciliation,
        meta,
        benchmark=bench,
        benchmark_name="NIFTYBEES Buy-and-Hold",
    )
    print("VERDICT:\n" + summary_str)
    print(f"\nTearsheet exported to: {paths['md']}")


if __name__ == "__main__":
    main()
