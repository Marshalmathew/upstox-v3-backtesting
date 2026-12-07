"""Strategy Cookbook 1: Cross-Sectional NSE Cash Equity Swing Momentum.

Demonstrates the complete 4-stage `upstox-v3-backtesting` workflow on NSE cash
equities (`EQ_DELIVERY`):
1. Stage 1 — Data ingestion (Upstox V3 daily Parquet cache via `fetch_candles`
   or offline `--demo` synthetic multi-stock panel) + NSE calendar alignment.
2. Stage 2 — Strictly causal cross-sectional risk-adjusted momentum signal
   (20d return / 20d realized volatility) gated by Phase A prefix-truncation
   causality audit (`audit_causality.py`) & Phase B Rank IC / Quintile audit.
3. Stage 3 — Dual-engine execution: `ScreeningEngine` vs. `EventDrivenEngine`
   with post-April 2026 delivery charges (0.10% buy/sell STT, Rs 20 brokerage,
   Rs 20 DP sell charge, 0.00307% NSE txn, 0.015% stamp duty, 18% GST),
   ATR impact slippage, circuit-lock deferral, and causal ADV_20 participation cap.
4. Stage 4 — Phase C 0x/1x/1.5x/2x cost-stress matrix, DSR, NSE regime breakdown,
   exact rupee reconciliation assertion, and Markdown + HTML tearsheet export.

Usage:
  # Run immediately offline with synthetic NSE multi-stock data:
  python templates/nse_equity_momentum.py --demo --output-dir reports/equity_mom

  # Run on cached/live Upstox V3 data (requires UPSTOX_ANALYTICS_TOKEN in env):
  python templates/nse_equity_momentum.py --symbols RELIANCE TCS HDFCBANK ICICIBANK INFY \
      --from-date 2022-01-01 --to-date 2026-06-30 --output-dir reports/equity_mom
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

# Make `scripts/` importable when a template is run straight from a checkout
# (no `pip install -e .` required).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd
from audit_causality import audit_signal_fill_alignment, run_phase_a_audit
from backtest_engine import (
    CashAccrualModel,
    ClockGatedDataHandler,
    EventDrivenEngine,
    FlattenAllAction,
    PeriodicTrigger,
    RebalanceTargetWeightsAction,
    RiskTrigger,
    ScreeningEngine,
    Strategy,
)
from nse_calendar import NSECalendar
from nse_costs_and_rolls import (
    ATRImpactSlippage,
    CostRegime,
    NSECostCalculator,
    Segment,
)
from tearsheet import TearsheetMetadata, export_tearsheet
from trial_registry import TrialRegistry
from validation_suite import (
    attach_forward_returns,
    compute_equity_metrics,
    compute_ic_decay_table,
    compute_quantile_buckets,
    compute_rank_ic,
    run_cost_stress_matrix,
)


def equal_weight_buy_and_hold(panel: pd.DataFrame) -> pd.DataFrame:
    """Benchmark level for the same universe: equal-weight buy-and-hold from the first bar.

    This is the honest hurdle for a stock-selection strategy: could simply holding every stock
    in the universe have done as well? (Use a total-return index series for a real benchmark.)
    """
    closes = panel.pivot(index="date", columns="symbol", values="close").sort_index()
    rel = closes / closes.bfill().iloc[0]
    return pd.DataFrame({"date": rel.index, "close": rel.mean(axis=1).to_numpy()})


# ---------------------------------------------------------------------------
# 1. Data Loaders (Upstox V3 Live/Cached or Synthetic Demo)
# ---------------------------------------------------------------------------

def build_demo_equity_panel(
    n_symbols: int = 20,
    start_date: str = "2023-01-02",
    n_days: int = 360,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a realistic NSE daily cash-equity panel with persistent momentum."""
    rng = np.random.default_rng(seed)
    cal = NSECalendar(load_cached_syncs=False)
    dates = cal.trading_days(start_date, pd.Timestamp(start_date) + pd.Timedelta(days=int(n_days * 1.6)))[:n_days]

    rows = []
    for i in range(n_symbols):
        sym = f"NSE_EQ_{i + 1:02d}"
        base_px = float(rng.uniform(400.0, 3200.0))
        regime_drift = pd.Series(rng.normal(0.0004, 0.004, len(dates))).rolling(20, min_periods=1).mean().to_numpy()
        noise = rng.normal(0.0, 0.014, len(dates))
        log_ret = regime_drift + noise
        close = base_px * np.exp(np.cumsum(log_ret))
        open_px = close * (1.0 + rng.normal(0.0, 0.003, len(dates)))
        high_px = np.maximum(open_px, close) * (1.0 + rng.uniform(0.002, 0.015, len(dates)))
        low_px = np.minimum(open_px, close) * (1.0 - rng.uniform(0.002, 0.015, len(dates)))
        vol = rng.integers(80_000, 500_000, len(dates))
        for dt, o, h, l, c, v in zip(dates, open_px, high_px, low_px, close, vol):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "contract": sym,
                    "open": float(o),
                    "high": float(h),
                    "low": float(l),
                    "close": float(c),
                    "volume": int(v),
                    "open_interest": 0,
                    "lot_size": 1,
                }
            )
    return pd.DataFrame(rows).sort_values(["symbol", "date"]).reset_index(drop=True)


def load_upstox_equity_panel(
    symbols: Sequence[str],
    *,
    from_date: str,
    to_date: str,
    data_root: str | Path = "data/raw",
) -> pd.DataFrame:
    """Resolve active NSE equities and pull/cache daily candles via Upstox V3."""
    from fetch_candles import UpstoxCandleFetcher
    from resolve_contracts import UpstoxContractResolver, UpstoxHTTPClient

    client = UpstoxHTTPClient()
    resolver = UpstoxContractResolver(client=client, data_root=data_root)
    fetcher = UpstoxCandleFetcher(client=client, data_root=data_root)
    master_df = resolver.load_instrument_master("NSE")

    frames: list[pd.DataFrame] = []
    for sym in symbols:
        meta = resolver.resolve_active_equity(sym, master_df=master_df)
        df = fetcher.fetch_v3_historical(
            meta["instrument_key"],
            from_date=from_date,
            to_date=to_date,
            unit="days",
            interval=1,
        )
        if df.empty:
            continue
        df["date"] = df["timestamp"].dt.tz_localize(None).dt.normalize()
        df["symbol"] = meta["trading_symbol"]
        df["contract"] = meta["instrument_key"]
        df["lot_size"] = 1
        frames.append(df)

    if not frames:
        raise RuntimeError("No Upstox equity candles retrieved for requested symbols.")
    return pd.concat(frames, ignore_index=True).sort_values(["symbol", "date"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
# 2. Strictly Causal Signal Pipeline (Must Pass Prefix-Truncation Audit)
# ---------------------------------------------------------------------------

def compute_momentum_signal(
    panel_df: pd.DataFrame,
    *,
    lookback_days: int = 20,
    vol_window: int = 20,
    skip_recent_days: int = 1,
) -> pd.DataFrame:
    """Risk-adjusted cross-sectional momentum signal computed strictly causally.

    - Uses only backward rolling windows per symbol (`pct_change`, `rolling.std`).
    - Cross-sectional rank computed strictly within each `date` slice.
    - Zero `shift(-1)`, zero `bfill()`, zero full-sample normalization.
    """
    df = panel_df.sort_values(["symbol", "date"]).copy()
    grp = df.groupby("symbol", sort=False)

    daily_ret = grp["close"].pct_change(1)
    shifted_close = grp["close"].shift(skip_recent_days) if skip_recent_days > 0 else df["close"]
    base_close = grp["close"].shift(lookback_days + skip_recent_days)
    raw_mom = (shifted_close / base_close) - 1.0

    realized_vol = daily_ret.groupby(df["symbol"]).transform(
        lambda s: s.rolling(vol_window, min_periods=vol_window).std(ddof=1)
    )
    df["risk_adj_mom"] = raw_mom / realized_vol.replace(0.0, np.nan)
    df["cs_rank_pct"] = df.groupby("date")["risk_adj_mom"].rank(pct=True)
    return df[["date", "symbol", "risk_adj_mom", "cs_rank_pct"]]


# ---------------------------------------------------------------------------
# 3. End-to-End Runner
# ---------------------------------------------------------------------------

def run_strategy(
    panel_df: pd.DataFrame,
    *,
    top_n: int = 5,
    rebalance_days: int = 5,
    lookback_days: int = 20,
    initial_capital: float = 1_000_000.0,
    output_dir: str | Path | None = None,
    universe_label: str = "NSE Cash Equities (Survivorship-Exposed Live Master)",
) -> dict[str, object]:
    cal = NSECalendar(load_cached_syncs=False)
    clean_df, cal_audit = cal.align_panel_to_calendar(panel_df)

    # Phase A Hard Gate: Prefix-Truncation Causality + Corporate Action Jumps
    signal_fn = lambda d: compute_momentum_signal(d, lookback_days=lookback_days)
    phase_a_report = run_phase_a_audit(
        clean_df,
        signal_fn,
        using_current_constituents_only=True,
        raise_on_failure=True,
    )

    # Phase B Alpha Diagnostics (Rank IC, IC Decay, Quintile Monotonicity)
    sig_df = signal_fn(clean_df)
    research_panel = pd.merge(clean_df, sig_df, on=["date", "symbol"], how="left")
    research_panel = attach_forward_returns(research_panel, horizons=(1, 3, 5, 10, 20))
    ic_5d = compute_rank_ic(research_panel, signal_col="risk_adj_mom", fwd_return_col="fwd_ret_5d", horizon=5)
    ic_decay = compute_ic_decay_table(research_panel, signal_col="risk_adj_mom", horizons=(1, 3, 5, 10, 20))
    q_rep = compute_quantile_buckets(research_panel, signal_col="risk_adj_mom", fwd_return_col="fwd_ret_5d", n_quantiles=5)

    # Stage 3: Dual Engines (Screening + EventDriven)
    sig_input = pd.merge(clean_df, sig_df, on=["date", "symbol"], how="left")
    data_handler = ClockGatedDataHandler(signal_df=sig_input, execution_df=clean_df)

    def top_n_equal_weights(ts: pd.Timestamp, dh: ClockGatedDataHandler, _port) -> dict[str, float]:
        hist = dh.get_signal_history(lookback_bars=1)
        if hist.empty or "risk_adj_mom" not in hist.columns:
            return {}
        latest = hist.dropna(subset=["risk_adj_mom"]).sort_values("risk_adj_mom", ascending=False)
        winners = latest[latest["risk_adj_mom"] > 0.0].head(top_n)
        if winners.empty:
            return {}
        w = 0.95 / len(winners)
        return {str(sym): w for sym in winners["symbol"]}

    strategy = Strategy(
        name=f"NSE_Cash_Momentum_Top{top_n}_{rebalance_days}D",
        triggers=[
            PeriodicTrigger(
                cadence=rebalance_days,
                actions=[RebalanceTargetWeightsAction(top_n_equal_weights, segment=Segment.EQ_DELIVERY)],
            ),
            RiskTrigger(max_drawdown=-0.15, actions=[FlattenAllAction(reason="dd_circuit_breaker")]),
        ],
        initial_capital=initial_capital,
        cost_calculator=NSECostCalculator(
            regime=CostRegime.CURRENT_2026,
            slippage_model=ATRImpactSlippage(k=0.10, fallback_bps=6.0),
        ),
        cash_accrual_model=CashAccrualModel(annual_rate=0.05, eligible_pledge_fraction=0.50),
        defer_circuit_locked_fills=True,
        max_adv_participation=0.01,
    )

    screen_res = ScreeningEngine(flat_one_way_cost_bps=18.0).run(strategy, data_handler)
    prod_res = EventDrivenEngine().run(strategy, data_handler)

    assert abs(prod_res.reconciliation["reconciliation_gap_inr"]) < 1e-6, prod_res.reconciliation
    align_res = audit_signal_fill_alignment(prod_res.ledger)
    assert align_res.passed, align_res.summary

    stress_df, stress_viable = run_cost_stress_matrix(prod_res.equity_curve, prod_res.ledger)
    written_paths = {}
    if output_dir is not None:
        # Log THIS variant so N_trials (for the Deflated Sharpe) comes from a record, not memory.
        registry = TrialRegistry(Path(output_dir) / "trial_registry.jsonl")
        family = f"nse_equity_momentum|{universe_label}"
        n_trials = registry.log_trial(
            family,
            {"top_n": top_n, "rebalance_days": rebalance_days, "lookback_days": lookback_days},
            metrics={"net_sharpe": compute_equity_metrics(prod_res.equity_curve)["sharpe"]},
        )
        meta = TearsheetMetadata(
            strategy_name=strategy.name,
            universe=universe_label,
            rebalance_cadence=f"Every {rebalance_days} Trading Days",
            fill_rule="T+1 Open (Circuit-Deferred, <=1% ADV_20)",
            roll_rule="N/A (Cash Delivery)",
            cost_regime="current_2026",
            n_trials=n_trials,
            n_trials_source=registry.describe(family),
            causality_audit_passed=phase_a_report.passed and align_res.passed,
        )
        written_paths = export_tearsheet(
            output_dir,
            "nse_equity_momentum",
            prod_res.equity_curve,
            prod_res.ledger,
            prod_res.reconciliation,
            meta,
            rank_ic_report=ic_5d,
            quantile_report=q_rep,
            benchmark=equal_weight_buy_and_hold(clean_df),
            benchmark_name="Equal-weight universe",
        )

    return {
        "calendar_audit": cal_audit,
        "phase_a_report": phase_a_report,
        "rank_ic_5d": ic_5d,
        "ic_decay": ic_decay,
        "quantiles": q_rep,
        "screening_result": screen_res,
        "production_result": prod_res,
        "cost_stress": stress_df,
        "stress_viable": stress_viable,
        "tearsheet_paths": written_paths,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NSE Cross-Sectional Cash Equity Swing Momentum Cookbook.")
    p.add_argument("--demo", action="store_true", help="Run offline on synthetic NSE panel")
    p.add_argument("--symbols", nargs="+", default=["RELIANCE", "TCS", "HDFCBANK", "ICICIBANK", "INFY"])
    p.add_argument("--from-date", default="2023-01-01")
    p.add_argument("--to-date", default="2026-06-30")
    p.add_argument("--top-n", type=int, default=5)
    p.add_argument("--rebalance-days", type=int, default=5)
    p.add_argument("--output-dir", default="reports/equity_momentum")
    args = p.parse_args()
    if args.demo:
        print("\n" + "=" * 72)
        print("  SYNTHETIC DEMO DATA - metrics below are NOT evidence of any edge.")
        print("  This run only demonstrates the pipeline wiring and accounting checks.")
        print("=" * 72 + "\n")

    if args.demo:
        panel = build_demo_equity_panel()
        label = "Synthetic 20-Stock NSE Demo Universe"
    else:
        panel = load_upstox_equity_panel(args.symbols, from_date=args.from_date, to_date=args.to_date)
        label = f"Upstox V3 NSE_EQ ({len(args.symbols)} symbols)"

    out = run_strategy(
        panel,
        top_n=args.top_n,
        rebalance_days=args.rebalance_days,
        output_dir=args.output_dir,
        universe_label=label,
    )
    prod = out["production_result"]
    print(out["phase_a_report"].format_summary())
    print("\n=== EventDrivenEngine Summary (Post-Apr 2026 Delivery Costs) ===")
    for k, v in prod.summary_metrics().items():
        print(f"  {k:<24}: {v:.4f}" if isinstance(v, float) else f"  {k:<24}: {v}")
    print("\n=== 5d Rank IC & Quintiles ===")
    print(f"  Mean Rank IC: {out['rank_ic_5d'].mean_ic:.4f} | ICIR: {out['rank_ic_5d'].icir:.2f} | Monotonic: {out['quantiles'].is_strictly_monotonic}")
    print("\n=== Cost Stress Matrix ===")
    print(out["cost_stress"][["scenario", "cagr_pct", "sharpe", "max_drawdown_pct", "total_friction_inr"]].to_string(index=False))
    print("\nTearsheets written:", {k: str(v) for k, v in out["tearsheet_paths"].items()})


if __name__ == "__main__":
    main()
