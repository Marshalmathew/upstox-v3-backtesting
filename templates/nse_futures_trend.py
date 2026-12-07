"""Strategy Cookbook 2: Liquid NSE Futures Trend-Following with Explicit Rolls.

Demonstrates dual-series futures discipline on NSE index/stock futures:
1. Stage 1 — Stacked monthly expired futures contracts (via Upstox V2 Expired API
   or offline `--demo` multi-month NIFTY futures with basis premium & lot-size
   revision) stitched via `stitch_continuous_futures(..., anchor="forward")`.
2. Stage 2 — Causal trend-following signal (EMA crossover + volatility targeting)
   computed STRICTLY on forward ratio-adjusted continuous prices, verified by
   Phase A prefix-truncation causality audit.
3. Stage 3 — `EventDrivenEngine` executing on RAW contract prices with:
   - Explicit two-leg `roll_exit` / `roll_entry` trades (`T-3` or OI-crossover)
   - Automatic integer lot rescaling across historical NSE lot-size revisions
   - Post-April 2026 futures statutory fees (`0.05%` sell STT, `0.00183%` NSE txn)
   - `CashAccrualModel` modeling ~6.0% p.a. pledged liquid-ETF collateral yield
   - `RiskTrigger` drawdown circuit-breaker (`FlattenAllAction`)
4. Stage 4 — Cost-stress matrix (`0x/1x/1.5x/2x`), rupee reconciliation check,
   and Markdown + HTML tearsheet export.

Usage:
  # Run immediately offline on synthetic 8-month NIFTY futures (with lot-size change):
  python templates/nse_futures_trend.py --demo --output-dir reports/futures_trend

  # Run on Upstox V2 Expired Futures (requires Upstox Plus + UPSTOX_ANALYTICS_TOKEN):
  python templates/nse_futures_trend.py --underlying "NSE_INDEX|Nifty 50" \
      --from-date 2025-11-01 --to-date 2026-05-31 --output-dir reports/futures_trend
"""

from __future__ import annotations

import argparse
import sys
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
    NSEMarginModel,
    PeriodicTrigger,
    RebalanceTargetWeightsAction,
    RiskTrigger,
    ScreeningEngine,
    Strategy,
)
from nse_calendar import NSECalendar
from nse_costs_and_rolls import (
    CostRegime,
    FixedBpsSlippage,
    NSECostCalculator,
    RollRule,
    Segment,
    stitch_continuous_futures,
)
from tearsheet import TearsheetMetadata, export_tearsheet, plain_english_summary
from trial_registry import TrialRegistry
from validation_suite import run_cost_stress_matrix

# ---------------------------------------------------------------------------
# 1. Data Loaders (Upstox V2 Expired Futures or Synthetic 8-Month Demo)
# ---------------------------------------------------------------------------

def build_demo_futures_contracts(seed: int = 19) -> pd.DataFrame:
    """Build 8 consecutive monthly NIFTY futures with realistic basis & lot-size shift."""
    rng = np.random.default_rng(seed)
    cal = NSECalendar(load_cached_syncs=False)

    exp_targets = [
        "2026-01-29", "2026-02-26", "2026-03-26", "2026-04-30",
        "2026-05-28", "2026-06-25", "2026-07-30", "2026-08-27",
    ]
    expiries = [cal.shift_trading_days(e, 0, include_special_sessions=False) for e in exp_targets]

    all_days = cal.trading_days("2025-12-15", expiries[-1])
    n = len(all_days)
    drift = np.concatenate([
        np.full(n // 3, 0.0014),
        np.full(n // 3, -0.0011),
        np.full(n - 2 * (n // 3), 0.0016),
    ])
    spot_ret = drift + rng.normal(0.0, 0.0085, n)
    spot_close = pd.Series(23500.0 * np.exp(np.cumsum(spot_ret)), index=all_days)

    rows = []
    for idx, exp_dt in enumerate(expiries):
        start_dt = max(all_days[0], exp_dt - pd.Timedelta(days=60))
        c_days = [d for d in all_days if start_dt <= d <= exp_dt]
        lot_size = 75 if idx < 4 else 65
        c_key = f"NSE_FO|NIFTY_{exp_dt.strftime('%b%y').upper()}_FUT"

        for d in c_days:
            dte = max(0, (exp_dt - d).days)
            basis = float(spot_close.loc[d]) * 0.07 * (dte / 365.0)
            c_px = float(spot_close.loc[d]) + basis
            o_px = c_px * (1.0 + float(rng.normal(0.0, 0.002)))
            h_px = max(o_px, c_px) * (1.0 + float(rng.uniform(0.002, 0.007)))
            l_px = min(o_px, c_px) * (1.0 - float(rng.uniform(0.002, 0.007)))
            oi = int(1_800_000 * np.exp(-((dte - 12.0) / 16.0) ** 2)) + 150_000
            rows.append(
                {
                    "date": d,
                    "symbol": "NIFTY",
                    "contract": c_key,
                    "expiry": exp_dt,
                    "lot_size": lot_size,
                    "tick_size": 0.05,
                    "open": o_px,
                    "high": h_px,
                    "low": l_px,
                    "close": c_px,
                    "volume": int(rng.integers(90_000, 220_000)),
                    "open_interest": oi,
                }
            )
    return pd.DataFrame(rows).sort_values(["expiry", "date"]).reset_index(drop=True)


def load_upstox_expired_futures(
    underlying_key: str,
    *,
    from_date: str,
    to_date: str,
    data_root: str | Path = "data/raw",
) -> pd.DataFrame:
    """Resolve and pull stacked monthly expired futures contracts via Upstox V2."""
    from fetch_candles import UpstoxCandleFetcher
    from resolve_contracts import UpstoxContractResolver, UpstoxHTTPClient

    client = UpstoxHTTPClient()
    resolver = UpstoxContractResolver(client=client, data_root=data_root)
    fetcher = UpstoxCandleFetcher(client=client, data_root=data_root)
    df = fetcher.fetch_expired_futures_history(
        resolver,
        underlying_key,
        from_date=from_date,
        to_date=to_date,
        interval="day",
    )
    if df.empty:
        raise RuntimeError(f"No expired futures retrieved for '{underlying_key}'.")
    df["symbol"] = underlying_key.split("|")[-1]
    return df


# ---------------------------------------------------------------------------
# 2. Strictly Causal Futures Trend Signal (Computed on Forward-Ratio Series)
# ---------------------------------------------------------------------------

def compute_trend_signal(
    signal_df: pd.DataFrame,
    *,
    fast_span: int = 8,
    slow_span: int = 21,
    vol_window: int = 20,
) -> pd.DataFrame:
    """Causal EMA trend + realized vol estimator on forward ratio-adjusted closes."""
    df = signal_df.sort_values(["symbol", "date"]).copy()
    grp = df.groupby("symbol", sort=False)

    df["ema_fast"] = grp["close"].transform(lambda s: s.ewm(span=fast_span, adjust=False).mean())
    df["ema_slow"] = grp["close"].transform(lambda s: s.ewm(span=slow_span, adjust=False).mean())
    df["trend_dir"] = np.where(df["ema_fast"] > df["ema_slow"], 1.0, -1.0)
    df["ann_vol"] = grp["close"].transform(
        lambda s: s.pct_change().rolling(vol_window, min_periods=10).std(ddof=1) * np.sqrt(252.0)
    )
    return df[["date", "symbol", "ema_fast", "ema_slow", "trend_dir", "ann_vol"]]


# ---------------------------------------------------------------------------
# 3. End-to-End Runner
# ---------------------------------------------------------------------------

def run_strategy(
    contracts_df: pd.DataFrame,
    *,
    symbol: str = "NIFTY",
    roll_rule: RollRule = RollRule.OI_CROSSOVER,
    roll_days_before_expiry: int = 3,
    target_ann_vol: float = 0.14,
    max_leverage: float = 1.5,
    initial_capital: float = 2_500_000.0,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    stitched = stitch_continuous_futures(
        contracts_df,
        roll_rule=roll_rule,
        roll_days_before_expiry=roll_days_before_expiry,
        roll_price_col="open",
        anchor="forward",
    )
    stitched.signal_df["symbol"] = symbol
    stitched.execution_df["symbol"] = symbol

    phase_a_report = run_phase_a_audit(
        stitched.signal_df,
        compute_trend_signal,
        using_current_constituents_only=False,
        raise_on_failure=True,
    )

    sig_table = compute_trend_signal(stitched.signal_df)
    sig_input = pd.merge(stitched.signal_df, sig_table, on=["date", "symbol"], how="left")

    data_handler = ClockGatedDataHandler(
        signal_df=sig_input,
        execution_df=stitched.execution_df,
        contracts_df=contracts_df,
    )

    def vol_targeted_trend_weight(ts: pd.Timestamp, dh: ClockGatedDataHandler, _port) -> dict[str, float]:
        hist = dh.get_signal_history(symbol, lookback_bars=1)
        if hist.empty or pd.isna(hist["ann_vol"].iloc[-1]):
            return {symbol: 0.0}
        direction = float(hist["trend_dir"].iloc[-1])
        ann_vol = max(0.05, float(hist["ann_vol"].iloc[-1]))
        gross_lev = min(max_leverage, target_ann_vol / ann_vol)
        return {symbol: direction * gross_lev}

    strategy = Strategy(
        name=f"{symbol}_Futures_Trend_{roll_rule.value}",
        triggers=[
            PeriodicTrigger(
                cadence=3,
                actions=[RebalanceTargetWeightsAction(vol_targeted_trend_weight, segment=Segment.FUTURES)],
            ),
            RiskTrigger(max_drawdown=-0.12, actions=[FlattenAllAction(reason="dd_risk_stop")]),
        ],
        initial_capital=initial_capital,
        cost_calculator=NSECostCalculator(
            regime=CostRegime.CURRENT_2026,
            slippage_model=FixedBpsSlippage(bps=2.5),
        ),
        cash_accrual_model=CashAccrualModel(annual_rate=0.06, eligible_pledge_fraction=0.80),
        margin_model=NSEMarginModel(futures_margin_pct=0.20, max_margin_utilization=0.85),
        scheduled_rolls={symbol: stitched.rolls},
        rebalance_notional_on_lot_change=True,
    )

    screen_res = ScreeningEngine(flat_one_way_cost_bps=6.5).run(strategy, data_handler)
    prod_res = EventDrivenEngine().run(strategy, data_handler)

    assert abs(prod_res.reconciliation["reconciliation_gap_inr"]) < 1e-6, prod_res.reconciliation
    align_res = audit_signal_fill_alignment(prod_res.ledger)
    assert align_res.passed, align_res.summary

    stress_df, stress_viable = run_cost_stress_matrix(prod_res.equity_curve, prod_res.ledger)
    bench_series = (
        stitched.signal_df.sort_values("date")
        .drop_duplicates("date")
        .set_index("date")["close"]
        .astype(float)
    )
    bench_name = f"{symbol} Buy-and-Hold (Continuous)"
    written_paths = {}
    summary_text = ""
    if output_dir is not None:
        reg = TrialRegistry(Path(output_dir) / "trial_registry.jsonl")
        n_trials = reg.log_trial(
            "nse_futures_trend",
            {
                "symbol": symbol,
                "roll_rule": roll_rule.value,
                "roll_days_before_expiry": roll_days_before_expiry,
                "target_ann_vol": target_ann_vol,
                "max_leverage": max_leverage,
            },
            metrics=prod_res.summary_metrics(),
        )
        meta = TearsheetMetadata(
            strategy_name=strategy.name,
            universe=f"NSE {symbol} Monthly Futures ({len(stitched.rolls)} rolls)",
            rebalance_cadence="Every 3 Trading Days",
            fill_rule="T+1 Open (Integer Lots, SPAN Cap 85%)",
            roll_rule=f"{roll_rule.value} (Fallback T-{roll_days_before_expiry}, Forward Ratio Signal)",
            cost_regime="current_2026",
            survivorship_status="N/A (Expired Futures Contracts via V2 API)",
            n_trials=n_trials,
            n_trials_source=reg.describe("nse_futures_trend"),
            causality_audit_passed=phase_a_report.passed and align_res.passed,
        )
        written_paths = export_tearsheet(
            output_dir,
            "nse_futures_trend",
            prod_res.equity_curve,
            prod_res.ledger,
            prod_res.reconciliation,
            meta,
            benchmark=bench_series,
            benchmark_name=bench_name,
        )
        summary_text = plain_english_summary(
            prod_res.equity_curve,
            prod_res.ledger,
            prod_res.reconciliation,
            meta,
            benchmark=bench_series,
            benchmark_name=bench_name,
        )

    return {
        "stitched": stitched,
        "phase_a_report": phase_a_report,
        "screening_result": screen_res,
        "production_result": prod_res,
        "cost_stress": stress_df,
        "stress_viable": stress_viable,
        "tearsheet_paths": written_paths,
        "summary": summary_text,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NSE Futures Trend-Following Cookbook.")
    p.add_argument("--demo", action="store_true", help="Run offline on synthetic 8-month NIFTY futures")
    p.add_argument("--underlying", default="NSE_INDEX|Nifty 50")
    p.add_argument("--from-date", default="2025-11-01")
    p.add_argument("--to-date", default="2026-05-31")
    p.add_argument("--roll-rule", choices=[r.value for r in RollRule], default=RollRule.OI_CROSSOVER.value)
    p.add_argument("--output-dir", default="reports/futures_trend")
    args = p.parse_args()
    if args.demo:
        print("\n" + "=" * 72)
        print("  SYNTHETIC DEMO DATA - metrics below are NOT evidence of any edge.")
        print("  This run only demonstrates the pipeline wiring and accounting checks.")
        print("=" * 72 + "\n")

    if args.demo:
        cdf = build_demo_futures_contracts()
        sym = "NIFTY"
    else:
        cdf = load_upstox_expired_futures(args.underlying, from_date=args.from_date, to_date=args.to_date)
        sym = args.underlying.split("|")[-1]

    out = run_strategy(
        cdf,
        symbol=sym,
        roll_rule=RollRule(args.roll_rule),
        output_dir=args.output_dir,
    )
    prod = out["production_result"]
    print(out["phase_a_report"].format_summary())
    print("\n=== EventDrivenEngine Summary (Post-Apr 2026 Futures STT 0.05% + Collateral Yield) ===")
    for k, v in prod.summary_metrics().items():
        print(f"  {k:<24}: {v:.4f}" if isinstance(v, float) else f"  {k:<24}: {v}")
    print("\n=== Rupee Reconciliation ===")
    for k, v in prod.reconciliation.items():
        print(f"  {k:<30}: Rs {v:,.4f}")
    print("\n=== Cost Stress Matrix ===")
    print(out["cost_stress"][["scenario", "cagr_pct", "sharpe", "max_drawdown_pct", "total_friction_inr"]].to_string(index=False))
    if out["summary"]:
        print("\n" + out["summary"])
    print("\nTearsheets written:", {k: str(v) for k, v in out["tearsheet_paths"].items()})


if __name__ == "__main__":
    main()
