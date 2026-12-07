"""Strategy Cookbook 3: Multi-Month NIFTY 5-Min Intraday Iron Condor.

Demonstrates multi-leg NSE options backtesting on 5-minute expired option chains:
1. Stage 1 — Spot-anchored `ATM +/- N` expired option chains (`fetch_expired_option_chain`
   with `UDAPI1020` 1m->5m fallback) or offline `--demo` 6-expiry synthetic NIFTY chain.
2. Stage 2 — Intraday `ClockGatedDataHandler` enforcing causal spot & option-chain
   visibility (blocks H/L/C during bar open) + dynamic ATM strike selection at 09:25 IST.
3. Stage 3 — `EventDrivenEngine` executing 4 simultaneous legs per expiry day:
   - Buy protective OTM wings (`ATM + wing_dist CE`, `ATM - wing_dist PE`) FIRST
     for 65% hedged SPAN margin relief (`NSEMarginModel`)
   - Sell ATM/near-OTM short legs (`ATM + short_dist CE`, `ATM - short_dist PE`)
     with per-leg `ProtectiveOrder` stop-loss (worst-case SL-first tie-breaker)
   - Post-April 2026 options cost model (`0.15%` sell STT, `0.15%` ITM exercise STT,
     `0.03553%` NSE txn, flat Rs 20/order brokerage) + `OptionMoneynessSlippage`
   - Configurable `option_expiry_mode` (`square_off` at 15:20 IST or `hold_to_expiry`)
4. Stage 4 — Causal timestamp audit, `0x/1x/1.5x/2x` slippage stress matrix, exact
   rupee reconciliation check, and Markdown + HTML tearsheet export.

Usage:
  # Run immediately offline on 6 synthetic weekly NIFTY expiries:
  python templates/nse_options_iron_condor.py --demo --output-dir reports/options_ic

  # Run on Upstox V2 Expired Options (~6-month rolling API cap, Upstox Plus required):
  python templates/nse_options_iron_condor.py --from-date 2026-01-01 --to-date 2026-05-31 \
      --expiry-mode square_off --output-dir reports/options_ic
"""

from __future__ import annotations

import argparse
import sys
from datetime import time as dt_time
from pathlib import Path
from typing import Literal

# Make `scripts/` importable when a template is run straight from a checkout
# (no `pip install -e .` required).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import numpy as np
import pandas as pd
from audit_causality import audit_signal_fill_alignment
from backtest_engine import (
    CashAccrualModel,
    ClockGatedDataHandler,
    EventDrivenEngine,
    FlattenAllAction,
    MarketConditionTrigger,
    MultiLegOptionOrderAction,
    NSEMarginModel,
    OrderIntent,
    ProtectiveOrder,
    RiskTrigger,
    Strategy,
)
from nse_calendar import NSECalendar
from nse_costs_and_rolls import (
    CostRegime,
    NSECostCalculator,
    OptionMoneynessSlippage,
    OptionType,
    Segment,
    Side,
)
from tearsheet import TearsheetMetadata, export_tearsheet, plain_english_summary
from trial_registry import TrialRegistry
from validation_suite import run_cost_stress_matrix

# ---------------------------------------------------------------------------
# 1. Data Loaders (Upstox V2 Expired Option Chain or Synthetic 6-Expiry Demo)
# ---------------------------------------------------------------------------

def _approx_option_price(spot: float, strike: float, otype: str, t_rem_frac: float, iv: float = 0.14) -> float:
    """Fast smooth intrinsic + time-value proxy for synthetic intraday demo chains."""
    intrinsic = max(0.0, spot - strike) if otype == "CE" else max(0.0, strike - spot)
    sigma_pts = spot * iv * np.sqrt(max(t_rem_frac, 1e-4) / 252.0)
    otm_dist = abs(spot - strike)
    time_val = 0.42 * sigma_pts * np.exp(-0.5 * (otm_dist / max(sigma_pts, 1.0)) ** 2)
    return float(max(0.50, round((intrinsic + time_val) / 0.05) * 0.05))


def build_demo_intraday_option_data(seed: int = 31) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generate 6 weekly NIFTY expiry sessions (5-min bars) with realistic theta decay & moves."""
    rng = np.random.default_rng(seed)
    cal = NSECalendar(load_cached_syncs=False)

    # NSE weekly Nifty expiries are Tuesdays from Sep 2025; holidays shift to Monday.
    exp_dates = [
        cal.shift_trading_days(d, 0, include_special_sessions=False)
        for d in ("2026-03-17", "2026-03-24", "2026-03-31", "2026-04-07", "2026-04-14", "2026-04-21")
    ]

    spot_rows = []
    opt_rows = []
    cur_spot = 24000.0

    for exp_idx, exp_dt in enumerate(exp_dates):
        bars = pd.date_range(
            f"{exp_dt.strftime('%Y-%m-%d')} 09:15:00",
            f"{exp_dt.strftime('%Y-%m-%d')} 15:25:00",
            freq="5min",
            tz="Asia/Kolkata",
        )
        bar_drift = 0.00018 if exp_idx == 2 else 0.0
        bar_vol = 0.0011 if exp_idx == 2 else 0.0007
        n_b = len(bars)

        spot_path = [cur_spot]
        for _ in range(n_b - 1):
            spot_path.append(spot_path[-1] * np.exp(bar_drift + float(rng.normal(0.0, bar_vol))))
        cur_spot = spot_path[-1]

        atm_center = round(spot_path[0] / 50.0) * 50.0
        strikes = [atm_center + 50.0 * k for k in range(-8, 9)]

        for b_i, (ts, sp) in enumerate(zip(bars, spot_path)):
            sp_h = sp * (1.0 + float(rng.uniform(0.0002, 0.0008)))
            sp_l = sp * (1.0 - float(rng.uniform(0.0002, 0.0008)))
            spot_rows.append(
                {
                    "timestamp": ts,
                    "date": exp_dt,
                    "symbol": "NIFTY",
                    "open": sp,
                    "high": sp_h,
                    "low": sp_l,
                    "close": sp,
                    "volume": 0,
                }
            )
            t_rem = max(0.001, (n_b - 1 - b_i) / max(1, n_b - 1))
            for k in strikes:
                for ot in ("CE", "PE"):
                    px_o = _approx_option_price(sp, k, ot, t_rem)
                    px_h = _approx_option_price(sp_h if ot == "CE" else sp_l, k, ot, t_rem)
                    px_l = _approx_option_price(sp_l if ot == "CE" else sp_h, k, ot, t_rem)
                    px_c = px_o
                    opt_rows.append(
                        {
                            "timestamp": ts,
                            "date": exp_dt,
                            "symbol": "NIFTY",
                            "contract": f"NSE_FO|NIFTY_{exp_dt.strftime('%Y%m%d')}_{int(k)}_{ot}",
                            "expiry": exp_dt,
                            "strike_price": float(k),
                            "option_type": ot,
                            "lot_size": 65,
                            "tick_size": 0.05,
                            "open": px_o,
                            "high": max(px_o, px_h, px_l, px_c),
                            "low": min(px_o, px_h, px_l, px_c),
                            "close": px_c,
                            "volume": int(rng.integers(20_000, 180_000)),
                            "open_interest": int(rng.integers(100_000, 900_000)),
                        }
                    )

    return pd.DataFrame(spot_rows), pd.DataFrame(opt_rows)


def load_upstox_intraday_options(
    underlying_key: str,
    *,
    from_date: str,
    to_date: str,
    interval: Literal["1minute", "3minute", "5minute", "15minute", "30minute"] = "5minute",
    strikes_each_side: int = 10,
    data_root: str | Path = "data/raw",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Pull/cache 5-min underlying spot + spot-anchored ATM +/- N expired option chains."""
    from fetch_candles import UpstoxCandleFetcher
    from resolve_contracts import UpstoxContractResolver, UpstoxHTTPClient

    client = UpstoxHTTPClient()
    resolver = UpstoxContractResolver(client=client, data_root=data_root)
    fetcher = UpstoxCandleFetcher(client=client, data_root=data_root)

    minutes_num = int(interval.replace("minute", ""))
    spot_df = fetcher.fetch_v3_historical(
        underlying_key,
        from_date=from_date,
        to_date=to_date,
        unit="minutes",
        interval=minutes_num,
    )
    spot_df["symbol"] = underlying_key.split("|")[-1]
    spot_df["date"] = spot_df["timestamp"].dt.tz_localize(None).dt.normalize()

    opt_df, summary = fetcher.fetch_expired_option_chain(
        resolver,
        underlying_key,
        from_date=from_date,
        to_date=to_date,
        interval=interval,
        strikes_each_side=strikes_each_side,
    )
    if opt_df.empty:
        raise RuntimeError(f"No expired option candles retrieved ({summary}).")
    opt_df["symbol"] = underlying_key.split("|")[-1]
    return spot_df, opt_df


# ---------------------------------------------------------------------------
# 2. Causal ATM Iron Condor Leg Builder
# ---------------------------------------------------------------------------

def build_iron_condor_entry_fn(
    symbol: str,
    *,
    lots: int = 2,
    short_offset_pts: float = 100.0,
    wing_offset_pts: float = 350.0,
    short_leg_sl_mult: float = 1.60,
    entry_time: dt_time = dt_time(9, 25),
):
    """Build a causal 4-leg Iron Condor generator firing at `entry_time` on expiry day."""

    def generate_ic_legs(
        ts: pd.Timestamp,
        dh: ClockGatedDataHandler,
        portfolio,
    ) -> list[OrderIntent]:
        if ts.time() != entry_time or len(portfolio.positions) > 0:
            return []

        spot = dh.get_spot_price(symbol, "close")
        if spot is None:
            return []

        chain = dh.get_option_chain(symbol)
        if chain.empty:
            return []

        chain = chain.copy()
        chain["expiry_norm"] = pd.to_datetime(chain["expiry"]).dt.tz_localize(None).dt.normalize() if getattr(pd.to_datetime(chain["expiry"]).dt, "tz", None) is not None else pd.to_datetime(chain["expiry"]).dt.normalize()
        today = ts.tz_localize(None).normalize() if ts.tzinfo is not None else ts.normalize()
        valid_exp = chain[chain["expiry_norm"] >= today]
        if valid_exp.empty:
            return []
        nearest_exp = valid_exp["expiry_norm"].min()
        exp_chain = valid_exp[valid_exp["expiry_norm"] == nearest_exp]

        def pick_nearest(otype: str, target_strike: float) -> pd.Series | None:
            sub = exp_chain[exp_chain["option_type"].str.upper() == otype]
            if sub.empty:
                return None
            idx = (sub["strike_price"].astype(float) - target_strike).abs().idxmin()
            return sub.loc[idx]

        short_ce = pick_nearest("CE", spot + short_offset_pts)
        short_pe = pick_nearest("PE", spot - short_offset_pts)
        long_ce = pick_nearest("CE", spot + wing_offset_pts)
        long_pe = pick_nearest("PE", spot - wing_offset_pts)
        if any(x is None for x in (short_ce, short_pe, long_ce, long_pe)):
            return []
        if float(long_ce["strike_price"]) <= float(short_ce["strike_price"]):
            return []
        if float(long_pe["strike_price"]) >= float(short_pe["strike_price"]):
            return []

        lot_sz = int(short_ce["lot_size"])
        qty = lots * lot_sz

        return [
            OrderIntent(
                signal_timestamp=ts,
                symbol=symbol,
                segment=Segment.OPTIONS,
                explicit_side=Side.BUY,
                explicit_quantity=qty,
                explicit_contract=str(long_ce["contract"]),
                explicit_lot_size=lot_sz,
                expiry=nearest_exp,
                strike_price=float(long_ce["strike_price"]),
                option_type=OptionType.CE,
                reason="ic_long_ce_wing",
            ),
            OrderIntent(
                signal_timestamp=ts,
                symbol=symbol,
                segment=Segment.OPTIONS,
                explicit_side=Side.BUY,
                explicit_quantity=qty,
                explicit_contract=str(long_pe["contract"]),
                explicit_lot_size=lot_sz,
                expiry=nearest_exp,
                strike_price=float(long_pe["strike_price"]),
                option_type=OptionType.PE,
                reason="ic_long_pe_wing",
            ),
            OrderIntent(
                signal_timestamp=ts,
                symbol=symbol,
                segment=Segment.OPTIONS,
                explicit_side=Side.SELL,
                explicit_quantity=qty,
                explicit_contract=str(short_ce["contract"]),
                explicit_lot_size=lot_sz,
                expiry=nearest_exp,
                strike_price=float(short_ce["strike_price"]),
                option_type=OptionType.CE,
                protective_order=ProtectiveOrder(
                    contract=str(short_ce["contract"]),
                    stop_loss_price=float(short_ce["close"]) * short_leg_sl_mult,
                    reason_sl="short_ce_stop_loss",
                ),
                reason="ic_short_ce",
            ),
            OrderIntent(
                signal_timestamp=ts,
                symbol=symbol,
                segment=Segment.OPTIONS,
                explicit_side=Side.SELL,
                explicit_quantity=qty,
                explicit_contract=str(short_pe["contract"]),
                explicit_lot_size=lot_sz,
                expiry=nearest_exp,
                strike_price=float(short_pe["strike_price"]),
                option_type=OptionType.PE,
                protective_order=ProtectiveOrder(
                    contract=str(short_pe["contract"]),
                    stop_loss_price=float(short_pe["close"]) * short_leg_sl_mult,
                    reason_sl="short_pe_stop_loss",
                ),
                reason="ic_short_pe",
            ),
        ]

    return generate_ic_legs


# ---------------------------------------------------------------------------
# 3. End-to-End Runner
# ---------------------------------------------------------------------------

def run_strategy(
    spot_df: pd.DataFrame,
    opt_df: pd.DataFrame,
    *,
    symbol: str = "NIFTY",
    lots: int = 2,
    expiry_mode: Literal["square_off", "hold_to_expiry"] = "square_off",
    initial_capital: float = 1_000_000.0,
    output_dir: str | Path | None = None,
) -> dict[str, object]:
    data_handler = ClockGatedDataHandler(
        signal_df=spot_df,
        execution_df=spot_df,
        contracts_df=opt_df,
        spot_df=spot_df,
    )

    ic_legs_fn = build_iron_condor_entry_fn(symbol, lots=lots)
    strategy = Strategy(
        name=f"{symbol}_5m_IronCondor_{expiry_mode}",
        triggers=[
            MarketConditionTrigger(
                predicate=lambda ts, dh, port: ts.time() == dt_time(9, 25) and len(port.positions) == 0,
                actions=[MultiLegOptionOrderAction(ic_legs_fn)],
            ),
            RiskTrigger(max_drawdown=-0.08, actions=[FlattenAllAction(reason="portfolio_dd_stop")]),
        ],
        initial_capital=initial_capital,
        cost_calculator=NSECostCalculator(
            regime=CostRegime.CURRENT_2026,
            slippage_model=OptionMoneynessSlippage(min_ticks=2),
        ),
        cash_accrual_model=CashAccrualModel(
            annual_rate=0.06,
            eligible_pledge_fraction=0.80,
            exclude_short_option_proceeds=True,
        ),
        margin_model=NSEMarginModel(
            option_short_margin_pct=0.20,
            hedged_spread_margin_credit=0.65,
            max_margin_utilization=0.85,
        ),
        option_expiry_mode=expiry_mode,
        expiry_square_off_time="15:20",
    )

    prod_res = EventDrivenEngine().run(strategy, data_handler)

    assert abs(prod_res.reconciliation["reconciliation_gap_inr"]) < 1e-6, prod_res.reconciliation
    align_res = audit_signal_fill_alignment(prod_res.ledger)
    assert align_res.passed, align_res.summary

    daily_eq = (
        prod_res.equity_curve.groupby("date", sort=True)["equity"]
        .last()
        .reset_index()
    )
    stress_df, stress_viable = run_cost_stress_matrix(daily_eq, prod_res.ledger)
    spot_bench = (
        spot_df.sort_values("timestamp")
        .groupby("date", sort=True)["close"]
        .last()
        .astype(float)
    )
    bench_name = f"{symbol} Spot Buy-and-Hold (expiry sessions)"

    written_paths = {}
    summary_text = ""
    if output_dir is not None:
        reg = TrialRegistry(Path(output_dir) / "trial_registry.jsonl")
        n_trials = reg.log_trial(
            "nse_options_iron_condor",
            {
                "symbol": symbol,
                "lots": lots,
                "expiry_mode": expiry_mode,
                "short_offset_pts": 100.0,
                "wing_offset_pts": 350.0,
            },
            metrics=prod_res.summary_metrics(),
        )
        meta = TearsheetMetadata(
            strategy_name=strategy.name,
            universe=f"NSE {symbol} 5m Expired Option Chains (ATM +/- N Band)",
            rebalance_cadence="Intraday 09:25 IST Entry on Expiry Days",
            fill_rule="Next-Bar Open (Worst-Case SL Tie-Breaker)",
            roll_rule=f"Option Expiry Mode: {expiry_mode}",
            cost_regime="current_2026",
            survivorship_status="Upstox V2 Expired Options (~6-month API lookback cap; archive locally for multi-year tests)",
            n_trials=n_trials,
            n_trials_source=reg.describe("nse_options_iron_condor"),
            causality_audit_passed=align_res.passed,
        )
        written_paths = export_tearsheet(
            output_dir,
            "nse_options_iron_condor",
            daily_eq,
            prod_res.ledger,
            prod_res.reconciliation,
            meta,
            benchmark=spot_bench,
            benchmark_name=bench_name,
        )
        summary_text = plain_english_summary(
            daily_eq,
            prod_res.ledger,
            prod_res.reconciliation,
            meta,
            benchmark=spot_bench,
            benchmark_name=bench_name,
        )

    return {
        "production_result": prod_res,
        "daily_equity": daily_eq,
        "cost_stress": stress_df,
        "stress_viable": stress_viable,
        "tearsheet_paths": written_paths,
        "summary": summary_text,
    }


def main() -> None:
    p = argparse.ArgumentParser(description="NSE 5-Min Intraday NIFTY Iron Condor Cookbook.")
    p.add_argument("--demo", action="store_true", help="Run offline on 6 synthetic weekly NIFTY expiries")
    p.add_argument("--underlying", default="NSE_INDEX|Nifty 50")
    p.add_argument("--from-date", default="2026-01-01")
    p.add_argument("--to-date", default="2026-05-31")
    p.add_argument("--lots", type=int, default=2)
    p.add_argument("--expiry-mode", choices=["square_off", "hold_to_expiry"], default="square_off")
    p.add_argument("--output-dir", default="reports/options_ic")
    args = p.parse_args()
    if args.demo:
        print("\n" + "=" * 72)
        print("  SYNTHETIC DEMO DATA - metrics below are NOT evidence of any edge.")
        print("  This run only demonstrates the pipeline wiring and accounting checks.")
        print("=" * 72 + "\n")

    if args.demo:
        spot_df, opt_df = build_demo_intraday_option_data()
        sym = "NIFTY"
    else:
        spot_df, opt_df = load_upstox_intraday_options(
            args.underlying, from_date=args.from_date, to_date=args.to_date
        )
        sym = args.underlying.split("|")[-1]

    out = run_strategy(
        spot_df,
        opt_df,
        symbol=sym,
        lots=args.lots,
        expiry_mode=args.expiry_mode,
        output_dir=args.output_dir,
    )
    prod = out["production_result"]
    print("=== EventDrivenEngine Summary (Post-Apr 2026 Options STT 0.15% + Moneyness Slippage) ===")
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
