"""Golden tests: engine results vs. independent hand calculations.

These tests deliberately do NOT call NSECostCalculator to compute expected values.
Each expected number is derived from the published rates written out below, so a bug
in the calculator or the engine's accounting cannot cancel itself out.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import numpy as np
import pandas as pd
import pytest
from backtest_engine import (
    CashAccrualModel,
    ClockGatedDataHandler,
    EventDrivenEngine,
    MarketConditionTrigger,
    MultiLegOptionOrderAction,
    NSEMarginModel,
    OrderIntent,
    ProtectiveOrder,
    ScreeningEngine,
    Strategy,
)
from nse_costs_and_rolls import CostRegime, NSECostCalculator, Segment, Side


def _rupee(x: float) -> float:
    return float(Decimal(f"{x:.8f}").quantize(Decimal(1), rounding=ROUND_HALF_UP))


# Hand-written reference rates (CURRENT_2026 unless stated)
def ref_delivery(side: str, notional: float) -> float:
    brokerage, exch, sebi = 20.0, notional * 0.0000307, notional * 0.000001
    dp = 20.0 if side == "SELL" else 0.0
    stt = _rupee(notional * 0.001)
    stamp = notional * 0.00015 if side == "BUY" else 0.0
    gst = 0.18 * (brokerage + exch + sebi + dp)
    return brokerage + exch + sebi + dp + stt + stamp + gst


def ref_futures(side: str, notional: float, *, stt_sell: float, exch_rate: float, gst_rate: float = 0.18) -> float:
    brokerage = min(20.0, notional * 0.0005)
    exch, sebi = notional * exch_rate, notional * 0.000001
    stt = _rupee(notional * stt_sell) if side == "SELL" else 0.0
    stamp = notional * 0.00002 if side == "BUY" else 0.0
    gst = gst_rate * (brokerage + exch + sebi)
    return brokerage + exch + sebi + stt + stamp + gst


def ref_option_sell(premium_notional: float) -> float:
    brokerage = 20.0
    exch, sebi = premium_notional * 0.0003553, premium_notional * 0.000001
    stt = _rupee(premium_notional * 0.0015)
    gst = 0.18 * (brokerage + exch + sebi)
    return brokerage + exch + sebi + stt + gst


def _strategy(triggers, calc, capital=1_000_000.0, **kw):
    return Strategy(
        name="golden",
        triggers=triggers,
        initial_capital=capital,
        cost_calculator=calc,
        cash_accrual_model=CashAccrualModel(annual_rate=0.0),
        **kw,
    )


def _one_shot(fire_on, intents):
    """Trigger that fires once on `fire_on` and emits the given intents (signal = bar close)."""
    def legs(ts, h, p):
        sig = ts + pd.Timedelta(hours=15, minutes=30)
        return [OrderIntent(sig, **i) for i in intents]
    return MarketConditionTrigger(lambda ts, h, p: ts == fire_on, [MultiLegOptionOrderAction(legs)])


@pytest.mark.parametrize("regime", [CostRegime.CURRENT_2026, CostRegime.DATED])
def test_golden_cash_equity_round_trip_to_the_rupee(regime):
    dates = pd.bdate_range("2026-06-01", periods=8)
    opens = [1000.0, 1000.0, 1000.0, 1020.0, 1030.0, 1050.0, 1050.0, 1050.0]
    df = pd.DataFrame({"date": dates, "symbol": "RELIANCE", "open": opens,
                       "high": [o + 5 for o in opens], "low": [o - 5 for o in opens],
                       "close": opens, "volume": 5_000_000})
    dh = ClockGatedDataHandler(df)
    buy = _one_shot(dates[1], [dict(symbol="RELIANCE", segment=Segment.EQ_DELIVERY, explicit_side=Side.BUY, explicit_quantity=100)])
    sell = _one_shot(dates[4], [dict(symbol="RELIANCE", segment=Segment.EQ_DELIVERY, explicit_side=Side.SELL, explicit_quantity=100)])
    res = EventDrivenEngine().run(_strategy([buy, sell], NSECostCalculator(regime=regime)), dh)

    assert len(res.ledger) == 2
    assert pd.Timestamp(res.ledger.iloc[0]["fill_timestamp"]).normalize() == dates[2]   # next-bar open
    assert pd.Timestamp(res.ledger.iloc[1]["fill_timestamp"]).normalize() == dates[5]
    assert float(res.ledger.iloc[0]["raw_price"]) == 1000.0 and float(res.ledger.iloc[1]["raw_price"]) == 1050.0

    gross = (1050.0 - 1000.0) * 100
    costs = ref_delivery("BUY", 100_000.0) + ref_delivery("SELL", 105_000.0)
    r = res.reconciliation
    assert r["gross_trading_pnl_inr"] == pytest.approx(gross, abs=1e-6)
    assert r["total_friction_inr"] == pytest.approx(costs, abs=1e-6)
    assert r["ending_equity_inr"] == pytest.approx(1_000_000.0 + gross - costs, abs=1e-6)
    assert abs(r["reconciliation_gap_inr"]) < 1e-6


@pytest.mark.parametrize(
    "start,regime,stt_sell,exch_rate,gst",
    [
        ("2026-06-01", CostRegime.CURRENT_2026, 0.0005, 0.0000183, 0.18),
        # Dated: 2019 futures STT was 0.01% (exchange fee 0.002%: Dec-2020 rate applied backwards, low confidence)
        ("2019-06-03", CostRegime.DATED, 0.0001, 0.00002, 0.18),
        ("2016-02-01", CostRegime.DATED, 0.0001, 0.00002, 0.145),  # pre-GST service tax
    ],
)
def test_golden_futures_round_trip_and_dated_stt(start, regime, stt_sell, exch_rate, gst):
    dates = pd.bdate_range(start, periods=10)
    opens = [24000.0] * 3 + [24100.0] * 2 + [24300.0] * 5
    ck = "NSE_FO|NIFTY_FUT"
    df = pd.DataFrame({
        "date": dates, "symbol": "NIFTY", "contract": ck, "expiry": dates[-1] + pd.Timedelta(days=60),
        "lot_size": 75, "open": opens, "high": [o + 20 for o in opens], "low": [o - 20 for o in opens],
        "close": opens, "volume": 100_000, "open_interest": 1_000_000,
    })
    dh = ClockGatedDataHandler(df, df, contracts_df=df)
    intent = lambda side: dict(symbol="NIFTY", segment=Segment.FUTURES, explicit_side=side, explicit_quantity=75,
                               explicit_contract=ck, explicit_lot_size=75)
    trig = [_one_shot(dates[1], [intent(Side.BUY)]), _one_shot(dates[4], [intent(Side.SELL)])]
    res = EventDrivenEngine().run(_strategy(trig, NSECostCalculator(regime=regime), capital=2_500_000.0), dh)

    entry, exit_ = 24000.0, 24300.0
    gross = (exit_ - entry) * 75
    costs = (ref_futures("BUY", entry * 75, stt_sell=stt_sell, exch_rate=exch_rate, gst_rate=gst)
             + ref_futures("SELL", exit_ * 75, stt_sell=stt_sell, exch_rate=exch_rate, gst_rate=gst))
    r = res.reconciliation
    assert float(res.ledger.iloc[0]["raw_price"]) == entry and float(res.ledger.iloc[1]["raw_price"]) == exit_
    assert r["gross_trading_pnl_inr"] == pytest.approx(gross, abs=1e-6)
    assert r["total_friction_inr"] == pytest.approx(costs, abs=1e-6)
    assert r["ending_equity_inr"] == pytest.approx(2_500_000.0 + gross - costs, abs=1e-6)
    assert abs(r["reconciliation_gap_inr"]) < 1e-6


def test_golden_short_call_itm_hold_to_expiry_cash_settlement():
    ts_day = pd.date_range("2026-04-30 09:15:00", "2026-04-30 15:25:00", freq="5min")
    spot = pd.DataFrame({"timestamp": ts_day, "symbol": "NIFTY",
                         "open": np.linspace(24000, 24300, len(ts_day)), "high": np.linspace(24010, 24310, len(ts_day)),
                         "low": np.linspace(23990, 24290, len(ts_day)), "close": np.linspace(24000, 24300, len(ts_day)),
                         "volume": 0})
    ck = "NSE_FO|NIFTY_20260430_24000_CE"
    opt = pd.DataFrame({
        "timestamp": ts_day, "symbol": "NIFTY", "contract": ck, "expiry": pd.Timestamp("2026-04-30"),
        "strike_price": 24000.0, "option_type": "CE", "lot_size": 75, "tick_size": 0.05,
        "open": 120.0, "high": 120.0, "low": 120.0, "close": 120.0, "volume": 50_000, "open_interest": 200_000,
    })
    dh = ClockGatedDataHandler(spot, spot, contracts_df=opt, spot_df=spot)
    sell = MarketConditionTrigger(
        lambda ts, h, p: ts == ts_day[1],
        [MultiLegOptionOrderAction(lambda ts, h, p: [OrderIntent(
            ts, "NIFTY", Segment.OPTIONS, explicit_side=Side.SELL, explicit_quantity=75,
            explicit_contract=ck, explicit_lot_size=75, reason="short_ce")])],
    )
    strat = _strategy([sell], NSECostCalculator(regime=CostRegime.CURRENT_2026), option_expiry_mode="hold_to_expiry")
    res = EventDrivenEngine().run(strat, dh)

    settlement_spot = 24300.0
    intrinsic = settlement_spot - 24000.0  # 300
    gross = (120.0 - intrinsic) * 75       # received 120, paid 300 at expiry
    costs = ref_option_sell(120.0 * 75)    # short ITM pays intrinsic with Rs 0 exit STT / brokerage
    r = res.reconciliation
    assert "expiry_itm_exercise" in set(res.ledger["reason"])
    assert r["gross_trading_pnl_inr"] == pytest.approx(gross, abs=1e-6)
    assert r["total_friction_inr"] == pytest.approx(costs, abs=1e-6)
    assert r["ending_equity_inr"] == pytest.approx(1_000_000.0 + gross - costs, abs=1e-6)
    assert abs(r["reconciliation_gap_inr"]) < 1e-6


def test_golden_collateral_accrual_matches_closed_form():
    """One idle calendar year of cash at 6% with 80% pledge eligibility: 1M * 0.8 * 0.06 * days/365."""
    dates = pd.bdate_range("2026-01-01", periods=60)
    df = pd.DataFrame({"date": dates, "symbol": "X", "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0, "volume": 1_000_000})
    dh = ClockGatedDataHandler(df)
    strat = Strategy(name="idle", triggers=[], initial_capital=1_000_000.0,
                     cost_calculator=NSECostCalculator(regime=CostRegime.CURRENT_2026),
                     cash_accrual_model=CashAccrualModel(0.06))
    res = EventDrivenEngine().run(strat, dh)
    # Daily accrual on a constant balance compounds into the cash balance, so compare with compounding.
    bal, prev = 1_000_000.0, None
    for d in dates:
        if prev is not None:
            bal += bal * 0.8 * 0.06 * ((d - prev).days / 365)
        prev = d
    assert res.reconciliation["ending_equity_inr"] == pytest.approx(bal, rel=1e-9)
    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6


def test_engine_margin_flip_protective_clone_tz_and_screening_guards():
    dates = pd.bdate_range("2026-04-01", periods=5)
    fut_df = pd.DataFrame({
        "date": dates,
        "symbol": "NIFTY",
        "contract": "NIFTY-FUT",
        "open": [100.0] * 5,
        "high": [105.0] * 5,
        "low": [98.0] * 5,
        "close": [100.0] * 5,
        "volume": [10_000] * 5,
        "lot_size": [100] * 5,
    })
    dh = ClockGatedDataHandler(fut_df, fut_df)
    po = ProtectiveOrder(contract="NIFTY-FUT", trailing_stop_pct=0.10)

    # Capital 20,000 with 20% futures margin & 85% max_margin_utilization -> max margin 17,000.
    # 1 lot notional = 10,000 -> margin = 2,000.
    # Day 0 close: buy 8 lots (800 qty, margin 16,000 <= 17,000).
    # Day 1 close: sell 17 lots (1700 qty -> flip from +800 to -900, add_qty_needed = 100, avail_margin = 1000 < 2000).
    # Must still execute the non-expanding flip (1600 qty -> -800), not drop the order!
    def _legs(ts, handler, port):
        if ts == dates[0]:
            return [OrderIntent(
                signal_timestamp=ts,
                symbol="NIFTY",
                segment=Segment.FUTURES,
                explicit_side=Side.BUY,
                explicit_quantity=800,
                explicit_contract="NIFTY-FUT",
                explicit_lot_size=100,
                protective_order=po,
            )]
        if ts == dates[1]:
            return [OrderIntent(
                signal_timestamp=ts,
                symbol="NIFTY",
                segment=Segment.FUTURES,
                explicit_side=Side.SELL,
                explicit_quantity=1700,
                explicit_contract="NIFTY-FUT",
                explicit_lot_size=100,
            )]
        return []

    strat = Strategy(
        name="MarginFlipTest",
        triggers=[MarketConditionTrigger(lambda ts, h, p: ts in (dates[0], dates[1]), [MultiLegOptionOrderAction(_legs)])],
        initial_capital=20_000.0,
        cash_accrual_model=CashAccrualModel(0.0),
        margin_model=NSEMarginModel(futures_margin_pct=0.20, max_margin_utilization=0.85),
    )
    res = EventDrivenEngine().run(strat, dh)
    assert len(res.ledger) == 2
    assert res.ledger.iloc[1]["quantity"] == 1600
    assert res.ledger.iloc[1]["side"] == "SELL"
    # ProtectiveOrder on caller must not be mutated in place
    assert po.best_favorable_price is None

    # ScreeningEngine raises ValueError on empty date window
    with pytest.raises(ValueError, match="No trading bars"):
        ScreeningEngine().run(strat, dh, start_date="2030-01-01")
