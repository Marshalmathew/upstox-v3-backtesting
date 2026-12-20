"""Accounting reconciliation & anti-lookahead regression tests for backtest_engine."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from audit_causality import audit_signal_fill_alignment
from backtest_engine import (
    ClockGatedDataHandler,
    EventDrivenEngine,
    FlattenAllAction,
    LookaheadAccessError,
    MarketConditionTrigger,
    MultiLegOptionOrderAction,
    OrderIntent,
    PeriodicTrigger,
    ProtectiveOrder,
    RebalanceTargetWeightsAction,
    RiskTrigger,
    ScreeningEngine,
    Strategy,
)
from nse_costs_and_rolls import (
    CostRegime,
    NSECostCalculator,
    OptionMoneynessSlippage,
    RollRule,
    Segment,
    Side,
    stitch_continuous_futures,
)


def test_clock_gated_data_handler_blocks_future_ohlc_and_backward_clock():
    dates = pd.bdate_range("2026-04-01", periods=10)
    df = pd.DataFrame({
        "date": dates, "symbol": "RELIANCE",
        "open": 1300.0, "high": 1320.0, "low": 1290.0, "close": 1310.0, "volume": 500_000,
    })
    dh = ClockGatedDataHandler(df)
    dh.set_clock(dates[5], "open")

    # Open phase allows open price, blocks high/low/close, and truncates signal history < t
    assert dh.get_execution_price("RELIANCE", "open") == 1300.0
    for forbidden in ("high", "low", "close"):
        with pytest.raises(LookaheadAccessError):
            dh.get_execution_price("RELIANCE", forbidden)
    assert dh.get_signal_history("RELIANCE")["date"].max() < dates[5]
    open_row = dh.get_contract_row("RELIANCE")
    assert open_row is not None and open_row["open"] == 1300.0
    for forbidden in ("high", "low", "close", "volume", "open_interest"):
        assert forbidden not in open_row.index

    # Moving clock backward must raise LookaheadAccessError
    dh.set_clock(dates[5], "close")
    close_row = dh.get_contract_row("RELIANCE")
    assert close_row is not None and close_row["close"] == 1310.0 and close_row["volume"] == 500_000
    with pytest.raises(LookaheadAccessError):
        dh.set_clock(dates[5], "open")
    with pytest.raises(LookaheadAccessError):
        dh.set_clock(dates[4], "close")


def test_cash_equity_circuit_lock_adv_cap_and_zero_reconciliation_gap():
    dates = pd.bdate_range("2026-05-01", periods=30)
    rows = []
    for i, dt in enumerate(dates):
        if i == 21:
            rows.append({"date": dt, "symbol": "MIDCAP", "open": 1050.0, "high": 1050.0, "low": 1050.0, "close": 1050.0, "volume": 0})
        else:
            px = 1000.0 + i * 2.0
            rows.append({"date": dt, "symbol": "MIDCAP", "open": px, "high": px + 5.0, "low": px - 5.0, "close": px, "volume": 1000})
    df = pd.DataFrame(rows)
    dh = ClockGatedDataHandler(df)

    strat = Strategy(
        name="Equity_Guards_Test",
        triggers=[MarketConditionTrigger(lambda ts, h, p: ts == dates[20], [RebalanceTargetWeightsAction(lambda ts, h, p: {"MIDCAP": 0.50}, segment=Segment.EQ_DELIVERY)])],
        initial_capital=1_000_000.0,
        defer_circuit_locked_fills=True,
        max_adv_participation=0.10,
    )
    res = EventDrivenEngine().run(strat, dh)
    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6
    assert res.deferred_circuit_orders == 1
    assert res.adv_capped_orders == 1
    assert pd.Timestamp(res.ledger.iloc[0]["fill_timestamp"]).normalize() == dates[22]
    assert audit_signal_fill_alignment(res.ledger).passed


def test_futures_roll_reversal_and_risk_trigger_reconciliation():
    dates_1 = pd.bdate_range("2026-04-01", "2026-04-30")
    dates_2 = pd.bdate_range("2026-04-15", "2026-05-28")
    df1 = pd.DataFrame({
        "date": dates_1, "contract": "NSE_FO|NIFTY_APR26_FUT", "expiry": pd.Timestamp("2026-04-30"), "lot_size": 75,
        "open": np.linspace(24000, 24300, len(dates_1)), "high": np.linspace(24050, 24350, len(dates_1)),
        "low": np.linspace(23950, 24250, len(dates_1)), "close": np.linspace(24010, 24310, len(dates_1)),
        "volume": 100_000, "open_interest": 1_000_000,
    })
    df2 = pd.DataFrame({
        "date": dates_2, "contract": "NSE_FO|NIFTY_MAY26_FUT", "expiry": pd.Timestamp("2026-05-28"), "lot_size": 65,
        "open": np.linspace(24200, 22200, len(dates_2)), "high": np.linspace(24250, 22250, len(dates_2)),
        "low": np.linspace(24150, 22150, len(dates_2)), "close": np.linspace(24210, 22210, len(dates_2)),
        "volume": 100_000, "open_interest": 1_500_000,
    })
    stacked = pd.concat([df1, df2], ignore_index=True)
    stitched = stitch_continuous_futures(stacked, roll_rule=RollRule.CALENDAR, roll_days_before_expiry=3, anchor="forward")
    stitched.signal_df["symbol"] = "NIFTY"
    stitched.execution_df["symbol"] = "NIFTY"
    dh = ClockGatedDataHandler(stitched.signal_df, stitched.execution_df, contracts_df=stacked)

    strat = Strategy(
        name="Futures_Roll_And_RiskStop",
        triggers=[
            PeriodicTrigger(cadence=15, actions=[RebalanceTargetWeightsAction(lambda ts, h, p: {"NIFTY": 1.0}, segment=Segment.FUTURES)]),
            RiskTrigger(max_drawdown=-0.025, actions=[FlattenAllAction(reason="dd_stop")]),
        ],
        initial_capital=2_500_000.0,
        scheduled_rolls={"NIFTY": stitched.rolls},
    )
    res_fast = ScreeningEngine().run(strat, dh)
    res_prod = EventDrivenEngine().run(strat, dh)

    assert abs(res_fast.reconciliation["reconciliation_gap_inr"]) < 1e-6
    assert abs(res_prod.reconciliation["reconciliation_gap_inr"]) < 1e-6
    assert (res_prod.ledger["reason"].str.startswith("roll_")).sum() == 2
    assert "dd_stop" in set(res_prod.ledger["reason"])
    assert audit_signal_fill_alignment(res_prod.ledger).passed


def test_intraday_multileg_options_sl_tiebreaker_hedged_margin_and_expiry():
    ts_day = pd.date_range("2026-04-30 09:15:00", "2026-04-30 15:25:00", freq="5min")
    spot_df = pd.DataFrame({
        "timestamp": ts_day, "symbol": "NIFTY",
        "open": np.linspace(24000, 24300, len(ts_day)),
        "high": np.linspace(24010, 24310, len(ts_day)),
        "low": np.linspace(23990, 24290, len(ts_day)),
        "close": np.linspace(24000, 24300, len(ts_day)),
        "volume": 0,
    })

    opt_rows = []
    def add_leg(strike, otype, start_p, end_p, spike_idx=None):
        ck = f"NSE_FO|NIFTY_20260430_{strike}_{otype}"
        for i, ts in enumerate(ts_day):
            p = start_p + (end_p - start_p) * (i / max(1, len(ts_day) - 1))
            o, h, l, c = p, p * 1.01, max(0.05, p * 0.99), p
            if spike_idx is not None and i == spike_idx:
                o, h, l, c = 110.0, 175.0, 45.0, 100.0  # hits BOTH SL=160 and TP=60
            opt_rows.append({
                "timestamp": ts, "symbol": "NIFTY", "contract": ck,
                "expiry": pd.Timestamp("2026-04-30"), "strike_price": float(strike),
                "option_type": otype, "lot_size": 75, "tick_size": 0.05,
                "open": o, "high": h, "low": l, "close": c, "volume": 50_000, "open_interest": 200_000,
            })

    add_leg(24000, "CE", 120.0, 300.0, spike_idx=8)  # Short CE hits worst-case SL
    add_leg(24100, "CE", 70.0, 200.0)                # Long ITM CE -> 200 intrinsic -> 0.15% exercise STT = Rs 45
    add_leg(24000, "PE", 115.0, 1.0)                 # Short OTM PE -> expires worthless Rs 0
    add_leg(23500, "PE", 18.0, 0.5)                  # Long OTM PE wing -> hedges short PE margin

    dh = ClockGatedDataHandler(spot_df, spot_df, contracts_df=pd.DataFrame(opt_rows), spot_df=spot_df)

    def enter_legs(ts, handler, port):
        if ts != ts_day[1]:
            return []
        return [
            OrderIntent(ts, "NIFTY", Segment.OPTIONS, explicit_side=Side.BUY, explicit_quantity=150, explicit_contract="NSE_FO|NIFTY_20260430_24100_CE", explicit_lot_size=75, reason="long_ce"),
            OrderIntent(ts, "NIFTY", Segment.OPTIONS, explicit_side=Side.BUY, explicit_quantity=150, explicit_contract="NSE_FO|NIFTY_20260430_23500_PE", explicit_lot_size=75, reason="long_pe"),
            OrderIntent(
                ts, "NIFTY", Segment.OPTIONS, explicit_side=Side.SELL, explicit_quantity=150,
                explicit_contract="NSE_FO|NIFTY_20260430_24000_CE", explicit_lot_size=75,
                protective_order=ProtectiveOrder("NSE_FO|NIFTY_20260430_24000_CE", stop_loss_price=160.0, take_profit_price=60.0, reason_sl="sl_wins", reason_tp="tp_loses"),
                reason="short_ce",
            ),
            OrderIntent(ts, "NIFTY", Segment.OPTIONS, explicit_side=Side.SELL, explicit_quantity=150, explicit_contract="NSE_FO|NIFTY_20260430_24000_PE", explicit_lot_size=75, reason="short_pe"),
        ]

    strat = Strategy(
        name="Intraday_Options_HoldToExpiry",
        triggers=[MarketConditionTrigger(lambda ts, h, p: ts == ts_day[1], [MultiLegOptionOrderAction(enter_legs)])],
        initial_capital=1_000_000.0,
        cost_calculator=NSECostCalculator(regime=CostRegime.CURRENT_2026, slippage_model=OptionMoneynessSlippage()),
        option_expiry_mode="hold_to_expiry",
    )
    res = EventDrivenEngine().run(strat, dh)

    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6
    assert "sl_wins" in set(res.ledger["reason"])
    assert "tp_loses" not in set(res.ledger["reason"])
    assert audit_signal_fill_alignment(res.ledger).passed

    # Verify OTM worthless (Rs 0 cost) & ITM Long exercise STT (Rs 45)
    otm = res.ledger[res.ledger["reason"] == "expiry_otm_worthless"]
    itm = res.ledger[res.ledger["reason"] == "expiry_itm_exercise"]
    assert len(otm) == 2 and float(otm["total_cost"].sum()) == 0.0
    assert len(itm) == 1 and float(itm.iloc[0]["stt"]) == 45.0
