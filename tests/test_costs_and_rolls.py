"""Regression tests for post-April 2026 NSE/Upstox costs, slippage & futures rolls."""

from __future__ import annotations

import numpy as np
import pandas as pd
from nse_costs_and_rolls import (
    ATRImpactSlippage,
    CostRegime,
    NSECostCalculator,
    OptionMoneynessSlippage,
    OptionType,
    RollRule,
    Segment,
    Side,
    generate_explicit_roll_legs,
    stitch_continuous_futures,
)


def test_post_april_2026_statutory_benchmarks_rs_10_lakh():
    calc = NSECostCalculator(regime=CostRegime.CURRENT_2026, default_slippage_bps=0.0)
    fut_rt = calc.calculate_round_trip(Segment.FUTURES, 1000.0, 1000.0, 1000, slippage_bps=0.0)
    intra_rt = calc.calculate_round_trip(Segment.EQ_INTRADAY, 1000.0, 1000.0, 1000, slippage_bps=0.0)
    del_rt = calc.calculate_round_trip(Segment.EQ_DELIVERY, 1000.0, 1000.0, 1000, slippage_bps=0.0)

    # Exact post-April 2026 benchmarks on Rs 10,00,000 notional
    assert np.isclose(fut_rt["total_cost"], 612.75, atol=0.02)
    assert fut_rt["sell_leg"].stt == 500.0  # 0.05% sell-side futures STT
    assert fut_rt["buy_leg"].stt == 0.0
    assert np.isclose(intra_rt["total_cost"], 402.01, atol=0.02)
    assert np.isclose(del_rt["total_cost"], 2295.61, atol=0.02)


def test_options_2026_vs_pre_april_2026_and_exercise_stt():
    c26 = NSECostCalculator(regime=CostRegime.CURRENT_2026, default_slippage_bps=0.0)
    c_pre = NSECostCalculator(regime=CostRegime.PRE_APRIL_2026, default_slippage_bps=0.0)

    # Rs 1,00,000 option sell premium -> 0.15% STT = Rs 150 (vs Rs 100 pre-Apr 2026)
    s26 = c26.calculate_leg(Segment.OPTIONS, Side.SELL, 200.0, 500)
    s_pre = c_pre.calculate_leg(Segment.OPTIONS, Side.SELL, 200.0, 500)
    assert s26.stt == 150.0
    assert s_pre.stt == 100.0
    assert s26.brokerage == 20.0
    assert np.isclose(s26.exchange_txn, 100_000.0 * 0.0003553)

    # OTM expiry -> Rs 0 settlement & Rs 0 STT
    otm = c26.calculate_option_exercise(
        option_type=OptionType.CE, position_side=Side.BUY, strike_price=24500, settlement_spot=24200, quantity=150
    )
    assert not otm.is_itm and otm.net_settlement_cash == 0.0 and otm.exercise_stt == 0.0

    # Long ITM PE (strike 24500, spot 24000, qty 200 -> Rs 1,00,000 intrinsic -> Rs 150 exercise STT)
    itm_long = c26.calculate_option_exercise(
        option_type=OptionType.PE, position_side=Side.BUY, strike_price=24500, settlement_spot=24000, quantity=200
    )
    assert itm_long.exercise_stt == 150.0
    assert itm_long.net_settlement_cash == 99_850.0

    # Short ITM pays intrinsic with Rs 0 STT
    itm_short = c26.calculate_option_exercise(
        option_type=OptionType.PE, position_side=Side.SELL, strike_price=24500, settlement_spot=24000, quantity=200
    )
    assert itm_short.exercise_stt == 0.0
    assert itm_short.net_settlement_cash == -100_000.0


def test_moneyness_slippage_floor_and_stress_scaling():
    model = OptionMoneynessSlippage(min_ticks=2)
    c1 = NSECostCalculator(regime=CostRegime.CURRENT_2026, slippage_model=model, slippage_multiplier=1.0)
    c2 = NSECostCalculator(regime=CostRegime.CURRENT_2026, slippage_model=model, slippage_multiplier=2.0)

    # Cheap OTM option (Rs 5) clamps to 2-tick floor (Rs 0.10 * 150 = Rs 15)
    wing = c1.calculate_leg(Segment.OPTIONS, Side.BUY, 5.0, 150, spot_price=24000, strike_price=25500, option_type=OptionType.CE)
    assert np.isclose(wing.slippage, 15.0)

    # Stress multiplier doubles slippage while holding statutory fees invariant
    atm1 = c1.calculate_leg(Segment.OPTIONS, Side.BUY, 200.0, 150, spot_price=24000, strike_price=24000, option_type=OptionType.CE)
    atm2 = c2.calculate_leg(Segment.OPTIONS, Side.BUY, 200.0, 150, spot_price=24000, strike_price=24000, option_type=OptionType.CE)
    assert np.isclose(atm2.slippage, 2.0 * atm1.slippage)
    assert np.isclose(atm2.statutory_and_brokerage, atm1.statutory_and_brokerage)

    # ATR impact slippage formula check
    c_atr = NSECostCalculator(regime=CostRegime.CURRENT_2026, slippage_model=ATRImpactSlippage(k=0.10))
    leg_atr = c_atr.calculate_leg(Segment.EQ_DELIVERY, Side.BUY, 1000.0, 1000, atr=20.0, adv_notional=100_000_000.0)
    assert np.isclose(leg_atr.slippage, 200.0)


def test_forward_ratio_futures_stitcher_prefix_invariance_and_lot_rescale():
    dates_1 = pd.bdate_range("2026-04-01", "2026-04-30")
    dates_2 = pd.bdate_range("2026-04-15", "2026-05-28")
    dates_3 = pd.bdate_range("2026-05-10", "2026-06-25")

    df1 = pd.DataFrame({
        "date": dates_1, "contract": "FUT_APR", "expiry": pd.Timestamp("2026-04-30"), "lot_size": 75,
        "open": np.linspace(24000, 24200, len(dates_1)), "high": np.linspace(24050, 24250, len(dates_1)),
        "low": np.linspace(23950, 24150, len(dates_1)), "close": np.linspace(24010, 24210, len(dates_1)),
        "volume": 100_000, "open_interest": np.linspace(1_500_000, 200_000, len(dates_1)).astype(int),
    })
    df2 = pd.DataFrame({
        "date": dates_2, "contract": "FUT_MAY", "expiry": pd.Timestamp("2026-05-28"), "lot_size": 50,
        "open": np.linspace(24200, 24600, len(dates_2)), "high": np.linspace(24250, 24650, len(dates_2)),
        "low": np.linspace(24150, 24550, len(dates_2)), "close": np.linspace(24210, 24610, len(dates_2)),
        "volume": 100_000, "open_interest": np.linspace(300_000, 1_800_000, len(dates_2)).astype(int),
    })
    df3 = pd.DataFrame({
        "date": dates_3, "contract": "FUT_JUN", "expiry": pd.Timestamp("2026-06-25"), "lot_size": 50,
        "open": np.linspace(24550, 24900, len(dates_3)), "high": np.linspace(24600, 24950, len(dates_3)),
        "low": np.linspace(24500, 24850, len(dates_3)), "close": np.linspace(24560, 24910, len(dates_3)),
        "volume": 100_000, "open_interest": np.linspace(200_000, 1_900_000, len(dates_3)).astype(int),
    })

    # Forward anchor must be bit-for-bit identical on Apr-May when June contract is added later!
    st_2 = stitch_continuous_futures(pd.concat([df1, df2], ignore_index=True), roll_rule=RollRule.CALENDAR, roll_days_before_expiry=3, anchor="forward")
    st_3 = stitch_continuous_futures(pd.concat([df1, df2, df3], ignore_index=True), roll_rule=RollRule.CALENDAR, roll_days_before_expiry=3, anchor="forward")

    cutoff = st_2.rolls[0].roll_date + pd.Timedelta(days=5)
    s2 = st_2.signal_df[st_2.signal_df["date"] <= cutoff].reset_index(drop=True)
    s3 = st_3.signal_df[st_3.signal_df["date"] <= cutoff].reset_index(drop=True)
    assert np.allclose(s2["close"].to_numpy(), s3["close"].to_numpy(), atol=1e-12)

    # Explicit roll legs rescale integer lots when SEBI revises lot_size (75 -> 50)
    calc = NSECostCalculator(regime=CostRegime.CURRENT_2026, default_slippage_bps=2.0)
    legs, total_cost = generate_explicit_roll_legs(st_2.rolls, position_direction=1, current_lots=2, cost_calculator=calc)
    assert len(legs) == 2
    assert legs[0].quantity == 150  # 2 * 75
    assert legs[1].lot_size == 50 and legs[1].lots in (2, 3)  # notional-preserving rescale
    assert total_cost > 0
