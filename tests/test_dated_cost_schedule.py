"""Dated (point-in-time) cost schedule: CostRegime.DATED."""

from __future__ import annotations

import pandas as pd
import pytest
from nse_costs_and_rolls import (
    CostRegime,
    NSECostCalculator,
    OptionType,
    Segment,
    Side,
    dated_rate_provenance,
    rates_for_date,
    stitch_continuous_futures,
)


def test_dated_requires_as_of():
    calc = NSECostCalculator(regime=CostRegime.DATED)
    with pytest.raises(ValueError, match="as_of"):
        calc.calculate_leg(Segment.FUTURES, Side.SELL, 24000.0, 75)


def test_dated_matches_fixed_regimes_in_their_own_windows():
    d = NSECostCalculator(regime=CostRegime.DATED)
    cur = NSECostCalculator(regime=CostRegime.CURRENT_2026)
    pre = NSECostCalculator(regime=CostRegime.PRE_APRIL_2026)
    for seg, px, qty in ((Segment.FUTURES, 24000.0, 75), (Segment.OPTIONS, 200.0, 500), (Segment.EQ_DELIVERY, 1000.0, 100)):
        for side in (Side.BUY, Side.SELL):
            assert d.calculate_leg(seg, side, px, qty, as_of="2026-06-01").statutory_and_brokerage == pytest.approx(
                cur.calculate_leg(seg, side, px, qty).statutory_and_brokerage)
            assert d.calculate_leg(seg, side, px, qty, as_of="2025-06-02").statutory_and_brokerage == pytest.approx(
                pre.calculate_leg(seg, side, px, qty).statutory_and_brokerage)


@pytest.mark.parametrize(
    "date,fut,opt,gst",
    [
        ("2016-03-01", 0.0001, 0.0005, 0.145),
        ("2016-09-01", 0.0001, 0.0005, 0.15),
        ("2019-01-01", 0.0001, 0.0005, 0.18),
        ("2023-03-31", 0.0001, 0.0005, 0.18),
        ("2023-04-03", 0.000125, 0.000625, 0.18),
        ("2024-09-30", 0.000125, 0.000625, 0.18),
        ("2024-10-01", 0.0002, 0.001, 0.18),
        ("2026-04-01", 0.0005, 0.0015, 0.18),
    ],
)
def test_stt_and_gst_step_on_effective_dates(date, fut, opt, gst):
    assert rates_for_date(Segment.FUTURES, date).stt_sell == pytest.approx(fut)
    assert rates_for_date(Segment.OPTIONS, date).stt_sell == pytest.approx(opt)
    assert rates_for_date(Segment.FUTURES, date).gst_rate == pytest.approx(gst)


def test_delivery_and_intraday_stt_constant_over_decade():
    for date in ("2016-01-04", "2021-01-04", "2026-06-01"):
        assert rates_for_date(Segment.EQ_DELIVERY, date).stt_buy == pytest.approx(0.001)
        assert rates_for_date(Segment.EQ_DELIVERY, date).stt_sell == pytest.approx(0.001)
        assert rates_for_date(Segment.EQ_INTRADAY, date).stt_sell == pytest.approx(0.00025)


def test_futures_round_trip_cost_rises_monotonically_with_stt():
    d = NSECostCalculator(regime=CostRegime.DATED)
    costs = [
        d.calculate_round_trip(Segment.FUTURES, 24000.0, 24000.0, 75, as_of=day)["total_statutory_and_brokerage"]
        for day in ("2019-06-03", "2023-06-01", "2025-01-02", "2026-06-01")
    ]
    assert costs == sorted(costs) and len(set(costs)) == 4


def test_exercise_stt_is_dated_and_tz_aware_dates_accepted():
    d = NSECostCalculator(regime=CostRegime.DATED)
    old = d.calculate_option_exercise(option_type=OptionType.CE, position_side=Side.BUY, strike_price=24000,
                                      settlement_spot=24500, quantity=75, as_of="2024-01-04")
    new = d.calculate_option_exercise(option_type=OptionType.CE, position_side=Side.BUY, strike_price=24000,
                                      settlement_spot=24500, quantity=75, as_of=pd.Timestamp("2026-06-01", tz="Asia/Kolkata"))
    assert old.exercise_stt == pytest.approx(round(500 * 75 * 0.00125))
    assert new.exercise_stt == pytest.approx(round(500 * 75 * 0.0015))


def test_provenance_flags_low_confidence_for_old_dates():
    old = {r["field"]: r["confidence"] for r in dated_rate_provenance(Segment.FUTURES, "2018-05-01")}
    new = {r["field"]: r["confidence"] for r in dated_rate_provenance(Segment.FUTURES, "2025-05-01")}
    assert old["exchange_txn"] == "low" and old["stamp_duty_buy"] == "low"
    assert new["stamp_duty_buy"] == "high" and new["exchange_txn"] == "medium"
    assert {r["field"]: r["confidence"] for r in dated_rate_provenance(Segment.FUTURES, "2026-06-01")}["exchange_txn"] == "high"


def test_exchange_charge_history_matches_nse_circulars():
    # NSE/FA/73061: total 307 / 183 / 3,553 per crore on both sides of 1 Mar 2026
    for day in ("2025-06-02", "2026-02-27", "2026-03-02"):
        assert rates_for_date(Segment.EQ_DELIVERY, day).exchange_txn == pytest.approx(307e-7)
        assert rates_for_date(Segment.FUTURES, day).exchange_txn == pytest.approx(183e-7)
        assert rates_for_date(Segment.OPTIONS, day).exchange_txn == pytest.approx(3553e-7)
    # NSE/FA/56129 first-slab headline rates, effective 1 Apr 2023 (per lakh: 3.25 / 1.90 / 50)
    assert rates_for_date(Segment.EQ_DELIVERY, "2023-06-01").exchange_txn == pytest.approx(3.25e-5)
    assert rates_for_date(Segment.FUTURES, "2023-06-01").exchange_txn == pytest.approx(1.90e-5)
    assert rates_for_date(Segment.OPTIONS, "2023-06-01").exchange_txn == pytest.approx(50e-5)


def test_fixed_pre_april_regime_includes_ipft():
    pre = NSECostCalculator(regime=CostRegime.PRE_APRIL_2026)
    leg = pre.calculate_leg(Segment.FUTURES, Side.BUY, 24000.0, 75)
    assert leg.exchange_txn == pytest.approx(24000.0 * 75 * 183e-7)


def test_provenance_tz_aware_and_negative_guards():
    prov = dated_rate_provenance(
        Segment.FUTURES, pd.Timestamp("2026-06-01", tz="Asia/Kolkata")
    )
    assert {r["field"]: r["confidence"] for r in prov}["exchange_txn"] == "high"

    with pytest.raises(ValueError, match="default_slippage_bps"):
        NSECostCalculator(default_slippage_bps=-1.0)
    calc = NSECostCalculator()
    with pytest.raises(ValueError, match="slippage_bps"):
        calc.calculate_leg(Segment.FUTURES, Side.BUY, 100.0, 10, slippage_bps=-0.5)
    with pytest.raises(ValueError, match="roll_days_before_expiry"):
        stitch_continuous_futures(pd.DataFrame(), roll_days_before_expiry=-1)
