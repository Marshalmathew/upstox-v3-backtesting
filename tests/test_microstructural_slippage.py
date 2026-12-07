"""Unit tests for MicrostructuralQueueSlippage and execution styles in nse_costs_and_rolls.py."""

import pandas as pd
import pytest
from nse_costs_and_rolls import (
    CostRegime,
    ExecutionStyle,
    MicrostructuralQueueSlippage,
    NSECostCalculator,
    Segment,
    Side,
    get_tod_spread_multiplier,
)


def test_time_of_day_multiplier_u_shape() -> None:
    """Test U-shaped spread multiplier across Indian trading hours (IST)."""
    # 09:20 IST -> Opening price discovery (2.2x)
    ts_open = pd.Timestamp("2026-04-06 09:20:00", tz="Asia/Kolkata")
    assert get_tod_spread_multiplier(ts_open) == pytest.approx(2.2)

    # 09:45 IST -> Morning settling (1.4x)
    ts_morning = pd.Timestamp("2026-04-06 09:45:00", tz="Asia/Kolkata")
    assert get_tod_spread_multiplier(ts_morning) == pytest.approx(1.4)

    # 12:30 IST -> Midday core continuous (1.0x)
    ts_midday = pd.Timestamp("2026-04-06 12:30:00", tz="Asia/Kolkata")
    assert get_tod_spread_multiplier(ts_midday) == pytest.approx(1.0)

    # 15:00 IST -> Pre-close / roll window (1.2x)
    ts_preclose = pd.Timestamp("2026-04-06 15:00:00", tz="Asia/Kolkata")
    assert get_tod_spread_multiplier(ts_preclose) == pytest.approx(1.2)

    # 15:20 IST -> Expiry close rush (1.8x)
    ts_close = pd.Timestamp("2026-04-06 15:20:00", tz="Asia/Kolkata")
    assert get_tod_spread_multiplier(ts_close) == pytest.approx(1.8)

    # None / Weekend fallback
    assert get_tod_spread_multiplier(None) == pytest.approx(1.0)


def test_microstructural_slippage_tod_impact() -> None:
    """Test that open discovery (09:20) has strictly higher slippage than midday (12:00)."""
    model = MicrostructuralQueueSlippage(base_spread_bps=4.0, fallback_bps=0.0, min_ticks=1)

    slip_open = model.slippage_per_unit(
        segment=Segment.FUTURES,
        side=Side.BUY,
        price=24000.0,
        quantity=50,
        timestamp=pd.Timestamp("2026-04-06 09:20:00", tz="Asia/Kolkata"),
        execution_style=ExecutionStyle.AGGRESSIVE_CROSS,
    )

    slip_midday = model.slippage_per_unit(
        segment=Segment.FUTURES,
        side=Side.BUY,
        price=24000.0,
        quantity=50,
        timestamp=pd.Timestamp("2026-04-06 12:00:00", tz="Asia/Kolkata"),
        execution_style=ExecutionStyle.AGGRESSIVE_CROSS,
    )

    assert slip_open > slip_midday
    # Ratio should reflect 2.2 / 1.0 = 2.2x on the spread component
    assert slip_open / slip_midday == pytest.approx(2.2, rel=1e-2)


def test_execution_style_ordering() -> None:
    """Verify that AGGRESSIVE_CROSS > MIDPOINT_PEG > PASSIVE_JOIN for orders with market impact."""
    model = MicrostructuralQueueSlippage(base_spread_bps=3.0, impact_coef=0.10, min_ticks=1)
    ts = pd.Timestamp("2026-04-06 12:00:00", tz="Asia/Kolkata")

    slip_aggressive = model.slippage_per_unit(
        segment=Segment.EQ_DELIVERY,
        side=Side.BUY,
        price=2500.0,
        quantity=1000,
        atr=50.0,
        bar_volume=5000.0,
        timestamp=ts,
        execution_style=ExecutionStyle.AGGRESSIVE_CROSS,
    )

    slip_midpoint = model.slippage_per_unit(
        segment=Segment.EQ_DELIVERY,
        side=Side.BUY,
        price=2500.0,
        quantity=1000,
        atr=50.0,
        bar_volume=5000.0,
        timestamp=ts,
        execution_style=ExecutionStyle.MIDPOINT_PEG,
    )

    slip_passive = model.slippage_per_unit(
        segment=Segment.EQ_DELIVERY,
        side=Side.BUY,
        price=2500.0,
        quantity=1000,
        atr=50.0,
        bar_volume=5000.0,
        timestamp=ts,
        execution_style=ExecutionStyle.PASSIVE_JOIN,
    )

    assert slip_aggressive > slip_midpoint
    assert slip_midpoint > slip_passive
    assert slip_passive >= 0.0


def test_square_root_impact_scaling() -> None:
    """Verify market impact follows square-root law of order notional / bar volume."""
    model = MicrostructuralQueueSlippage(base_spread_bps=0.0, impact_coef=0.10, min_ticks=0)
    ts = pd.Timestamp("2026-04-06 12:00:00", tz="Asia/Kolkata")

    # Order 1: qty = 100
    slip_100 = model.slippage_per_unit(
        segment=Segment.EQ_DELIVERY,
        side=Side.BUY,
        price=1000.0,
        quantity=100,
        atr=20.0,
        bar_volume=10000.0,
        timestamp=ts,
        execution_style=ExecutionStyle.MIDPOINT_PEG,
    )

    # Order 2: qty = 400 (4x quantity -> sqrt(4) = 2x impact)
    slip_400 = model.slippage_per_unit(
        segment=Segment.EQ_DELIVERY,
        side=Side.BUY,
        price=1000.0,
        quantity=400,
        atr=20.0,
        bar_volume=10000.0,
        timestamp=ts,
        execution_style=ExecutionStyle.MIDPOINT_PEG,
    )

    assert slip_400 / slip_100 == pytest.approx(2.0, rel=1e-3)


def test_cost_calculator_integration() -> None:
    """Verify NSECostCalculator properly accepts bar_volume and execution_style."""
    model = MicrostructuralQueueSlippage()
    calc = NSECostCalculator(regime=CostRegime.CURRENT_2026, slippage_model=model)

    ts = pd.Timestamp("2026-04-06 09:20:00", tz="Asia/Kolkata")
    breakdown = calc.calculate_leg(
        segment=Segment.FUTURES,
        side=Side.BUY,
        price=24000.0,
        quantity=50,
        as_of=ts,
        bar_volume=2000.0,
        execution_style=ExecutionStyle.MIDPOINT_PEG,
    )

    assert breakdown.execution_style == ExecutionStyle.MIDPOINT_PEG
    assert breakdown.slippage > 0.0
    assert breakdown.effective_fill_price == pytest.approx(
        breakdown.price + (breakdown.slippage / breakdown.quantity), abs=1e-6
    )
