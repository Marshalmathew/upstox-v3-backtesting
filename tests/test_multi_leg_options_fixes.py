"""Regression tests for multi-leg options, cross-expiry margin, atomic_group, MTM, clock, and ingestion fixes."""

from __future__ import annotations

from datetime import datetime

import pandas as pd
import pytest

from backtest_engine import (
    Action,
    ClockGatedDataHandler,
    EventDrivenEngine,
    NSEMarginModel,
    OrderIntent,
    PortfolioState,
    Position,
    Strategy,
    Trigger,
)
from fetch_candles import IST_TZ, align_offgrid_intraday_timestamps
from nse_costs_and_rolls import (
    CostRegime,
    NSECostCalculator,
    OptionType,
    Segment,
    Side,
)


class _OneShotTrigger(Trigger):
    def __init__(self, fire_ts: pd.Timestamp, actions: list[Action]) -> None:
        self.fire_ts = fire_ts.tz_localize(None) if fire_ts.tzinfo is not None else fire_ts
        self.actions = actions
        self.fired = False

    def triggered(self, ts: pd.Timestamp, data_handler: ClockGatedDataHandler, portfolio: PortfolioState) -> bool:
        if not self.fired and ts == self.fire_ts:
            self.fired = True
            return True
        return False


class _StaticAction(Action):
    def __init__(self, intents_fn) -> None:
        self._intents_fn = intents_fn

    def generate_orders(
        self, ts: pd.Timestamp, data_handler: ClockGatedDataHandler, portfolio: PortfolioState
    ) -> list[OrderIntent]:
        return self._intents_fn(ts)


def _make_intraday_spot_and_contracts(
    timestamps: list[pd.Timestamp],
    contracts_spec: list[dict],
    missing_bars: set[tuple[pd.Timestamp, str]] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    missing_bars = missing_bars or set()
    spot_rows = [
        {
            "timestamp": ts,
            "symbol": "NIFTY",
            "contract": "NIFTY_SPOT",
            "open": 25000.0,
            "high": 25020.0,
            "low": 24980.0,
            "close": 25000.0,
            "volume": 100_000,
        }
        for ts in timestamps
    ]
    c_rows = []
    for ts in timestamps:
        for spec in contracts_spec:
            if (ts, spec["contract"]) in missing_bars:
                continue
            c_rows.append(
                {
                    "timestamp": ts,
                    "symbol": "NIFTY",
                    "contract": spec["contract"],
                    "open": spec["price"],
                    "high": spec["price"] + 5.0,
                    "low": max(0.05, spec["price"] - 5.0),
                    "close": spec["price"],
                    "volume": 50_000,
                    "lot_size": spec.get("lot_size", 75),
                    "tick_size": 0.05,
                    "expiry": spec["expiry"],
                    "strike_price": spec["strike"],
                    "option_type": spec["option_type"],
                }
            )
    return pd.DataFrame(spot_rows), pd.DataFrame(c_rows)


def test_cross_expiry_margin_pairing_and_unmatched_quantity():
    model = NSEMarginModel(option_short_margin_pct=0.14, hedged_spread_margin_credit=0.65)
    front_exp = pd.Timestamp("2026-06-04")
    next_exp = pd.Timestamp("2026-06-11")
    far_exp = pd.Timestamp("2026-06-18")
    spot_map = {"NIFTY": 25000.0}

    # 1. Calendar spread: long in next_exp, short in front_exp -> 35% hedged margin
    positions_cal = {
        "LONG_NEXT": Position(
            symbol="NIFTY",
            contract="LONG_NEXT",
            segment=Segment.OPTIONS,
            quantity=75,
            lot_size=75,
            avg_entry_price=200.0,
            last_mark_price=200.0,
            expiry=next_exp,
            strike_price=25000.0,
            option_type=OptionType.CE,
        ),
        "SHORT_FRONT": Position(
            symbol="NIFTY",
            contract="SHORT_FRONT",
            segment=Segment.OPTIONS,
            quantity=-75,
            lot_size=75,
            avg_entry_price=120.0,
            last_mark_price=120.0,
            expiry=front_exp,
            strike_price=25000.0,
            option_type=OptionType.CE,
        ),
    }
    margins_cal = model.compute_portfolio_margins(positions_cal, spot_map)
    expected_hedged_1lot = 75 * 25000.0 * 0.14 * (1.0 - 0.65)
    assert margins_cal["LONG_NEXT"] == 0.0
    assert margins_cal["SHORT_FRONT"] == pytest.approx(expected_hedged_1lot)

    # 2. Reverse calendar: long.expiry < short.expiry -> 100% naked margin
    positions_rev = {
        "LONG_FRONT": Position(
            symbol="NIFTY",
            contract="LONG_FRONT",
            segment=Segment.OPTIONS,
            quantity=75,
            lot_size=75,
            avg_entry_price=120.0,
            last_mark_price=120.0,
            expiry=front_exp,
            strike_price=25000.0,
            option_type=OptionType.CE,
        ),
        "SHORT_NEXT": Position(
            symbol="NIFTY",
            contract="SHORT_NEXT",
            segment=Segment.OPTIONS,
            quantity=-75,
            lot_size=75,
            avg_entry_price=200.0,
            last_mark_price=200.0,
            expiry=next_exp,
            strike_price=25000.0,
            option_type=OptionType.CE,
        ),
    }
    margins_rev = model.compute_portfolio_margins(positions_rev, spot_map)
    expected_naked_1lot = 75 * 25000.0 * 0.14
    assert margins_rev["SHORT_NEXT"] == pytest.approx(expected_naked_1lot)

    # 3. Unmatched quantity tracking: 1 long lot in far_exp, 2 short lots across front_exp & next_exp
    positions_excess = {
        "LONG_FAR": Position(
            symbol="NIFTY",
            contract="LONG_FAR",
            segment=Segment.OPTIONS,
            quantity=75,
            lot_size=75,
            avg_entry_price=250.0,
            last_mark_price=250.0,
            expiry=far_exp,
            strike_price=25000.0,
            option_type=OptionType.PE,
        ),
        "SHORT_FRONT": Position(
            symbol="NIFTY",
            contract="SHORT_FRONT",
            segment=Segment.OPTIONS,
            quantity=-75,
            lot_size=75,
            avg_entry_price=100.0,
            last_mark_price=100.0,
            expiry=front_exp,
            strike_price=25000.0,
            option_type=OptionType.PE,
        ),
        "SHORT_NEXT": Position(
            symbol="NIFTY",
            contract="SHORT_NEXT",
            segment=Segment.OPTIONS,
            quantity=-75,
            lot_size=75,
            avg_entry_price=150.0,
            last_mark_price=150.0,
            expiry=next_exp,
            strike_price=25000.0,
            option_type=OptionType.PE,
        ),
    }
    margins_ex = model.compute_portfolio_margins(positions_excess, spot_map)
    # Exactly 1 short lot is hedged and 1 short lot is naked
    assert (margins_ex["SHORT_FRONT"] + margins_ex["SHORT_NEXT"]) == pytest.approx(
        expected_hedged_1lot + expected_naked_1lot
    )
    assert model.unmatched_long_hedge_qty(positions_excess, "NIFTY", front_exp, OptionType.PE) == 0


def test_atomic_group_rejects_on_missing_bar_and_margin_breach():
    ts_list = [
        pd.Timestamp("2026-06-01 09:15:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:20:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:25:00", tz=IST_TZ),
    ]
    front_exp = pd.Timestamp("2026-06-04")
    next_exp = pd.Timestamp("2026-06-11")
    specs = [
        {"contract": "L_CE", "price": 150.0, "expiry": next_exp, "strike": 25200.0, "option_type": OptionType.CE},
        {"contract": "S_CE", "price": 100.0, "expiry": front_exp, "strike": 25200.0, "option_type": OptionType.CE},
        {"contract": "L_PE", "price": 150.0, "expiry": next_exp, "strike": 24800.0, "option_type": OptionType.PE},
        {"contract": "S_PE", "price": 100.0, "expiry": front_exp, "strike": 24800.0, "option_type": OptionType.PE},
    ]

    def _build_intents(sig_ts: pd.Timestamp) -> list[OrderIntent]:
        return [
            OrderIntent(
                signal_timestamp=sig_ts, symbol="NIFTY", segment=Segment.OPTIONS,
                explicit_side=Side.BUY, explicit_quantity=75, explicit_contract="L_CE",
                explicit_lot_size=75, expiry=next_exp, strike_price=25200.0,
                option_type=OptionType.CE, atomic_group="dd_entry",
            ),
            OrderIntent(
                signal_timestamp=sig_ts, symbol="NIFTY", segment=Segment.OPTIONS,
                explicit_side=Side.SELL, explicit_quantity=75, explicit_contract="S_CE",
                explicit_lot_size=75, expiry=front_exp, strike_price=25200.0,
                option_type=OptionType.CE, atomic_group="dd_entry",
            ),
            OrderIntent(
                signal_timestamp=sig_ts, symbol="NIFTY", segment=Segment.OPTIONS,
                explicit_side=Side.BUY, explicit_quantity=75, explicit_contract="L_PE",
                explicit_lot_size=75, expiry=next_exp, strike_price=24800.0,
                option_type=OptionType.PE, atomic_group="dd_entry",
            ),
            OrderIntent(
                signal_timestamp=sig_ts, symbol="NIFTY", segment=Segment.OPTIONS,
                explicit_side=Side.SELL, explicit_quantity=75, explicit_contract="S_PE",
                explicit_lot_size=75, expiry=front_exp, strike_price=24800.0,
                option_type=OptionType.PE, atomic_group="dd_entry",
            ),
        ]

    # Case 1: 1 of 4 legs missing at fill_ts (09:20) -> 0 legs filled
    spot_df, c_df = _make_intraday_spot_and_contracts(
        ts_list, specs, missing_bars={(ts_list[1], "S_PE")}
    )
    dh1 = ClockGatedDataHandler(spot_df, spot_df, contracts_df=c_df, spot_df=spot_df, timeline_from_signal_only=True)
    strat1 = Strategy(
        name="atomic_missing_bar",
        initial_capital=1_000_000.0,
        triggers=[_OneShotTrigger(ts_list[0], [_StaticAction(_build_intents)])],
        cost_calculator=NSECostCalculator(CostRegime.CURRENT_2026),
        margin_model=NSEMarginModel(max_margin_utilization=0.95),
    )
    res1 = EventDrivenEngine().run(strat1, dh1)
    assert res1.ledger.empty

    # Case 2: Margin breach (capital too small for 2 hedged short lots) -> 0 legs filled
    spot_df2, c_df2 = _make_intraday_spot_and_contracts(ts_list, specs)
    dh2 = ClockGatedDataHandler(spot_df2, spot_df2, contracts_df=c_df2, spot_df=spot_df2, timeline_from_signal_only=True)
    strat2 = Strategy(
        name="atomic_margin_breach",
        initial_capital=100_000.0,  # Hedged margin for 2 lots ~ 183,750 > 95% of 100k
        triggers=[_OneShotTrigger(ts_list[0], [_StaticAction(_build_intents)])],
        cost_calculator=NSECostCalculator(CostRegime.CURRENT_2026),
        margin_model=NSEMarginModel(max_margin_utilization=0.95),
    )
    res2 = EventDrivenEngine().run(strat2, dh2)
    assert res2.ledger.empty

    # Case 3: Tight margin right near 95% cap -> all 4 legs fill atomically & gap == 0
    # Default option_short_margin_pct=0.20, hedged_spread_margin_credit=0.65
    # -> hedged margin for 2 short lots = 2 * 75 * 25000 * 0.20 * 0.35 = 262,500
    # With initial_capital = 276,600, 95% = 262,770 (fits 262,500 even after ~150 entry friction)
    dh3 = ClockGatedDataHandler(spot_df2, spot_df2, contracts_df=c_df2, spot_df=spot_df2, timeline_from_signal_only=True)
    strat3 = Strategy(
        name="atomic_tight_cap",
        initial_capital=276_600.0,
        triggers=[_OneShotTrigger(ts_list[0], [_StaticAction(_build_intents)])],
        cost_calculator=NSECostCalculator(CostRegime.CURRENT_2026),
        margin_model=NSEMarginModel(max_margin_utilization=0.95),
    )
    res3 = EventDrivenEngine().run(strat3, dh3)
    assert len(res3.ledger) == 4
    assert abs(res3.reconciliation["reconciliation_gap_inr"]) < 1e-6


def test_mark_to_market_options_missing_bar_uses_last_mark_not_spot():
    ts_list = [
        pd.Timestamp("2026-06-01 09:15:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:20:00", tz=IST_TZ),
    ]
    exp = pd.Timestamp("2026-06-04")
    specs = [
        {"contract": "OPT_CE", "price": 100.0, "expiry": exp, "strike": 25000.0, "option_type": OptionType.CE},
    ]
    # Drop OPT_CE at 09:20 while spot is 25000.0
    spot_df, c_df = _make_intraday_spot_and_contracts(
        ts_list, specs, missing_bars={(ts_list[1], "OPT_CE")}
    )
    dh = ClockGatedDataHandler(spot_df, spot_df, contracts_df=c_df, spot_df=spot_df, timeline_from_signal_only=True)
    dh.set_clock(ts_list[1], "close")

    portfolio = PortfolioState(
        initial_capital=500_000.0,
        margin_model=NSEMarginModel(),
    )
    portfolio.positions["OPT_CE"] = Position(
        symbol="NIFTY",
        contract="OPT_CE",
        segment=Segment.OPTIONS,
        quantity=75,
        lot_size=75,
        avg_entry_price=100.0,
        last_mark_price=100.0,
        expiry=exp,
        strike_price=25000.0,
        option_type=OptionType.CE,
    )
    pnl = portfolio.mark_to_market(dh)
    assert portfolio.positions["OPT_CE"].last_mark_price == 100.0
    assert pnl == 0.0


def test_timeline_from_signal_only_ignores_offgrid_contract_bars():
    sig_ts = [
        pd.Timestamp("2026-06-01 09:15:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:20:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:25:00", tz=IST_TZ),
        pd.Timestamp("2026-06-01 09:30:00", tz=IST_TZ),
    ]
    spot_df = pd.DataFrame(
        {
            "timestamp": sig_ts,
            "symbol": "NIFTY",
            "contract": "NIFTY_SPOT",
            "open": 25000.0,
            "high": 25010.0,
            "low": 24990.0,
            "close": 25000.0,
            "volume": 100_000,
        }
    )
    # Contract has an off-grid 09:26 bar
    c_df = pd.DataFrame(
        {
            "timestamp": [
                pd.Timestamp("2026-06-01 09:15:00", tz=IST_TZ),
                pd.Timestamp("2026-06-01 09:26:00", tz=IST_TZ),
            ],
            "symbol": "NIFTY",
            "contract": "OFFGRID_OPT",
            "open": 100.0,
            "high": 105.0,
            "low": 95.0,
            "close": 102.0,
            "volume": 10_000,
            "lot_size": 75,
            "tick_size": 0.05,
        }
    )

    dh_default = ClockGatedDataHandler(spot_df, spot_df, contracts_df=c_df, spot_df=spot_df)
    assert pd.Timestamp("2026-06-01 09:26:00") in dh_default.calendar

    dh_sig = ClockGatedDataHandler(
        spot_df, spot_df, contracts_df=c_df, spot_df=spot_df, timeline_from_signal_only=True
    )
    assert pd.Timestamp("2026-06-01 09:26:00") not in dh_sig.calendar
    assert len(dh_sig.calendar) == 4


def test_expiry_square_off_fallback_counter():
    ts_list = [
        pd.Timestamp("2026-06-04 09:15:00", tz=IST_TZ),
        pd.Timestamp("2026-06-04 09:20:00", tz=IST_TZ),
        pd.Timestamp("2026-06-04 15:20:00", tz=IST_TZ),
    ]
    exp = pd.Timestamp("2026-06-04")
    specs = [
        {"contract": "EXP_CE", "price": 50.0, "expiry": exp, "strike": 25000.0, "option_type": OptionType.CE},
    ]
    # Missing bar at 15:20 square-off time
    spot_df, c_df = _make_intraday_spot_and_contracts(
        ts_list, specs, missing_bars={(ts_list[2], "EXP_CE")}
    )
    dh = ClockGatedDataHandler(spot_df, spot_df, contracts_df=c_df, spot_df=spot_df, timeline_from_signal_only=True)
    strat = Strategy(
        name="exp_sq_fallback",
        initial_capital=500_000.0,
        triggers=[
            _OneShotTrigger(
                ts_list[0],
                [
                    _StaticAction(
                        lambda sig_ts: [
                            OrderIntent(
                                signal_timestamp=sig_ts,
                                symbol="NIFTY",
                                segment=Segment.OPTIONS,
                                explicit_side=Side.BUY,
                                explicit_quantity=75,
                                explicit_contract="EXP_CE",
                                explicit_lot_size=75,
                                expiry=exp,
                                strike_price=25000.0,
                                option_type=OptionType.CE,
                            )
                        ]
                    )
                ],
            )
        ],
        cost_calculator=NSECostCalculator(CostRegime.CURRENT_2026),
        margin_model=NSEMarginModel(),
    )
    res = EventDrivenEngine().run(strat, dh)
    assert res.expiry_square_off_fallbacks == 1
    assert res.stats_counters["expiry_square_off_fallbacks"] == 1
    assert abs(res.reconciliation["reconciliation_gap_inr"]) < 1e-6


def test_align_offgrid_intraday_timestamps_causal():
    df = pd.DataFrame(
        {
            "timestamp": [
                datetime(2026, 6, 1, 9, 15),
                datetime(2026, 6, 1, 9, 16),
                datetime(2026, 6, 1, 9, 21),
            ],
            "open": [100.0, 101.0, 102.0],
            "high": [105.0, 106.0, 107.0],
            "low": [99.0, 100.0, 101.0],
            "close": [102.0, 103.0, 104.0],
            "volume": [10, 20, 30],
            "open_interest": [100, 100, 100],
        }
    )
    aligned = align_offgrid_intraday_timestamps(df, 5)
    ts_strs = [t.strftime("%H:%M") for t in aligned["timestamp"]]
    # 09:15 unchanged; 09:16 ([09:16, 09:21)) -> 09:25; 09:21 ([09:21, 09:26)) -> 09:30
    assert ts_strs == ["09:15", "09:25", "09:30"]


def test_brokerage_override_zero():
    calc = NSECostCalculator(CostRegime.CURRENT_2026, brokerage_override=0.0)
    leg = calc.calculate_leg(Segment.OPTIONS, Side.BUY, price=100.0, quantity=75)
    assert leg.brokerage == 0.0
    assert leg.stamp_duty > 0.0
