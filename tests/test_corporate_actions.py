import pandas as pd
import pytest
from audit_causality import detect_corporate_action_jumps
from backtest_engine import (
    ClockGatedDataHandler,
    EventDrivenEngine,
    PeriodicTrigger,
    RebalanceTargetWeightsAction,
    Strategy,
)
from corporate_actions import (
    CorporateActionLedger,
    CorporateActionRecord,
    CorporateActionType,
    compute_benchmark_tri,
    parse_nse_purpose,
)
from nse_costs_and_rolls import Segment


def test_parse_nse_purpose_dividends_splits_and_bonuses():
    atype, cash, mult = parse_nse_purpose("DIVIDEND - RS 12.50 PER SHARE")
    assert atype == CorporateActionType.DIVIDEND
    assert cash == 12.50
    assert mult == 1.0

    atype, cash, mult = parse_nse_purpose("INTERIM DIVIDEND - RS 28/- PER SHARE")
    assert atype == CorporateActionType.DIVIDEND
    assert cash == 28.0

    atype, cash, mult = parse_nse_purpose("BONUS 1:1")
    assert atype == CorporateActionType.BONUS
    assert mult == 2.0

    atype, cash, mult = parse_nse_purpose("BONUS 1:2")
    assert atype == CorporateActionType.BONUS
    assert mult == 1.5

    atype, cash, mult = parse_nse_purpose("SPLIT RS 10 TO RS 1")
    assert atype == CorporateActionType.SPLIT
    assert mult == 10.0


def test_corporate_action_ledger_dataframe_and_parquet(tmp_path):
    records = [
        CorporateActionRecord(
            symbol="RELIANCE",
            ex_date=pd.Timestamp("2024-08-19"),
            action_type=CorporateActionType.DIVIDEND,
            cash_amount=10.0,
            purpose="DIVIDEND - RS 10",
        ),
        CorporateActionRecord(
            symbol="TCS",
            ex_date=pd.Timestamp("2024-05-16"),
            action_type=CorporateActionType.DIVIDEND,
            cash_amount=28.0,
            purpose="FINAL DIVIDEND RS 28",
        ),
    ]
    ledger = CorporateActionLedger(records)
    assert len(ledger.get_actions("RELIANCE")) == 1
    assert len(ledger.get_actions("INFY")) == 0

    p = tmp_path / "ca.parquet"
    ledger.save_parquet(p)
    loaded = CorporateActionLedger.load_parquet(p)
    assert len(loaded.records) == 2
    assert loaded.records[0].symbol == "RELIANCE"
    assert loaded.records[0].cash_amount == 10.0


def test_compute_benchmark_tri_reinvests_dividends_on_ex_date():
    dates = pd.date_range("2024-01-01", periods=4, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "symbol": "ABC",
        "close": [100.0, 95.0, 105.0, 110.0],
    })
    # Dividend of Rs 5 on day 1 (so total return from day 0 to day 1 is (95 + 5)/100 = 1.0)
    records = [
        CorporateActionRecord(
            symbol="ABC",
            ex_date=dates[1],
            action_type=CorporateActionType.DIVIDEND,
            cash_amount=5.0,
        )
    ]
    tri_df = compute_benchmark_tri(df, records, initial_tri=100.0)
    # Day 0: 100
    # Day 1: 100 * (95 + 5)/100 = 100.0
    # Day 2: 100 * (105 / 95) = 110.526
    assert pytest.approx(tri_df["tri_close"].iloc[0]) == 100.0
    assert pytest.approx(tri_df["tri_close"].iloc[1]) == 100.0
    assert pytest.approx(tri_df["tri_close"].iloc[2]) == 100.0 * (105.0 / 95.0)


def test_detect_corporate_action_jumps_cross_referencing():
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    # Day 1 drops by 50% due to 1:1 bonus
    df = pd.DataFrame({
        "date": dates,
        "symbol": "ABC",
        "close": [200.0, 100.0, 102.0],
    })
    # Without corporate actions: jump is flagged and fails
    res, flagged = detect_corporate_action_jumps(df, fail_on_jumps=True)
    assert not res.passed
    assert len(flagged) == 1

    # With corporate action: jump is explained and passes
    ca_ledger = CorporateActionLedger([
        CorporateActionRecord(
            symbol="ABC",
            ex_date=dates[1],
            action_type=CorporateActionType.BONUS,
            ratio_multiplier=2.0,
            purpose="BONUS 1:1",
        )
    ])
    res_ca, flagged_ca = detect_corporate_action_jumps(df, fail_on_jumps=True, corporate_actions=ca_ledger)
    assert res_ca.passed
    assert flagged_ca["explanation"].iloc[0].startswith("bonus:")


def test_event_driven_engine_credits_dividends_to_cash_and_reconciles_rupee():
    dates = pd.date_range("2024-01-01", periods=5, freq="D")
    df = pd.DataFrame({
        "date": dates,
        "symbol": "ABC",
        "open": [100.0, 100.0, 95.0, 97.0, 100.0],
        "high": [102.0, 101.0, 96.0, 98.0, 101.0],
        "low": [99.0, 99.0, 94.0, 96.0, 99.0],
        "close": [100.0, 95.0, 97.0, 100.0, 102.0],
        "volume": [10000] * 5,
    })
    contracts_df = pd.DataFrame([{
        "date": dates[0],
        "symbol": "ABC",
        "contract": "ABC",
        "lot_size": 1,
        "tick_size": 0.05,
    }])
    dh = ClockGatedDataHandler(signal_df=df, execution_df=df, contracts_df=contracts_df)

    # Strategy buys 1000 shares on day 0
    def target_weights(ts, data_h, port):
        return {"ABC": 0.50}

    ca_ledger = CorporateActionLedger([
        CorporateActionRecord(
            symbol="ABC",
            ex_date=dates[2],  # ex-date on day 2
            action_type=CorporateActionType.DIVIDEND,
            cash_amount=5.0,
            purpose="DIVIDEND RS 5",
        )
    ])

    strat = Strategy(
        name="DividendTest",
        triggers=[PeriodicTrigger(cadence=1, actions=[RebalanceTargetWeightsAction(target_weights, segment=Segment.EQ_DELIVERY)])],
        initial_capital=1_000_000.0,
        corporate_actions=ca_ledger,
    )
    result = EventDrivenEngine().run(strat, dh)

    # Rupee reconciliation gap must be ~0
    assert abs(result.reconciliation["reconciliation_gap_inr"]) < 1e-6
    # Dividends received must be positive
    assert result.reconciliation["dividends_received_inr"] > 0
    # Dividend credit ledger entries exist
    div_entries = result.ledger[result.ledger["reason"] == "dividend_credit"] if "reason" in result.ledger.columns else result.ledger
    assert len(div_entries) > 0


def test_corporate_actions_empty_df_tz_ex_date_same_day_sum_and_bonus_zero():
    empty_tri = compute_benchmark_tri(pd.DataFrame(columns=["date", "symbol", "close"]))
    assert empty_tri.empty and "tri_close" in empty_tri.columns

    # Same-day interim + special dividends with tz-aware ex_date must sum and match
    dates = pd.date_range("2024-01-01", periods=3, freq="D")
    df = pd.DataFrame({"date": dates, "symbol": "ABC", "close": [100.0, 90.0, 90.0]})
    ex_tz = pd.Timestamp("2024-01-02", tz="Asia/Kolkata")
    recs = [
        CorporateActionRecord("ABC", ex_tz, CorporateActionType.DIVIDEND, cash_amount=6.0),
        CorporateActionRecord("ABC", ex_tz, CorporateActionType.DIVIDEND, cash_amount=4.0),
    ]
    tri_df = compute_benchmark_tri(df, recs, initial_tri=100.0)
    assert tri_df["tri_close"].iloc[1] == pytest.approx(100.0)

    atype, _, mult = parse_nse_purpose("BONUS 1:0")
    assert atype == CorporateActionType.BONUS and mult == 1.0
