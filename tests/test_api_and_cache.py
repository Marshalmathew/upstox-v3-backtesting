"""Offline API contract, caching, calendar, calibration, and archiver tests."""

from __future__ import annotations

from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from archive_expired_fo import ArchiveConfig, ArchiveLockError, ExpiredFOArchiver, FileLock
from archive_expired_fo import main as archive_main
from calibrate_broker import UpstoxBrokerCalibrator
from fetch_candles import (
    UpstoxCandleFetcher,
    build_date_chunks,
    filter_contracts_atm_band,
    get_v2_expired_safe_chunk_days,
    get_v3_safe_chunk_days,
    infer_strike_step,
    normalize_candles,
    resample_ist_candles,
)
from nse_calendar import NSECalendar
from nse_costs_and_rolls import Segment, Side
from resolve_contracts import (
    ExpiredContractMeta,
    UpstoxAPIError,
    UpstoxContractResolver,
    encode_instrument_key,
    load_upstox_token,
)


def _patch_parquet_if_missing(monkeypatch) -> None:
    """Allow tests to run even in environments without pyarrow/fastparquet."""
    try:
        import pyarrow  # noqa: F401
        return
    except ImportError:
        pass
    try:
        import fastparquet  # noqa: F401
        return
    except ImportError:
        monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, index=False, **kw: self.to_pickle(path))
        monkeypatch.setattr(pd, "read_parquet", lambda path, **kw: pd.read_pickle(path))


def test_instrument_key_url_encoding():
    assert encode_instrument_key("NSE_EQ|INE002A01018") == "NSE_EQ%7CINE002A01018"
    assert encode_instrument_key("NSE_INDEX|Nifty 50") == "NSE_INDEX%7CNifty%2050"
    assert encode_instrument_key("NSE_FO|73507|24-04-2025") == "NSE_FO%7C73507%7C24-04-2025"


def test_token_preference_analytics_over_oauth(monkeypatch):
    monkeypatch.setenv("UPSTOX_ANALYTICS_TOKEN", "analytics_tok_123")
    monkeypatch.setenv("UPSTOX_ACCESS_TOKEN", "oauth_tok_456")
    assert load_upstox_token() == "analytics_tok_123"

    monkeypatch.delenv("UPSTOX_ANALYTICS_TOKEN", raising=False)
    assert load_upstox_token() == "oauth_tok_456"

    monkeypatch.delenv("UPSTOX_ACCESS_TOKEN", raising=False)
    with pytest.raises(EnvironmentError):
        load_upstox_token()


def test_v3_and_v2_chunk_limits_and_date_splitting():
    assert get_v3_safe_chunk_days("minutes", 1) == 28
    assert get_v3_safe_chunk_days("minutes", 15) == 28
    assert get_v3_safe_chunk_days("minutes", 30) == 85
    assert get_v3_safe_chunk_days("hours", 1) == 85
    assert get_v3_safe_chunk_days("days", 1) == 3285
    assert get_v3_safe_chunk_days("weeks", 1) is None

    for iv in ("1minute", "3minute", "5minute", "15minute"):
        assert get_v2_expired_safe_chunk_days(iv) == 28
    assert get_v2_expired_safe_chunk_days("30minute") == 85
    assert get_v2_expired_safe_chunk_days("day") == 365

    with pytest.raises(ValueError):
        get_v2_expired_safe_chunk_days("days")  # V3 syntax must be rejected on V2

    chunks = build_date_chunks(date(2026, 1, 1), date(2026, 3, 15), 28)
    assert len(chunks) == 3
    assert chunks[0] == (date(2026, 1, 1), date(2026, 1, 28))
    assert chunks[-1][1] == date(2026, 3, 15)


def test_normalize_candles_sorts_dedups_and_filters_ist_session():
    # Reverse chronological payload with duplicate & off-session ticks
    raw = [
        ["2026-04-23T15:35:00+05:30", 100.0, 101.0, 99.0, 100.5, 50, 0],
        ["2026-04-23T15:29:00+05:30", 100.0, 102.0, 99.5, 101.0, 500, 1000],
        ["2026-04-23T09:15:00+05:30", 99.0, 100.5, 98.5, 100.0, 800, 900],
        ["2026-04-23T09:15:00+05:30", 99.0, 100.5, 98.5, 100.0, 800, 900],
        ["2026-04-23T09:07:00+05:30", 98.0, 98.0, 98.0, 98.0, 20, 0],
    ]
    df = normalize_candles(raw, is_intraday=True, filter_regular_session=True)
    assert len(df) == 2
    assert df["timestamp"].is_monotonic_increasing
    assert str(df["timestamp"].dt.tz) == "Asia/Kolkata"

    # Malformed OHLC must raise ValueError
    bad_ohlc = [["2026-04-23T09:15:00+05:30", 100.0, 95.0, 90.0, 99.0, 100, 0]]
    with pytest.raises(ValueError, match="OHLC integrity violation"):
        normalize_candles(bad_ohlc, is_intraday=True)


def test_ist_session_anchored_resampling():
    ts_1m = pd.date_range("2026-04-23 09:15:00", periods=15, freq="1min", tz="Asia/Kolkata")
    df_1m = pd.DataFrame(
        {
            "timestamp": ts_1m,
            "open": np.arange(100.0, 115.0),
            "high": np.arange(101.0, 116.0),
            "low": np.arange(99.0, 114.0),
            "close": np.arange(100.5, 115.5),
            "volume": np.full(15, 100, dtype="int64"),
            "open_interest": np.arange(1000, 1015, dtype="int64"),
        }
    )
    df_5m = resample_ist_candles(df_1m, 5)
    assert len(df_5m) == 3
    assert list(df_5m["timestamp"].dt.strftime("%H:%M")) == ["09:15", "09:20", "09:25"]
    assert df_5m.loc[0, "open"] == 100.0
    assert df_5m.loc[0, "high"] == 105.0
    assert df_5m.loc[0, "low"] == 99.0
    assert df_5m.loc[0, "close"] == 104.5
    assert df_5m.loc[0, "volume"] == 500
    assert df_5m.loc[0, "open_interest"] == 1004


def test_atm_band_filtering_and_udapi1020_resampling_fallback(tmp_path: Path, monkeypatch):
    _patch_parquet_if_missing(monkeypatch)

    strikes = [23500 + 50 * i for i in range(21)]  # 23500..24500 step 50
    assert infer_strike_step(strikes) == 50.0

    mock_contracts = [
        ExpiredContractMeta(
            "NSE_INDEX|Nifty 50",
            f"NSE_FO|OPT_{k}_{ot}|23-04-2026",
            f"NIFTY {k} {ot} 23 APR 26",
            "2026-04-23",
            75,
            0.05,
            ot,
            float(k),
        )
        for k in strikes
        for ot in ("CE", "PE")
    ]
    band = filter_contracts_atm_band(mock_contracts, spot_min=23980.0, spot_max=24020.0, strikes_each_side=1)
    assert sorted({c.strike_price for c in band}) == [23900.0, 23950.0, 24000.0, 24050.0, 24100.0]

    class MockClient:
        def __init__(self):
            self.paths: list[str] = []

        def get_json(self, path, params=None):
            self.paths.append(path)
            if path.startswith("/v3/historical-candle/"):
                parts = path.strip("/").split("/")
                assert parts[-2] >= parts[-1], "to_date must precede from_date!"
                return {
                    "status": "success",
                    "data": {"candles": [["2026-04-23T00:00:00+05:30", 24000.0, 24020.0, 23980.0, 24010.0, 0, 0]]},
                }
            if "/v2/expired-instruments/historical-candle/" in path:
                parts = path.strip("/").split("/")
                assert parts[-2] >= parts[-1], "to_date must precede from_date!"
                if parts[-3] == "5minute":
                    raise UpstoxAPIError("Invalid interval", status_code=400, error_code="UDAPI1020")
                ts_list = pd.date_range("2026-04-23 09:15:00", periods=10, freq="1min", tz="Asia/Kolkata")
                candles = [[t.isoformat(), 100.0 + i, 102.0 + i, 99.0 + i, 101.0 + i, 100, 5000] for i, t in enumerate(ts_list)]
                candles.reverse()
                return {"status": "success", "data": {"candles": candles}}
            raise AssertionError(f"Unexpected path {path}")

    class MockResolver:
        def get_expired_expiries(self, u, *, from_date=None, to_date=None):
            return ["2026-04-23"]

        def get_expired_contracts(self, u, exp, *, contract_type="option"):
            return mock_contracts

    client = MockClient()
    fetcher = UpstoxCandleFetcher(client=client, data_root=tmp_path)
    df1, sum1 = fetcher.fetch_expired_option_chain(
        MockResolver(),
        "NSE_INDEX|Nifty 50",
        from_date="2026-04-20",
        to_date="2026-04-25",
        interval="5minute",
        strikes_each_side=1,
        max_contracts_this_run=4,
    )
    assert sum1["contracts_fetched_from_api"] == 4
    assert sum1["contracts_deferred_by_budget"] == 6
    assert len(df1) == 4 * 2

    # Resume second batch -> 4 cache hits + 6 remaining fetches
    df2, sum2 = fetcher.fetch_expired_option_chain(
        MockResolver(),
        "NSE_INDEX|Nifty 50",
        from_date="2026-04-20",
        to_date="2026-04-25",
        interval="5minute",
        strikes_each_side=1,
    )
    assert sum2["contracts_loaded_from_cache"] == 4
    assert sum2["contracts_fetched_from_api"] == 6
    assert sum2["skipped_dirty_contracts"] == []
    assert sum2["complete"] is True
    assert len(df2) == 10 * 2


def test_fetch_expired_option_chain_skips_dirty_contracts(tmp_path: Path):
    good = ExpiredContractMeta(
        "NSE_INDEX|Nifty 50", "NSE_FO|GOOD|2026-04-23", "NIFTY24000CE",
        "2026-04-23", 75, 0.05, "CE", 24000.0,
    )
    dirty = ExpiredContractMeta(
        "NSE_INDEX|Nifty 50", "NSE_FO|DIRTY|2026-04-23", "NIFTY24000PE",
        "2026-04-23", 75, 0.05, "PE", 24000.0,
    )

    class MockClient:
        def get_json(self, path, params=None):
            if "/v3/historical-candle/" in path:
                return {
                    "status": "success",
                    "data": {"candles": [["2026-04-22T00:00:00+05:30", 24000, 24050, 23950, 24010, 1000, 0]]},
                }
            if "/v2/expired-instruments/historical-candle/" in path:
                if "DIRTY" in path:
                    return {
                        "status": "success",
                        "data": {"candles": [["2026-04-22T00:00:00+05:30", 100.0, 105.0, 95.0, 102.0, -5, 1000]]},
                    }
                return {
                    "status": "success",
                    "data": {"candles": [["2026-04-22T00:00:00+05:30", 100.0, 105.0, 95.0, 102.0, 50, 1000]]},
                }
            raise AssertionError(f"Unexpected path {path}")

    class MockResolver:
        def get_expired_expiries(self, u, *, from_date=None, to_date=None):
            return ["2026-04-23"]

        def get_expired_contracts(self, u, exp, *, contract_type="option"):
            return [good, dirty]

    fetcher = UpstoxCandleFetcher(client=MockClient(), data_root=tmp_path)
    df, summary = fetcher.fetch_expired_option_chain(
        MockResolver(),
        "NSE_INDEX|Nifty 50",
        from_date="2026-04-20",
        to_date="2026-04-25",
        interval="day",
        strikes_each_side=1,
    )
    assert len(df) == 1
    assert df["trading_symbol"].iloc[0] == "NIFTY24000CE"
    assert len(summary["skipped_dirty_contracts"]) == 1
    assert summary["skipped_dirty_contracts"][0]["trading_symbol"] == "NIFTY24000PE"
    assert "negative volume" in summary["skipped_dirty_contracts"][0]["reason"]

    with pytest.raises(ValueError, match="negative volume"):
        fetcher.fetch_expired_option_chain(
            MockResolver(),
            "NSE_INDEX|Nifty 50",
            from_date="2026-04-20",
            to_date="2026-04-25",
            interval="day",
            strikes_each_side=1,
            skip_dirty_contracts=False,
        )


def test_nse_calendar_holidays_rolls_and_upstox_sync(tmp_path: Path):
    cal = NSECalendar(cache_dir=tmp_path, load_cached_syncs=False)
    assert not cal.is_trading_day("2026-05-28")  # Bakri Id
    assert not cal.is_trading_day("2026-04-03")  # Good Friday
    assert cal.is_trading_day("2026-11-08", include_special_sessions=True)
    assert not cal.is_trading_day("2026-11-08", include_special_sessions=False)

    # T-3 roll before May 28, 2026 snaps to May 27 -> T-3 = Fri May 22
    assert cal.get_roll_date("2026-05-28", days_before_expiry=3) == pd.Timestamp("2026-05-22")

    # Sync payload ignores SETTLEMENT_HOLIDAY while honoring TRADING_HOLIDAY
    sync_out = cal.ingest_upstox_holiday_payload(
        {
            "data": [
                {"date": "2027-01-26", "holiday_type": "TRADING_HOLIDAY", "closed_exchanges": ["NSE"]},
                {"date": "2027-02-19", "holiday_type": "SETTLEMENT_HOLIDAY", "closed_exchanges": []},
            ]
        }
    )
    assert sync_out["added_holidays"] == 1
    assert not cal.is_trading_day("2027-01-26")
    assert cal.is_trading_day("2027-02-19")


def test_broker_calibration_and_archiver_lockfile(tmp_path: Path):
    class MockChargesClient:
        def get_json(self, path, params=None):
            return {
                "status": "success",
                "data": {
                    "charges": {
                        "total": 546.47,
                        "brokerage": 20.0,
                        "taxes": {"gst": 7.07, "stt": 500.0, "stamp_duty": 0.0},
                        "other_taxes": {"transaction": 17.30, "clearing": 0.0, "ipft": 1.00, "sebi_turnover": 1.00},
                        "dp_plan": {"min_expense": 0.0},
                    }
                },
            }

        def post_json(self, path, json_body=None):
            return {"status": "success", "data": {"required_margin": 145000.0, "final_margin": 52000.0}}

    cal = UpstoxBrokerCalibrator(MockChargesClient())
    res_b = cal.compare_leg_costs(
        segment=Segment.FUTURES, side=Side.SELL, instrument_key="NSE_FO|NIFTY_FUT", price=1000.0, quantity=1000
    )
    assert res_b.within_tolerance and res_b.abs_diff_inr < 0.20

    res_m = cal.compare_basket_margin(
        instruments=[{"instrument_key": "A"}, {"instrument_key": "B"}],
        local_estimated_margin=50400.0,
    )
    assert res_m.within_tolerance and res_m.live_hedge_benefit_pct > 60.0

    # Lockfile blocks overlapping cron executions cleanly
    lock_path = tmp_path / ".archive.lock"
    with FileLock(lock_path, stale_seconds=3600), pytest.raises(ArchiveLockError):
        with FileLock(lock_path, stale_seconds=3600):
            pass


def test_fetch_candles_empty_cache_resample_naive_tz_and_date_guard(tmp_path: Path):
    # 1. resample_ist_candles must not shift tz-naive IST timestamps by +05:30
    naive_1m = pd.DataFrame({
        "timestamp": pd.date_range("2026-04-23 09:15:00", periods=5, freq="1min"),
        "open": [100.0] * 5,
        "high": [101.0] * 5,
        "low": [99.0] * 5,
        "close": [100.5] * 5,
        "volume": [10] * 5,
        "open_interest": [100] * 5,
    })
    res = resample_ist_candles(naive_1m, 5)
    assert len(res) == 1
    assert res["timestamp"].iloc[0].hour == 9 and res["timestamp"].iloc[0].minute == 15

    # 2. Empty cached V2 expired parquet must not trigger a repeat API call
    class CountingEmptyClient:
        def __init__(self):
            self.calls = 0

        def get_json(self, path, params=None):
            self.calls += 1
            return {"status": "success", "data": {"candles": []}}

    client = CountingEmptyClient()
    fetcher = UpstoxCandleFetcher(client=client, data_root=tmp_path)
    meta = ExpiredContractMeta(
        "NSE_INDEX|Nifty 50",
        "NSE_FO|OPT_99000_CE|23-04-2026",
        "NIFTY 99000 CE 23 APR 26",
        "2026-04-23",
        75,
        0.05,
        "CE",
        99000.0,
    )
    df1 = fetcher.fetch_v2_expired_contract("NSE_INDEX|Nifty 50", meta, from_date="2026-04-20", interval="day")
    df2 = fetcher.fetch_v2_expired_contract("NSE_INDEX|Nifty 50", meta, from_date="2026-04-20", interval="day")
    assert df1.empty and df2.empty
    assert client.calls == 1

    # 3. from_date > to_date in fetch_expired_option_chain raises ValueError
    with pytest.raises(ValueError, match="from_date"):
        fetcher.fetch_expired_option_chain(
            None,  # type: ignore[arg-type]
            "NSE_INDEX|Nifty 50",
            from_date="2026-05-01",
            to_date="2026-04-01",
        )


def test_resolve_active_equity_nan_isin_and_date_expiry_filter(tmp_path: Path):
    master = pd.DataFrame({
        "segment": ["NSE_EQ"],
        "instrument_key": ["NSE_EQ|INE002A01018"],
        "trading_symbol": ["RELIANCE"],
        "isin": [np.nan],
        "name": ["Reliance Industries"],
        "lot_size": [1],
        "tick_size": [0.05],
    })
    resolver = UpstoxContractResolver(data_root=tmp_path)
    eq = resolver.resolve_active_equity("reliance", master_df=master)
    assert eq["instrument_key"] == "NSE_EQ|INE002A01018"

    class MockExpiryClient:
        def get_json(self, path, params=None):
            return {"status": "success", "data": ["2026-03-26", "2026-04-30", "2026-05-28"]}

    r2 = UpstoxContractResolver(client=MockExpiryClient(), data_root=tmp_path)
    exps = r2.get_expired_expiries(
        "NSE_INDEX|Nifty 50",
        from_date=date(2026, 4, 1),  # type: ignore[arg-type]
        to_date=date(2026, 5, 1),    # type: ignore[arg-type]
    )
    assert exps == ["2026-04-30"]


def test_nse_calendar_utc_to_ist_date_conversion(tmp_path: Path):
    cal = NSECalendar(cache_dir=tmp_path, load_cached_syncs=False)
    # 2026-04-03 is Good Friday (holiday), 19:00 UTC is 2026-04-04 00:30 IST (Saturday)
    # 2026-04-02 19:00 UTC is 2026-04-03 00:30 IST (Good Friday -> closed!)
    ts_good_friday_ist = pd.Timestamp("2026-04-02 19:00:00", tz="UTC")
    assert not cal.is_trading_day(ts_good_friday_ist)

    # align_panel_to_calendar converts tz-aware UTC timestamps to IST before normalizing
    panel = pd.DataFrame({
        "date": [pd.Timestamp("2026-04-01 19:00:00", tz="UTC"), ts_good_friday_ist],
        "symbol": ["NIFTY", "NIFTY"],
        "close": [24000.0, 24000.0],
    })
    cleaned, summary = cal.align_panel_to_calendar(panel)
    assert len(cleaned) == 1
    assert cleaned["date"].iloc[0] == pd.Timestamp("2026-04-02")
    assert summary["dropped_non_trading_rows"] == 1


def test_archiver_deferred_futures_and_negative_budget(tmp_path: Path):
    with pytest.raises(ValueError, match="--max-contracts-per-run"):
        archive_main(["--max-contracts-per-run", "-1"])

    class MockArchClient:
        def get_json(self, path, params=None):
            if path.startswith("/v3/historical-candle/"):
                return {
                    "status": "success",
                    "data": {"candles": [["2026-04-20T00:00:00+05:30", 24000.0, 24050.0, 23950.0, 24010.0, 0, 0]]},
                }
            raise AssertionError(path)

    class MockArchResolver:
        def get_expired_expiries(self, u, *, from_date=None, to_date=None):
            return ["2026-04-30"]

        def get_expired_contracts(self, u, exp, *, contract_type="future"):
            return [
                ExpiredContractMeta(u, "NSE_FO|FUT1|30-04-2026", "NIFTY FUT 30 APR 26", "2026-04-30", 75, 0.05, "FUT")
            ]

    cfg = ArchiveConfig(
        data_root=tmp_path,
        underlyings=["NSE_INDEX|Nifty 50"],
        as_of_date=date(2026, 5, 1),
        include_futures=True,
        include_options=False,
        sync_holidays=False,
        max_contracts_per_run=0,
    )
    arch = ExpiredFOArchiver(cfg, client=MockArchClient(), resolver=MockArchResolver())
    summary = arch.run()
    assert summary.complete is False
    assert summary.total_deferred_by_budget == 1
    assert summary.underlyings[0].futures_deferred_budget == 1
    assert summary.underlyings[0].options_deferred_budget == 0
    state = arch._load_state()
    assert "NSE_INDEX|Nifty 50" not in state["coverage_by_underlying"]


def test_calibrate_broker_zero_final_margin_fails_tolerance():
    class ZeroMarginClient:
        def post_json(self, path, json_body=None):
            return {"status": "success", "data": {"required_margin": 0.0, "final_margin": 0.0}}

    cal = UpstoxBrokerCalibrator(ZeroMarginClient())
    res = cal.compare_basket_margin(
        instruments=[{"instrument_key": "A"}],
        local_estimated_margin=50_000.0,
    )
    assert res.within_tolerance is False
    assert res.rel_diff_pct == 100.0
