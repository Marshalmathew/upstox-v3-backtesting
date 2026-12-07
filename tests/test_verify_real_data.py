import numpy as np
import pandas as pd
from nse_calendar import NSECalendar
from verify_real_data import (
    FAIL,
    INFO,
    PASS,
    WARN,
    check_calendar,
    check_jumps,
    check_ohlc_integrity,
    load_bhavcopy_dir,
    normalize_daily,
    reconcile_with_bhavcopy,
    run_verification,
)

CAL = NSECalendar(load_cached_syncs=False)


def _frame(start="2024-01-01", end="2024-12-31", seed=0):
    days = CAL.trading_days(start, end)
    rng = np.random.default_rng(seed)
    close = 100 * np.cumprod(1 + rng.normal(0, 0.01, len(days)))
    return pd.DataFrame({"date": days, "open": close, "high": close * 1.01, "low": close * 0.99,
                         "close": close, "volume": 1000})


def _status(results, name):
    return next(r.status for r in results if r.name.startswith(name))


def test_clean_data_passes():
    df = _frame()
    assert all(r.status != FAIL for r in check_ohlc_integrity("X", df) + check_calendar("X", df, CAL))


def test_ohlc_violation_and_duplicates_fail():
    df = _frame()
    df.loc[5, "high"] = df.loc[5, "low"] * 0.5
    df = pd.concat([df, df.iloc[[10]]]).reset_index(drop=True)
    res = check_ohlc_integrity("X", df)
    assert _status(res, "OHLC ordering") == FAIL
    assert _status(res, "duplicate dates") == FAIL


def test_missing_days_detected():
    df = _frame().drop(index=range(50, 70)).reset_index(drop=True)
    res = check_calendar("X", df, CAL)
    assert _status(res, "missing NSE trading days") == FAIL


def test_weekend_bar_warns():
    df = _frame()
    df.loc[0, "date"] = pd.Timestamp("2024-01-06")  # Saturday
    assert _status(check_calendar("X", df, CAL), "bars on non-trading") == WARN


def test_jump_flagged():
    df = _frame()
    df.loc[100:, ["open", "high", "low", "close"]] *= 0.5
    assert _status(check_jumps("X", df), "single-day jumps") == WARN
    assert _status(check_jumps("X", _frame()), "single-day jumps") == PASS


def test_normalize_handles_tz_and_timestamp_column():
    df = _frame().rename(columns={"date": "timestamp"})
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize("Asia/Kolkata") + pd.Timedelta(hours=9)
    out = normalize_daily(df)
    assert out["date"].dt.tz is None and (out["date"].dt.hour == 0).all()


def _write_formats(tmp_path, df):
    d = df.tail(80)
    pd.DataFrame({"SYMBOL": "ABC", "SERIES": "EQ", "DATE1": d["date"].dt.strftime("%d-%b-%Y"),
                  "CLOSE_PRICE": d["close"]}).to_csv(tmp_path / "a.csv", index=False)
    return d


def test_bhavcopy_formats_load(tmp_path):
    d = _frame().tail(10)
    pd.DataFrame({"SYMBOL": "ABC", "SERIES": "EQ", "TIMESTAMP": d["date"].dt.strftime("%d-%b-%Y"),
                  "CLOSE": d["close"]}).to_csv(tmp_path / "old.csv", index=False)
    e = _frame().iloc[100:110]
    pd.DataFrame({"TckrSymb": "ABC", "SctySrs": "EQ", "TradDt": e["date"].dt.strftime("%Y-%m-%d"),
                  "ClsPric": e["close"]}).to_csv(tmp_path / "udiff.csv", index=False)
    pd.DataFrame({"TckrSymb": "ABC", "SctySrs": "BE", "TradDt": "2024-03-01", "ClsPric": 1}, index=[0]).to_csv(tmp_path / "be.csv", index=False)
    out = load_bhavcopy_dir(tmp_path, "ABC")
    assert len(out) == 20 and out["close"].gt(1).all()


def test_reconcile_exact_match_passes(tmp_path):
    df = _frame()
    _write_formats(tmp_path, df)
    res = reconcile_with_bhavcopy("ABC", df, load_bhavcopy_dir(tmp_path, "ABC"))
    assert _status(res, "recent closes") == PASS


def test_reconcile_detects_adjustment_step(tmp_path):
    nse = _frame()
    up = nse.copy()
    up.loc[up["date"] < "2024-07-01", "close"] /= 2  # upstox adjusted for a 1:2 split
    pd.DataFrame({"SYMBOL": "ABC", "SERIES": "EQ", "DATE1": nse["date"].dt.strftime("%d-%b-%Y"),
                  "CLOSE_PRICE": nse["close"]}).to_csv(tmp_path / "a.csv", index=False)
    res = reconcile_with_bhavcopy("ABC", up, load_bhavcopy_dir(tmp_path, "ABC"))
    assert _status(res, "recent closes") == PASS
    adj = next(r for r in res if r.name.startswith("price adjustment"))
    assert adj.status == INFO and "ratio changes 1" in adj.detail


def test_reconcile_mismatch_fails(tmp_path):
    nse = _frame()
    up = nse.copy()
    up["close"] *= 1.05
    pd.DataFrame({"SYMBOL": "ABC", "SERIES": "EQ", "DATE1": nse["date"].dt.strftime("%d-%b-%Y"),
                  "CLOSE_PRICE": nse["close"]}).to_csv(tmp_path / "a.csv", index=False)
    assert _status(reconcile_with_bhavcopy("ABC", up, load_bhavcopy_dir(tmp_path, "ABC")), "recent closes") == FAIL


def test_run_verification_end_to_end_with_failing_fetch(tmp_path):
    good = _frame()
    def fetch(key):
        if key == "bad":
            raise RuntimeError("401 Unauthorized")
        return good
    rep = run_verification({"GOOD": "g", "BAD": "bad"}, fetch, from_date="2024-01-01", output_dir=tmp_path / "o", calendar=CAL)
    assert rep.overall == FAIL
    assert any(r.instrument == "BAD" and r.status == FAIL for r in rep.results)
    assert (tmp_path / "o" / "verify_report.md").exists() and (tmp_path / "o" / "GOOD_daily.csv").exists()
    # CSV must be consumable by the quickstart
    assert {"date", "close", "symbol"} <= set(pd.read_csv(rep.csv_paths["GOOD"]).columns)


def test_reconcile_noisy_ratios_no_index_error_and_utc_normalize():
    df = _frame().head(25).copy()
    bhav = df[["date", "close"]].copy()
    # Every day has a slightly different ratio so no segment has >= 3 consecutive identical days
    df["close"] = df["close"] * np.linspace(1.01, 1.30, len(df))
    res = reconcile_with_bhavcopy("ABC", df, bhav)
    adj = next(r for r in res if r.name.startswith("price adjustment"))
    assert adj.status == WARN and "no stable" in adj.detail

    utc_df = pd.DataFrame({
        "timestamp": [pd.Timestamp("2024-01-01 19:00:00", tz="UTC")],
        "open": [100.0], "high": [101.0], "low": [99.0], "close": [100.5], "volume": [1000],
    })
    norm = normalize_daily(utc_df)
    assert norm["date"].iloc[0] == pd.Timestamp("2024-01-02")
