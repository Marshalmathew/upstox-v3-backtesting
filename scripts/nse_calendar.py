"""Canonical NSE Equities & F&O Trading Calendar (2016-2026+ with Upstox live sync).

Implements Milestone 4.1 calendar hygiene:
- Embedded NSE Capital Market / F&O trading holiday table (2016-2026), including
  verified 2025 & 2026 exchange circulars and special sessions (Diwali Muhurat
  trading & Budget-day Saturday sessions).
- Optional live sync and local JSON caching via Upstox `GET /v2/market/holidays`:
    * Marks `TRADING_HOLIDAY` where `"NSE"` is in `closed_exchanges` as closed.
    * Marks `SPECIAL_TIMING` where `"NSE"` is in `open_exchanges` as a special
      trading session (preserving session start/end timestamps).
    * Ignores `SETTLEMENT_HOLIDAY` (NSE trading remains open on settlement holidays).
- Exact trading-day arithmetic (`shift_trading_days`, `trading_days`,
  `count_trading_days`) for `T-N` futures rolls and `align_panel_to_calendar()`.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Any

import pandas as pd

try:
    from resolve_contracts import UpstoxHTTPClient
except ImportError:
    UpstoxHTTPClient = Any  # type: ignore[misc,assignment]


# ---------------------------------------------------------------------------
# Embedded Historical NSE Equity & F&O Weekday Trading Holidays (2016 - 2026)
# ---------------------------------------------------------------------------
# Note: Only weekday full closures are listed here (weekends are closed by
# default unless explicitly listed in NSE_SPECIAL_SESSIONS).
# Diwali Laxmi Pujan falls on a trading holiday with a 1-hour Muhurat session;
# dates with Muhurat sessions are tracked in `NSE_SPECIAL_SESSIONS`.

NSE_WEEKDAY_HOLIDAYS: dict[int, set[str]] = {
    2016: {
        "2016-01-26", "2016-03-07", "2016-03-24", "2016-03-25", "2016-04-14",
        "2016-04-15", "2016-04-19", "2016-07-06", "2016-08-15", "2016-09-05",
        "2016-09-13", "2016-10-11", "2016-10-12", "2016-10-31", "2016-11-14",
    },
    2017: {
        "2017-01-26", "2017-02-24", "2017-03-13", "2017-04-04", "2017-04-14",
        "2017-05-01", "2017-06-26", "2017-08-15", "2017-08-25", "2017-10-02",
        "2017-10-19", "2017-10-20", "2017-12-25",
    },
    2018: {
        "2018-01-26", "2018-02-13", "2018-03-02", "2018-03-29", "2018-03-30",
        "2018-05-01", "2018-08-15", "2018-08-22", "2018-09-13", "2018-09-20",
        "2018-10-02", "2018-10-18", "2018-11-07", "2018-11-08", "2018-11-23",
        "2018-12-25",
    },
    2019: {
        "2019-03-04", "2019-03-21", "2019-04-17", "2019-04-19", "2019-04-29",
        "2019-05-01", "2019-06-05", "2019-08-12", "2019-08-15", "2019-09-02",
        "2019-09-10", "2019-10-02", "2019-10-08", "2019-10-21", "2019-10-28",
        "2019-11-12", "2019-12-25",
    },
    2020: {
        "2020-02-21", "2020-03-10", "2020-04-02", "2020-04-06", "2020-04-10",
        "2020-04-14", "2020-05-01", "2020-05-25", "2020-10-02", "2020-11-16",
        "2020-11-30", "2020-12-25",
    },
    2021: {
        "2021-01-26", "2021-03-11", "2021-03-29", "2021-04-02", "2021-04-14",
        "2021-04-21", "2021-05-13", "2021-07-21", "2021-08-19", "2021-09-10",
        "2021-10-15", "2021-11-04", "2021-11-05", "2021-11-19",
    },
    2022: {
        "2022-01-26", "2022-03-01", "2022-03-18", "2022-04-14", "2022-04-15",
        "2022-05-03", "2022-08-09", "2022-08-15", "2022-08-31", "2022-10-05",
        "2022-10-24", "2022-10-26", "2022-11-08",
    },
    2023: {
        "2023-01-26", "2023-03-07", "2023-03-30", "2023-04-04", "2023-04-07",
        "2023-04-14", "2023-05-01", "2023-06-29", "2023-08-15", "2023-09-19",
        "2023-10-02", "2023-10-24", "2023-11-14", "2023-11-27", "2023-12-25",
    },
    2024: {
        "2024-01-22", "2024-01-26", "2024-03-08", "2024-03-25", "2024-03-29",
        "2024-04-11", "2024-04-17", "2024-05-01", "2024-05-20", "2024-06-17",
        "2024-07-17", "2024-08-15", "2024-10-02", "2024-11-01", "2024-11-15",
        "2024-11-20", "2024-12-25",
    },
    2025: {
        "2025-02-26", "2025-03-14", "2025-03-31", "2025-04-10", "2025-04-14",
        "2025-04-18", "2025-05-01", "2025-08-15", "2025-08-27", "2025-10-02",
        "2025-10-21", "2025-10-22", "2025-11-05", "2025-12-25",
    },
    2026: {
        "2026-01-15", "2026-01-26", "2026-03-03", "2026-03-26", "2026-03-31",
        "2026-04-03", "2026-04-14", "2026-05-01", "2026-05-28", "2026-06-26",
        "2026-09-14", "2026-10-02", "2026-10-20", "2026-11-10", "2026-11-24",
        "2026-12-25",
    },
}


@dataclass(frozen=True)
class SpecialSession:
    session_date: date
    description: str
    open_time: dt_time = dt_time(18, 15)
    close_time: dt_time = dt_time(19, 15)
    is_muhurat: bool = True


# Notable special sessions (Diwali Muhurat trading + special Saturday sessions)
NSE_DEFAULT_SPECIAL_SESSIONS: dict[str, SpecialSession] = {
    "2016-10-30": SpecialSession(date(2016, 10, 30), "Diwali Muhurat Trading"),
    "2017-10-19": SpecialSession(date(2017, 10, 19), "Diwali Muhurat Trading"),
    "2018-11-07": SpecialSession(date(2018, 11, 7), "Diwali Muhurat Trading"),
    "2019-10-27": SpecialSession(date(2019, 10, 27), "Diwali Muhurat Trading"),
    "2020-02-01": SpecialSession(date(2020, 2, 1), "Union Budget Special Session", dt_time(9, 15), dt_time(15, 30), False),
    "2020-11-14": SpecialSession(date(2020, 11, 14), "Diwali Muhurat Trading"),
    "2021-11-04": SpecialSession(date(2021, 11, 4), "Diwali Muhurat Trading"),
    "2022-10-24": SpecialSession(date(2022, 10, 24), "Diwali Muhurat Trading"),
    "2023-11-12": SpecialSession(date(2023, 11, 12), "Diwali Muhurat Trading"),
    "2024-01-20": SpecialSession(date(2024, 1, 20), "NSE Special Live Trading Session", dt_time(9, 15), dt_time(15, 30), False),
    "2024-03-02": SpecialSession(date(2024, 3, 2), "NSE Disaster Recovery Special Session", dt_time(9, 15), dt_time(12, 30), False),
    "2024-05-18": SpecialSession(date(2024, 5, 18), "NSE Disaster Recovery Special Session", dt_time(9, 15), dt_time(12, 30), False),
    "2024-11-01": SpecialSession(date(2024, 11, 1), "Diwali Muhurat Trading"),
    "2025-02-01": SpecialSession(date(2025, 2, 1), "Union Budget Special Session", dt_time(9, 15), dt_time(15, 30), False),
    "2025-10-21": SpecialSession(date(2025, 10, 21), "Diwali Muhurat Trading"),
    "2026-11-08": SpecialSession(date(2026, 11, 8), "Diwali Muhurat Trading"),
}


def _to_date(d: str | date | datetime | pd.Timestamp) -> date:
    if isinstance(d, date) and not isinstance(d, datetime):
        return d
    ts = pd.Timestamp(d)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata")
    return ts.date()


class NSECalendar:
    """Canonical NSE Equity & F&O trading calendar with Upstox `/v2/market/holidays` sync."""

    def __init__(
        self,
        *,
        extra_holidays: Iterable[str | date] = (),
        extra_special_sessions: Iterable[SpecialSession] = (),
        cache_dir: str | Path = "data/raw/metadata/holidays",
        load_cached_syncs: bool = True,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self._holidays: set[date] = set()
        for year_set in NSE_WEEKDAY_HOLIDAYS.values():
            for ds in year_set:
                self._holidays.add(date.fromisoformat(ds))
        for d in extra_holidays:
            self._holidays.add(_to_date(d))

        self._special_sessions: dict[date, SpecialSession] = {
            s.session_date: s for s in NSE_DEFAULT_SPECIAL_SESSIONS.values()
        }
        for sp in extra_special_sessions:
            self._special_sessions[sp.session_date] = sp

        if load_cached_syncs and self.cache_dir.exists():
            for fp in sorted(self.cache_dir.glob("upstox_holidays_*.json")):
                try:
                    payload = json.loads(fp.read_text(encoding="utf-8"))
                    self.ingest_upstox_holiday_payload(payload)
                except (ValueError, KeyError):
                    continue

    # ------------------------------------------------------------------
    # Live Upstox `/v2/market/holidays` Sync
    # ------------------------------------------------------------------

    def ingest_upstox_holiday_payload(self, payload: dict[str, Any]) -> dict[str, int]:
        """Parse an Upstox `/v2/market/holidays` response into NSE holidays & special sessions."""
        items = payload.get("data") or []
        added_holidays = 0
        added_specials = 0

        for item in items:
            raw_date = item.get("date")
            if not raw_date:
                continue
            dt_val = date.fromisoformat(str(raw_date)[:10])
            htype = str(item.get("holiday_type", "")).upper()
            desc = str(item.get("description", ""))
            closed = {str(x).upper() for x in (item.get("closed_exchanges") or [])}
            open_list = item.get("open_exchanges") or []
            open_nse = [
                o for o in open_list
                if isinstance(o, dict) and str(o.get("exchange", "")).upper() in ("NSE", "NFO")
            ]

            if htype == "SETTLEMENT_HOLIDAY":
                # NSE trading stays open on clearing/settlement-only holidays
                continue

            if htype == "SPECIAL_TIMING" or open_nse:
                if open_nse:
                    o0 = open_nse[0]
                    st_ms = o0.get("start_time")
                    en_ms = o0.get("end_time")
                    if st_ms and en_ms:
                        st_dt = pd.Timestamp(int(st_ms), unit="ms", tz="UTC").tz_convert("Asia/Kolkata")
                        en_dt = pd.Timestamp(int(en_ms), unit="ms", tz="UTC").tz_convert("Asia/Kolkata")
                        o_t, c_t = st_dt.time(), en_dt.time()
                    else:
                        o_t, c_t = dt_time(18, 15), dt_time(19, 15)
                    self._special_sessions[dt_val] = SpecialSession(
                        session_date=dt_val,
                        description=desc or "NSE Special Session",
                        open_time=o_t,
                        close_time=c_t,
                        is_muhurat=("muhurat" in desc.lower() or "diwali" in desc.lower()),
                    )
                    added_specials += 1
                continue

            if htype == "TRADING_HOLIDAY" and ("NSE" in closed or "NFO" in closed):
                self._holidays.add(dt_val)
                added_holidays += 1

        return {"added_holidays": added_holidays, "added_special_sessions": added_specials}

    def sync_from_upstox(
        self,
        client: UpstoxHTTPClient,
        *,
        year_tag: int | None = None,
        save_cache: bool = True,
    ) -> dict[str, int]:
        """Fetch current-year holidays from Upstox `GET /v2/market/holidays` and cache locally."""
        payload = client.get_json("/v2/market/holidays")
        if save_cache:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            tag = year_tag or date.today().year
            cache_path = self.cache_dir / f"upstox_holidays_{tag}.json"
            cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return self.ingest_upstox_holiday_payload(payload)

    # ------------------------------------------------------------------
    # Trading-Day Queries & Roll Arithmetic
    # ------------------------------------------------------------------

    def is_special_session(self, d: str | date | datetime | pd.Timestamp) -> bool:
        return _to_date(d) in self._special_sessions

    def get_special_session(self, d: str | date | datetime | pd.Timestamp) -> SpecialSession | None:
        return self._special_sessions.get(_to_date(d))

    def is_trading_day(
        self,
        d: str | date | datetime | pd.Timestamp,
        *,
        include_special_sessions: bool = True,
    ) -> bool:
        """Return True if NSE Cash/F&O is open on date `d`."""
        dt_val = _to_date(d)
        if dt_val in self._special_sessions:
            return include_special_sessions
        if dt_val.weekday() >= 5:  # Saturday (5) or Sunday (6)
            return False
        if dt_val in self._holidays:
            return False
        return True

    def trading_days(
        self,
        start: str | date | datetime | pd.Timestamp,
        end: str | date | datetime | pd.Timestamp,
        *,
        include_special_sessions: bool = True,
    ) -> pd.DatetimeIndex:
        """Return sorted DatetimeIndex of all NSE trading days in [start, end]."""
        s_dt = _to_date(start)
        e_dt = _to_date(end)
        if s_dt > e_dt:
            raise ValueError(f"start ({s_dt}) must be <= end ({e_dt}).")

        out: list[pd.Timestamp] = []
        cur = s_dt
        one_day = timedelta(days=1)
        while cur <= e_dt:
            if self.is_trading_day(cur, include_special_sessions=include_special_sessions):
                out.append(pd.Timestamp(cur))
            cur += one_day
        return pd.DatetimeIndex(out, name="date")

    def shift_trading_days(
        self,
        d: str | date | datetime | pd.Timestamp,
        n: int,
        *,
        include_special_sessions: bool = False,
    ) -> pd.Timestamp:
        """Shift date `d` by `n` NSE trading days (e.g., `n=-3` for T-3 futures roll).

        Note: Defaults `include_special_sessions=False` for roll arithmetic so a
        1-hour Sunday Muhurat session does not unexpectedly advance a T-3 roll date.
        """
        cur = _to_date(d)
        if n == 0:
            while not self.is_trading_day(cur, include_special_sessions=include_special_sessions):
                cur -= timedelta(days=1)
            return pd.Timestamp(cur)

        step = timedelta(days=1 if n > 0 else -1)
        remaining = abs(n)
        while remaining > 0:
            cur += step
            if self.is_trading_day(cur, include_special_sessions=include_special_sessions):
                remaining -= 1
        return pd.Timestamp(cur)

    def previous_trading_day(
        self,
        d: str | date | datetime | pd.Timestamp,
        *,
        include_special_sessions: bool = True,
    ) -> pd.Timestamp:
        return self.shift_trading_days(d, -1, include_special_sessions=include_special_sessions)

    def next_trading_day(
        self,
        d: str | date | datetime | pd.Timestamp,
        *,
        include_special_sessions: bool = True,
    ) -> pd.Timestamp:
        return self.shift_trading_days(d, 1, include_special_sessions=include_special_sessions)

    def count_trading_days(
        self,
        start: str | date | datetime | pd.Timestamp,
        end: str | date | datetime | pd.Timestamp,
        *,
        include_special_sessions: bool = True,
    ) -> int:
        return len(self.trading_days(start, end, include_special_sessions=include_special_sessions))

    def get_roll_date(
        self,
        expiry_date: str | date | datetime | pd.Timestamp,
        *,
        days_before_expiry: int = 3,
    ) -> pd.Timestamp:
        """Compute exact NSE trading day `T - days_before_expiry` prior to expiry."""
        if days_before_expiry < 0:
            raise ValueError("days_before_expiry must be >= 0.")
        exp = _to_date(expiry_date)
        # If expiry fell on a holiday/weekend, snap back to actual exchange expiry trading day
        actual_exp = self.shift_trading_days(exp, 0, include_special_sessions=False)
        return self.shift_trading_days(
            actual_exp, -days_before_expiry, include_special_sessions=False
        )

    # ------------------------------------------------------------------
    # Multi-Asset Panel Alignment & Gap Audit
    # ------------------------------------------------------------------

    def align_panel_to_calendar(
        self,
        df: pd.DataFrame,
        *,
        date_col: str = "date",
        symbol_col: str = "symbol",
        include_special_sessions: bool = True,
        drop_non_trading_dates: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, Any]]:
        """Validate and align a multi-asset daily panel onto the canonical NSE calendar.

        Never forward-fills missing prices (missing bars remain untradable NaNs / absent
        per validation-audit.md). Returns `(cleaned_df, calendar_audit_summary)`.
        """
        work = df.copy()
        dt_ser = pd.to_datetime(work[date_col])
        if getattr(dt_ser.dt, "tz", None) is not None:
            dt_ser = dt_ser.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        work[date_col] = dt_ser.dt.normalize()
        if work.empty:
            return work, {"dropped_non_trading_rows": 0, "missing_calendar_dates_by_symbol": {}}

        min_dt = work[date_col].min()
        max_dt = work[date_col].max()
        expected_cal = set(
            self.trading_days(min_dt, max_dt, include_special_sessions=include_special_sessions)
        )

        is_valid = work[date_col].isin(expected_cal)
        dropped_rows = int((~is_valid).sum())
        non_trading_dates = sorted(
            {pd.Timestamp(x).strftime("%Y-%m-%d") for x in work.loc[~is_valid, date_col].unique()}
        )

        if drop_non_trading_dates:
            work = work.loc[is_valid].reset_index(drop=True)

        missing_by_sym: dict[str, int] = {}
        if symbol_col in work.columns:
            for sym, grp in work.groupby(symbol_col, sort=False):
                sym_min, sym_max = grp[date_col].min(), grp[date_col].max()
                sym_expected = {d for d in expected_cal if sym_min <= d <= sym_max}
                sym_present = set(grp[date_col].unique())
                missing_cnt = len(sym_expected - sym_present)
                if missing_cnt > 0:
                    missing_by_sym[str(sym)] = missing_cnt

        summary = {
            "date_range": f"{min_dt.strftime('%Y-%m-%d')} to {max_dt.strftime('%Y-%m-%d')}",
            "expected_trading_days": len(expected_cal),
            "dropped_non_trading_rows": dropped_rows,
            "non_trading_dates_found": non_trading_dates,
            "missing_calendar_dates_by_symbol": missing_by_sym,
        }
        return work, summary
