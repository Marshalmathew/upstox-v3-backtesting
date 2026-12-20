"""Rate-limited, auto-chunked Upstox V3 & V2 Expired historical candle fetcher
for NSE Cash Equities, Indices, Futures, and Multi-Month Option Chains.

Milestone 3.2 upgrade (100% backwards-compatible with v1 imports):
- Expands `VALID_V2_EXPIRED_INTERVALS` to support `3minute`, `5minute`, and
  `15minute` alongside `1minute`, `30minute`, `day`, `week`, and `month`.
- Adds automatic `UDAPI1020` fallback: if an expired contract rejects `3minute`,
  `5minute`, or `15minute`, automatically fetches `1minute` bars and resamples
  locally in `Asia/Kolkata` (`+05:30`) anchored to NSE open (`09:15 IST`).
- Adds `fetch_expired_option_chain()` with spot-anchored `ATM +/- N` strike
  filtering, automatic strike-step inference, option-type filtering (`CE`/`PE`),
  quota budgeting, and resumable checkpoints in `fetch_manifest.json`.
- Adds `resample_ist_candles()` helper for clean local bar aggregation.
"""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from datetime import time as dt_time
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from resolve_contracts import (
    ExpiredContractMeta,
    UpstoxAPIError,
    UpstoxContractResolver,
    UpstoxHTTPClient,
    encode_instrument_key,
)

IST_TZ = "Asia/Kolkata"
logger = logging.getLogger(__name__)
CANDLE_COLUMNS = ["timestamp", "open", "high", "low", "close", "volume", "open_interest"]
VALID_V3_UNITS = {"minutes", "hours", "days", "weeks", "months"}
VALID_V2_EXPIRED_INTERVALS = {
    "1minute",
    "3minute",
    "5minute",
    "15minute",
    "30minute",
    "day",
    "week",
    "month",
}
RESAMPLEABLE_V2_MINUTES: dict[str, int] = {
    "3minute": 3,
    "5minute": 5,
    "15minute": 15,
    "30minute": 30,
}


# ---------------------------------------------------------------------------
# Date Chunking & Interval Validation
# ---------------------------------------------------------------------------

def get_v3_safe_chunk_days(unit: str, interval: int) -> int | None:
    """Return safe calendar-day chunk size for Upstox V3 historical candles.

    Official limits:
    - minutes 1-15: 1 month -> safe 28 days
    - minutes 16-300: 1 quarter -> safe 85 days
    - hours 1-5: 1 quarter -> safe 85 days
    - days 1: 1 decade -> safe 3,285 days (9 years)
    - weeks/months 1: no limit -> None
    """
    if unit not in VALID_V3_UNITS:
        raise ValueError(f"Invalid V3 unit '{unit}'. Expected one of {sorted(VALID_V3_UNITS)}.")
    if unit == "minutes":
        if not (1 <= interval <= 300):
            raise ValueError(f"V3 minutes interval must be 1..300, got {interval}.")
        return 28 if interval <= 15 else 85
    if unit == "hours":
        if not (1 <= interval <= 5):
            raise ValueError(f"V3 hours interval must be 1..5, got {interval}.")
        return 85
    if unit == "days":
        if interval != 1:
            raise ValueError(f"V3 days interval must be 1, got {interval}.")
        return 3285
    if interval != 1:
        raise ValueError(f"V3 {unit} interval must be 1, got {interval}.")
    return None


def get_v2_expired_safe_chunk_days(interval: str) -> int | None:
    """Return safe calendar-day chunk size for Upstox V2 expired candle endpoints."""
    if interval not in VALID_V2_EXPIRED_INTERVALS:
        raise ValueError(
            f"Invalid V2 expired interval '{interval}'. "
            f"Must be one of {sorted(VALID_V2_EXPIRED_INTERVALS)} "
            "(never pass V3 split unit/interval)."
        )
    if interval in ("1minute", "3minute", "5minute", "15minute"):
        return 28
    if interval == "30minute":
        return 85
    if interval == "day":
        return 365
    return None


def build_date_chunks(from_dt: date, to_dt: date, max_days: int | None) -> list[tuple[date, date]]:
    """Split [from_dt, to_dt] into non-overlapping inclusive date windows."""
    if from_dt > to_dt:
        raise ValueError(f"from_date ({from_dt}) must be <= to_date ({to_dt}).")
    if max_days is None:
        return [(from_dt, to_dt)]

    chunks: list[tuple[date, date]] = []
    cursor = from_dt
    step = timedelta(days=max_days - 1)
    while cursor <= to_dt:
        chunk_end = min(cursor + step, to_dt)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + timedelta(days=1)
    return chunks


# ---------------------------------------------------------------------------
# Normalization, Resampling & Option Strike Filtering Helpers
# ---------------------------------------------------------------------------

def normalize_candles(
    raw_candles: list[list],
    *,
    is_intraday: bool,
    filter_regular_session: bool = True,
    strict_ohlc_check: bool = True,
) -> pd.DataFrame:
    """Convert raw Upstox candle arrays into strictly ascending, validated IST DataFrame."""
    if not raw_candles:
        empty = pd.DataFrame(columns=CANDLE_COLUMNS)
        empty["timestamp"] = pd.to_datetime(empty["timestamp"], utc=True).dt.tz_convert(IST_TZ)
        return empty

    df = pd.DataFrame(raw_candles, columns=CANDLE_COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(IST_TZ)

    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="raise").astype("float64")
    for col in ("volume", "open_interest"):
        df[col] = pd.to_numeric(df[col], errors="raise").fillna(0).astype("int64")

    # Upstox returns newest-first -> sort strictly ascending and drop duplicates
    df = (
        df.sort_values("timestamp", ascending=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )

    # Filter off-session intraday ticks outside 09:15:00 - 15:29:59 IST
    if is_intraday and filter_regular_session and not df.empty:
        t = df["timestamp"].dt.time
        mask = (t >= dt_time(9, 15, 0)) & (t <= dt_time(15, 29, 59))
        df = df.loc[mask].reset_index(drop=True)

    # Sanity assertions
    if strict_ohlc_check and not df.empty:
        max_oc = df[["open", "close"]].max(axis=1)
        min_oc = df[["open", "close"]].min(axis=1)
        if (df["high"] < max_oc - 1e-9).any():
            bad = int((df["high"] < max_oc - 1e-9).sum())
            raise ValueError(f"OHLC integrity violation: {bad} rows have high < max(open, close).")
        if (df["low"] > min_oc + 1e-9).any():
            bad = int((df["low"] > min_oc + 1e-9).sum())
            raise ValueError(f"OHLC integrity violation: {bad} rows have low > min(open, close).")
        if (df["volume"] < 0).any():
            raise ValueError("OHLC integrity violation: negative volume detected.")

    return df


def resample_ist_candles(
    df_1min: pd.DataFrame,
    target_minutes: int,
) -> pd.DataFrame:
    """Resample 1-minute IST candles into N-minute NSE session-anchored bars.

    Anchored strictly to 09:15 IST per session (so 15m -> 09:15, 09:30, ...;
    30m -> 09:15, 09:45, ..., 15:15) without crossing midnight or session gaps.
    """
    if target_minutes <= 1 or df_1min.empty:
        return df_1min.copy().reset_index(drop=True)

    work = df_1min[CANDLE_COLUMNS].copy()
    ts_col = pd.to_datetime(work["timestamp"])
    if ts_col.dt.tz is None:
        ts_col = ts_col.dt.tz_localize(IST_TZ)
    else:
        ts_col = ts_col.dt.tz_convert(IST_TZ)
    work["timestamp"] = ts_col
    work["timestamp"] = ts_col
    work = work.sort_values("timestamp").reset_index(drop=True)

    # Compute session-anchored bucket timestamp per day: 09:15 + floor((t - 09:15)/N)*N
    local_ts = work["timestamp"]
    session_dates = local_ts.dt.normalize()
    session_open = session_dates + pd.Timedelta(hours=9, minutes=15)
    mins_since_open = ((local_ts - session_open).dt.total_seconds() // 60).astype("int64")

    # Rows before 09:15 (e.g., special session) anchor to midnight; standard rows anchor to 09:15
    bucket_mins = (mins_since_open // target_minutes) * target_minutes
    work["_bucket_ts"] = session_open + pd.to_timedelta(bucket_mins, unit="m")

    agg = (
        work.groupby("_bucket_ts", sort=True, as_index=False)
        .agg(
            open=("open", "first"),
            high=("high", "max"),
            low=("low", "min"),
            close=("close", "last"),
            volume=("volume", "sum"),
            open_interest=("open_interest", "last"),
        )
        .rename(columns={"_bucket_ts": "timestamp"})
    )
    agg["volume"] = agg["volume"].astype("int64")
    agg["open_interest"] = agg["open_interest"].astype("int64")
    return agg[CANDLE_COLUMNS].reset_index(drop=True)


def align_offgrid_intraday_timestamps(
    df: pd.DataFrame,
    interval_minutes: int,
    *,
    filter_regular_session: bool = True,
) -> pd.DataFrame:
    """Causally align off-grid Upstox V2 intraday timestamps to standard NSE 09:15-anchored bars.

    Upstox V2 expired option candles occasionally anchor buckets to the contract's
    first trade minute (e.g., 09:16, 09:21, 09:26). An off-grid bar starting at `ts`
    with duration `N` minutes closes at `ts + N`, so it is causally shifted forward
    to the next standard NSE grid timestamp >= `ts + N` (e.g. 09:16 -> 09:25 for 5-min).
    On-grid bars (e.g. 09:15, 09:20) are left untouched.
    """
    if interval_minutes <= 1 or df.empty:
        return df

    work = df.copy()
    ts_col = pd.to_datetime(work["timestamp"])
    if ts_col.dt.tz is None:
        ts_col = ts_col.dt.tz_localize(IST_TZ)
    else:
        ts_col = ts_col.dt.tz_convert(IST_TZ)
    work["timestamp"] = ts_col

    session_open = ts_col.dt.normalize() + pd.Timedelta(hours=9, minutes=15)
    delta_secs = (ts_col - session_open).dt.total_seconds()
    mins_since_open = (delta_secs // 60).astype("int64")
    secs_rem = (delta_secs % 60).astype("int64")

    off_grid = (mins_since_open % interval_minutes != 0) | (secs_rem != 0)
    if not off_grid.any():
        return work

    # Causal end-of-bar alignment: bar [ts, ts + N) is only known at ts + N
    end_mins = mins_since_open + interval_minutes
    # If there were sub-minute seconds, push past the minute boundary
    end_mins = end_mins + (secs_rem > 0).astype("int64")
    next_grid_mins = ((end_mins + interval_minutes - 1) // interval_minutes) * interval_minutes
    aligned_ts = session_open + pd.to_timedelta(next_grid_mins, unit="m")

    work.loc[off_grid, "timestamp"] = aligned_ts.loc[off_grid]
    work = (
        work.sort_values("timestamp", ascending=True)
        .drop_duplicates(subset=["timestamp"], keep="last")
        .reset_index(drop=True)
    )
    if filter_regular_session and not work.empty:
        t = work["timestamp"].dt.time
        mask = (t >= dt_time(9, 15, 0)) & (t <= dt_time(15, 29, 59))
        work = work.loc[mask].reset_index(drop=True)
    return work


def infer_strike_step(strikes: Sequence[float]) -> float:
    """Infer the canonical strike step (e.g., 50 for NIFTY, 100 for BANKNIFTY)."""
    uniq = sorted({float(s) for s in strikes if s is not None and np.isfinite(s)})
    if len(uniq) < 2:
        return 50.0
    diffs = np.diff(uniq)
    pos_diffs = diffs[diffs > 1e-6]
    if len(pos_diffs) == 0:
        return 50.0
    # Use the smallest positive modal increment to ignore occasional missing strikes
    vals, counts = np.unique(np.round(pos_diffs, 4), return_counts=True)
    return float(vals[int(np.argmax(counts))])


def _infer_option_type(contract: ExpiredContractMeta) -> str:
    """Extract canonical 'CE' or 'PE' from V2 ExpiredContractMeta."""
    itype = contract.instrument_type.strip().upper()
    if itype in ("CE", "CALL"):
        return "CE"
    if itype in ("PE", "PUT"):
        return "PE"
    sym = contract.trading_symbol.strip().upper()
    if sym.endswith(" CE") or sym.endswith("CE") or " CE " in sym:
        return "CE"
    if sym.endswith(" PE") or sym.endswith("PE") or " PE " in sym:
        return "PE"
    return itype


def filter_contracts_atm_band(
    contracts: Sequence[ExpiredContractMeta],
    *,
    spot_min: float,
    spot_max: float,
    strikes_each_side: int = 10,
    strike_step: float | None = None,
    option_types: Sequence[str] = ("CE", "PE"),
) -> list[ExpiredContractMeta]:
    """Keep only option contracts within `[floor(spot_min) - N*step, ceil(spot_max) + N*step]`."""
    if not contracts:
        return []
    allowed_types = {t.strip().upper() for t in option_types}
    valid_strikes = [c.strike_price for c in contracts if c.strike_price is not None]
    step = float(strike_step) if (strike_step is not None and strike_step > 0) else infer_strike_step(valid_strikes)

    lower_anchor = math.floor(spot_min / step) * step
    upper_anchor = math.ceil(spot_max / step) * step
    low_bound = lower_anchor - (strikes_each_side * step) - 1e-6
    high_bound = upper_anchor + (strikes_each_side * step) + 1e-6

    selected: list[ExpiredContractMeta] = []
    for c in contracts:
        if c.strike_price is None:
            continue
        otype = _infer_option_type(c)
        if otype not in allowed_types:
            continue
        if low_bound <= float(c.strike_price) <= high_bound:
            selected.append(c)

    selected.sort(key=lambda x: (float(x.strike_price or 0.0), _infer_option_type(x)))
    return selected


# ---------------------------------------------------------------------------
# Local Parquet Store & Fetcher
# ---------------------------------------------------------------------------

@dataclass
class UpstoxCandleFetcher:
    """Fetches, sanitizes, and incrementally caches Upstox V3 and V2 expired candles."""

    client: UpstoxHTTPClient
    data_root: Path = Path("data/raw")
    overlap_refresh_days: int = 2

    def __post_init__(self) -> None:
        self.data_root = Path(self.data_root)
        self.manifest_path = self.data_root / "metadata" / "fetch_manifest.json"
        self.manifest_path.parent.mkdir(parents=True, exist_ok=True)

    def _load_manifest(self) -> dict[str, dict]:
        if self.manifest_path.exists():
            return json.loads(self.manifest_path.read_text(encoding="utf-8"))
        return {}

    def _save_manifest(self, manifest: dict[str, dict]) -> None:
        self.manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    @staticmethod
    def _safe_filename(text: str) -> str:
        return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in text).strip("_")

    def _v3_cache_path(self, instrument_key: str, unit: str, interval: int) -> Path:
        prefix, _, ident = instrument_key.partition("|")
        segment_dir = prefix.lower() or "other"
        interval_label = f"{interval}_{unit}"
        out_dir = self.data_root / "candles" / segment_dir / interval_label
        out_dir.mkdir(parents=True, exist_ok=True)
        return out_dir / f"{self._safe_filename(ident or instrument_key)}.parquet"

    def _v2_expired_cache_path(
        self,
        underlying_key: str,
        contract: ExpiredContractMeta,
        interval: str,
        *,
        is_option: bool = False,
    ) -> Path:
        bucket = "nse_fo_expired_options" if is_option else "nse_fo_expired"
        out_dir = (
            self.data_root
            / "candles"
            / bucket
            / interval
            / self._safe_filename(underlying_key)
        )
        if is_option:
            out_dir = out_dir / contract.expiry[:10]
        out_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{contract.expiry[:10]}_{self._safe_filename(contract.trading_symbol)}.parquet"
        return out_dir / fname

    def fetch_v3_historical(
        self,
        instrument_key: str,
        *,
        from_date: str | date,
        to_date: str | date,
        unit: Literal["minutes", "hours", "days", "weeks", "months"] = "days",
        interval: int = 1,
        filter_regular_session: bool = True,
        use_cache: bool = True,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        """Fetch active instrument candles via Upstox V3 with incremental Parquet caching."""
        start_dt = date.fromisoformat(from_date) if isinstance(from_date, str) else from_date
        end_dt = date.fromisoformat(to_date) if isinstance(to_date, str) else to_date
        max_chunk = get_v3_safe_chunk_days(unit, interval)
        is_intraday = unit in ("minutes", "hours")
        cache_path = self._v3_cache_path(instrument_key, unit, interval)

        existing_df: pd.DataFrame | None = None
        effective_start = start_dt
        if use_cache and cache_path.exists() and not force_refresh:
            existing_df = pd.read_parquet(cache_path)
            if not existing_df.empty:
                existing_df["timestamp"] = pd.to_datetime(existing_df["timestamp"], utc=True).dt.tz_convert(IST_TZ)
                min_cached = existing_df["timestamp"].min().date()
                max_cached = existing_df["timestamp"].max().date()
                if min_cached <= start_dt and max_cached >= end_dt:
                    mask = (existing_df["timestamp"].dt.date >= start_dt) & (
                        existing_df["timestamp"].dt.date <= end_dt
                    )
                    return existing_df.loc[mask].reset_index(drop=True)
                if min_cached <= start_dt:
                    effective_start = max(start_dt, max_cached - timedelta(days=self.overlap_refresh_days))

        encoded_key = encode_instrument_key(instrument_key)
        raw_all: list[list] = []
        for c_from, c_to in build_date_chunks(effective_start, end_dt, max_chunk):
            # Upstox path order: to_date BEFORE from_date
            path = (
                f"/v3/historical-candle/{encoded_key}/{unit}/{interval}/"
                f"{c_to.isoformat()}/{c_from.isoformat()}"
            )
            payload = self.client.get_json(path)
            candles = (payload.get("data") or {}).get("candles") or []
            raw_all.extend(candles)

        new_df = normalize_candles(
            raw_all,
            is_intraday=is_intraday,
            filter_regular_session=filter_regular_session,
        )

        if existing_df is not None and not existing_df.empty:
            merged = (
                pd.concat([existing_df, new_df], ignore_index=True)
                .sort_values("timestamp", ascending=True)
                .drop_duplicates(subset=["timestamp"], keep="last")
                .reset_index(drop=True)
            )
        else:
            merged = new_df

        if use_cache:
            merged.to_parquet(cache_path, index=False)
            manifest = self._load_manifest()
            manifest[f"v3|{instrument_key}|{unit}|{interval}"] = {
                "path": str(cache_path),
                "rows": len(merged),
                "min_timestamp": str(merged["timestamp"].min()) if not merged.empty else None,
                "max_timestamp": str(merged["timestamp"].max()) if not merged.empty else None,
                "updated_at_ist": datetime.now().isoformat(timespec="seconds"),
            }
            self._save_manifest(manifest)

        mask = (merged["timestamp"].dt.date >= start_dt) & (merged["timestamp"].dt.date <= end_dt)
        return merged.loc[mask].reset_index(drop=True)

    def _pull_v2_expired_chunks(
        self,
        encoded_key: str,
        start_dt: date,
        end_dt: date,
        interval: str,
    ) -> list[list]:
        max_chunk = get_v2_expired_safe_chunk_days(interval)
        raw_all: list[list] = []
        for c_from, c_to in build_date_chunks(start_dt, end_dt, max_chunk):
            # Upstox V2 expired path order: to_date BEFORE from_date
            path = (
                f"/v2/expired-instruments/historical-candle/{encoded_key}/{interval}/"
                f"{c_to.isoformat()}/{c_from.isoformat()}"
            )
            payload = self.client.get_json(path)
            candles = (payload.get("data") or {}).get("candles") or []
            raw_all.extend(candles)
        return raw_all

    def fetch_v2_expired_contract(
        self,
        underlying_key: str,
        contract: ExpiredContractMeta,
        *,
        from_date: str | date,
        to_date: str | date | None = None,
        interval: Literal[
            "1minute", "3minute", "5minute", "15minute", "30minute", "day", "week", "month"
        ] = "day",
        filter_regular_session: bool = True,
        use_cache: bool = True,
        force_refresh: bool = False,
        fallback_resample_on_udapi1020: bool = True,
    ) -> pd.DataFrame:
        """Fetch historical candles for one expired F&O contract via Upstox V2.

        If Upstox returns error `UDAPI1020` on `3minute`/`5minute`/`15minute`/`30minute`,
        automatically falls back to fetching `1minute` candles and resampling locally
        in IST anchored to 09:15.
        """
        start_dt = date.fromisoformat(from_date) if isinstance(from_date, str) else from_date
        exp_dt = date.fromisoformat(contract.expiry[:10])
        end_dt = exp_dt if to_date is None else (date.fromisoformat(to_date) if isinstance(to_date, str) else to_date)
        end_dt = min(end_dt, exp_dt)

        # Validate interval upfront
        get_v2_expired_safe_chunk_days(interval)
        is_intraday = interval in ("1minute", "3minute", "5minute", "15minute", "30minute")
        is_option = contract.strike_price is not None or _infer_option_type(contract) in ("CE", "PE")
        cache_path = self._v2_expired_cache_path(
            underlying_key, contract, interval, is_option=is_option
        )

        if use_cache and cache_path.exists() and not force_refresh:
            cached = pd.read_parquet(cache_path)
            if not cached.empty:
                cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True).dt.tz_convert(IST_TZ)
            else:
                cached["timestamp"] = pd.to_datetime(cached["timestamp"], utc=True).dt.tz_convert(IST_TZ)
            return cached

        encoded_key = encode_instrument_key(contract.instrument_key)
        resampled_from_1m = False
        try:
            raw_all = self._pull_v2_expired_chunks(encoded_key, start_dt, end_dt, interval)
            df = normalize_candles(
                raw_all,
                is_intraday=is_intraday,
                filter_regular_session=filter_regular_session,
            )
        except UpstoxAPIError as exc:
            if (
                fallback_resample_on_udapi1020
                and exc.error_code == "UDAPI1020"
                and interval in RESAMPLEABLE_V2_MINUTES
            ):
                raw_1m = self._pull_v2_expired_chunks(encoded_key, start_dt, end_dt, "1minute")
                df_1m = normalize_candles(
                    raw_1m,
                    is_intraday=True,
                    filter_regular_session=filter_regular_session,
                )
                df = resample_ist_candles(df_1m, RESAMPLEABLE_V2_MINUTES[interval])
                resampled_from_1m = True
            else:
                raise

        if not resampled_from_1m and interval in RESAMPLEABLE_V2_MINUTES:
            df = align_offgrid_intraday_timestamps(
                df,
                RESAMPLEABLE_V2_MINUTES[interval],
                filter_regular_session=filter_regular_session,
            )

        raw_tick = float(contract.tick_size)
        norm_tick = raw_tick / 100.0 if raw_tick > 1.0 else raw_tick

        df["contract"] = contract.instrument_key
        df["trading_symbol"] = contract.trading_symbol
        df["expiry"] = pd.Timestamp(contract.expiry[:10])
        df["lot_size"] = int(contract.lot_size)
        df["tick_size"] = norm_tick
        df["date"] = df["timestamp"].dt.tz_localize(None).dt.normalize()
        if is_option:
            df["strike_price"] = float(contract.strike_price) if contract.strike_price is not None else np.nan
            df["option_type"] = _infer_option_type(contract)

        if use_cache:
            df.to_parquet(cache_path, index=False)
            manifest = self._load_manifest()
            manifest[f"v2_expired|{contract.instrument_key}|{interval}"] = {
                "path": str(cache_path),
                "rows": len(df),
                "expiry": contract.expiry[:10],
                "lot_size": contract.lot_size,
                "strike_price": contract.strike_price,
                "option_type": _infer_option_type(contract) if is_option else None,
                "resampled_from_1m": resampled_from_1m,
                "updated_at_ist": datetime.now().isoformat(timespec="seconds"),
            }
            self._save_manifest(manifest)

        return df

    def fetch_expired_futures_history(
        self,
        resolver: UpstoxContractResolver,
        underlying_key: str,
        *,
        from_date: str,
        to_date: str,
        interval: Literal[
            "1minute", "3minute", "5minute", "15minute", "30minute", "day", "week", "month"
        ] = "day",
        contract_lookback_days: int = 100,
    ) -> pd.DataFrame:
        """Resolve and fetch stacked OHLCV bars for all expired monthly futures in a window.

        Output schema directly feeds `stitch_continuous_futures()` in `nse_costs_and_rolls.py`.
        """
        expiries = resolver.get_expired_expiries(
            underlying_key, from_date=from_date, to_date=to_date
        )
        frames: list[pd.DataFrame] = []
        for exp in expiries:
            contracts = resolver.get_expired_contracts(
                underlying_key, exp, contract_type="future"
            )
            exp_dt = date.fromisoformat(exp[:10])
            c_start = max(date.fromisoformat(from_date), exp_dt - timedelta(days=contract_lookback_days))
            for contract in contracts:
                df_c = self.fetch_v2_expired_contract(
                    underlying_key,
                    contract,
                    from_date=c_start,
                    to_date=exp_dt,
                    interval=interval,
                )
                if not df_c.empty:
                    frames.append(df_c)

        if not frames:
            return pd.DataFrame(
                columns=[
                    "date", "timestamp", "contract", "trading_symbol", "expiry",
                    "lot_size", "tick_size", "open", "high", "low", "close",
                    "volume", "open_interest",
                ]
            )
        return pd.concat(frames, ignore_index=True).sort_values(["expiry", "timestamp"]).reset_index(drop=True)

    def fetch_expired_option_chain(
        self,
        resolver: UpstoxContractResolver,
        underlying_key: str,
        *,
        from_date: str,
        to_date: str,
        interval: Literal[
            "1minute", "3minute", "5minute", "15minute", "30minute", "day"
        ] = "5minute",
        strikes_each_side: int = 10,
        strike_step: float | None = None,
        option_types: Sequence[str] = ("CE", "PE"),
        contract_lookback_days: int = 14,
        underlying_daily_df: pd.DataFrame | None = None,
        max_contracts_this_run: int | None = None,
        resume_from_cache: bool = True,
        skip_dirty_contracts: bool = True,
    ) -> tuple[pd.DataFrame, dict[str, object]]:
        """Fetch spot-anchored ATM +/- N expired option chains across multiple expiries.

        Prevents exhausting Upstox's 2,000 req/30 min quota by:
        1. Anchoring each expiry's strike band to the underlying's realized
           [min_low, max_high] across that expiry's trading window.
        2. Skipping already-cached contracts cleanly when resuming interrupted runs.
        3. Supporting an optional `max_contracts_this_run` budget cap so multi-month
           downloads can be run in deterministic batches.
        4. When `skip_dirty_contracts=True` (default), catching OHLC integrity errors
           per contract, logging them, and recording them in
           `fetch_summary["skipped_dirty_contracts"]` instead of aborting the chain pull.

        Note: Upstox V2 Expired Instruments is documented as ~6 months, but empirically
        check `/v2/expired-instruments/expiries` — live depth can reach ~2 years, with
        occasional empty or dirty older strikes.
        Returns `(stacked_options_df, fetch_summary)`.
        """
        start_dt = date.fromisoformat(from_date)
        end_dt = date.fromisoformat(to_date)
        if start_dt > end_dt:
            raise ValueError(f"from_date ({start_dt}) must be <= to_date ({end_dt}).")

        # 1. Obtain underlying daily [low, high] to anchor ATM strike bands per expiry
        if underlying_daily_df is not None and not underlying_daily_df.empty:
            spot_df = underlying_daily_df.copy()
            if "date" not in spot_df.columns and "timestamp" in spot_df.columns:
                spot_df["date"] = pd.to_datetime(spot_df["timestamp"]).dt.tz_localize(None).dt.normalize()
            else:
                spot_df["date"] = pd.to_datetime(spot_df["date"]).dt.normalize()
        else:
            pad_start = start_dt - timedelta(days=contract_lookback_days + 7)
            spot_df = self.fetch_v3_historical(
                underlying_key,
                from_date=pad_start,
                to_date=end_dt,
                unit="days",
                interval=1,
            )
            if not spot_df.empty:
                spot_df["date"] = spot_df["timestamp"].dt.tz_localize(None).dt.normalize()

        if spot_df.empty:
            raise ValueError(
                f"Unable to determine underlying spot range for '{underlying_key}' "
                f"between {from_date} and {to_date}."
            )

        expiries = resolver.get_expired_expiries(
            underlying_key, from_date=from_date, to_date=to_date
        )

        frames: list[pd.DataFrame] = []
        contracts_fetched_api = 0
        contracts_loaded_cache = 0
        contracts_skipped_budget = 0
        skipped_dirty_contracts: list[dict[str, str]] = []
        expiries_processed = 0

        for exp in expiries:
            exp_dt = date.fromisoformat(exp[:10])
            win_start = max(start_dt, exp_dt - timedelta(days=contract_lookback_days))
            win_spot = spot_df[
                (spot_df["date"] >= pd.Timestamp(win_start))
                & (spot_df["date"] <= pd.Timestamp(exp_dt))
            ]
            if win_spot.empty:
                # Fall back to closest available underlying bar <= exp_dt
                prior = spot_df[spot_df["date"] <= pd.Timestamp(exp_dt)]
                if prior.empty:
                    continue
                spot_min = float(prior["low"].iloc[-1])
                spot_max = float(prior["high"].iloc[-1])
            else:
                spot_min = float(win_spot["low"].min())
                spot_max = float(win_spot["high"].max())

            all_contracts = resolver.get_expired_contracts(
                underlying_key, exp, contract_type="option"
            )
            filtered = filter_contracts_atm_band(
                all_contracts,
                spot_min=spot_min,
                spot_max=spot_max,
                strikes_each_side=strikes_each_side,
                strike_step=strike_step,
                option_types=option_types,
            )

            for contract in filtered:
                cache_path = self._v2_expired_cache_path(
                    underlying_key, contract, interval, is_option=True
                )
                is_cached = resume_from_cache and cache_path.exists()
                if not is_cached:
                    if (
                        max_contracts_this_run is not None
                        and contracts_fetched_api >= max_contracts_this_run
                    ):
                        contracts_skipped_budget += 1
                        continue
                    contracts_fetched_api += 1
                else:
                    contracts_loaded_cache += 1

                try:
                    df_c = self.fetch_v2_expired_contract(
                        underlying_key,
                        contract,
                        from_date=win_start,
                        to_date=exp_dt,
                        interval=interval,
                        use_cache=True,
                        force_refresh=not resume_from_cache,
                    )
                except ValueError as exc:
                    if skip_dirty_contracts and "OHLC integrity violation" in str(exc):
                        logger.warning(
                            "Skipping dirty expired contract %s (%s, expiry %s): %s",
                            contract.trading_symbol,
                            contract.instrument_key,
                            contract.expiry,
                            exc,
                        )
                        skipped_dirty_contracts.append(
                            {
                                "instrument_key": contract.instrument_key,
                                "trading_symbol": contract.trading_symbol,
                                "expiry": contract.expiry,
                                "reason": str(exc),
                            }
                        )
                        continue
                    raise
                if not df_c.empty:
                    frames.append(df_c)

            expiries_processed += 1

        summary: dict[str, object] = {
            "underlying_key": underlying_key,
            "interval": interval,
            "expiries_found": len(expiries),
            "expiries_processed": expiries_processed,
            "contracts_fetched_from_api": contracts_fetched_api,
            "contracts_loaded_from_cache": contracts_loaded_cache,
            "contracts_deferred_by_budget": contracts_skipped_budget,
            "skipped_dirty_contracts": skipped_dirty_contracts,
            "complete": contracts_skipped_budget == 0,
            "api_history_note": (
                "Upstox V2 Expired Instruments is documented as ~6 months, but empirically check "
                "/v2/expired-instruments/expiries — live depth can reach ~2 years, with occasional "
                "empty or dirty older strikes."
            ),
        }

        if not frames:
            empty = pd.DataFrame(
                columns=[
                    "date", "timestamp", "contract", "trading_symbol", "expiry",
                    "strike_price", "option_type", "lot_size", "tick_size",
                    "open", "high", "low", "close", "volume", "open_interest",
                ]
            )
            return empty, summary

        stacked = (
            pd.concat(frames, ignore_index=True)
            .sort_values(["expiry", "strike_price", "option_type", "timestamp"])
            .reset_index(drop=True)
        )
        return stacked, summary
