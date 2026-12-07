"""One-command real-data verification for the Upstox backtesting toolkit.

Run this on a machine with your Upstox token (`UPSTOX_ANALYTICS_TOKEN`) to find out, in minutes,
whether live data flows end to end and whether it can be trusted:

    python scripts/verify_real_data.py --from-date 2019-01-01 --to-date 2026-11-27 \
        --symbols RELIANCE INFY --bhavcopy-dir ~/nse_bhavcopy --output-dir reports/verify

It checks, for the Nifty 50 index and each symbol: OHLC integrity, NSE-calendar alignment (missing
or extra days), history depth, single-day price jumps (unadjusted corporate actions), and (if you
supply NSE bhavcopy CSVs) agreement of closes with an independent source and the shape of any
adjustment factors. It writes `verify_report.md/.json` and a quickstart-ready CSV per instrument.
Send the report back for review. The report contains prices and counts only, never tokens.

The checks are pure functions (see `run_verification`) so they are unit-tested offline with
synthetic and mocked data. They cannot prove the data is right; they find the common failures.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from audit_causality import detect_corporate_action_jumps
from nse_calendar import NSECalendar

PASS, WARN, FAIL, INFO = "PASS", "WARN", "FAIL", "INFO"


@dataclass
class CheckResult:
    instrument: str
    name: str
    status: str
    detail: str


@dataclass
class VerificationReport:
    results: list[CheckResult] = field(default_factory=list)
    csv_paths: dict[str, str] = field(default_factory=dict)

    @property
    def overall(self) -> str:
        statuses = {r.status for r in self.results}
        return FAIL if FAIL in statuses else WARN if WARN in statuses else PASS

    def to_markdown(self) -> str:
        lines = [f"# Real-data verification: {self.overall}", "",
                 "| Instrument | Check | Status | Detail |", "|---|---|---|---|"]
        lines += [f"| {r.instrument} | {r.name} | {r.status} | {r.detail} |" for r in self.results]
        lines += ["", "FAIL = do not trust this data until explained. WARN = needs a human look. "
                      "INFO = context. PASS = this specific check found nothing wrong (not a proof)."]
        return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------
def normalize_daily(df: pd.DataFrame) -> pd.DataFrame:
    """Return date/open/high/low/close/volume sorted by date, tz-naive normalised dates."""
    out = df.copy()
    if "date" not in out.columns:
        out["date"] = pd.to_datetime(out["timestamp"])
    out["date"] = pd.to_datetime(out["date"])
    if getattr(out["date"].dt, "tz", None) is not None:
        out["date"] = out["date"].dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    out["date"] = out["date"].dt.normalize()
    cols = [c for c in ("date", "open", "high", "low", "close", "volume") if c in out.columns]
    return out[cols].sort_values("date").reset_index(drop=True)


def check_ohlc_integrity(name: str, df: pd.DataFrame) -> list[CheckResult]:
    res: list[CheckResult] = []
    dup = int(df["date"].duplicated().sum())
    bad_px = int(((df[["open", "high", "low", "close"]] <= 0) | df[["open", "high", "low", "close"]].isna()).any(axis=1).sum())
    bad_rng = int(((df["high"] < df[["open", "close", "low"]].max(axis=1)) | (df["low"] > df[["open", "close", "high"]].min(axis=1))).sum())
    res.append(CheckResult(name, "duplicate dates", FAIL if dup else PASS, f"{dup} duplicate date(s)"))
    res.append(CheckResult(name, "non-positive/NaN prices", FAIL if bad_px else PASS, f"{bad_px} bad row(s)"))
    res.append(CheckResult(name, "OHLC ordering (low<=open,close<=high)", FAIL if bad_rng else PASS, f"{bad_rng} violating row(s)"))
    if "volume" in df.columns:
        zero_vol = int((df["volume"].fillna(0) <= 0).sum())
        is_index = name.upper().startswith("NSE_INDEX") or "NIFTY" in name.upper()
        res.append(CheckResult(name, "zero volume bars", INFO if is_index else (WARN if zero_vol > 0.02 * len(df) else PASS),
                               f"{zero_vol} bar(s) with zero/NaN volume" + (" (indices report none)" if is_index else "")))
    return res


def check_calendar(name: str, df: pd.DataFrame, calendar: NSECalendar, *, max_missing: int = 3) -> list[CheckResult]:
    if df.empty:
        return [CheckResult(name, "calendar alignment", FAIL, "no data")]
    expected = pd.DatetimeIndex(calendar.trading_days(df["date"].min(), df["date"].max()))
    have = pd.DatetimeIndex(df["date"].unique())
    missing, extra = expected.difference(have), have.difference(expected)
    st_m = PASS if len(missing) == 0 else WARN if len(missing) <= max_missing else FAIL
    res = [CheckResult(name, "missing NSE trading days", st_m,
                       f"{len(missing)} missing" + (f" (first: {', '.join(d.strftime('%Y-%m-%d') for d in missing[:5])})" if len(missing) else ""))]
    res.append(CheckResult(name, "bars on non-trading days", WARN if len(extra) else PASS,
                           f"{len(extra)} bar(s)" + (f" (first: {', '.join(d.strftime('%Y-%m-%d') for d in extra[:5])}); the calendar may be stale" if len(extra) else "")))
    return res


def check_history(name: str, df: pd.DataFrame, *, from_date: str, tolerance_days: int = 10) -> list[CheckResult]:
    if df.empty:
        return [CheckResult(name, "history depth", FAIL, "no data returned")]
    gap = (df["date"].min() - pd.Timestamp(from_date)).days
    st = PASS if gap <= tolerance_days else WARN
    return [CheckResult(name, "history depth", st, f"first bar {df['date'].min():%Y-%m-%d}, requested from {from_date} ({max(gap, 0)} days later)")]


def check_jumps(name: str, df: pd.DataFrame) -> list[CheckResult]:
    work = df[["date", "close"]].assign(symbol=name)
    _, flagged = detect_corporate_action_jumps(work, symbol_col="symbol")
    if flagged.empty:
        return [CheckResult(name, "single-day jumps (<-35% / >+50%)", PASS, "none (prices look split/bonus adjusted or no events)")]
    when = "; ".join(f"{r['date']:%Y-%m-%d} {r['pct_return']:+.0%}" for _, r in flagged.head(5).iterrows())
    return [CheckResult(name, "single-day jumps (<-35% / >+50%)", WARN, f"{len(flagged)} jump(s): {when}. Check for unadjusted splits/bonus/demergers.")]


# ---------------------------------------------------------------------------------------------
def load_bhavcopy_dir(directory: str | Path, symbol: str) -> pd.DataFrame:
    """Read NSE cash-market bhavcopy CSVs from a folder and return date/close for one EQ symbol.

    Accepts the three layouts NSE has used: `sec_bhavdata_full_*.csv` (SYMBOL, SERIES, DATE1, CLOSE_PRICE),
    the older `cm*bhav.csv` (SYMBOL, SERIES, CLOSE, TIMESTAMP) and the UDiFF format
    (TckrSymb, SctySrs, TradDt, ClsPric).
    """
    frames: list[pd.DataFrame] = []
    for path in sorted(Path(directory).expanduser().glob("*.csv")):
        try:
            raw = pd.read_csv(path, skipinitialspace=True, low_memory=False)
        except Exception:
            continue
        raw.columns = [str(c).strip() for c in raw.columns]
        layouts = (("SYMBOL", "SERIES", "DATE1", "CLOSE_PRICE"), ("SYMBOL", "SERIES", "TIMESTAMP", "CLOSE"),
                   ("TckrSymb", "SctySrs", "TradDt", "ClsPric"))
        for sym_c, ser_c, dt_c, px_c in layouts:
            if {sym_c, ser_c, dt_c, px_c} <= set(raw.columns):
                sub = raw[(raw[sym_c].astype(str).str.strip() == symbol) & (raw[ser_c].astype(str).str.strip() == "EQ")]
                if not sub.empty:
                    frames.append(pd.DataFrame({"date": pd.to_datetime(sub[dt_c].astype(str).str.strip(), format="mixed", dayfirst=False, errors="coerce"),
                                                "close": pd.to_numeric(sub[px_c], errors="coerce")}))
                break
    if not frames:
        return pd.DataFrame(columns=["date", "close"])
    out = pd.concat(frames).dropna().drop_duplicates("date").sort_values("date").reset_index(drop=True)
    out["date"] = out["date"].dt.normalize()
    return out


def reconcile_with_bhavcopy(
    name: str, df: pd.DataFrame, bhav: pd.DataFrame, *, tolerance: float = 0.001, recent_days: int = 60,
) -> list[CheckResult]:
    """Compare closes with NSE bhavcopy (UNADJUSTED). Recent days should match; older differences reveal adjustment."""
    if bhav.empty:
        return [CheckResult(name, "bhavcopy reconciliation", WARN, "no bhavcopy rows found for this symbol")]
    m = df[["date", "close"]].merge(bhav, on="date", suffixes=("_upstox", "_nse"))
    if len(m) < 20:
        return [CheckResult(name, "bhavcopy reconciliation", WARN, f"only {len(m)} overlapping dates")]
    m["ratio"] = m["close_upstox"] / m["close_nse"]
    recent = m.tail(recent_days)
    recent_ok = float((np.abs(recent["ratio"] - 1.0) <= tolerance).mean())
    res = [CheckResult(name, "recent closes match NSE bhavcopy", PASS if recent_ok >= 0.98 else FAIL,
                       f"{recent_ok:.1%} of the last {len(recent)} overlapping closes within {tolerance:.2%}")]
    steps = m["ratio"].round(3).ne(m["ratio"].round(3).shift()).cumsum()
    seg = m.groupby(steps).agg(start=("date", "min"), ratio=("ratio", "median"), n=("date", "size"))
    seg = seg[seg["n"] >= 3]
    if len(seg) <= 1 and np.abs(m["ratio"] - 1).max() <= tolerance:
        res.append(CheckResult(name, "price adjustment vs NSE", INFO, "closes equal unadjusted NSE closes over the whole overlap: no adjustment applied"))
    elif seg.empty:
        res.append(CheckResult(name, "price adjustment vs NSE", WARN, "no stable adjustment segments (>= 3 days); noisy or unaligned ratios"))
    elif len(seg) == 1:
        res.append(CheckResult(name, "price adjustment vs NSE", WARN, f"constant ratio {seg['ratio'].iloc[0]:.4f} throughout: unexplained level difference"))
    else:
        txt = "; ".join(f"from {r.start:%Y-%m-%d} ratio {r.ratio:.4f}" for r in seg.itertuples())
        res.append(CheckResult(name, "price adjustment vs NSE", INFO,
                               f"ratio changes {len(seg) - 1} time(s): {txt}. Consistent with split/bonus adjustment; verify each step against a known event."))
    return res


# ---------------------------------------------------------------------------------------------
def run_verification(
    instruments: dict[str, str],
    fetch_daily: Callable[[str], pd.DataFrame],
    *,
    from_date: str,
    output_dir: str | Path,
    bhavcopy_dir: str | Path | None = None,
    calendar: NSECalendar | None = None,
    bhavcopy_symbols: Iterable[str] | None = None,
) -> VerificationReport:
    """`instruments` maps display name -> instrument key. `fetch_daily(key)` returns daily candles."""
    cal = calendar or NSECalendar(load_cached_syncs=False)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rep = VerificationReport()
    bhav_syms = set(bhavcopy_symbols or [])
    for name, key in instruments.items():
        try:
            raw = fetch_daily(key)
        except Exception as exc:  # keep going: one bad symbol must not hide the others
            rep.results.append(CheckResult(name, "fetch", FAIL, f"{type(exc).__name__}: {str(exc)[:200]}"))
            continue
        if raw is None or len(raw) == 0:
            rep.results.append(CheckResult(name, "fetch", FAIL, "empty response"))
            continue
        df = normalize_daily(raw)
        rep.results.append(CheckResult(name, "fetch", PASS, f"{len(df)} daily bars, {df['date'].min():%Y-%m-%d} to {df['date'].max():%Y-%m-%d}"))
        rep.results += check_ohlc_integrity(name, df)
        rep.results += check_calendar(name, df, cal)
        rep.results += check_history(name, df, from_date=from_date)
        rep.results += check_jumps(name, df)
        if bhavcopy_dir and name in bhav_syms:
            rep.results += reconcile_with_bhavcopy(name, df, load_bhavcopy_dir(bhavcopy_dir, name))
        csv = out / f"{name.replace(' ', '_')}_daily.csv"
        df.assign(symbol=name.replace(" ", "_")).to_csv(csv, index=False)
        rep.csv_paths[name] = str(csv)
    (out / "verify_report.md").write_text(rep.to_markdown(), encoding="utf-8")
    (out / "verify_report.json").write_text(json.dumps({"overall": rep.overall, "results": [asdict(r) for r in rep.results],
                                                        "csv": rep.csv_paths}, indent=2), encoding="utf-8")
    return rep


def _live_fetcher(data_root: str, from_date: str, to_date: str) -> Callable[[str], pd.DataFrame]:
    from fetch_candles import UpstoxCandleFetcher
    from resolve_contracts import UpstoxHTTPClient

    client = UpstoxHTTPClient()
    fetcher = UpstoxCandleFetcher(client=client, data_root=data_root)
    return lambda key: fetcher.fetch_v3_historical(key, from_date=from_date, to_date=to_date, unit="days", interval=1)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--from-date", default="2019-01-01")
    p.add_argument("--to-date", default=str(pd.Timestamp.today().date()))
    p.add_argument("--symbols", nargs="*", default=["RELIANCE"], help="active NSE_EQ trading symbols")
    p.add_argument("--index-key", default="NSE_INDEX|Nifty 50")
    p.add_argument("--bhavcopy-dir", help="folder of NSE bhavcopy CSVs for independent reconciliation")
    p.add_argument("--data-root", default="data/raw")
    p.add_argument("--output-dir", default="reports/verify")
    a = p.parse_args(argv)

    from resolve_contracts import UpstoxContractResolver, UpstoxHTTPClient
    client = UpstoxHTTPClient()  # raises a clear error if no token is configured
    resolver = UpstoxContractResolver(client=client, data_root=a.data_root)
    master = resolver.load_instrument_master("NSE")
    instruments = {"Nifty 50": a.index_key}
    for s in a.symbols:
        instruments[s] = resolver.resolve_active_equity(s, master_df=master)["instrument_key"]
    rep = run_verification(instruments, _live_fetcher(a.data_root, a.from_date, a.to_date), from_date=a.from_date,
                           output_dir=a.output_dir, bhavcopy_dir=a.bhavcopy_dir, bhavcopy_symbols=a.symbols)
    print(rep.to_markdown())
    print(f"Report: {Path(a.output_dir) / 'verify_report.md'}\nNext: python templates/quickstart_trend_filter.py --csv "
          f"{next(iter(rep.csv_paths.values()), '<csv>')} --sma 100")
    return 1 if rep.overall == FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
