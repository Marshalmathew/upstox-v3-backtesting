"""Idempotent Cron/Container CLI to Archive Expiring NSE F&O Data from Upstox.

Implements Milestone 4.2 archival hygiene:
Upstox's V2 Expired Instruments API is documented as retaining ~6 months of rolling
history (though empirically check `/v2/expired-instruments/expiries` — live depth can
reach ~2 years, with occasional empty or dirty older strikes).
Running this script on a weekly or monthly schedule (e.g., Sunday morning IST)
continuously archives expired NSE futures, ATM-band options, underlying spot
bars, and exchange holidays into partitioned local Parquet before contracts age
out of Upstox's servers.

Operational design for low-RAM Linux servers / containers:
- File lock (`archive_fo.lock`) with stale-lock recovery prevents overlapping
  cron executions from colliding on rate limits or Parquet writes.
- Processes one underlying and one expiry at a time, calling `gc.collect()`
  after each expiry to keep peak memory low.
- Respects Upstox's `2,000 req/30 min` quota via `--max-contracts-per-run`
  budgeting and resumable cache checks (`fetch_manifest.json` +
  `archive_state.json`).
- Isolates per-underlying failures so one bad symbol or `UDAPI1149` error never
  aborts archival of the remaining universe.

Example cron (Sundays 04:30 IST):
  30 4 * * 0 cd /path/to/repo && UPSTOX_ANALYTICS_TOKEN=... python scripts/archive_expired_fo.py \
      --data-root data/raw --lookback-days 180 --option-intervals 5minute day --strikes-each-side 10
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

try:
    from resolve_contracts import UpstoxContractResolver, UpstoxHTTPClient
except ImportError as exc:  # pragma: no cover
    raise ImportError("resolve_contracts.py must be importable on PYTHONPATH.") from exc

from fetch_candles import UpstoxCandleFetcher

try:
    from nse_calendar import NSECalendar
except ImportError:
    NSECalendar = None  # type: ignore[misc,assignment]


DEFAULT_INDEX_UNDERLYINGS: tuple[str, ...] = (
    "NSE_INDEX|Nifty 50",
    "NSE_INDEX|Nifty Bank",
    "NSE_INDEX|Nifty Fin Service",
)


# ---------------------------------------------------------------------------
# Configuration & Lockfile Guard
# ---------------------------------------------------------------------------

@dataclass
class ArchiveConfig:
    data_root: Path = Path("data/raw")
    underlyings: list[str] = field(default_factory=lambda: list(DEFAULT_INDEX_UNDERLYINGS))
    lookback_days: int = 180
    as_of_date: date = field(default_factory=date.today)
    include_futures: bool = True
    include_options: bool = True
    futures_intervals: list[str] = field(default_factory=lambda: ["day"])
    option_intervals: list[str] = field(default_factory=lambda: ["5minute", "day"])
    strikes_each_side: int = 10
    option_types: tuple[str, ...] = ("CE", "PE")
    futures_lookback_days: int = 100
    option_lookback_days: int = 14
    max_contracts_per_run: int | None = 400
    sync_holidays: bool = True
    dry_run: bool = False
    lock_stale_hours: float = 6.0

    @classmethod
    def from_json(cls, config_path: str | Path) -> ArchiveConfig:
        raw = json.loads(Path(config_path).read_text(encoding="utf-8"))
        kwargs: dict[str, Any] = dict(raw)
        if "data_root" in kwargs:
            kwargs["data_root"] = Path(kwargs["data_root"])
        if "as_of_date" in kwargs and isinstance(kwargs["as_of_date"], str):
            kwargs["as_of_date"] = date.fromisoformat(kwargs["as_of_date"])
        if "option_types" in kwargs:
            kwargs["option_types"] = tuple(kwargs["option_types"])
        return cls(**kwargs)


class ArchiveLockError(RuntimeError):
    """Raised when another active archiver process holds the lockfile."""


class FileLock:
    """Simple POSIX/Windows-safe lockfile with stale-lock recovery for cron jobs."""

    def __init__(self, lock_path: Path, stale_seconds: float = 21_600.0) -> None:
        self.lock_path = Path(lock_path)
        self.stale_seconds = float(stale_seconds)
        self._acquired = False

    def acquire(self) -> None:
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        if self.lock_path.exists():
            age = time.time() - self.lock_path.stat().st_mtime
            if age < self.stale_seconds:
                holder = self.lock_path.read_text(encoding="utf-8", errors="ignore").strip()
                raise ArchiveLockError(
                    f"Lockfile {self.lock_path} is active (age={age:.0f}s, holder={holder}). "
                    "Skipping overlapping cron run."
                )
            # Recover stale lock from a crashed prior container/process
            self.lock_path.unlink(missing_ok=True)

        payload = json.dumps({"pid": os.getpid(), "started_at": datetime.now().isoformat(timespec="seconds")})
        fd = os.open(str(self.lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        try:
            os.write(fd, payload.encode("utf-8"))
        finally:
            os.close(fd)
        self._acquired = True

    def release(self) -> None:
        if self._acquired:
            self.lock_path.unlink(missing_ok=True)
            self._acquired = False

    def __enter__(self) -> FileLock:
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()


# ---------------------------------------------------------------------------
# State Persistence & Archiver Runner
# ---------------------------------------------------------------------------

@dataclass
class UnderlyingArchiveReport:
    underlying_key: str
    window_from: str
    window_to: str
    spot_rows: int = 0
    expiries_discovered: int = 0
    futures_fetched_api: int = 0
    futures_loaded_cache: int = 0
    futures_deferred_budget: int = 0
    options_fetched_api: int = 0
    options_loaded_cache: int = 0
    options_deferred_budget: int = 0
    errors: list[str] = field(default_factory=list)


@dataclass
class ArchiveRunSummary:
    run_started_at: str
    run_finished_at: str
    dry_run: bool
    window_from: str
    window_to: str
    budget_cap: int | None
    total_api_contracts_fetched: int
    total_cache_hits: int
    total_deferred_by_budget: int
    holidays_synced: dict[str, int] | None
    underlyings: list[UnderlyingArchiveReport]
    complete: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_started_at": self.run_started_at,
            "run_finished_at": self.run_finished_at,
            "dry_run": self.dry_run,
            "window_from": self.window_from,
            "window_to": self.window_to,
            "budget_cap": self.budget_cap,
            "total_api_contracts_fetched": self.total_api_contracts_fetched,
            "total_cache_hits": self.total_cache_hits,
            "total_deferred_by_budget": self.total_deferred_by_budget,
            "holidays_synced": self.holidays_synced,
            "complete": self.complete,
            "underlyings": [asdict(u) for u in self.underlyings],
        }


class ExpiredFOArchiver:
    """Orchestrates incremental, quota-bounded archival of expired NSE F&O history."""

    def __init__(
        self,
        config: ArchiveConfig,
        *,
        client: UpstoxHTTPClient | None = None,
        resolver: UpstoxContractResolver | None = None,
        fetcher: UpstoxCandleFetcher | None = None,
    ) -> None:
        self.config = config
        self.data_root = Path(config.data_root)
        self.meta_dir = self.data_root / "metadata"
        self.meta_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.meta_dir / "archive_state.json"
        self.lock_path = self.meta_dir / ".archive_fo.lock"

        self.client = client or UpstoxHTTPClient()
        self.resolver = resolver or UpstoxContractResolver(client=self.client, data_root=self.data_root)
        self.fetcher = fetcher or UpstoxCandleFetcher(client=self.client, data_root=self.data_root)

    def _load_state(self) -> dict[str, Any]:
        if self.state_path.exists():
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        return {"coverage_by_underlying": {}, "recent_runs": []}

    def _save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")

    def _update_coverage(self, state: dict[str, Any], underlying_key: str, expiries: Sequence[str]) -> None:
        if not expiries:
            return
        cov = state.setdefault("coverage_by_underlying", {}).setdefault(
            underlying_key,
            {"archived_expiries": [], "oldest_expiry": None, "newest_expiry": None},
        )
        merged = sorted(set(cov.get("archived_expiries", [])) | {e[:10] for e in expiries})
        cov["archived_expiries"] = merged
        cov["oldest_expiry"] = merged[0]
        cov["newest_expiry"] = merged[-1]
        cov["total_expiries_archived"] = len(merged)

    def run(self) -> ArchiveRunSummary:
        """Execute one lock-guarded archival pass over the configured universe."""
        started_at = datetime.now().isoformat(timespec="seconds")
        window_to_dt = self.config.as_of_date
        window_from_dt = window_to_dt - timedelta(days=self.config.lookback_days)
        window_from = window_from_dt.isoformat()
        window_to = window_to_dt.isoformat()

        remaining_budget: int | None = self.config.max_contracts_per_run
        reports: list[UnderlyingArchiveReport] = []
        holidays_synced: dict[str, int] | None = None

        with FileLock(self.lock_path, stale_seconds=self.config.lock_stale_hours * 3600.0):
            # 1. Optional live NSE holiday sync
            if self.config.sync_holidays and NSECalendar is not None and not self.config.dry_run:
                try:
                    cal = NSECalendar(cache_dir=self.meta_dir / "holidays")
                    holidays_synced = cal.sync_from_upstox(self.client, year_tag=window_to_dt.year)
                except Exception as exc:
                    holidays_synced = {"error": str(exc)}  # type: ignore[dict-item]

            state = self._load_state()

            # 2. Archive each underlying independently
            for u_key in self.config.underlyings:
                rep = UnderlyingArchiveReport(
                    underlying_key=u_key,
                    window_from=window_from,
                    window_to=window_to,
                )
                try:
                    # 2a. Fetch/update underlying daily spot (needed to anchor option ATM bands)
                    spot_pad_start = (
                        window_from_dt - timedelta(days=max(self.config.option_lookback_days, 21))
                    ).isoformat()
                    if self.config.dry_run:
                        expiries = self.resolver.get_expired_expiries(
                            u_key, from_date=window_from, to_date=window_to
                        )
                        rep.expiries_discovered = len(expiries)
                        reports.append(rep)
                        continue

                    spot_df = self.fetcher.fetch_v3_historical(
                        u_key,
                        from_date=spot_pad_start,
                        to_date=window_to,
                        unit="days",
                        interval=1,
                    )
                    rep.spot_rows = len(spot_df)

                    expiries = self.resolver.get_expired_expiries(
                        u_key, from_date=window_from, to_date=window_to
                    )
                    rep.expiries_discovered = len(expiries)

                    # 2b. Archive expired monthly futures
                    if self.config.include_futures and expiries:
                        for f_iv in self.config.futures_intervals:
                            for exp in expiries:
                                exp_dt = date.fromisoformat(exp[:10])
                                c_start = max(
                                    window_from_dt,
                                    exp_dt - timedelta(days=self.config.futures_lookback_days),
                                )
                                fut_contracts = self.resolver.get_expired_contracts(
                                    u_key, exp, contract_type="future"
                                )
                                for contract in fut_contracts:
                                    cache_path = self.fetcher._v2_expired_cache_path(
                                        u_key, contract, f_iv, is_option=False
                                    )
                                    if cache_path.exists():
                                        rep.futures_loaded_cache += 1
                                        continue
                                    if remaining_budget is not None and remaining_budget <= 0:
                                        rep.futures_deferred_budget += 1
                                        continue
                                    df_f = self.fetcher.fetch_v2_expired_contract(
                                        u_key,
                                        contract,
                                        from_date=c_start,
                                        to_date=exp_dt,
                                        interval=f_iv,  # type: ignore[arg-type]
                                    )
                                    del df_f
                                    rep.futures_fetched_api += 1
                                    if remaining_budget is not None:
                                        remaining_budget -= 1

                    # 2c. Archive spot-anchored ATM +/- N expired options
                    if self.config.include_options and expiries:
                        for opt_iv in self.config.option_intervals:
                            if remaining_budget is not None and remaining_budget <= 0:
                                # Still count deferred contracts cleanly via fetcher budget=0
                                _, opt_sum = self.fetcher.fetch_expired_option_chain(
                                    self.resolver,
                                    u_key,
                                    from_date=window_from,
                                    to_date=window_to,
                                    interval=opt_iv,  # type: ignore[arg-type]
                                    strikes_each_side=self.config.strikes_each_side,
                                    option_types=self.config.option_types,
                                    contract_lookback_days=self.config.option_lookback_days,
                                    underlying_daily_df=spot_df,
                                    max_contracts_this_run=0,
                                    resume_from_cache=True,
                                )
                                rep.options_loaded_cache += int(opt_sum["contracts_loaded_from_cache"])
                                rep.options_deferred_budget += int(opt_sum["contracts_deferred_by_budget"])
                                continue

                            opt_df, opt_sum = self.fetcher.fetch_expired_option_chain(
                                self.resolver,
                                u_key,
                                from_date=window_from,
                                to_date=window_to,
                                interval=opt_iv,  # type: ignore[arg-type]
                                strikes_each_side=self.config.strikes_each_side,
                                option_types=self.config.option_types,
                                contract_lookback_days=self.config.option_lookback_days,
                                underlying_daily_df=spot_df,
                                max_contracts_this_run=remaining_budget,
                                resume_from_cache=True,
                            )
                            del opt_df
                            fetched_now = int(opt_sum["contracts_fetched_from_api"])
                            rep.options_fetched_api += fetched_now
                            rep.options_loaded_cache += int(opt_sum["contracts_loaded_from_cache"])
                            rep.options_deferred_budget += int(opt_sum["contracts_deferred_by_budget"])
                            if remaining_budget is not None:
                                remaining_budget = max(0, remaining_budget - fetched_now)

                    if rep.futures_deferred_budget == 0 and rep.options_deferred_budget == 0:
                        self._update_coverage(state, u_key, expiries)
                    del spot_df
                    gc.collect()

                except Exception as exc:
                    rep.errors.append(f"{type(exc).__name__}: {exc}")

                reports.append(rep)

            finished_at = datetime.now().isoformat(timespec="seconds")
            total_api = sum(r.futures_fetched_api + r.options_fetched_api for r in reports)
            total_cache = sum(r.futures_loaded_cache + r.options_loaded_cache for r in reports)
            total_deferred = sum(
                r.futures_deferred_budget + r.options_deferred_budget for r in reports
            )
            any_errors = any(len(r.errors) > 0 for r in reports)

            summary = ArchiveRunSummary(
                run_started_at=started_at,
                run_finished_at=finished_at,
                dry_run=self.config.dry_run,
                window_from=window_from,
                window_to=window_to,
                budget_cap=self.config.max_contracts_per_run,
                total_api_contracts_fetched=total_api,
                total_cache_hits=total_cache,
                total_deferred_by_budget=total_deferred,
                holidays_synced=holidays_synced,
                underlyings=reports,
                complete=(total_deferred == 0 and not any_errors),
            )

            if not self.config.dry_run:
                recent = state.setdefault("recent_runs", [])
                recent.append(summary.to_dict())
                state["recent_runs"] = recent[-25:]  # Keep last 25 run logs compact
                self._save_state(state)

        return summary


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Idempotent NSE expired F&O Parquet archiver (beats Upstox's rolling expired window: doc ~6m / live up to ~2y)."
    )
    p.add_argument("--config", type=str, default=None, help="Optional JSON ArchiveConfig path")
    p.add_argument("--data-root", type=str, default="data/raw", help="Root folder for Parquet cache")
    p.add_argument(
        "--underlyings",
        nargs="+",
        default=None,
        help="Underlying keys, e.g. 'NSE_INDEX|Nifty 50' 'NSE_INDEX|Nifty Bank'",
    )
    p.add_argument("--lookback-days", type=int, default=180, help="Rolling lookback window (default 180d)")
    p.add_argument("--strikes-each-side", type=int, default=10, help="ATM +/- N strikes per expiry")
    p.add_argument(
        "--futures-intervals",
        nargs="+",
        default=["day"],
        help="Expired futures intervals to archive (default: day)",
    )
    p.add_argument(
        "--option-intervals",
        nargs="+",
        default=["5minute", "day"],
        help="Expired option intervals to archive (default: 5minute day)",
    )
    p.add_argument("--skip-futures", action="store_true", help="Do not archive expired futures")
    p.add_argument("--skip-options", action="store_true", help="Do not archive expired options")
    p.add_argument("--skip-holidays", action="store_true", help="Skip /v2/market/holidays sync")
    p.add_argument(
        "--max-contracts-per-run",
        type=int,
        default=400,
        help="Quota safety cap per cron invocation (0 = unlimited)",
    )
    p.add_argument("--dry-run", action="store_true", help="Discover expiries without fetching candles")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.max_contracts_per_run < 0:
        raise ValueError("--max-contracts-per-run must be >= 0.")
    if args.config:
        cfg = ArchiveConfig.from_json(args.config)
    else:
        cfg = ArchiveConfig(
            data_root=Path(args.data_root),
            underlyings=list(args.underlyings) if args.underlyings else list(DEFAULT_INDEX_UNDERLYINGS),
            lookback_days=args.lookback_days,
            include_futures=not args.skip_futures,
            include_options=not args.skip_options,
            futures_intervals=list(args.futures_intervals),
            option_intervals=list(args.option_intervals),
            strikes_each_side=args.strikes_each_side,
            max_contracts_per_run=None if args.max_contracts_per_run == 0 else args.max_contracts_per_run,
            sync_holidays=not args.skip_holidays,
            dry_run=args.dry_run,
        )

    try:
        summary = ExpiredFOArchiver(cfg).run()
    except ArchiveLockError as exc:
        print(f"[SKIP] {exc}", file=sys.stderr)
        return 0

    print(json.dumps(summary.to_dict(), indent=2))
    return 0 if summary.complete else 2


if __name__ == "__main__":
    raise SystemExit(main())
