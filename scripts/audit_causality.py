"""Automated Phase A zero-lookahead causality, fill-alignment, data hygiene,
and corporate-action anomaly audits.

Implements hard gates from `references/validation-audit.md` and
`references/nse-costs-and-rolls.md`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Audit Report Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class AuditCheckResult:
    name: str
    passed: bool
    summary: str
    details: dict = field(default_factory=dict)


@dataclass
class PhaseAAuditReport:
    checks: list[AuditCheckResult]
    survivorship_warning: str | None = None

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def format_summary(self) -> str:
        badge = "PASS" if self.passed else "FAIL"
        lines = [f"=== Phase A Causality & Integrity Audit: [{badge}] ==="]
        for c in self.checks:
            status = "PASS" if c.passed else "FAIL"
            lines.append(f"[{status}] {c.name}: {c.summary}")
        if self.survivorship_warning:
            lines.append(f"[WARN] Survivorship Disclosure: {self.survivorship_warning}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 1. Prefix-Truncation Causality Test (Mandatory Gate)
# ---------------------------------------------------------------------------

def audit_prefix_truncation(
    price_df: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], pd.DataFrame],
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    signal_cols: Sequence[str] | None = None,
    cutoff_quantiles: Sequence[float] = (0.25, 0.50, 0.75),
    future_horizon_dates: int = 100,
    atol: float = 1e-12,
) -> AuditCheckResult:
    """Verify bit-for-bit (or <= atol) invariance of signals under prefix truncation.

    For each cutoff date T_i:
      - Run `signal_fn` on `price_df[date <= T_i]` -> `sig_trunc`.
      - Run `signal_fn` on `price_df[date <= T_i + future_horizon_dates]` and slice
        to `date <= T_i` -> `sig_full`.
      - Assert identical values (including identical NaN positions) across all
        symbols and signal columns.
    """
    if date_col not in price_df.columns or symbol_col not in price_df.columns:
        raise ValueError(f"price_df must contain '{date_col}' and '{symbol_col}'.")

    df = price_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    unique_dates = np.sort(df[date_col].unique())
    if len(unique_dates) < 20:
        raise ValueError("Need at least 20 unique dates to run prefix-truncation audit.")

    violations: list[dict] = []
    tested_cutoffs: list[str] = []

    for q in cutoff_quantiles:
        idx = int(np.clip(round(q * (len(unique_dates) - 1)), 5, len(unique_dates) - 2))
        cutoff_dt = pd.Timestamp(unique_dates[idx])
        future_idx = min(len(unique_dates) - 1, idx + future_horizon_dates)
        future_dt = pd.Timestamp(unique_dates[future_idx])
        tested_cutoffs.append(cutoff_dt.strftime("%Y-%m-%d"))

        df_trunc_in = df[df[date_col] <= cutoff_dt].copy()
        df_full_in = df[df[date_col] <= future_dt].copy()

        sig_trunc = signal_fn(df_trunc_in).copy()
        sig_full = signal_fn(df_full_in).copy()

        sig_trunc[date_col] = pd.to_datetime(sig_trunc[date_col])
        sig_full[date_col] = pd.to_datetime(sig_full[date_col])
        sig_full_sliced = sig_full[sig_full[date_col] <= cutoff_dt].copy()

        key_cols = [date_col, symbol_col]
        if signal_cols is None:
            cols_to_check = [c for c in sig_trunc.columns if c not in key_cols]
        else:
            cols_to_check = list(signal_cols)

        trunc_dups = int(sig_trunc.duplicated(subset=key_cols).sum())
        full_dups = int(sig_full_sliced.duplicated(subset=key_cols).sum())
        if trunc_dups > 0 or full_dups > 0:
            violations.append(
                {
                    "cutoff": cutoff_dt.strftime("%Y-%m-%d"),
                    "issue": "duplicate_keys",
                    "trunc_duplicates": trunc_dups,
                    "full_duplicates": full_dups,
                }
            )
            continue

        merged = pd.merge(
            sig_trunc[key_cols + cols_to_check],
            sig_full_sliced[key_cols + cols_to_check],
            on=key_cols,
            how="outer",
            suffixes=("_trunc", "_full"),
            indicator=True,
        )

        unmatched = int((merged["_merge"] != "both").sum())
        if unmatched > 0:
            violations.append(
                {
                    "cutoff": cutoff_dt.strftime("%Y-%m-%d"),
                    "issue": "index_mismatch",
                    "unmatched_rows": unmatched,
                }
            )
            continue

        for col in cols_to_check:
            a = merged[f"{col}_trunc"]
            b = merged[f"{col}_full"]
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                a_arr = a.to_numpy(dtype="float64", na_value=np.nan)
                b_arr = b.to_numpy(dtype="float64", na_value=np.nan)
                both_nan = np.isnan(a_arr) & np.isnan(b_arr)
                close = np.isclose(a_arr, b_arr, rtol=0.0, atol=atol, equal_nan=False)
                mismatch_mask = ~(both_nan | close)
                n_bad = int(mismatch_mask.sum())
                if n_bad > 0:
                    max_diff = float(
                        np.nanmax(np.abs(a_arr[mismatch_mask] - b_arr[mismatch_mask]))
                        if np.any(~np.isnan(a_arr[mismatch_mask]) & ~np.isnan(b_arr[mismatch_mask]))
                        else np.nan
                    )
                    first_bad_row = merged.loc[mismatch_mask, key_cols].iloc[0].to_dict()
                    violations.append(
                        {
                            "cutoff": cutoff_dt.strftime("%Y-%m-%d"),
                            "column": col,
                            "mismatched_rows": n_bad,
                            "max_abs_diff": max_diff,
                            "first_mismatch": {k: str(v) for k, v in first_bad_row.items()},
                        }
                    )
            else:
                mismatch_mask = (a != b) & ~(a.isna() & b.isna())
                n_bad = int(mismatch_mask.sum())
                if n_bad > 0:
                    violations.append(
                        {
                            "cutoff": cutoff_dt.strftime("%Y-%m-%d"),
                            "column": col,
                            "mismatched_rows": n_bad,
                        }
                    )

    passed = len(violations) == 0
    summary = (
        f"Passed bit-for-bit (atol={atol}) across {len(tested_cutoffs)} cutoffs ({', '.join(tested_cutoffs)})."
        if passed
        else f"LOOKAHEAD LEAK DETECTED: {len(violations)} mismatch group(s) across cutoffs {tested_cutoffs}."
    )
    return AuditCheckResult(
        name="prefix_truncation_causality",
        passed=passed,
        summary=summary,
        details={"cutoffs": tested_cutoffs, "violations": violations},
    )


# ---------------------------------------------------------------------------
# 2. Signal-to-Fill Timestamp Alignment Check
# ---------------------------------------------------------------------------

def audit_signal_fill_alignment(
    trades_df: pd.DataFrame,
    *,
    signal_ts_col: str = "signal_timestamp",
    fill_ts_col: str = "fill_timestamp",
    require_next_day_for_daily: bool = False,
) -> AuditCheckResult:
    """Assert fill_timestamp > signal_timestamp for every simulated trade."""
    for col in (signal_ts_col, fill_ts_col):
        if col not in trades_df.columns:
            raise ValueError(f"trades_df missing required column '{col}'.")

    if trades_df.empty:
        return AuditCheckResult(
            name="signal_to_fill_alignment",
            passed=True,
            summary="No trades in log; alignment vacuously passed.",
        )

    sig_ts = pd.to_datetime(trades_df[signal_ts_col])
    fill_ts = pd.to_datetime(trades_df[fill_ts_col])

    # Align timezone awareness if only one side is tz-aware
    if (sig_ts.dt.tz is None) != (fill_ts.dt.tz is None):
        if sig_ts.dt.tz is not None:
            sig_ts = sig_ts.dt.tz_localize(None)
        if fill_ts.dt.tz is not None:
            fill_ts = fill_ts.dt.tz_localize(None)

    nat_mask = sig_ts.isna() | fill_ts.isna()
    if require_next_day_for_daily:
        order_bad = fill_ts.dt.normalize() <= sig_ts.dt.normalize()
    else:
        order_bad = fill_ts <= sig_ts

    bad_mask = nat_mask | order_bad

    n_bad = int(bad_mask.sum())
    n_nat = int(nat_mask.sum())
    passed = n_bad == 0
    bad_examples = (
        trades_df.loc[bad_mask, [signal_ts_col, fill_ts_col]].head(5).astype(str).to_dict(orient="records")
        if not passed
        else []
    )
    if passed:
        summary = f"All {len(trades_df)} trades have strictly causal fill timestamps."
    elif n_nat > 0:
        summary = (
            f"ALIGNMENT VIOLATION: {n_bad} trade(s) failed alignment "
            f"({n_nat} with missing/NaT timestamp)."
        )
    else:
        summary = f"ALIGNMENT VIOLATION: {n_bad} trade(s) filled at or before signal timestamp."
    return AuditCheckResult(
        name="signal_to_fill_alignment",
        passed=passed,
        summary=summary,
        details={
            "total_trades": len(trades_df),
            "violations": n_bad,
            "nat_violations": n_nat,
            "examples": bad_examples,
        },
    )


# ---------------------------------------------------------------------------
# 3. Data Hygiene Assertions
# ---------------------------------------------------------------------------

def audit_data_hygiene(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    numeric_cols: Sequence[str] = ("open", "high", "low", "close"),
) -> AuditCheckResult:
    """Check duplicate (symbol, timestamp) keys, monotonicity, and inf/non-positive prices."""
    issues: list[str] = []

    dups = int(df.duplicated(subset=[symbol_col, date_col]).sum())
    if dups > 0:
        issues.append(f"{dups} duplicate ({symbol_col}, {date_col}) row(s)")

    non_monotonic_syms: list[str] = []
    for sym, grp in df.groupby(symbol_col, sort=False):
        ts = pd.to_datetime(grp[date_col])
        if not ts.is_monotonic_increasing:
            non_monotonic_syms.append(str(sym))
    if non_monotonic_syms:
        issues.append(f"{len(non_monotonic_syms)} symbol(s) with non-monotonic timestamps")

    inf_counts: dict[str, int] = {}
    non_pos_counts: dict[str, int] = {}
    for col in numeric_cols:
        if col in df.columns:
            arr = df[col].to_numpy(dtype="float64", na_value=np.nan)
            n_inf = int(np.isinf(arr).sum())
            n_non_pos = int((arr <= 0).sum())
            if n_inf > 0:
                inf_counts[col] = n_inf
            if n_non_pos > 0:
                non_pos_counts[col] = n_non_pos

    if inf_counts:
        issues.append(f"infinite values found: {inf_counts}")
    if non_pos_counts:
        issues.append(f"non-positive prices found: {non_pos_counts}")

    passed = len(issues) == 0
    summary = (
        f"Clean panel: {len(df)} rows across {df[symbol_col].nunique()} symbol(s)."
        if passed
        else "DATA HYGIENE FAILURE: " + "; ".join(issues)
    )
    return AuditCheckResult(
        name="data_hygiene",
        passed=passed,
        summary=summary,
        details={
            "duplicate_keys": dups,
            "non_monotonic_symbols": non_monotonic_syms[:10],
            "inf_counts": inf_counts,
            "non_positive_counts": non_pos_counts,
        },
    )


# ---------------------------------------------------------------------------
# 4. Equity Corporate-Action Jump Detector
# ---------------------------------------------------------------------------

def detect_corporate_action_jumps(
    df: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    close_col: str = "close",
    lower_threshold: float = -0.35,
    upper_threshold: float = 0.50,
    fail_on_jumps: bool = False,
    corporate_actions: Any = None,
) -> tuple[AuditCheckResult, pd.DataFrame]:
    """Flag single-day close-to-close jumps < -35% or > +50% for split/bonus audit."""
    work = df[[symbol_col, date_col, close_col]].copy()
    work[date_col] = pd.to_datetime(work[date_col]).dt.tz_localize(None).dt.normalize()
    work = work.sort_values([symbol_col, date_col])
    work["prev_close"] = work.groupby(symbol_col)[close_col].shift(1)
    work["pct_return"] = (work[close_col] / work["prev_close"]) - 1.0

    flagged = work[
        (work["pct_return"] < lower_threshold) | (work["pct_return"] > upper_threshold)
    ].copy().reset_index(drop=True)

    if corporate_actions is not None and not flagged.empty:
        # Cross-reference known corporate actions on flagged ex-dates
        ca_records = (
            corporate_actions.records
            if hasattr(corporate_actions, "records")
            else list(corporate_actions)
        )

        def _norm_ex_date(val: Any) -> pd.Timestamp:
            ts = pd.to_datetime(val)
            if ts.tzinfo is not None:
                ts = ts.tz_localize(None)
            return ts.normalize()

        ca_map = {(r.symbol, _norm_ex_date(r.ex_date)): r for r in ca_records}
        explanations = []
        for _, row in flagged.iterrows():
            key = (row[symbol_col], row[date_col])
            rec = ca_map.get(key)
            if rec is not None:
                explanations.append(f"{rec.action_type.value}: {rec.purpose or rec.notes or 'verified'}")
            else:
                explanations.append("UNEXPLAINED")
        flagged["explanation"] = explanations
        unexplained_count = sum(1 for e in explanations if e == "UNEXPLAINED")
    else:
        unexplained_count = len(flagged)

    passed = (unexplained_count == 0) if fail_on_jumps else True
    summary = (
        "No anomalous single-day close jumps detected."
        if flagged.empty
        else (
            f"Flagged {len(flagged)} single-day jump(s) outside "
            f"[{lower_threshold:.0%}, +{upper_threshold:.0%}] "
            f"({unexplained_count} unexplained) — verify splits/bonuses/demergers."
        )
    )
    return (
        AuditCheckResult(
            name="corporate_action_jump_check",
            passed=passed,
            summary=summary,
            details={"flagged_count": len(flagged)},
        ),
        flagged,
    )


# ---------------------------------------------------------------------------
# Unified Phase A Gate Runner
# ---------------------------------------------------------------------------

def run_phase_a_audit(
    price_df: pd.DataFrame,
    signal_fn: Callable[[pd.DataFrame], pd.DataFrame],
    trades_df: pd.DataFrame | None = None,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    signal_cols: Sequence[str] | None = None,
    using_current_constituents_only: bool = True,
    require_next_day_for_daily: bool = False,
    corporate_actions: Any = None,
    fail_on_jumps: bool = False,
    raise_on_failure: bool = True,
) -> PhaseAAuditReport:
    """Execute the full Phase A hard gate before accepting any backtest metrics."""
    checks = [
        audit_data_hygiene(price_df, date_col=date_col, symbol_col=symbol_col),
        audit_prefix_truncation(
            price_df,
            signal_fn,
            date_col=date_col,
            symbol_col=symbol_col,
            signal_cols=signal_cols,
        ),
    ]
    if trades_df is not None:
        checks.append(
            audit_signal_fill_alignment(
                trades_df,
                require_next_day_for_daily=require_next_day_for_daily,
            )
        )

    ca_check, _ = detect_corporate_action_jumps(
        price_df,
        date_col=date_col,
        symbol_col=symbol_col,
        corporate_actions=corporate_actions,
        fail_on_jumps=fail_on_jumps,
    )
    checks.append(ca_check)

    warning = (
        "Using live Upstox instrument master / contemporary index constituents without "
        "point-in-time historical membership; returns carry survivorship bias."
        if using_current_constituents_only
        else None
    )

    report = PhaseAAuditReport(checks=checks, survivorship_warning=warning)
    if raise_on_failure and not report.passed:
        raise AssertionError(report.format_summary())
    return report


# ---------------------------------------------------------------------------
# Self-Test Demo (Verifying Both Clean & Leaky Signals)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2024-01-01", periods=160)
    rows = []
    for sym in ("RELIANCE", "TCS", "HDFCBANK"):
        px = 1000.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.015, len(dates))))
        for dt, c in zip(dates, px):
            rows.append(
                {
                    "date": dt,
                    "symbol": sym,
                    "open": c * 0.998,
                    "high": c * 1.01,
                    "low": c * 0.99,
                    "close": c,
                }
            )
    sample_df = pd.DataFrame(rows)

    def clean_momentum_signal(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["mom_20"] = out.groupby("symbol")["close"].pct_change(20)
        out["rank_pct"] = out.groupby("date")["mom_20"].rank(pct=True)
        return out[["date", "symbol", "mom_20", "rank_pct"]]

    def leaky_zscore_signal(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        # Intentional bug: full-sample normalization leaks future mean/std
        out["leaky_z"] = out.groupby("symbol")["close"].transform(
            lambda s: (s - s.mean()) / s.std()
        )
        return out[["date", "symbol", "leaky_z"]]

    sample_trades = pd.DataFrame(
        {
            "signal_timestamp": pd.to_datetime(["2024-03-01 15:30:00", "2024-03-15 15:30:00"]),
            "fill_timestamp": pd.to_datetime(["2024-03-04 09:15:00", "2024-03-18 09:15:00"]),
        }
    )

    clean_report = run_phase_a_audit(
        sample_df,
        clean_momentum_signal,
        trades_df=sample_trades,
        raise_on_failure=True,
    )
    print(clean_report.format_summary())

    leaky_report = run_phase_a_audit(
        sample_df,
        leaky_zscore_signal,
        trades_df=sample_trades,
        raise_on_failure=False,
    )
    print("\n" + leaky_report.format_summary())
    assert not leaky_report.passed, "Expected leaky signal to fail Phase A audit!"
