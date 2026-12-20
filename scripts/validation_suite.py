"""Executable Phase B (Alpha Quality) & Phase C (Robustness, Walk-Forward,
Cost Stress, Deflated Sharpe & NSE Regime) Validation Suite.

Implements every quantitative gate documented in `references/validation-audit.md`
using numpy, pandas, and scipy. Designed to run cleanly against outputs from
`backtest_engine.py` and signal panels audited by `audit_causality.py`.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Default NSE Market Regimes (2016 - 2026+)
# ---------------------------------------------------------------------------

DEFAULT_NSE_REGIMES: dict[str, tuple[str, str]] = {
    "2016-2019 Chop & Narrow Rally": ("2016-01-01", "2019-12-31"),
    "2020 COVID Shock & Recovery": ("2020-01-01", "2020-12-31"),
    "2021-2024 Secular Bull": ("2021-01-01", "2024-09-30"),
    "2024-2026 Volatility & Consolidation": ("2024-10-01", "2026-12-31"),
}


# ---------------------------------------------------------------------------
# Helper: Core Performance & HAC Statistics
# ---------------------------------------------------------------------------

def _newey_west_tstat(series: np.ndarray, max_lag: int | None = None) -> float:
    """Compute Newey-West (HAC) t-statistic for the mean of a 1D time series."""
    x = np.asarray(series, dtype="float64")
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 3:
        return 0.0
    mean = float(np.mean(x))
    resid = x - mean
    if max_lag is None:
        max_lag = int(np.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    max_lag = min(max_lag, n - 1)

    gamma_0 = float(np.dot(resid, resid) / n)
    var_hac = gamma_0
    for lag in range(1, max_lag + 1):
        weight = 1.0 - (lag / (max_lag + 1.0))
        gamma_l = float(np.dot(resid[lag:], resid[:-lag]) / n)
        var_hac += 2.0 * weight * gamma_l

    if var_hac <= 0.0:
        return 0.0
    se = np.sqrt(var_hac / n)
    return float(mean / se) if se > 0 else 0.0


def compute_equity_metrics(
    equity_series: pd.Series | pd.DataFrame,
    *,
    date_col: str = "date",
    equity_col: str = "equity",
    risk_free_rate: float = 0.065,
    periods_per_year: int = 252,
) -> dict[str, float]:
    """Compute standard risk/return metrics from an equity curve."""
    if isinstance(equity_series, pd.DataFrame):
        df = equity_series.sort_values(date_col).reset_index(drop=True)
        eq = df[equity_col].astype("float64")
        dates = pd.to_datetime(df[date_col])
    else:
        eq = equity_series.astype("float64").reset_index(drop=True)
        dates = None

    if len(eq) < 2 or eq.iloc[0] <= 0:
        return {
            "total_return_pct": 0.0,
            "cagr_pct": 0.0,
            "ann_vol_pct": 0.0,
            "sharpe": 0.0,
            "sortino": 0.0,
            "calmar": 0.0,
            "max_drawdown_pct": 0.0,
            "max_dd_duration_days": 0.0,
            "n_observations": float(len(eq)),
        }

    daily_ret = eq.pct_change().dropna()
    n_ret = len(daily_ret)
    years = max(n_ret / float(periods_per_year), 1e-6)
    total_ret = float((eq.iloc[-1] / eq.iloc[0]) - 1.0)
    cagr = float((eq.iloc[-1] / eq.iloc[0]) ** (1.0 / years) - 1.0) if eq.iloc[-1] > 0 else -1.0

    std_daily = float(daily_ret.std(ddof=1)) if n_ret > 1 else 0.0
    ann_vol = std_daily * np.sqrt(periods_per_year)

    rf_daily = risk_free_rate / float(periods_per_year)
    excess = daily_ret - rf_daily
    sharpe = float((excess.mean() / std_daily) * np.sqrt(periods_per_year)) if std_daily > 0 else 0.0

    downside_diff = np.minimum(0.0, daily_ret.to_numpy(dtype="float64") - rf_daily)
    downside_var = float(np.mean(downside_diff ** 2)) if n_ret > 0 else 0.0
    downside_vol = float(np.sqrt(downside_var) * np.sqrt(periods_per_year)) if downside_var > 0 else 0.0
    sortino = float((cagr - risk_free_rate) / downside_vol) if downside_vol > 0 else 0.0

    running_max = eq.cummax()
    dd = (eq / running_max) - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    # Max drawdown duration in trading bars (or calendar days if dates available)
    in_dd = dd < 0
    max_dd_dur = 0
    cur_dur = 0
    dd_start_dt = None
    for i, flag in enumerate(in_dd):
        if flag:
            if dates is not None:
                if dd_start_dt is None:
                    dd_start_dt = dates.iloc[max(0, i - 1)]
                cur_dur = int((dates.iloc[i] - dd_start_dt).days)
            else:
                cur_dur += 1
            max_dd_dur = max(max_dd_dur, cur_dur)
        else:
            cur_dur = 0
            dd_start_dt = None

    return {
        "total_return_pct": total_ret * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "calmar": calmar,
        "max_drawdown_pct": max_dd * 100.0,
        "max_dd_duration_days": float(max_dd_dur),
        "n_observations": float(len(eq)),
    }


def _to_naive_day(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s)
    if getattr(d.dt, "tz", None) is not None:
        d = d.dt.tz_localize(None)
    return d.dt.normalize()


def compute_benchmark_comparison(
    equity_curve: pd.DataFrame,
    benchmark: pd.DataFrame | pd.Series,
    *,
    date_col: str = "date",
    equity_col: str = "equity",
    benchmark_col: str = "close",
    risk_free_rate: float = 0.065,
    periods_per_year: int = 252,
    min_overlap: int = 60,
) -> dict[str, float | bool | str]:
    """Compare a strategy equity curve with a buy-and-hold benchmark.

    `benchmark` is a DataFrame with `date_col` and `benchmark_col` (or a Series indexed by date)
    holding the benchmark LEVEL (index close or ETF close). Prefer a total-return series
    (e.g. Nifty 50 TRI); a price series omits dividends and understates the hurdle.

    Returns `{"available": False, "reason": ...}` when the overlap is too short to say anything,
    otherwise CAGR/Sharpe/drawdown for both, excess CAGR, CAPM alpha and beta (annualised,
    over the risk-free rate), correlation, information ratio, up/down capture and `beats_index`
    (excess CAGR > 0 AND strategy Sharpe > benchmark Sharpe).
    """
    if isinstance(benchmark, pd.Series):
        bdf = pd.DataFrame({date_col: benchmark.index, benchmark_col: benchmark.to_numpy()})
    else:
        bdf = benchmark[[date_col, benchmark_col]].copy()
    sdf = equity_curve[[date_col, equity_col]].copy()
    sdf[date_col] = _to_naive_day(sdf[date_col])
    bdf[date_col] = _to_naive_day(bdf[date_col])
    merged = (
        sdf.drop_duplicates(date_col).merge(bdf.drop_duplicates(date_col), on=date_col, how="inner", suffixes=("", "_b"))
        .sort_values(date_col)
        .reset_index(drop=True)
    )
    merged = merged[(merged[equity_col] > 0) & (merged[benchmark_col] > 0)]
    if len(merged) < min_overlap:
        return {"available": False, "reason": f"only {len(merged)} overlapping dates (need >= {min_overlap})"}

    s_eq = merged[[date_col, equity_col]]
    b_eq = merged[[date_col, benchmark_col]].rename(columns={benchmark_col: equity_col})
    sm = compute_equity_metrics(s_eq, date_col=date_col, equity_col=equity_col,
                                risk_free_rate=risk_free_rate, periods_per_year=periods_per_year)
    bm = compute_equity_metrics(b_eq, date_col=date_col, equity_col=equity_col,
                                risk_free_rate=risk_free_rate, periods_per_year=periods_per_year)

    rs = merged[equity_col].astype("float64").pct_change().dropna().to_numpy()
    rb = merged[benchmark_col].astype("float64").pct_change().dropna().to_numpy()
    rf_d = risk_free_rate / periods_per_year
    var_b = float(np.var(rb, ddof=1))
    beta = float(np.cov(rs, rb, ddof=1)[0, 1] / var_b) if var_b > 0 else float("nan")
    alpha_d = float(np.mean(rs - rf_d) - beta * np.mean(rb - rf_d)) if np.isfinite(beta) else float("nan")
    corr = float(np.corrcoef(rs, rb)[0, 1]) if len(rs) > 2 else float("nan")
    active = rs - rb
    te = float(np.std(active, ddof=1) * np.sqrt(periods_per_year))
    ir = float(np.mean(active) * periods_per_year / te) if te > 0 else float("nan")
    up, down = rb > 0, rb < 0
    up_cap = float(np.mean(rs[up]) / np.mean(rb[up])) if up.any() else float("nan")
    down_cap = float(np.mean(rs[down]) / np.mean(rb[down])) if down.any() else float("nan")
    excess_cagr = sm["cagr_pct"] - bm["cagr_pct"]
    beats = bool(excess_cagr > 0 and sm["sharpe"] > bm["sharpe"])
    treynor = float((sm["cagr_pct"] - risk_free_rate * 100.0) / beta) if (np.isfinite(beta) and beta > 0.05) else None
    return {
        "available": True,
        "n_overlap": len(merged),
        "strategy_cagr_pct": sm["cagr_pct"],
        "benchmark_cagr_pct": bm["cagr_pct"],
        "excess_cagr_pct": excess_cagr,
        "strategy_sharpe": sm["sharpe"],
        "benchmark_sharpe": bm["sharpe"],
        "strategy_max_dd_pct": sm["max_drawdown_pct"],
        "benchmark_max_dd_pct": bm["max_drawdown_pct"],
        "beta": beta,
        "alpha_ann_pct": alpha_d * periods_per_year * 100.0,
        "treynor_ratio": treynor,
        "correlation": corr,
        "tracking_error_pct": te * 100.0,
        "information_ratio": ir,
        "up_capture": up_cap,
        "down_capture": down_cap,
        "beats_index": beats,
    }


# ---------------------------------------------------------------------------
# Phase B — Cross-Sectional & Signal Quality Diagnostics
# ---------------------------------------------------------------------------

@dataclass
class RankICReport:
    horizon: int
    ic_series: pd.Series
    mean_ic: float
    std_ic: float
    icir: float
    hit_rate_pct: float
    t_stat_hac: float
    n_dates: int
    passed_threshold: bool


def attach_forward_returns(
    panel_df: pd.DataFrame,
    horizons: Sequence[int] = (1, 3, 5, 10, 20),
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    entry_price_col: str = "open",
    exit_price_col: str = "close",
) -> pd.DataFrame:
    """Attach strictly causal T+1 forward return labels `fwd_ret_{h}d` OUTSIDE signal code.

    For a signal observed at close of day t:
    - Entry occurs at `entry_price_col(t + 1)` (default `open(t + 1)`).
    - Exit occurs at `exit_price_col(t + h)` (default `close(t + h)`).
    Note: Returned columns are prefixed `fwd_` and MUST NEVER be passed into signal_fn.
    """
    df = panel_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([symbol_col, date_col]).reset_index(drop=True)

    grp = df.groupby(symbol_col, sort=False)
    entry_px = grp[entry_price_col].shift(-1)
    for h in horizons:
        if h < 1:
            raise ValueError(f"Horizon must be >= 1, got {h}.")
        exit_px = grp[exit_price_col].shift(-h)
        df[f"fwd_ret_{h}d"] = (exit_px / entry_px) - 1.0
    return df


def compute_rank_ic(
    df: pd.DataFrame,
    *,
    signal_col: str,
    fwd_return_col: str,
    date_col: str = "date",
    horizon: int = 5,
    min_cross_section: int = 5,
    ic_threshold: float = 0.02,
) -> RankICReport:
    """Compute cross-sectional Spearman Rank IC, ICIR, hit rate, and HAC t-stat."""
    work = df[[date_col, signal_col, fwd_return_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col])

    ic_records: list[tuple[pd.Timestamp, float]] = []
    for dt, grp in work.groupby(date_col, sort=True):
        if len(grp) < min_cross_section:
            continue
        if grp[signal_col].nunique() < 2 or grp[fwd_return_col].nunique() < 2:
            continue
        corr, _ = stats.spearmanr(grp[signal_col], grp[fwd_return_col])
        if np.isfinite(corr):
            ic_records.append((pd.Timestamp(dt), float(corr)))

    if not ic_records:
        empty_s = pd.Series(dtype="float64", name="rank_ic")
        return RankICReport(
            horizon=horizon,
            ic_series=empty_s,
            mean_ic=0.0,
            std_ic=0.0,
            icir=0.0,
            hit_rate_pct=0.0,
            t_stat_hac=0.0,
            n_dates=0,
            passed_threshold=False,
        )

    dates_idx, vals = zip(*ic_records)
    ic_series = pd.Series(vals, index=pd.DatetimeIndex(dates_idx), name="rank_ic")
    mean_ic = float(ic_series.mean())
    std_ic = float(ic_series.std(ddof=1)) if len(ic_series) > 1 else 0.0
    icir = float(mean_ic / std_ic) if std_ic > 0 else 0.0
    hit_rate = float((ic_series > 0).mean() * 100.0)
    t_hac = _newey_west_tstat(ic_series.to_numpy(), max_lag=max(1, horizon - 1))

    return RankICReport(
        horizon=horizon,
        ic_series=ic_series,
        mean_ic=mean_ic,
        std_ic=std_ic,
        icir=icir,
        hit_rate_pct=hit_rate,
        t_stat_hac=t_hac,
        n_dates=len(ic_series),
        passed_threshold=(mean_ic > ic_threshold),
    )


def compute_ic_decay_table(
    df: pd.DataFrame,
    *,
    signal_col: str,
    horizons: Sequence[int] = (1, 3, 5, 10, 20),
    date_col: str = "date",
    min_cross_section: int = 5,
) -> pd.DataFrame:
    """Compute Rank IC summary across multiple forward horizons (`fwd_ret_{h}d`)."""
    rows = []
    for h in horizons:
        col = f"fwd_ret_{h}d"
        if col not in df.columns:
            continue
        rep = compute_rank_ic(
            df,
            signal_col=signal_col,
            fwd_return_col=col,
            date_col=date_col,
            horizon=h,
            min_cross_section=min_cross_section,
        )
        rows.append(
            {
                "horizon_days": h,
                "mean_rank_ic": rep.mean_ic,
                "std_ic": rep.std_ic,
                "icir": rep.icir,
                "hit_rate_pct": rep.hit_rate_pct,
                "t_stat_hac": rep.t_stat_hac,
                "n_dates": rep.n_dates,
            }
        )
    return pd.DataFrame(rows)


@dataclass
class QuantileBucketReport:
    bucket_summary: pd.DataFrame
    long_short_mean_return_pct: float
    is_strictly_monotonic: bool
    spearman_bucket_order: float


def compute_quantile_buckets(
    df: pd.DataFrame,
    *,
    signal_col: str,
    fwd_return_col: str,
    date_col: str = "date",
    n_quantiles: int = 5,
    min_cross_section: int = 10,
) -> QuantileBucketReport:
    """Sort universe into Q1..Qn equal-weight buckets each date and test monotonicity."""
    work = df[[date_col, signal_col, fwd_return_col]].dropna().copy()
    work[date_col] = pd.to_datetime(work[date_col])

    bucket_rows: list[dict[str, Any]] = []
    for dt, grp in work.groupby(date_col, sort=True):
        if len(grp) < max(min_cross_section, n_quantiles):
            continue
        ranks = grp[signal_col].rank(method="first")
        try:
            q_labels = pd.qcut(ranks, q=n_quantiles, labels=range(1, n_quantiles + 1))
        except ValueError:
            continue
        tmp = grp.assign(bucket=q_labels.astype(int))
        means = tmp.groupby("bucket")[fwd_return_col].mean()
        row = {"date": dt}
        for b in range(1, n_quantiles + 1):
            row[f"Q{b}"] = float(means.get(b, np.nan))
        bucket_rows.append(row)

    if not bucket_rows:
        return QuantileBucketReport(
            bucket_summary=pd.DataFrame(columns=["bucket", "mean_return_pct", "std_return_pct", "n_dates"]),
            long_short_mean_return_pct=0.0,
            is_strictly_monotonic=False,
            spearman_bucket_order=0.0,
        )

    per_date = pd.DataFrame(bucket_rows).sort_values("date")
    summary_rows = []
    mean_vals = []
    for b in range(1, n_quantiles + 1):
        col = f"Q{b}"
        s = per_date[col].dropna()
        m = float(s.mean()) if len(s) else np.nan
        mean_vals.append(m)
        summary_rows.append(
            {
                "bucket": col,
                "mean_return_pct": m * 100.0,
                "std_return_pct": float(s.std(ddof=1) * 100.0) if len(s) > 1 else 0.0,
                "n_dates": len(s),
            }
        )

    arr = np.array(mean_vals, dtype="float64")
    is_mono = bool(np.all(np.isfinite(arr)) and np.all(np.diff(arr) > 0))
    order_corr = (
        float(stats.spearmanr(np.arange(1, n_quantiles + 1), arr)[0])
        if np.all(np.isfinite(arr))
        else 0.0
    )
    ls_spread = float((arr[-1] - arr[0]) * 100.0) if np.isfinite(arr[0]) and np.isfinite(arr[-1]) else 0.0

    return QuantileBucketReport(
        bucket_summary=pd.DataFrame(summary_rows),
        long_short_mean_return_pct=ls_spread,
        is_strictly_monotonic=is_mono,
        spearman_bucket_order=order_corr,
    )


def compute_signal_autocorrelation(
    df: pd.DataFrame,
    *,
    signal_col: str,
    date_col: str = "date",
    symbol_col: str = "symbol",
    lag: int = 1,
) -> dict[str, float]:
    """Measure cross-sectional rank persistence (autocorrelation) across rebalance steps."""
    piv = (
        df[[date_col, symbol_col, signal_col]]
        .dropna()
        .pivot(index=date_col, columns=symbol_col, values=signal_col)
        .sort_index()
    )
    if len(piv) <= lag:
        return {"mean_rank_autocorr": 0.0, "implied_rank_turnover_pct": 0.0, "n_pairs": 0.0}

    ranks = piv.rank(axis=1, pct=True)
    corrs = []
    for i in range(lag, len(ranks)):
        a = ranks.iloc[i - lag]
        b = ranks.iloc[i]
        valid = a.notna() & b.notna()
        if valid.sum() >= 5:
            c = a[valid].corr(b[valid])
            if np.isfinite(c):
                corrs.append(float(c))

    mean_ac = float(np.mean(corrs)) if corrs else 0.0
    return {
        "mean_rank_autocorr": mean_ac,
        "implied_rank_turnover_pct": max(0.0, (1.0 - mean_ac) * 100.0),
        "n_pairs": float(len(corrs)),
    }


# ---------------------------------------------------------------------------
# Phase C — Walk-Forward Splits, Purged K-Fold, Cost Stress, DSR & Regimes
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class WalkForwardSplit:
    fold: int
    train_start: pd.Timestamp
    train_end: pd.Timestamp
    embargo_days: int
    test_start: pd.Timestamp
    test_end: pd.Timestamp


def generate_walk_forward_splits(
    dates: Sequence[pd.Timestamp] | pd.DatetimeIndex,
    *,
    train_bars: int = 756,    # ~3 trading years
    test_bars: int = 252,     # ~1 trading year
    step_bars: int | None = None,
    embargo_bars: int = 5,    # >= holding period to prevent overlapping-return leakage
    mode: Literal["rolling", "anchored"] = "rolling",
) -> list[WalkForwardSplit]:
    """Generate non-overlapping walk-forward IS/OOS splits with mandatory embargo gap."""
    cal = sorted(pd.to_datetime(pd.Index(dates).unique()))
    step = test_bars if step_bars is None else step_bars
    if train_bars < 10 or test_bars < 5 or step < 1 or embargo_bars < 0:
        raise ValueError("Invalid walk-forward window parameters.")

    splits: list[WalkForwardSplit] = []
    fold = 1
    train_end_idx = train_bars - 1
    while True:
        test_start_idx = train_end_idx + 1 + embargo_bars
        test_end_idx = test_start_idx + test_bars - 1
        if test_end_idx >= len(cal):
            break
        train_start_idx = 0 if mode == "anchored" else (train_end_idx - train_bars + 1)
        splits.append(
            WalkForwardSplit(
                fold=fold,
                train_start=pd.Timestamp(cal[train_start_idx]),
                train_end=pd.Timestamp(cal[train_end_idx]),
                embargo_days=embargo_bars,
                test_start=pd.Timestamp(cal[test_start_idx]),
                test_end=pd.Timestamp(cal[test_end_idx]),
            )
        )
        fold += 1
        train_end_idx += step
    return splits


def compute_walk_forward_efficiency(
    fold_results: Sequence[dict[str, float]],
    *,
    is_key: str = "is_sharpe",
    oos_key: str = "oos_sharpe",
    min_wfe_threshold: float = 0.50,
) -> dict[str, Any]:
    """Aggregate IS vs. OOS walk-forward fold results and flag overfitting (WFE < 0.50)."""
    if not fold_results:
        return {
            "mean_is": 0.0,
            "mean_oos": 0.0,
            "wfe": 0.0,
            "n_folds": 0,
            "passed_wfe": False,
        }
    is_vals = np.array([float(r[is_key]) for r in fold_results], dtype="float64")
    oos_vals = np.array([float(r[oos_key]) for r in fold_results], dtype="float64")
    mean_is = float(np.mean(is_vals))
    mean_oos = float(np.mean(oos_vals))
    wfe = float(mean_oos / mean_is) if mean_is > 0 else 0.0
    return {
        "mean_is": mean_is,
        "mean_oos": mean_oos,
        "wfe": wfe,
        "n_folds": len(fold_results),
        "passed_wfe": bool(mean_is > 0 and wfe >= min_wfe_threshold),
    }


class PurgedKFold:
    """Purged K-Fold CV splitter with embargo buffer (Lopez de Prado, AFML Ch. 7).

    Prevents leakage in tabular ML alpha pipelines where label horizons overlap
    adjacent validation folds.
    """

    def __init__(
        self,
        n_splits: int = 5,
        *,
        purge_bars: int = 5,
        embargo_pct: float = 0.02,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be >= 2.")
        self.n_splits = n_splits
        self.purge_bars = max(0, purge_bars)
        self.embargo_pct = max(0.0, embargo_pct)

    def split(
        self,
        dates: Sequence[pd.Timestamp] | pd.Series,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return list of (train_indices, val_indices) grouped by ordered unique dates."""
        dt_series = pd.to_datetime(pd.Series(dates)).reset_index(drop=True)
        unique_dates = np.sort(dt_series.unique())
        n_dates = len(unique_dates)
        if n_dates < self.n_splits * 2:
            raise ValueError("Not enough unique dates for requested n_splits.")

        embargo_bars = int(np.ceil(n_dates * self.embargo_pct))
        fold_slices = np.array_split(np.arange(n_dates), self.n_splits)

        splits: list[tuple[np.ndarray, np.ndarray]] = []
        for val_date_pos in fold_slices:
            v_start = int(val_date_pos[0])
            v_end = int(val_date_pos[-1])

            val_dates = set(unique_dates[v_start : v_end + 1])

            # Purge training dates immediately before val whose label horizon overlaps val
            purge_start = max(0, v_start - self.purge_bars)
            # Embargo training dates immediately after val to avoid serial correlation leak
            embargo_end = min(n_dates - 1, v_end + embargo_bars)

            excluded_dates = set(unique_dates[purge_start : embargo_end + 1])
            val_mask = dt_series.isin(val_dates).to_numpy()
            train_mask = ~dt_series.isin(excluded_dates).to_numpy()

            splits.append((np.flatnonzero(train_mask), np.flatnonzero(val_mask)))
        return splits


def run_cost_stress_matrix(
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    *,
    slippage_multipliers: Sequence[float] = (0.0, 1.0, 1.5, 2.0),
    date_col: str = "date",
    equity_col: str = "equity",
    risk_free_rate: float = 0.065,
    viability_sharpe_floor: float = 0.50,
) -> tuple[pd.DataFrame, bool]:
    """Instant vectorized 0x (Gross) / 1.0x / 1.5x / 2.0x friction stress matrix.

    Reconstructs daily net equity directly from an EventDrivenEngine output
    without re-running the simulation loop:
    - 0x (Gross): adds back 100% of statutory_and_brokerage and slippage.
    - m > 0: keeps 100% of post-April 2026 statutory_and_brokerage and scales
      slippage by multiplier `m`.
    """
    eq_df = equity_curve[[date_col, equity_col]].copy()
    eq_df[date_col] = _to_naive_day(eq_df[date_col])
    eq_df = eq_df.sort_values(date_col).reset_index(drop=True)

    # Aggregate daily costs from ledger
    if ledger.empty:
        daily_stat = pd.Series(0.0, index=eq_df[date_col])
        daily_slip = pd.Series(0.0, index=eq_df[date_col])
    else:
        led = ledger.copy()
        led["fill_date"] = _to_naive_day(led["fill_timestamp"])
        grouped = led.groupby("fill_date")[["statutory_and_brokerage", "slippage"]].sum()
        daily_stat = grouped["statutory_and_brokerage"].reindex(eq_df[date_col], fill_value=0.0)
        daily_slip = grouped["slippage"].reindex(eq_df[date_col], fill_value=0.0)

    cum_stat = daily_stat.cumsum().to_numpy(dtype="float64")
    cum_slip = daily_slip.cumsum().to_numpy(dtype="float64")
    base_eq = eq_df[equity_col].to_numpy(dtype="float64")

    rows = []
    sharpe_at_15x: float | None = None

    for mult in slippage_multipliers:
        if mult == 0.0:
            label = "0.0x (Gross)"
            adj_eq = base_eq + cum_stat + cum_slip
            total_cost = 0.0
        else:
            label = f"{mult:.1f}x ({'Base 2026' if mult == 1.0 else 'Stress'})"
            # Base equity already includes 1.0x statutory + 1.0x slippage; adjust delta slippage
            adj_eq = base_eq - (mult - 1.0) * cum_slip
            total_cost = float(cum_stat[-1] + mult * cum_slip[-1]) if len(cum_stat) else 0.0

        scenario_df = pd.DataFrame({date_col: eq_df[date_col], equity_col: adj_eq})
        m = compute_equity_metrics(
            scenario_df,
            date_col=date_col,
            equity_col=equity_col,
            risk_free_rate=risk_free_rate,
        )
        if np.isclose(mult, 1.5):
            sharpe_at_15x = m["sharpe"]

        rows.append(
            {
                "scenario": label,
                "slippage_multiplier": mult,
                "cagr_pct": m["cagr_pct"],
                "ann_vol_pct": m["ann_vol_pct"],
                "sharpe": m["sharpe"],
                "sortino": m["sortino"],
                "calmar": m["calmar"],
                "max_drawdown_pct": m["max_drawdown_pct"],
                "max_dd_duration_days": m["max_dd_duration_days"],
                "ending_equity_inr": float(adj_eq[-1]) if len(adj_eq) else 0.0,
                "total_friction_inr": total_cost,
            }
        )

    stress_df = pd.DataFrame(rows)
    viable = True if sharpe_at_15x is None else bool(sharpe_at_15x >= viability_sharpe_floor)
    return stress_df, viable


def compute_deflated_sharpe_ratio(
    returns: Sequence[float] | pd.Series,
    *,
    n_trials: int = 1,
    risk_free_rate: float = 0.065,
    periods_per_year: int = 252,
    trial_sharpe_std: float | None = None,
) -> dict[str, float]:
    """Compute Deflated Sharpe Ratio (Bailey & Lopez de Prado, 2014).

    Adjusts observed Sharpe ratio for non-normal skewness/kurtosis and multiple
    testing across `n_trials` strategy/parameter variants.
    Returns DSR probability in [0, 1] (values >= 0.95 indicate high confidence).
    """
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 10 or np.std(r, ddof=1) == 0:
        return {
            "observed_sharpe_ann": 0.0,
            "expected_max_sharpe_ann": 0.0,
            "dsr_probability": 0.0,
            "skewness": 0.0,
            "kurtosis": 3.0,
            "n_trials": float(n_trials),
        }

    rf_per_bar = risk_free_rate / float(periods_per_year)
    excess = r - rf_per_bar
    sr_bar = float(np.mean(excess) / np.std(r, ddof=1))
    sr_ann = sr_bar * np.sqrt(periods_per_year)

    skew = float(stats.skew(r, bias=False))
    # Full (non-excess) Pearson kurtosis; normal = 3.0
    kurt = float(stats.kurtosis(r, fisher=False, bias=False))

    # Expected maximum Sharpe under null across N independent trials
    n_eff = max(1, int(n_trials))
    if n_eff == 1:
        sr_star_bar = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = stats.norm.ppf(1.0 - (1.0 / n_eff))
        z2 = stats.norm.ppf(1.0 - (1.0 / (n_eff * np.e)))
        # Cross-trial Sharpe standard deviation (per-bar scale)
        if trial_sharpe_std is not None and trial_sharpe_std > 0:
            sigma_sr_bar = trial_sharpe_std / np.sqrt(periods_per_year)
        else:
            # Conservative analytical null std of sample SR across trials ~ 1/sqrt(n-1)
            sigma_sr_bar = 1.0 / np.sqrt(max(1, n - 1))
        sr_star_bar = sigma_sr_bar * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    # Variance of SR estimator adjusting for skewness and kurtosis
    denom_sq = 1.0 - skew * sr_bar + ((kurt - 1.0) / 4.0) * (sr_bar ** 2)
    denom_sq = max(denom_sq, 1e-9)
    z_stat = (sr_bar - sr_star_bar) * np.sqrt(n - 1.0) / np.sqrt(denom_sq)
    dsr_prob = float(stats.norm.cdf(z_stat))

    return {
        "observed_sharpe_ann": float(sr_ann),
        "expected_max_sharpe_ann": float(sr_star_bar * np.sqrt(periods_per_year)),
        "dsr_probability": dsr_prob,
        "skewness": skew,
        "kurtosis": kurt,
        "n_trials": float(n_eff),
    }


def evaluate_parameter_plateau(
    base_params: dict[str, float | int],
    score_fn: Callable[[dict[str, float | int]], float],
    *,
    perturbation_pct: float = 0.20,
    min_retention_ratio: float = 0.60,
) -> tuple[pd.DataFrame, bool]:
    """Perturb each parameter by +/-20% and check for sharp needle-in-haystack peaks."""
    base_score = float(score_fn(dict(base_params)))
    rows: list[dict[str, Any]] = [
        {
            "parameter": "BASELINE",
            "shift": "0%",
            "value": str(base_params),
            "score": base_score,
            "retention_ratio": 1.0,
        }
    ]
    retention_ratios: list[float] = []

    for param, val in base_params.items():
        for sign, label in ((-1, f"-{int(perturbation_pct*100)}%"), (1, f"+{int(perturbation_pct*100)}%")):
            if val == 0:
                shifted = float(sign * perturbation_pct)
            else:
                shifted = val + sign * abs(val) * perturbation_pct

            if isinstance(val, int) and not isinstance(val, bool):
                if val > 0:
                    new_val: int | float = max(1, int(round(shifted)))
                    if new_val == val:
                        new_val = max(1, val + sign)
                else:
                    new_val = int(round(shifted))
                    if new_val == val:
                        new_val = val + sign
            else:
                new_val = float(shifted)

            cand = dict(base_params)
            cand[param] = new_val
            sc = float(score_fn(cand))
            ret = (sc / base_score) if base_score > 0 else 0.0
            retention_ratios.append(ret)
            rows.append(
                {
                    "parameter": param,
                    "shift": label,
                    "value": str(new_val),
                    "score": sc,
                    "retention_ratio": ret,
                }
            )

    plateau_df = pd.DataFrame(rows)
    passed = bool(
        base_score > 0
        and len(retention_ratios) > 0
        and float(np.median(retention_ratios)) >= min_retention_ratio
        and float(np.min(retention_ratios)) >= (min_retention_ratio * 0.5)
    )
    return plateau_df, passed


def compute_regime_breakdown(
    equity_curve: pd.DataFrame,
    *,
    regimes: dict[str, tuple[str, str]] | None = None,
    date_col: str = "date",
    equity_col: str = "equity",
    risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Compute CAGR, Sharpe, Volatility, and Max DD across NSE market regimes."""
    regime_map = regimes or DEFAULT_NSE_REGIMES
    df = equity_curve[[date_col, equity_col]].copy()
    df[date_col] = _to_naive_day(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)

    rows = []
    for name, (start_s, end_s) in regime_map.items():
        sub = df[(df[date_col] >= pd.Timestamp(start_s)) & (df[date_col] <= pd.Timestamp(end_s))]
        if len(sub) < 5:
            continue
        m = compute_equity_metrics(
            sub,
            date_col=date_col,
            equity_col=equity_col,
            risk_free_rate=risk_free_rate,
        )
        rows.append(
            {
                "regime": name,
                "start_date": sub[date_col].iloc[0].strftime("%Y-%m-%d"),
                "end_date": sub[date_col].iloc[-1].strftime("%Y-%m-%d"),
                "trading_days": len(sub),
                "total_return_pct": m["total_return_pct"],
                "cagr_pct": m["cagr_pct"],
                "ann_vol_pct": m["ann_vol_pct"],
                "sharpe": m["sharpe"],
                "max_drawdown_pct": m["max_drawdown_pct"],
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Discrete Event / Level Studies: Same-Day Matched Placebo & Block Bootstrap
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class MatchedPlaceboReport:
    """Result of a discrete event/level study against same-day matched placebo zones."""

    n_events: int
    n_placebos: int
    n_matched_dates: int
    mean_event: float
    mean_placebo: float
    mean_diff: float
    se_boot: float
    ci_low: float
    ci_high: float
    t_stat_hac: float
    p_value_boot: float
    block_size: int
    n_boot: int
    alpha: float
    passed: bool
    matched_daily: pd.DataFrame


def evaluate_matched_placebo_event_study(
    events_df: pd.DataFrame,
    placebo_df: pd.DataFrame,
    *,
    outcome_col: str,
    date_col: str = "date",
    match_cols: Sequence[str] = (),
    block_size: int = 5,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> MatchedPlaceboReport:
    """Compare discrete events/levels against same-day matched placebo zones.

    Designed for S/R touches, breakouts, gap fills, and other discrete triggers
    where cross-sectional Rank IC is a poor fit:
    1. Matches events and placebos strictly within the same `date_col` (plus any
       optional `match_cols` strata such as direction, ATR bucket, or symbol).
    2. Clusters to one mean excess outcome per unique trading date so multiple
       same-day events do not inflate sample size or t-statistics.
    3. Runs a date-clustered moving-block bootstrap to compute a confidence
       interval and two-sided p-value robust to serial dependence.
    """
    if block_size < 1:
        raise ValueError("block_size must be >= 1.")
    if n_boot < 100:
        raise ValueError("n_boot must be >= 100.")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be in (0, 1).")

    key_cols = [date_col, *match_cols]
    ev = events_df[key_cols + [outcome_col]].copy()
    pl = placebo_df[key_cols + [outcome_col]].copy()
    ev[date_col] = _to_naive_day(ev[date_col])
    pl[date_col] = _to_naive_day(pl[date_col])
    ev[outcome_col] = pd.to_numeric(ev[outcome_col], errors="coerce")
    pl[outcome_col] = pd.to_numeric(pl[outcome_col], errors="coerce")
    ev = ev.dropna(subset=[outcome_col])
    pl = pl.dropna(subset=[outcome_col])

    ev_grp = ev.groupby(key_cols, observed=True)[outcome_col].agg(event_mean="mean", n_events="size").reset_index()
    pl_grp = pl.groupby(key_cols, observed=True)[outcome_col].agg(placebo_mean="mean", n_placebos="size").reset_index()

    merged = ev_grp.merge(pl_grp, on=key_cols, how="inner")
    if merged.empty:
        return MatchedPlaceboReport(
            n_events=0,
            n_placebos=0,
            n_matched_dates=0,
            mean_event=0.0,
            mean_placebo=0.0,
            mean_diff=0.0,
            se_boot=0.0,
            ci_low=0.0,
            ci_high=0.0,
            t_stat_hac=0.0,
            p_value_boot=1.0,
            block_size=block_size,
            n_boot=n_boot,
            alpha=alpha,
            passed=False,
            matched_daily=pd.DataFrame(columns=[date_col, "event_mean", "placebo_mean", "diff", "n_events", "n_placebos"]),
        )

    merged["diff"] = merged["event_mean"] - merged["placebo_mean"]
    daily = (
        merged.groupby(date_col, observed=True)
        .agg(
            event_mean=("event_mean", "mean"),
            placebo_mean=("placebo_mean", "mean"),
            diff=("diff", "mean"),
            n_events=("n_events", "sum"),
            n_placebos=("n_placebos", "sum"),
        )
        .sort_index()
        .reset_index()
    )

    diffs = daily["diff"].to_numpy(dtype="float64")
    n_days = len(diffs)
    mean_event = float(daily["event_mean"].mean())
    mean_placebo = float(daily["placebo_mean"].mean())
    mean_diff = float(np.mean(diffs))
    t_hac = _newey_west_tstat(diffs)

    # Date-clustered circular moving-block bootstrap
    rng = np.random.default_rng(seed)
    eff_block = min(block_size, n_days)
    n_blocks = int(np.ceil(n_days / eff_block))
    offsets = np.arange(eff_block)
    starts = rng.integers(0, n_days, size=(n_boot, n_blocks))
    idx = (starts[:, :, None] + offsets[None, None, :]) % n_days
    idx = idx.reshape(n_boot, n_blocks * eff_block)[:, :n_days]
    boot_means = diffs[idx].mean(axis=1)

    se_boot = float(np.std(boot_means, ddof=1)) if n_boot > 1 else 0.0
    ci_low = float(np.quantile(boot_means, alpha / 2.0))
    ci_high = float(np.quantile(boot_means, 1.0 - alpha / 2.0))

    # Centered two-sided bootstrap p-value under H0: mean_diff == 0
    centered = boot_means - mean_diff
    p_boot = float(np.mean(np.abs(centered) >= abs(mean_diff)))
    passed = bool(p_boot < alpha and (ci_low > 0.0 or ci_high < 0.0))

    return MatchedPlaceboReport(
        n_events=int(daily["n_events"].sum()),
        n_placebos=int(daily["n_placebos"].sum()),
        n_matched_dates=n_days,
        mean_event=mean_event,
        mean_placebo=mean_placebo,
        mean_diff=mean_diff,
        se_boot=se_boot,
        ci_low=ci_low,
        ci_high=ci_high,
        t_stat_hac=t_hac,
        p_value_boot=p_boot,
        block_size=block_size,
        n_boot=n_boot,
        alpha=alpha,
        passed=passed,
        matched_daily=daily,
    )
