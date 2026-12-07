"""Overfitting and robustness statistics that go beyond a single Sharpe ratio.

All functions take plain arrays/DataFrames of *periodic returns* (pass excess returns if you want a
risk-free adjustment) and a `seed` for reproducibility. None of them proves a strategy works; they
quantify how likely a good-looking result is to be luck, and how fragile it is.

* `probability_of_backtest_overfitting` - CSCV PBO (Bailey, Borwein, Lopez de Prado, Zhu).
* `bootstrap_sharpe_ci`                 - stationary-bootstrap confidence interval for the Sharpe.
* `reality_check_pvalue`                - White's Reality Check: is the best of K strategies better than chance?
* `trade_reshuffle_monte_carlo`         - sequence risk: drawdown and ruin odds if the same trades came in another order.
* `capacity_estimate`                   - how far a strategy can be scaled before its participation limit binds.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd


def _sharpe(returns: np.ndarray, periods_per_year: int) -> float:
    sd = float(np.std(returns, ddof=1)) if len(returns) > 1 else 0.0
    return float(np.mean(returns) / sd * math.sqrt(periods_per_year)) if sd > 0 else 0.0


def _stationary_indices(n_obs: int, n_boot: int, block_len: float, rng: np.random.Generator) -> np.ndarray:
    """(n_boot, n_obs) resample indices; geometric block lengths with mean `block_len`."""
    p = 1.0 / max(block_len, 1.0)
    idx = np.empty((n_boot, n_obs), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_obs, n_boot)
    fresh = rng.random((n_boot, n_obs)) < p
    starts = rng.integers(0, n_obs, (n_boot, n_obs))
    for t in range(1, n_obs):
        idx[:, t] = np.where(fresh[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_obs)
    return idx


def _auto_block(n_obs: int) -> float:
    return float(max(2, round(n_obs ** (1.0 / 3.0))))


# ---------------------------------------------------------------------------------------------
def probability_of_backtest_overfitting(
    returns: pd.DataFrame | np.ndarray,
    *,
    n_blocks: int = 16,
    max_combinations: int = 5000,
    periods_per_year: int = 252,
    seed: int | None = 0,
) -> dict[str, Any]:
    """CSCV probability of backtest overfitting for a (T x N) matrix of N strategy variants.

    Splits the T rows into `n_blocks` contiguous blocks, tries every (or a random `max_combinations`)
    half/half in-sample vs out-of-sample partition, picks the best in-sample variant each time and
    records its out-of-sample rank. PBO is the share of partitions where that "winner" lands in the
    bottom half out of sample. About 0.5 means the selection process is no better than random.

    Needs the SAME periods for every variant (the whole parameter grid, not just the survivor).
    """
    x = np.asarray(returns, dtype="float64")
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError("returns must be (T x N) with N >= 2 variants")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must contain only finite values (no NaN/inf)")
    if n_blocks % 2 or n_blocks < 4:
        raise ValueError("n_blocks must be an even number >= 4")
    t_obs, n_var = x.shape
    if t_obs < n_blocks * 5:
        raise ValueError("too few observations for the requested number of blocks")

    edges = np.linspace(0, t_obs, n_blocks + 1).astype(int)
    cnt = np.array([edges[i + 1] - edges[i] for i in range(n_blocks)], dtype="float64")[:, None]
    ssum = np.stack([x[edges[i]:edges[i + 1]].sum(axis=0) for i in range(n_blocks)])
    ssq = np.stack([(x[edges[i]:edges[i + 1]] ** 2).sum(axis=0) for i in range(n_blocks)])

    all_combos = math.comb(n_blocks, n_blocks // 2)
    rng = np.random.default_rng(seed)
    if all_combos <= max_combinations:
        combos = np.array(list(itertools.combinations(range(n_blocks), n_blocks // 2)))
    else:
        combos = np.array([rng.choice(n_blocks, n_blocks // 2, replace=False) for _ in range(max_combinations)])
    mask = np.zeros((len(combos), n_blocks))
    np.put_along_axis(mask, combos, 1.0, axis=1)

    def sharpe_from(m: np.ndarray) -> np.ndarray:
        n = m @ cnt
        mean = (m @ ssum) / n
        var = ((m @ ssq) - n * mean ** 2) / np.maximum(n - 1.0, 1.0)
        sd = np.sqrt(np.maximum(var, 1e-24))
        return mean / sd * math.sqrt(periods_per_year)

    is_perf, oos_perf = sharpe_from(mask), sharpe_from(1.0 - mask)
    best = np.argmax(is_perf, axis=1)
    rows = np.arange(len(combos))
    oos_best = oos_perf[rows, best]
    n_less = (oos_perf < oos_best[:, None]).sum(axis=1)
    n_equal = (oos_perf == oos_best[:, None]).sum(axis=1) - 1
    rank = n_less + 0.5 * n_equal + 1.0  # 1 = worst, N = best (mid-rank on ties)
    omega = rank / (n_var + 1.0)
    logits = np.log(omega / (1.0 - omega))
    is_best = is_perf[rows, best]
    slope = float(np.polyfit(is_best, oos_best, 1)[0]) if np.std(is_best) > 0 else float("nan")
    return {
        "pbo": float(np.mean(logits <= 0.0)),
        "n_variants": n_var,
        "n_combinations": len(combos),
        "prob_oos_loss": float(np.mean(oos_best < 0.0)),
        "mean_is_sharpe_of_winner": float(np.mean(is_best)),
        "mean_oos_sharpe_of_winner": float(np.mean(oos_best)),
        "is_oos_slope": slope,
        "logits": logits,
    }


# ---------------------------------------------------------------------------------------------
def bootstrap_sharpe_ci(
    returns: pd.Series | np.ndarray,
    *,
    n_boot: int = 2000,
    block_len: float | None = None,
    confidence: float = 0.95,
    periods_per_year: int = 252,
    seed: int | None = 0,
) -> dict[str, float]:
    """Stationary-bootstrap confidence interval for the annualised Sharpe (handles autocorrelation)."""
    r = np.asarray(returns, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) < 20:
        raise ValueError("need at least 20 observations")
    rng = np.random.default_rng(seed)
    idx = _stationary_indices(len(r), n_boot, block_len or _auto_block(len(r)), rng)
    samp = r[idx]
    mean, sd = samp.mean(axis=1), samp.std(axis=1, ddof=1)
    boot = np.where(sd > 0, mean / np.where(sd > 0, sd, 1.0), 0.0) * math.sqrt(periods_per_year)
    a = (1.0 - confidence) / 2.0
    return {
        "sharpe": _sharpe(r, periods_per_year),
        "ci_low": float(np.quantile(boot, a)),
        "ci_high": float(np.quantile(boot, 1.0 - a)),
        "prob_sharpe_le_0": float(np.mean(boot <= 0.0)),
        "n_obs": float(len(r)),
    }


def reality_check_pvalue(
    returns: pd.DataFrame | np.ndarray,
    benchmark: pd.Series | np.ndarray | None = None,
    *,
    n_boot: int = 1000,
    block_len: float | None = None,
    seed: int | None = 0,
) -> dict[str, float]:
    """White's Reality Check. H0: the BEST of the K variants has no edge over `benchmark` (default 0).

    A small p-value says the winner's advantage is unlikely to be the luckiest of K tries. It uses the
    mean excess return and a stationary bootstrap; give it every variant you tried.
    """
    x = np.asarray(returns, dtype="float64")
    if x.ndim == 1:
        x = x[:, None]
    if x.shape[0] < 2:
        raise ValueError("need at least 2 observations")
    if not np.all(np.isfinite(x)):
        raise ValueError("returns must contain only finite values (no NaN/inf)")
    b = np.zeros(x.shape[0]) if benchmark is None else np.asarray(benchmark, dtype="float64")
    if b.shape != (x.shape[0],):
        raise ValueError(f"benchmark length {b.shape} must match returns rows ({x.shape[0]},)")
    if not np.all(np.isfinite(b)):
        raise ValueError("benchmark must contain only finite values (no NaN/inf)")
    d = x - b[:, None]
    t_obs = d.shape[0]
    mean_k = d.mean(axis=0)
    stat = float(np.sqrt(t_obs) * mean_k.max())
    rng = np.random.default_rng(seed)
    idx = _stationary_indices(t_obs, n_boot, block_len or _auto_block(t_obs), rng)
    boot_stats = np.empty(n_boot)
    for i in range(n_boot):
        boot_stats[i] = np.sqrt(t_obs) * (d[idx[i]].mean(axis=0) - mean_k).max()
    return {
        "p_value": float(np.mean(boot_stats >= stat)),
        "best_mean_excess": float(mean_k.max()),
        "best_variant": int(mean_k.argmax()),
        "n_variants": int(x.shape[1]),
    }


# ---------------------------------------------------------------------------------------------
def trade_reshuffle_monte_carlo(
    trade_returns: pd.Series | np.ndarray,
    *,
    n_sims: int = 5000,
    ruin_drawdown: float = 0.30,
    seed: int | None = 0,
) -> dict[str, float]:
    """Sequence risk: shuffle the SAME per-trade fractional returns and compound them.

    The final equity is order-independent by construction; what changes is the path, so the output
    is the distribution of max drawdown and the chance of breaching `ruin_drawdown`. Reshuffling
    assumes trades are independent; clustered losses (regimes) make real risk worse than this shows.
    """
    r = np.asarray(trade_returns, dtype="float64")
    r = r[np.isfinite(r)]
    if len(r) < 10:
        raise ValueError("need at least 10 trades")
    rng = np.random.default_rng(seed)
    order = np.argsort(rng.random((n_sims, len(r))), axis=1)
    paths = np.cumprod(np.maximum(0.0, 1.0 + r[order]), axis=1)
    peak = np.maximum.accumulate(np.concatenate([np.ones((n_sims, 1)), paths], axis=1), axis=1)[:, 1:]
    mdd = (paths / peak - 1.0).min(axis=1)
    actual = np.cumprod(np.maximum(0.0, 1.0 + r))
    actual_mdd = float((actual / np.maximum.accumulate(np.concatenate([[1.0], actual]))[1:] - 1.0).min())
    return {
        "final_equity_multiple": float(actual[-1]),
        "actual_max_drawdown": actual_mdd,
        "mdd_median": float(np.median(mdd)),
        "mdd_p05": float(np.quantile(mdd, 0.05)),   # worse tail (more negative)
        "prob_drawdown_breach": float(np.mean(mdd <= -abs(ruin_drawdown))),
        "actual_mdd_percentile": float(np.mean(mdd <= actual_mdd)),  # share of reshuffles that are worse than reality
    }


# ---------------------------------------------------------------------------------------------
def capacity_estimate(
    fills: pd.DataFrame,
    *,
    notional_col: str = "notional",
    adv_col: str = "adv_inr",
    base_capital: float,
    max_participation: float = 0.05,
    quantile: float = 0.95,
) -> dict[str, float]:
    """Capital level at which the `quantile` fill reaches `max_participation` of average daily value.

    `fills` needs one row per fill with its traded notional and the instrument's average daily traded
    value (INR) on that date. Capacity scales linearly with the binding ratio. It ignores market impact
    beyond the participation cap, so treat it as an upper bound; impact grows faster than linearly.
    """
    if base_capital <= 0:
        raise ValueError("base_capital must be > 0")
    if not (0.0 < max_participation <= 1.0):
        raise ValueError("max_participation must be in (0, 1]")
    if not (0.0 < quantile <= 1.0):
        raise ValueError("quantile must be in (0, 1]")
    f = fills[[notional_col, adv_col]].astype("float64").dropna()
    f = f[f[adv_col] > 0]
    if f.empty:
        raise ValueError("no fills with positive ADV")
    part = f[notional_col].abs() / f[adv_col]
    binding = float(part.quantile(quantile))
    scale = max_participation / binding if binding > 0 else float("inf")
    return {
        "binding_participation": binding,
        "max_participation": max_participation,
        "scale_multiple": scale,
        "capacity_inr": float(base_capital * scale),
        "share_of_fills_over_limit": float((part > max_participation).mean()),
    }
