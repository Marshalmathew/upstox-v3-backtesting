"""Total-return construction and position-sizing helpers (all causal, no I/O).

* `total_return_index` - reinvests dividends on the ex-date so a price series becomes a
  total-return level series (the fair benchmark for equity strategies).
* `vol_target_weight` - leverage-capped weight that targets an annualised volatility, using only
  returns up to and including the current bar (safe with next-bar-open fills).
* `fixed_fractional_shares` / `lots_for_notional` - integer share and lot sizing.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def total_return_index(
    close: pd.Series,
    dividends: pd.Series | None = None,
    *,
    base: float = 100.0,
) -> pd.Series:
    """Total-return level from a (split-adjusted) close and cash dividends per share.

    `dividends` is indexed by ex-date (same index type as `close`); dates not in `close` are ignored.
    Daily factor on an ex-date is (close_t + dividend_t) / close_{t-1}; elsewhere close_t / close_{t-1}.
    Use split/bonus-adjusted closes AND dividends on the same adjusted basis.
    """
    px = close.astype("float64")
    if px.empty:
        return pd.Series(dtype="float64", index=px.index)
    if (px <= 0).any() or px.isna().any():
        raise ValueError("close must be positive with no NaN")
    div = pd.Series(0.0, index=px.index)
    if dividends is not None and len(dividends):
        d = dividends.astype("float64").groupby(level=0).sum()
        div.loc[div.index.intersection(d.index)] = d.loc[div.index.intersection(d.index)]
    factor = (px + div) / px.shift(1)
    factor.iloc[0] = 1.0
    return base * factor.cumprod()


def vol_target_weight(
    returns: pd.Series,
    *,
    target_vol: float = 0.10,
    window: int = 20,
    max_weight: float = 1.0,
    periods_per_year: int = 252,
) -> pd.Series:
    """Weight = target_vol / realised_vol, capped at `max_weight`; NaN until `window` returns exist.

    Realised vol uses returns through the current bar only, so a signal computed on today's close
    and filled at tomorrow's open has no lookahead.
    """
    if target_vol <= 0 or max_weight <= 0:
        raise ValueError("target_vol and max_weight must be positive")
    realised = returns.rolling(window, min_periods=window).std(ddof=1) * math.sqrt(periods_per_year)
    return (target_vol / realised.replace(0.0, np.nan)).clip(upper=max_weight)


def fixed_fractional_shares(equity: float, price: float, fraction: float, *, lot: int = 1) -> int:
    """Whole shares (multiple of `lot`) worth at most `fraction` of `equity` (floor, never round up)."""
    if price <= 0 or equity <= 0 or lot <= 0 or not 0 < fraction <= 1:
        return 0
    return int(math.floor(equity * fraction / price / lot)) * lot


def lots_for_notional(target_notional: float, price: float, lot_size: int) -> int:
    """Whole futures/option lots whose notional does not exceed `target_notional` (floor)."""
    if price <= 0 or lot_size <= 0 or target_notional <= 0:
        return 0
    return int(math.floor(target_notional / (price * lot_size)))
