from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from returns_and_sizing import (
    fixed_fractional_shares,
    lots_for_notional,
    total_return_index,
    vol_target_weight,
)


def test_total_return_index_reinvests_dividend_on_ex_date():
    idx = pd.bdate_range("2024-01-01", periods=4)
    close = pd.Series([100.0, 100.0, 98.0, 98.0], index=idx)
    div = pd.Series([2.0], index=[idx[2]])
    tri = total_return_index(close, div, base=100.0)
    # Day 3: (98 + 2) / 100 = 1.0 -> price drop fully offset by the dividend
    assert tri.iloc[2] == pytest.approx(100.0)
    assert total_return_index(close).iloc[-1] == pytest.approx(98.0)


def test_total_return_index_rejects_bad_prices_and_ignores_unknown_dates():
    idx = pd.bdate_range("2024-01-01", periods=3)
    with pytest.raises(ValueError):
        total_return_index(pd.Series([1.0, 0.0, 1.0], index=idx))
    out = total_return_index(pd.Series([10.0, 10.0, 10.0], index=idx), pd.Series([1.0], index=[pd.Timestamp("2030-01-01")]))
    assert out.iloc[-1] == pytest.approx(100.0)


def test_vol_target_weight_is_causal_and_capped():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0, 0.01, 200))
    w = vol_target_weight(r, target_vol=0.10, window=20, max_weight=1.0)
    assert w.iloc[:19].isna().all() and (w.dropna() <= 1.0).all()
    # Changing a FUTURE return must not change today's weight
    r2 = r.copy(); r2.iloc[150] = 0.5
    assert w.iloc[:150].equals(vol_target_weight(r2, target_vol=0.10, window=20).iloc[:150])
    # Calm market -> cap binds; wild market -> weight shrinks
    assert vol_target_weight(pd.Series(rng.normal(0, 0.001, 60))).dropna().eq(1.0).all()
    assert vol_target_weight(pd.Series(rng.normal(0, 0.05, 60))).dropna().max() < 0.5


def test_integer_sizing_never_rounds_up():
    assert fixed_fractional_shares(1_000_000, 1234.5, 0.10) == 81
    assert fixed_fractional_shares(1_000_000, 1234.5, 0.10, lot=10) == 80
    assert fixed_fractional_shares(0, 100, 0.1) == 0
    assert lots_for_notional(2_000_000, 24_000, 75) == 1      # 1.8m per lot -> only 1 lot fits
    assert lots_for_notional(1_700_000, 24_000, 75) == 0
    assert fixed_fractional_shares(1_000_000, 100.0, 0.1, lot=0) == 0
    assert total_return_index(pd.Series([], dtype="float64")).empty
