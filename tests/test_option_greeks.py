from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from option_greeks import (
    SVIParameters,
    black76_greeks,
    black76_price,
    black76_smile_greeks,
    fit_svi_slice,
    forward_from_spot,
    implied_forward_from_parity,
    implied_vol,
    implied_vol_frame,
    time_to_expiry_years,
)


def test_known_atm_value_and_put_call_parity():
    # F=K=100, T=1, r=0, sigma=20%: call = 100 * (2*N(0.1) - 1) = 7.9656
    c = black76_price(100, 100, 1.0, 0.0, 0.2, True)
    assert c == pytest.approx(7.9656, abs=1e-3)
    for r in (0.0, 0.065):
        c = black76_price(24500, 24000, 0.2, r, 0.15, True)
        p = black76_price(24500, 24000, 0.2, r, 0.15, False)
        assert c - p == pytest.approx(math.exp(-r * 0.2) * (24500 - 24000), abs=1e-8)


@pytest.mark.parametrize("is_call", [True, False])
@pytest.mark.parametrize("k", [22000, 24000, 26000])
@pytest.mark.parametrize("sigma", [0.08, 0.15, 0.45])
def test_iv_round_trip(k, sigma, is_call):
    t, r, f = 30 / 365, 0.065, 24500.0
    px = black76_price(f, k, t, r, sigma, is_call)
    iv = implied_vol(px, f, k, t, r, is_call)
    if px < 1e-6:  # essentially worthless: vol unidentifiable, must say so rather than guess
        assert math.isnan(iv) or abs(iv - sigma) < 1e-3
    else:
        assert iv == pytest.approx(sigma, rel=1e-6)


def test_iv_is_nan_for_impossible_prices_never_clipped():
    f, k, t, r = 24500.0, 24000.0, 0.1, 0.065
    intrinsic = math.exp(-r * t) * (f - k)
    assert math.isnan(implied_vol(intrinsic - 5, f, k, t, r, True))   # below intrinsic: arbitrage
    assert math.isnan(implied_vol(intrinsic, f, k, t, r, True))       # zero time value
    assert math.isnan(implied_vol(f * 2, f, k, t, r, True))           # above upper bound
    assert math.isnan(implied_vol(100.0, f, k, 0.0, r, True))         # expired


def test_greeks_match_finite_differences():
    f, k, t, r, s = 24500.0, 24400.0, 20 / 365, 0.065, 0.14
    g = black76_greeks(f, k, t, r, s, True)
    h = 1.0
    d_num = (black76_price(f + h, k, t, r, s, True) - black76_price(f - h, k, t, r, s, True)) / (2 * h)
    gam_num = (black76_price(f + h, k, t, r, s, True) - 2 * black76_price(f, k, t, r, s, True)
               + black76_price(f - h, k, t, r, s, True)) / h ** 2
    v_num = (black76_price(f, k, t, r, s + 1e-4, True) - black76_price(f, k, t, r, s - 1e-4, True)) / 2e-4
    th_num = (black76_price(f, k, t - 1e-5, r, s, True) - black76_price(f, k, t + 1e-5, r, s, True)) / 2e-5
    assert g["delta"] == pytest.approx(d_num, rel=1e-6)
    assert g["gamma"] == pytest.approx(gam_num, rel=1e-4)
    assert g["vega"] == pytest.approx(v_num, rel=1e-6)
    assert g["theta_per_year"] == pytest.approx(th_num, rel=1e-4)
    assert g["vega_per_pt"] == pytest.approx(g["vega"] / 100)


def test_call_put_delta_relation_and_expiry_limits():
    f, k, t, r, s = 24500.0, 24400.0, 0.1, 0.065, 0.14
    dc, dp = black76_greeks(f, k, t, r, s, True)["delta"], black76_greeks(f, k, t, r, s, False)["delta"]
    assert dc - dp == pytest.approx(math.exp(-r * t))
    assert black76_greeks(f, k, 0.0, r, s, True)["delta"] == pytest.approx(1.0)
    assert black76_greeks(f, 25000.0, 0.0, r, s, True)["delta"] == 0.0


def test_forward_from_parity_recovers_forward_and_time_helper():
    f_true, k, t, r = 24650.0, 24500.0, 14 / 365, 0.065
    c, p = black76_price(f_true, k, t, r, 0.13, True), black76_price(f_true, k, t, r, 0.13, False)
    assert implied_forward_from_parity(c, p, k, r, t) == pytest.approx(f_true, abs=1e-6)
    assert forward_from_spot(24500, 0.065, 0.5, 0.012) == pytest.approx(24500 * math.exp(0.053 * 0.5))
    # 09:15 IST on the day before a date-only expiry -> 1 day + 6h15m to 15:30 expiry
    assert time_to_expiry_years("2026-04-28 09:15", "2026-04-30") * 365 == pytest.approx(2 + 6.25 / 24, abs=1e-6)
    assert time_to_expiry_years("2026-05-01", "2026-04-30") == 0.0


def test_implied_vol_frame_columns_and_nan_rows():
    t = 10 / 365
    f = 24500.0
    rows = [
        {"close": black76_price(f, 24500, t, 0.065, 0.14, True), "forward": f, "strike_price": 24500, "t_years": t, "option_type": "CE"},
        {"close": black76_price(f, 24000, t, 0.065, 0.18, False), "forward": f, "strike_price": 24000, "t_years": t, "option_type": "PE"},
        {"close": 0.05, "forward": f, "strike_price": 26500, "t_years": t, "option_type": "CE"},  # stale/worthless
        {"close": 1.0, "forward": f, "strike_price": 24000, "t_years": t, "option_type": "CE"},    # below intrinsic
    ]
    out = implied_vol_frame(pd.DataFrame(rows))
    assert out["iv"].iloc[0] == pytest.approx(0.14, rel=1e-6) and out["iv"].iloc[1] == pytest.approx(0.18, rel=1e-6)
    assert out["iv"].iloc[3] != out["iv"].iloc[3]  # NaN, not clipped
    assert np.isfinite(out.loc[:1, ["delta", "gamma", "vega_per_pt", "theta_per_day"]].to_numpy()).all()


def test_option_greeks_nan_t_zero_sigma_and_weight_guards():
    assert math.isnan(implied_vol(100.0, 24500.0, 24000.0, float("nan"), 0.065, True))
    assert math.isnan(implied_vol(100.0, 24500.0, 24000.0, 0.1, float("nan"), True))

    p0 = SVIParameters(a=0.01, b=0.1, rho=0.0, m=0.0, sigma=0.0, t_years=0.1)
    wp, wpp = p0.derivatives(0.0)
    assert math.isfinite(wp) and math.isfinite(wpp)

    g = black76_smile_greeks(0.0, 24000.0, 0.1, 0.065, p0, True)
    assert g["vega"] == 0.0

    with pytest.raises(ValueError, match="weights shape"):
        fit_svi_slice([24000, 24500, 25000], [0.15, 0.14, 0.16], 24500.0, 0.1, weights=[1.0, 1.0])

    # NaN in weights must not crash lsq_linear
    fitted = fit_svi_slice(
        [24000, 24500, 25000, 25500],
        [0.16, 0.14, 0.15, 0.17],
        24500.0,
        0.1,
        weights=[1.0, float("nan"), 1.0, 1.0],
    )
    assert math.isfinite(fitted.a)
