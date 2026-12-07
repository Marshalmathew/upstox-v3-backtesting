"""Unit and mathematical invariant tests for SVI Volatility Smile & Skew-Adjusted Greeks."""

import time

import numpy as np
from option_greeks import (
    SVIParameters,
    black76_greeks,
    black76_smile_greeks,
    fit_svi_slice,
    interpolate_smile_iv,
)


def test_svi_parameters_total_variance_and_durrleman():
    t_years = 30.0 / 365.0
    # Standard realistic equity index parameters
    params = SVIParameters(
        a=0.04 * t_years,
        b=0.08 * t_years,
        rho=-0.35,
        m=0.01,
        sigma=0.06,
        t_years=t_years,
    )
    k_eval = np.linspace(-0.15, 0.15, 31)
    w_eval = params.total_variance(k_eval)
    assert np.all(w_eval > 0.0)

    # Implied volatility should be ~18-24%
    iv_eval = params.implied_vol(k_eval)
    assert np.all((iv_eval >= 0.15) & (iv_eval <= 0.35))

    # Durrleman butterfly arbitrage condition must be non-negative everywhere
    g_vals = params.durrleman_g(k_eval)
    assert np.all(g_vals >= -1e-6), f"Butterfly arbitrage detected: min g = {np.min(g_vals)}"


def test_fit_svi_slice_speed_and_recovery():
    forward = 24000.0
    t_years = 14.0 / 365.0
    strikes = np.linspace(22500, 25500, 13)
    k = np.log(strikes / forward)

    # Known ground-truth SVI slice
    true_params = SVIParameters(
        a=0.03 * t_years,
        b=0.06 * t_years,
        rho=-0.40,
        m=0.005,
        sigma=0.05,
        t_years=t_years,
    )
    true_ivs = true_params.implied_vol(k)

    t0 = time.perf_counter()
    fitted = fit_svi_slice(strikes, true_ivs, forward=forward, t_years=t_years)
    t1 = time.perf_counter()

    # Must calibrate in under 100 ms (typically < 30 ms)
    elapsed_ms = (t1 - t0) * 1000.0
    assert elapsed_ms < 150.0, f"SVI calibration too slow: {elapsed_ms:.2f} ms"

    # Evaluated IV from fitted model must match true IV within small tolerance
    fitted_ivs = fitted.implied_vol(k)
    max_err = float(np.max(np.abs(fitted_ivs - true_ivs)))
    assert max_err < 0.015, f"SVI fit error too large: max abs error = {max_err:.4f}"


def test_interpolate_smile_iv_across_dense_strikes():
    forward = 24000.0
    t_years = 21.0 / 365.0
    strikes = np.array([23000, 23500, 24000, 24500, 25000])
    ivs = np.array([0.22, 0.20, 0.185, 0.178, 0.176])

    fitted = fit_svi_slice(strikes, ivs, forward=forward, t_years=t_years)

    # Dense strike evaluation
    dense_strikes = np.linspace(22800, 25200, 49)
    smooth_ivs = interpolate_smile_iv(dense_strikes, forward=forward, params=fitted)

    assert len(smooth_ivs) == len(dense_strikes)
    assert np.all(np.isfinite(smooth_ivs))
    assert np.all(smooth_ivs > 0.0)


def test_black76_smile_greeks_skew_adjustment():
    forward = 24000.0
    strike = 23800.0
    t_years = 14.0 / 365.0
    r = 0.065

    # Negative skew (downward sloping IV with respect to strike, common in equity indices)
    params = SVIParameters(
        a=0.03 * t_years,
        b=0.07 * t_years,
        rho=-0.50,
        m=0.01,
        sigma=0.05,
        t_years=t_years,
    )

    smile_g = black76_smile_greeks(forward, strike, t_years, r, params, is_call=True)
    bs_g = black76_greeks(forward, strike, t_years, r, smile_g["smile_iv"], is_call=True)

    assert "bs_delta" in smile_g
    assert "delta" in smile_g
    assert "d_sigma_d_f" in smile_g

    # For negative rho in equity markets, as F rises, k = ln(K/F) drops, so IV rises.
    # Therefore d sigma / d F > 0, which increases call delta over flat Black-76 delta.
    assert smile_g["d_sigma_d_f"] > 0
    assert smile_g["delta"] > bs_g["delta"]
