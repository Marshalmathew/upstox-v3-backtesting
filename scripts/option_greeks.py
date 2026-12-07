"""Black-76 pricing, implied volatility and Greeks for European NSE index/stock options.

Upstox expired-option data gives option prices but no implied volatility or Greeks. This module
derives them. Index options and (since 2018) stock options on NSE are European, so Black-76 on the
FORWARD is appropriate. Assumptions to disclose when you use the output:

* The forward is estimated from put-call parity (`implied_forward_from_parity`) or supplied
  (futures price of the same expiry, or spot * exp((r - q) * T)); a wrong forward biases IV and delta.
* Prices are last/close traded prices, which can be stale for illiquid strikes; use mid-quotes if you have them.
* `risk_free_rate` is a flat annualised continuously-compounded rate; T is ACT/365 to 15:30 IST on expiry.
* Greeks are with respect to the FORWARD; vega is per 1.00 (100 vol points) of volatility unless noted.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import time

import numpy as np
import pandas as pd
from scipy.optimize import brentq, lsq_linear, minimize
from scipy.special import ndtr

SECONDS_PER_YEAR = 365.0 * 24.0 * 3600.0
_SQRT_2PI = math.sqrt(2.0 * math.pi)


def time_to_expiry_years(
    now: pd.Timestamp | str,
    expiry: pd.Timestamp | str,
    *,
    expiry_close: time = time(15, 30),
    tz: str = "Asia/Kolkata",
) -> float:
    """ACT/365 years from `now` to `expiry` at 15:30 IST (naive timestamps are treated as IST). Never negative."""
    n, e = pd.Timestamp(now), pd.Timestamp(expiry)
    n = n.tz_localize(tz) if n.tzinfo is None else n.tz_convert(tz)
    e = e.tz_localize(tz) if e.tzinfo is None else e.tz_convert(tz)
    if e.hour == 0 and e.minute == 0:
        e = e.replace(hour=expiry_close.hour, minute=expiry_close.minute)
    return max((e - n).total_seconds() / SECONDS_PER_YEAR, 0.0)


def forward_from_spot(spot: float, risk_free_rate: float, t_years: float, dividend_yield: float = 0.0) -> float:
    return float(spot * math.exp((risk_free_rate - dividend_yield) * t_years))


def implied_forward_from_parity(call_price: float, put_price: float, strike: float, risk_free_rate: float, t_years: float) -> float:
    """F = K + exp(rT) * (C - P) for European options with the same strike and expiry."""
    return float(strike + math.exp(risk_free_rate * t_years) * (call_price - put_price))


def _d1_d2(f: float, k: float, t: float, sigma: float) -> tuple[float, float]:
    v = sigma * math.sqrt(t)
    d1 = (math.log(f / k) + 0.5 * v * v) / v
    return d1, d1 - v


def black76_price(f: float, k: float, t: float, r: float, sigma: float, is_call: bool) -> float:
    """Discounted Black-76 option price. Collapses to discounted intrinsic value when t or sigma is ~0."""
    df = math.exp(-r * t)
    if t <= 0 or sigma <= 0:
        return df * max((f - k) if is_call else (k - f), 0.0)
    d1, d2 = _d1_d2(f, k, t, sigma)
    if is_call:
        return df * (f * ndtr(d1) - k * ndtr(d2))
    return df * (k * ndtr(-d2) - f * ndtr(-d1))


def black76_greeks(f: float, k: float, t: float, r: float, sigma: float, is_call: bool) -> dict[str, float]:
    """Delta/gamma (vs forward), vega (per 1.00 vol and per vol point), theta (per year and per calendar day)."""
    if t <= 0 or sigma <= 0:
        itm = (f > k) if is_call else (f < k)
        return {"delta": (math.exp(-r * t) if itm else 0.0) * (1.0 if is_call else -1.0), "gamma": 0.0,
                "vega": 0.0, "vega_per_pt": 0.0, "theta_per_year": 0.0, "theta_per_day": 0.0, "rho": 0.0}
    df = math.exp(-r * t)
    d1, d2 = _d1_d2(f, k, t, sigma)
    pdf = math.exp(-0.5 * d1 * d1) / _SQRT_2PI
    sqrt_t = math.sqrt(t)
    delta = df * ndtr(d1) if is_call else -df * ndtr(-d1)
    gamma = df * pdf / (f * sigma * sqrt_t)
    vega = df * f * pdf * sqrt_t
    price = black76_price(f, k, t, r, sigma, is_call)
    # dP/dt with F held fixed: -(df * f * pdf * sigma) / (2 sqrt t) + r * price  -> theta is its negative convention
    theta_year = -(df * f * pdf * sigma) / (2.0 * sqrt_t) + r * price
    return {"delta": float(delta), "gamma": float(gamma), "vega": float(vega), "vega_per_pt": float(vega / 100.0),
            "theta_per_year": float(theta_year), "theta_per_day": float(theta_year / 365.0), "rho": float(-t * price)}


def implied_vol(
    price: float, f: float, k: float, t: float, r: float, is_call: bool,
    *, lo: float = 1e-4, hi: float = 5.0, tol: float = 1e-10,
) -> float:
    """Implied volatility by Brent root-finding; NaN when no valid volatility exists.

    NaN cases: non-positive t, price at/below discounted intrinsic value (no time value, or an
    arbitrage-violating quote), or price above the no-arbitrage upper bound. Never silently clips.
    """
    if (
        not (np.isfinite(price) and np.isfinite(f) and np.isfinite(k) and np.isfinite(t) and np.isfinite(r))
        or t <= 0
        or f <= 0
        or k <= 0
    ):
        return float("nan")
    df = math.exp(-r * t)
    intrinsic = df * max((f - k) if is_call else (k - f), 0.0)
    upper = df * (f if is_call else k)
    if price <= intrinsic + 1e-12 or price >= upper:
        return float("nan")
    fn = lambda s: black76_price(f, k, t, r, s, is_call) - price
    if fn(lo) > 0 or fn(hi) < 0:
        return float("nan")
    return float(brentq(fn, lo, hi, xtol=tol, rtol=1e-12, maxiter=200))


def implied_vol_frame(
    df: pd.DataFrame, *, price_col: str = "close", forward_col: str = "forward", strike_col: str = "strike_price",
    t_col: str = "t_years", type_col: str = "option_type", risk_free_rate: float = 0.065,
) -> pd.DataFrame:
    """Add `iv`, `delta`, `gamma`, `vega_per_pt`, `theta_per_day` columns to an option-bar frame (option_type CE/PE)."""
    out = df.copy()
    ivs, deltas, gammas, vegas, thetas = [], [], [], [], []
    for p, f, k, t, ty in zip(out[price_col], out[forward_col], out[strike_col], out[t_col], out[type_col]):
        is_call = str(ty).upper() in ("CE", "CALL", "C")
        iv = implied_vol(float(p), float(f), float(k), float(t), risk_free_rate, is_call)
        ivs.append(iv)
        if np.isfinite(iv):
            g = black76_greeks(float(f), float(k), float(t), risk_free_rate, iv, is_call)
            deltas.append(g["delta"]); gammas.append(g["gamma"]); vegas.append(g["vega_per_pt"]); thetas.append(g["theta_per_day"])
        else:
            deltas.append(np.nan); gammas.append(np.nan); vegas.append(np.nan); thetas.append(np.nan)
    out["iv"], out["delta"], out["gamma"], out["vega_per_pt"], out["theta_per_day"] = ivs, deltas, gammas, vegas, thetas
    return out



# ---------------------------------------------------------------------------
# SVI Volatility Smile Calibration & Skew-Adjusted Greeks
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SVIParameters:
    """Gatheral Quasi-Explicit SVI parameters for a single expiry slice.

    Total implied variance formulation:
        w(k) = a + b * (rho * (k - m) + sqrt((k - m)**2 + sigma**2))
        where k = ln(K / F) is log-moneyness and T is time to expiry in ACT/365 years.
    """

    a: float
    b: float
    rho: float
    m: float
    sigma: float
    t_years: float

    def total_variance(self, k: float | np.ndarray) -> float | np.ndarray:
        """Evaluate total variance w(k) = sigma_implied(k)^2 * T."""
        k_arr = np.asarray(k, dtype=float)
        diff = k_arr - self.m
        root = np.sqrt(diff * diff + self.sigma * self.sigma)
        w = self.a + self.b * (self.rho * diff + root)
        return float(w) if np.ndim(k) == 0 else w

    def implied_vol(self, k: float | np.ndarray) -> float | np.ndarray:
        """Evaluate annualised implied volatility sigma_implied(k)."""
        w = self.total_variance(k)
        t = max(self.t_years, 1e-6)
        w_clean = np.maximum(w, 1e-8)
        iv = np.sqrt(w_clean / t)
        return float(iv) if np.ndim(k) == 0 else iv

    def derivatives(self, k: float | np.ndarray) -> tuple[np.ndarray | float, np.ndarray | float]:
        """Compute first and second derivatives w'(k) and w''(k)."""
        k_arr = np.asarray(k, dtype=float)
        diff = k_arr - self.m
        root = np.maximum(np.sqrt(diff * diff + self.sigma * self.sigma), 1e-12)
        w_p = self.b * (self.rho + diff / root)
        w_pp = self.b * (self.sigma * self.sigma) / (root ** 3)
        if np.ndim(k) == 0:
            return float(w_p), float(w_pp)
        return w_p, w_pp

    def durrleman_g(self, k: float | np.ndarray) -> float | np.ndarray:
        """Durrleman's function g(k).

        No butterfly arbitrage exists if and only if g(k) >= 0 for all k:
            g(k) = (1 - k*w'/(2w))^2 - (w'^2 / 4)*(1/w + 1/4) + w'' / 2
        """
        k_arr = np.asarray(k, dtype=float)
        w = np.maximum(self.total_variance(k_arr), 1e-8)
        w_p, w_pp = self.derivatives(k_arr)
        term1 = (1.0 - (k_arr * w_p) / (2.0 * w)) ** 2
        term2 = (w_p * w_p / 4.0) * (1.0 / w + 0.25)
        term3 = 0.5 * w_pp
        g = term1 - term2 + term3
        return float(g) if np.ndim(k) == 0 else g


def fit_svi_slice(
    strikes: Sequence[float] | np.ndarray,
    ivs: Sequence[float] | np.ndarray,
    forward: float,
    t_years: float,
    *,
    weights: Sequence[float] | np.ndarray | None = None,
    risk_free_rate: float = 0.065,
) -> SVIParameters:
    """Calibrate Quasi-Explicit SVI parameters on an option expiry slice.

    Uses Gatheral & Jacquier (2014) Quasi-Explicit linear regression for [a, c1, c2]
    inside a 2D bounded search over [m, sigma], penalized for any butterfly arbitrage violations.
    """
    if forward <= 0 or t_years <= 0:
        raise ValueError(f"forward ({forward}) and t_years ({t_years}) must be > 0.")

    s_arr = np.asarray(strikes, dtype=float)
    iv_arr = np.asarray(ivs, dtype=float)

    valid = np.isfinite(s_arr) & np.isfinite(iv_arr) & (s_arr > 0) & (iv_arr > 0)
    s_clean = s_arr[valid]
    iv_clean = iv_arr[valid]

    if len(s_clean) < 3:
        # Fallback to flat ATM volatility slice if insufficient quotes
        mean_iv = float(np.mean(iv_clean)) if len(iv_clean) > 0 else 0.15
        flat_w = (mean_iv ** 2) * t_years
        return SVIParameters(a=flat_w, b=0.0, rho=0.0, m=0.0, sigma=0.1, t_years=t_years)

    k_clean = np.log(s_clean / forward)
    w_clean = (iv_clean ** 2) * t_years

    # Vega weighting
    if weights is None:
        v_list = []
        for f_k, f_iv in zip(k_clean, iv_clean):
            d1 = (-f_k + 0.5 * (f_iv ** 2) * t_years) / (f_iv * math.sqrt(t_years))
            pdf = math.exp(-0.5 * d1 * d1) / _SQRT_2PI
            v = forward * math.sqrt(t_years) * pdf
            v_list.append(max(v, 1e-4))
        w_weights = np.asarray(v_list, dtype=float)
        w_weights /= np.sum(w_weights)
    else:
        w_raw = np.asarray(weights, dtype=float)
        if w_raw.shape != s_arr.shape:
            raise ValueError(f"weights shape {w_raw.shape} must match strikes shape {s_arr.shape}.")
        w_weights = np.where(np.isfinite(w_raw[valid]), np.maximum(w_raw[valid], 1e-6), 1e-6)
        w_weights /= np.sum(w_weights)

    sqrt_w = np.sqrt(w_weights)

    def solve_inner(m_val: float, sig_val: float) -> tuple[float, float, float, float]:
        """Solve for [a, c1, c2] using non-negative least squares formulation."""
        y = (k_clean - m_val) / max(sig_val, 1e-4)
        d = np.sqrt(y * y + 1.0)
        # SVI: w = a + c1*y + c2*d with c2 >= |c1| >= 0, a >= 0
        # Reparameterize: c1 = u - v, c2 = u + v with u >= 0, v >= 0
        # X: [1, d + y, d - y]
        X = np.column_stack([np.ones_like(y), d + y, d - y]) * sqrt_w[:, None]
        Y = w_clean * sqrt_w

        res = lsq_linear(X, Y, bounds=(0, np.inf), lsmr_tol="auto")
        a_opt, u_opt, v_opt = res.x
        c1_opt = u_opt - v_opt
        c2_opt = u_opt + v_opt

        b_opt = c2_opt / max(sig_val, 1e-4)
        rho_opt = float(c1_opt / c2_opt) if c2_opt > 1e-9 else 0.0
        rho_opt = max(-0.999, min(0.999, rho_opt))

        return a_opt, b_opt, rho_opt, res.cost

    def objective_2d(params_2d: np.ndarray) -> float:
        m_val, sig_val = float(params_2d[0]), float(params_2d[1])
        a_v, b_v, rho_v, cost_val = solve_inner(m_val, sig_val)
        temp_params = SVIParameters(a=a_v, b=b_v, rho=rho_v, m=m_val, sigma=sig_val, t_years=t_years)
        # Durrleman butterfly arbitrage penalty
        g_vals = temp_params.durrleman_g(k_clean)
        neg_g = np.maximum(0.0, -g_vals)
        penalty = 1000.0 * float(np.sum(neg_g * neg_g))
        return cost_val + penalty

    m_min, m_max = float(np.min(k_clean)) - 0.2, float(np.max(k_clean)) + 0.2
    res_2d = minimize(
        objective_2d,
        x0=np.array([0.0, 0.08]),
        bounds=[(m_min, m_max), (0.005, 0.50)],
        method="Nelder-Mead",
        options={"maxiter": 120, "xatol": 1e-4, "fatol": 1e-5},
    )

    best_m, best_sig = float(res_2d.x[0]), float(res_2d.x[1])
    best_a, best_b, best_rho, _ = solve_inner(best_m, best_sig)

    return SVIParameters(
        a=float(best_a),
        b=float(best_b),
        rho=float(best_rho),
        m=float(best_m),
        sigma=float(best_sig),
        t_years=float(t_years),
    )


def interpolate_smile_iv(
    strikes: float | Sequence[float] | np.ndarray,
    forward: float,
    params: SVIParameters,
) -> float | np.ndarray:
    """Evaluate smooth arbitrage-free implied volatility for any strike(s)."""
    s_arr = np.asarray(strikes, dtype=float)
    k = np.log(s_arr / forward)
    return params.implied_vol(k)


def black76_smile_greeks(
    f: float,
    k: float,
    t: float,
    r: float,
    params: SVIParameters,
    is_call: bool,
) -> dict[str, float]:
    """Compute Black-76 Greeks adjusted for volatility smile skew dynamics.

    Skew-adjusted Delta:
        Delta_smile = Delta_BS + Vega_BS * (d sigma / d F)
        where d sigma / d F = - w'(k) / (2 * sigma(k) * T * F)
    """
    if t <= 0 or f <= 0 or k <= 0:
        return black76_greeks(f, k, t, r, 0.0, is_call)

    log_m = math.log(k / f)
    sigma_k = float(params.implied_vol(log_m))
    bs_greeks = black76_greeks(f, k, t, r, sigma_k, is_call)

    if sigma_k <= 0:
        return bs_greeks

    w_p, _ = params.derivatives(log_m)
    # d sigma / d F = - w'(k) / (2 * sigma_k * T * F)
    d_sigma_d_f = -float(w_p) / (2.0 * sigma_k * t * f)

    # bs_greeks["vega"] is vega per 1.00 vol
    delta_skew = bs_greeks["delta"] + bs_greeks["vega"] * d_sigma_d_f

    out = dict(bs_greeks)
    out["bs_delta"] = bs_greeks["delta"]
    out["delta"] = float(delta_skew)
    out["smile_iv"] = sigma_k
    out["d_sigma_d_f"] = d_sigma_d_f
    return out
