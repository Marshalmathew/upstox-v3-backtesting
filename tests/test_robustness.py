from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from robustness import (
    bootstrap_sharpe_ci,
    capacity_estimate,
    probability_of_backtest_overfitting,
    reality_check_pvalue,
    trade_reshuffle_monte_carlo,
)


def _noise(t=640, n=20, seed=1, sd=0.01):
    return np.random.default_rng(seed).normal(0.0, sd, (t, n))


def test_pbo_near_half_for_pure_noise_and_low_with_a_real_edge():
    pure = probability_of_backtest_overfitting(_noise(), seed=3)
    assert 0.25 < pure["pbo"] < 0.75
    assert pure["n_combinations"] == 5000  # C(16,8)=12,870 is subsampled to max_combinations
    x = _noise()
    x[:, 7] += 0.004  # one variant with a genuine, persistent edge (~6.3 Sharpe)
    real = probability_of_backtest_overfitting(x, seed=3)
    assert real["pbo"] < 0.1
    assert real["mean_oos_sharpe_of_winner"] > pure["mean_oos_sharpe_of_winner"]


def test_pbo_validates_inputs():
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(_noise(n=1))
    with pytest.raises(ValueError):
        probability_of_backtest_overfitting(_noise(), n_blocks=5)


def test_pbo_exhaustive_combo_count_is_exact_for_small_blocks():
    out = probability_of_backtest_overfitting(_noise(t=200), n_blocks=8)
    assert out["n_combinations"] == 70  # C(8,4)


def test_bootstrap_ci_brackets_zero_for_noise_and_excludes_it_for_edge():
    rng = np.random.default_rng(5)
    noise = bootstrap_sharpe_ci(rng.normal(0, 0.01, 750), seed=1)
    edge = bootstrap_sharpe_ci(rng.normal(0.002, 0.01, 750), seed=1)
    assert noise["ci_low"] < 0 < noise["ci_high"]
    assert edge["ci_low"] > 0 and edge["prob_sharpe_le_0"] < 0.01
    assert edge["ci_low"] < edge["sharpe"] < edge["ci_high"]


def test_reality_check_flags_data_snooping():
    x = _noise(t=750, n=40, seed=9)
    best_noise = reality_check_pvalue(x, seed=2)
    assert best_noise["p_value"] > 0.05            # best of 40 noise series should not look significant
    x[:, 3] += 0.003
    real = reality_check_pvalue(x, seed=2)
    assert real["p_value"] < 0.02 and real["best_variant"] == 3
    # Individually the lucky best noise series looks "good"; the test accounts for the 40 tries.
    assert best_noise["best_mean_excess"] > 0


def test_monte_carlo_final_equity_is_order_invariant_but_drawdown_is_not():
    r = np.array([0.02, -0.01, 0.03, -0.04, 0.01, 0.02, -0.02, 0.015, -0.005, 0.01, 0.02, -0.03])
    out = trade_reshuffle_monte_carlo(r, n_sims=2000, ruin_drawdown=0.05, seed=4)
    assert out["final_equity_multiple"] == pytest.approx(float(np.prod(1 + r)))
    assert out["mdd_p05"] <= out["mdd_median"] <= 0.0
    assert 0.0 <= out["prob_drawdown_breach"] <= 1.0
    # A sorted-losses-first ordering is a worse path than the median shuffle
    worst_order = np.sort(r)
    peak = np.maximum.accumulate(np.cumprod(1 + worst_order))
    assert (np.cumprod(1 + worst_order) / peak - 1).min() <= out["mdd_median"]


def test_capacity_scales_linearly_with_binding_participation():
    fills = pd.DataFrame({"notional": [10_000.0] * 95 + [50_000.0] * 5, "adv_inr": [1_000_000.0] * 100})
    out = capacity_estimate(fills, base_capital=1_000_000.0, max_participation=0.05, quantile=0.90)
    # 90th percentile participation = 1% -> can scale 5x before it reaches 5%
    assert out["binding_participation"] == pytest.approx(0.01)
    assert out["capacity_inr"] == pytest.approx(5_000_000.0)
    assert out["share_of_fills_over_limit"] == pytest.approx(0.0)


def test_robustness_nan_ruin_and_bounds_guards():
    x_nan = _noise(t=100, n=3)
    x_nan[10, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        probability_of_backtest_overfitting(x_nan, n_blocks=4)
    with pytest.raises(ValueError, match="finite"):
        reality_check_pvalue(x_nan)
    with pytest.raises(ValueError, match="match returns rows"):
        reality_check_pvalue(_noise(t=50, n=2), benchmark=np.zeros(10))

    # Total ruin trade (<= -100%) must not flip equity positive
    r_ruin = np.array([0.05] * 9 + [-1.2, -1.2])
    mc = trade_reshuffle_monte_carlo(r_ruin, n_sims=50, ruin_drawdown=0.50, seed=1)
    assert mc["final_equity_multiple"] == 0.0
    assert mc["actual_max_drawdown"] == pytest.approx(-1.0)

    fills = pd.DataFrame({"notional": [10_000.0], "adv_inr": [1_000_000.0]})
    with pytest.raises(ValueError, match="base_capital"):
        capacity_estimate(fills, base_capital=0.0)
    with pytest.raises(ValueError, match="max_participation"):
        capacity_estimate(fills, base_capital=1_000_000.0, max_participation=0.0)
