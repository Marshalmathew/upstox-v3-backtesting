"""Regression tests for Phase A causality audits, Phase B/C validation & tearsheets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from audit_causality import (
    audit_prefix_truncation,
    audit_signal_fill_alignment,
    detect_corporate_action_jumps,
    run_phase_a_audit,
)
from tearsheet import TearsheetMetadata, export_tearsheet
from validation_suite import (
    PurgedKFold,
    attach_forward_returns,
    compute_deflated_sharpe_ratio,
    compute_equity_metrics,
    compute_ic_decay_table,
    compute_quantile_buckets,
    compute_rank_ic,
    compute_regime_breakdown,
    compute_signal_autocorrelation,
    compute_walk_forward_efficiency,
    evaluate_matched_placebo_event_study,
    evaluate_parameter_plateau,
    generate_walk_forward_splits,
    run_cost_stress_matrix,
)


def _make_panel(n_syms: int = 12, n_days: int = 160, seed: int = 99) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-01", periods=n_days)
    rows = []
    for i in range(n_syms):
        sym = f"SYM_{i:02d}"
        alpha = pd.Series(rng.normal(0.0, 0.009, n_days)).rolling(5, min_periods=1).mean().to_numpy()
        ret = np.zeros(n_days)
        ret[1:] = 0.65 * alpha[:-1] + rng.normal(0.0002, 0.011, n_days - 1)
        close = 500.0 * np.exp(np.cumsum(ret))
        for dt, c, a in zip(dates, close, alpha):
            rows.append({
                "date": dt, "symbol": sym,
                "open": c * 0.999, "high": c * 1.01, "low": c * 0.99, "close": c,
                "alpha": a,
            })
    return pd.DataFrame(rows)


def test_prefix_truncation_passes_causal_and_catches_three_leakage_bugs():
    panel = _make_panel(n_syms=4, n_days=140)

    def clean_fn(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["mom_10"] = out.groupby("symbol")["close"].pct_change(10)
        return out[["date", "symbol", "mom_10"]]

    def leaky_full_zscore(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["z"] = out.groupby("symbol")["close"].transform(lambda s: (s - s.mean()) / s.std())
        return out[["date", "symbol", "z"]]

    def leaky_centered_rolling(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["ma"] = out.groupby("symbol")["close"].transform(lambda s: s.rolling(5, center=True).mean())
        return out[["date", "symbol", "ma"]]

    def leaky_shift_neg1(df: pd.DataFrame) -> pd.DataFrame:
        out = df.sort_values(["symbol", "date"]).copy()
        out["peek"] = out.groupby("symbol")["close"].shift(-1) / out["close"] - 1.0
        return out[["date", "symbol", "peek"]]

    assert audit_prefix_truncation(panel, clean_fn).passed is True
    assert audit_prefix_truncation(panel, leaky_full_zscore).passed is False
    assert audit_prefix_truncation(panel, leaky_centered_rolling).passed is False
    assert audit_prefix_truncation(panel, leaky_shift_neg1).passed is False


def test_corporate_action_jump_and_fill_alignment_audits():
    dates = pd.bdate_range("2025-01-01", periods=10)
    closes = [1000.0] * 5 + [500.0] * 5  # -50% unadjusted 2:1 split jump!
    df = pd.DataFrame({"date": dates, "symbol": "SPLITCO", "open": closes, "high": closes, "low": closes, "close": closes})
    ca_res, flagged = detect_corporate_action_jumps(df, fail_on_jumps=True)
    assert ca_res.passed is False and len(flagged) == 1

    bad_trades = pd.DataFrame({
        "signal_timestamp": pd.to_datetime(["2025-01-02 15:30:00"]),
        "fill_timestamp": pd.to_datetime(["2025-01-02 15:30:00"]),  # same-bar fill -> violation!
    })
    assert audit_signal_fill_alignment(bad_trades).passed is False


def test_phase_b_rank_ic_decay_and_monotonic_quintiles():
    panel = attach_forward_returns(_make_panel(n_syms=20, n_days=220), horizons=(1, 3, 5, 10))
    ic5 = compute_rank_ic(panel, signal_col="alpha", fwd_return_col="fwd_ret_5d", horizon=5)
    assert ic5.mean_ic > 0.05 and ic5.t_stat_hac > 2.0

    decay = compute_ic_decay_table(panel, signal_col="alpha", horizons=(1, 3, 5, 10))
    assert len(decay) == 4

    qrep = compute_quantile_buckets(panel, signal_col="alpha", fwd_return_col="fwd_ret_5d", n_quantiles=5)
    assert qrep.is_strictly_monotonic is True
    assert qrep.long_short_mean_return_pct > 0.0

    ac = compute_signal_autocorrelation(panel, signal_col="alpha", lag=1)
    assert 0.0 < ac["mean_rank_autocorr"] < 1.0


def test_phase_c_walk_forward_purged_cv_dsr_stress_and_tearsheet(tmp_path: Path):
    dates = pd.bdate_range("2020-01-01", "2026-06-30")
    wf = generate_walk_forward_splits(dates, train_bars=500, test_bars=200, embargo_bars=5)
    assert len(wf) >= 4
    for sp in wf:
        gap = len([d for d in dates if sp.train_end < d < sp.test_start])
        assert gap == 5

    wfe = compute_walk_forward_efficiency([{"is_sharpe": 1.5, "oos_sharpe": 1.0}, {"is_sharpe": 1.4, "oos_sharpe": 0.9}])
    assert wfe["passed_wfe"] is True

    pkf = PurgedKFold(n_splits=5, purge_bars=5, embargo_pct=0.02)
    for tr, va in pkf.split(pd.Series(dates)):
        assert len(set(tr) & set(va)) == 0

    rng = np.random.default_rng(7)
    rets = rng.normal(0.0008, 0.009, len(dates))
    dsr_1 = compute_deflated_sharpe_ratio(rets, n_trials=1)
    dsr_100 = compute_deflated_sharpe_ratio(rets, n_trials=100)
    assert dsr_1["dsr_probability"] > dsr_100["dsr_probability"]

    eq_df = pd.DataFrame({"date": dates, "equity": 1_000_000.0 * np.exp(np.cumsum(rets))})
    led_df = pd.DataFrame({
        "fill_timestamp": dates[::15] + pd.Timedelta(hours=9, minutes=15),
        "notional": 1_000_000.0,
        "statutory_and_brokerage": 612.75,
        "slippage": 500.0,
        "reason": "rebalance",
    })
    stress_df, _ = run_cost_stress_matrix(eq_df, led_df)
    assert stress_df.loc[0, "ending_equity_inr"] > stress_df.loc[1, "ending_equity_inr"] > stress_df.loc[3, "ending_equity_inr"]

    reg_df = compute_regime_breakdown(eq_df)
    assert len(reg_df) >= 3

    _, plateau_ok = evaluate_parameter_plateau({"lb": 20}, lambda p: 1.4 - 0.01 * abs(p["lb"] - 20))
    assert plateau_ok is True

    recon = {
        "initial_capital_inr": 1_000_000.0,
        "ending_equity_inr": float(eq_df["equity"].iloc[-1]),
        "gross_trading_pnl_inr": float(eq_df["equity"].iloc[-1] - 1_000_000.0 + led_df["statutory_and_brokerage"].sum() + led_df["slippage"].sum()),
        "cash_accrual_inr": 0.0,
        "statutory_and_brokerage_inr": float(led_df["statutory_and_brokerage"].sum()),
        "slippage_inr": float(led_df["slippage"].sum()),
        "total_friction_inr": float(led_df["statutory_and_brokerage"].sum() + led_df["slippage"].sum()),
        "reconciliation_gap_inr": 0.0,
    }
    meta = TearsheetMetadata(strategy_name="Pytest_Demo", universe="NIFTY", rebalance_cadence="15D")
    paths = export_tearsheet(tmp_path, "pytest_demo", eq_df, led_df, recon, meta)
    assert paths["md"].exists() and paths["html"].exists()
    assert "<svg viewBox=" in paths["html"].read_text(encoding="utf-8")


def test_causality_audit_edge_cases():
    # 1. NaT timestamps must fail alignment; mixed tz-aware/naive must not raise TypeError
    nat_trades = pd.DataFrame({
        "signal_timestamp": [pd.Timestamp("2025-01-02 15:30:00"), pd.NaT],
        "fill_timestamp": [pd.Timestamp("2025-01-03 09:15:00"), pd.Timestamp("2025-01-03 09:15:00")],
    })
    nat_res = audit_signal_fill_alignment(nat_trades)
    assert nat_res.passed is False
    assert nat_res.details["nat_violations"] == 1

    mixed_tz_trades = pd.DataFrame({
        "signal_timestamp": pd.to_datetime(["2025-01-02 15:30:00+05:30"]),
        "fill_timestamp": pd.to_datetime(["2025-01-03 09:15:00"]),
    })
    assert audit_signal_fill_alignment(mixed_tz_trades, require_next_day_for_daily=True).passed is True

    # 2. Duplicate (date, symbol) keys in signal_fn output must fail prefix truncation
    panel = _make_panel(n_syms=2, n_days=40)

    def dup_signal_fn(df: pd.DataFrame) -> pd.DataFrame:
        out = df[["date", "symbol", "close"]].copy()
        return pd.concat([out, out.iloc[:1]], ignore_index=True)

    dup_res = audit_prefix_truncation(panel, dup_signal_fn)
    assert dup_res.passed is False
    assert dup_res.details["violations"][0]["issue"] == "duplicate_keys"

    # 3. tz-aware corporate action ex_date must match price panel & run_phase_a_audit plumbs flags
    class _ActionType:
        value = "SPLIT"

    class _CA:
        symbol = "SPLITCO"
        ex_date = pd.Timestamp("2025-01-08", tz="Asia/Kolkata")
        action_type = _ActionType()
        purpose = "2:1 split"
        notes = ""

    dates = pd.bdate_range("2025-01-01", periods=25)
    closes = [1000.0] * 5 + [500.0] * 20
    ca_panel = pd.DataFrame({
        "date": dates,
        "symbol": "SPLITCO",
        "open": closes,
        "high": closes,
        "low": closes,
        "close": closes,
    })
    ca_res, flagged = detect_corporate_action_jumps(
        ca_panel, fail_on_jumps=True, corporate_actions=[_CA()]
    )
    assert ca_res.passed is True
    assert flagged.loc[0, "explanation"] == "SPLIT: 2:1 split"

    def clean_id(df: pd.DataFrame) -> pd.DataFrame:
        return df[["date", "symbol", "close"]].copy()

    same_day_trades = pd.DataFrame({
        "signal_timestamp": pd.to_datetime(["2025-01-02 09:15:00"]),
        "fill_timestamp": pd.to_datetime(["2025-01-02 15:00:00"]),
    })
    report = run_phase_a_audit(
        ca_panel,
        clean_id,
        trades_df=same_day_trades,
        require_next_day_for_daily=True,
        fail_on_jumps=True,
        raise_on_failure=False,
    )
    assert report.passed is False
    failed_names = {c.name for c in report.checks if not c.passed}
    assert failed_names == {"signal_to_fill_alignment", "corporate_action_jump_check"}


def test_validation_suite_tz_sortino_and_plateau_edge_cases():
    # 1. Mixed tz-aware ledger & tz-naive equity curve in cost stress & regime breakdown
    dates = pd.bdate_range("2024-01-01", periods=30)
    eq_naive = pd.DataFrame({"date": dates, "equity": np.linspace(1_000_000.0, 1_050_000.0, len(dates))})
    eq_tz = pd.DataFrame({"date": dates.tz_localize("Asia/Kolkata"), "equity": eq_naive["equity"]})
    led_tz = pd.DataFrame({
        "fill_timestamp": [pd.Timestamp("2024-01-10 09:15:00", tz="Asia/Kolkata")],
        "statutory_and_brokerage": [1000.0],
        "slippage": [500.0],
    })
    stress_df, _ = run_cost_stress_matrix(eq_naive, led_tz)
    assert stress_df.loc[0, "ending_equity_inr"] > stress_df.loc[1, "ending_equity_inr"]
    assert stress_df.loc[1, "total_friction_inr"] == 1500.0

    reg_df = compute_regime_breakdown(eq_tz)
    assert len(reg_df) >= 1

    # 2. Sortino uses full-sample semi-deviation (N denominator, not just N_downside)
    # 99 positive days (+0.1%) and 1 slightly negative day (-0.1%) -> tiny semi-deviation -> high Sortino
    rets = np.full(100, 0.001)
    rets[50] = -0.001
    eq_vals = 100.0 * np.cumprod(np.concatenate([[1.0], 1.0 + rets]))
    m = compute_equity_metrics(pd.Series(eq_vals), risk_free_rate=0.0)
    assert m["sortino"] > 20.0

    # 3. Parameter plateau handles zero and negative baselines cleanly
    plateau_df, ok = evaluate_parameter_plateau(
        {"zero_f": 0.0, "zero_i": 0, "neg_i": -10},
        lambda p: 1.5 - 0.01 * abs(p["neg_i"] + 10),
    )
    assert ok is True
    zero_f_vals = plateau_df.loc[plateau_df["parameter"] == "zero_f", "value"].tolist()
    zero_i_vals = plateau_df.loc[plateau_df["parameter"] == "zero_i", "value"].tolist()
    neg_i_vals = plateau_df.loc[plateau_df["parameter"] == "neg_i", "value"].tolist()
    assert zero_f_vals == ["-0.2", "0.2"]
    assert zero_i_vals == ["-1", "1"]
    assert neg_i_vals == ["-12", "-8"]


def test_matched_placebo_event_study_date_clustered_bootstrap():
    rng = np.random.default_rng(7)
    dates = pd.bdate_range("2025-01-01", periods=120)

    # Strong positive edge on event days vs same-day matched placebo
    ev_rows, pl_rows = [], []
    for d in dates:
        day_shock = rng.normal(0.0, 0.5)
        for side in ("S", "R"):
            ev_rows.append({"date": d, "side": side, "ret": day_shock + 0.8 + rng.normal(0.0, 0.3)})
            pl_rows.append({"date": d, "side": side, "ret": day_shock + rng.normal(0.0, 0.3)})
    res_sig = evaluate_matched_placebo_event_study(
        pd.DataFrame(ev_rows),
        pd.DataFrame(pl_rows),
        outcome_col="ret",
        match_cols=("side",),
        block_size=5,
        n_boot=1000,
        seed=42,
    )
    assert res_sig.n_matched_dates == 120
    assert res_sig.n_events == 240
    assert res_sig.n_placebos == 240
    assert res_sig.mean_diff > 0.5
    assert res_sig.ci_low > 0.0
    assert res_sig.p_value_boot < 0.01
    assert res_sig.passed is True

    # Null effect: identical distribution for events and placebos
    ev_null = [{"date": d, "ret": rng.normal(0.0, 0.5)} for d in dates]
    pl_null = [{"date": d, "ret": rng.normal(0.0, 0.5)} for d in dates]
    res_null = evaluate_matched_placebo_event_study(
        pd.DataFrame(ev_null),
        pd.DataFrame(pl_null),
        outcome_col="ret",
        block_size=5,
        n_boot=1000,
        seed=42,
    )
    assert res_null.p_value_boot >= 0.05
    assert res_null.passed is False

    # Disjoint dates -> empty matched report
    res_empty = evaluate_matched_placebo_event_study(
        pd.DataFrame({"date": dates[:5], "ret": [1.0] * 5}),
        pd.DataFrame({"date": dates[10:15], "ret": [0.0] * 5}),
        outcome_col="ret",
    )
    assert res_empty.n_matched_dates == 0
    assert res_empty.p_value_boot == 1.0
    assert res_empty.passed is False
