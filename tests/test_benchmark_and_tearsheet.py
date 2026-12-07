"""Benchmark comparison metrics and tearsheet panel."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from tearsheet import TearsheetMetadata, render_markdown_tearsheet
from validation_suite import compute_benchmark_comparison, run_cost_stress_matrix


def _curves(n=400, seed=7):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2022-01-03", periods=n)
    rb = rng.normal(0.0004, 0.01, n)
    bench = pd.DataFrame({"date": dates, "close": 100 * np.cumprod(1 + rb)})
    return dates, rb, bench


def _eq(dates, r, start=1_000_000.0):
    return pd.DataFrame({"date": dates, "equity": start * np.cumprod(1 + r)})


def test_identical_series_is_not_a_win():
    dates, rb, bench = _curves()
    # strategy return series equals benchmark return series (one day lag aligned by construction)
    eq = pd.DataFrame({"date": dates, "equity": bench["close"] * 10_000})
    out = compute_benchmark_comparison(eq, bench)
    assert out["available"] and out["beta"] == pytest.approx(1.0, abs=1e-9)
    assert out["alpha_ann_pct"] == pytest.approx(0.0, abs=1e-6)
    assert out["excess_cagr_pct"] == pytest.approx(0.0, abs=1e-6)
    assert out["beats_index"] is False
    assert out["up_capture"] == pytest.approx(1.0) and out["down_capture"] == pytest.approx(1.0)


def test_half_beta_with_constant_alpha_matches_closed_form():
    dates, rb, bench = _curves()
    rs = np.concatenate([[0.0], 0.5 * rb[1:] + 0.0004])
    out = compute_benchmark_comparison(_eq(dates, rs), bench, risk_free_rate=0.065)
    rf_d = 0.065 / 252
    assert out["beta"] == pytest.approx(0.5, abs=1e-9)
    assert out["alpha_ann_pct"] == pytest.approx((0.0004 - 0.5 * rf_d) * 252 * 100, abs=1e-6)
    assert out["down_capture"] < 0.6 and out["correlation"] > 0.99


def test_leveraged_beta_is_flagged_by_beta_and_captures():
    dates, rb, bench = _curves()
    rs = np.concatenate([[0.0], 1.5 * rb[1:]])
    out = compute_benchmark_comparison(_eq(dates, rs), bench)
    assert out["beta"] == pytest.approx(1.5, abs=1e-9)
    assert out["down_capture"] == pytest.approx(1.5, abs=1e-6)


def test_short_overlap_and_tz_aware_dates():
    dates, rb, bench = _curves(n=40)
    out = compute_benchmark_comparison(_eq(dates, rb), bench)
    assert out["available"] is False and "overlapping" in out["reason"]
    dates, rb, bench = _curves()
    bench_tz = bench.assign(date=pd.DatetimeIndex(bench["date"]).tz_localize("Asia/Kolkata"))
    assert compute_benchmark_comparison(_eq(dates, rb), bench_tz)["available"] is True


def _tiny_run():
    dates, rb, bench = _curves(n=120)
    eq = _eq(dates, rb)
    ledger = pd.DataFrame({
        "fill_timestamp": [dates[3]], "notional": [100_000.0], "reason": ["rebalance"],
        "statutory_and_brokerage": [50.0], "slippage": [10.0],
    })
    rec = {"initial_capital_inr": 1e6, "gross_trading_pnl_inr": 1000.0, "cash_accrual_inr": 0.0,
           "statutory_and_brokerage_inr": 50.0, "slippage_inr": 10.0, "ending_equity_inr": 1e6, "reconciliation_gap_inr": 0.0,
           "total_friction_inr": 60.0}
    meta = TearsheetMetadata(strategy_name="t", universe="u", rebalance_cadence="daily")
    return eq, ledger, rec, meta, bench


def test_tearsheet_has_benchmark_panel_and_flags_missing_benchmark():
    eq, ledger, rec, meta, bench = _tiny_run()
    with_b = render_markdown_tearsheet(eq, ledger, rec, meta, benchmark=bench, benchmark_name="Nifty 50 TRI")
    without = render_markdown_tearsheet(eq, ledger, rec, meta)
    assert "Benchmark Comparison (vs Nifty 50 TRI" in with_b and "Beat the benchmark" in with_b
    assert "NOT PROVIDED" in without


def test_gross_column_has_no_nan_and_stress_table_stays_narrow():
    eq, ledger, rec, meta, bench = _tiny_run()
    md = render_markdown_tearsheet(eq, ledger, rec, meta)
    core = md.split("## 2. Core Return & Risk")[1].split("###")[0].split("## 3.")[0]
    assert "NaN" not in core
    df, _ = run_cost_stress_matrix(eq, ledger)
    assert {"sortino", "calmar", "max_dd_duration_days"} <= set(df.columns)
    assert "max_dd_duration_days" not in md.split("## 4.")[1].split("## 5.")[0]


def test_plain_english_summary_verdict_branches():
    from tearsheet import plain_english_summary
    eq, ledger, rec, meta, bench = _tiny_run()
    no_bench = plain_english_summary(eq, ledger, rec, meta)
    assert "No benchmark was supplied" in no_bench and "Suggested verdict:" in no_bench
    bad = TearsheetMetadata(strategy_name="t", universe="u", rebalance_cadence="d", causality_audit_passed=False)
    assert "lookahead audit failed" in plain_english_summary(eq, ledger, rec, bad, benchmark=bench)
    # "Paper-trade candidate" must never be produced automatically
    assert "Paper-trade" not in no_bench


def test_quickstart_runs_from_bare_checkout_and_logs_trials(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    script = Path(__file__).resolve().parent.parent / "templates" / "quickstart_trend_filter.py"
    for sma in ("50", "80"):
        r = subprocess.run([sys.executable, str(script), "--demo", "--sma", sma, "--output-dir", str(tmp_path)],
                           capture_output=True, text=True, cwd=tmp_path, timeout=240)
        assert r.returncode == 0, r.stderr[-800:]
        assert "SYNTHETIC DEMO DATA" in r.stdout and "Suggested verdict:" in r.stdout
    assert len((tmp_path / "trial_registry.jsonl").read_text().strip().splitlines()) == 2
    assert "(2 distinct trial(s)" in (tmp_path / "quickstart_tearsheet.md").read_text()


def test_futures_and_options_templates_demo_log_trials_and_benchmark(tmp_path):
    import subprocess
    import sys
    from pathlib import Path
    templates_dir = Path(__file__).resolve().parent.parent / "templates"
    for name, slug in (("nse_futures_trend.py", "nse_futures_trend"), ("nse_options_iron_condor.py", "nse_options_iron_condor")):
        out = tmp_path / slug
        r = subprocess.run([sys.executable, str(templates_dir / name), "--demo", "--output-dir", str(out)],
                           capture_output=True, text=True, cwd=tmp_path, timeout=240)
        assert r.returncode == 0, r.stderr[-800:]
        assert "SYNTHETIC DEMO DATA" in r.stdout and "Suggested verdict:" in r.stdout
        assert (out / "trial_registry.jsonl").exists()
        md = (out / f"{slug}_tearsheet.md").read_text()
        assert "Benchmark Comparison" in md and "1 distinct trial(s)" in md


def test_tearsheet_intraday_years_dividends_and_svg_nan_guards():
    from tearsheet import _assemble_tearsheet_context, _build_svg_chart, render_html_tearsheet

    # 1. Intraday equity curve (10 bars/day across 2 days) must not inflate years
    ts = pd.date_range("2026-04-01 09:15", periods=10, freq="15min").tolist() + pd.date_range(
        "2026-04-02 09:15", periods=10, freq="15min"
    ).tolist()
    eq = pd.DataFrame({
        "timestamp": ts,
        "date": [t.normalize() for t in ts],
        "equity": np.linspace(1_000_000.0, 1_010_000.0, 20),
    })
    ledger = pd.DataFrame({
        "fill_timestamp": [ts[0]],
        "notional": [100_000.0],
        "statutory_and_brokerage": [50.0],
        "slippage": [25.0],
        "reason": ["rebalance"],
    })
    rec = {
        "initial_capital_inr": 1_000_000.0,
        "ending_equity_inr": 1_010_000.0,
        "gross_trading_pnl_inr": 9_075.0,
        "cash_accrual_inr": 0.0,
        "dividends_received_inr": 1_000.0,
        "statutory_and_brokerage_inr": 50.0,
        "slippage_inr": 25.0,
        "total_friction_inr": 75.0,
        "reconciliation_gap_inr": 0.0,
    }
    meta = TearsheetMetadata(strategy_name="Intraday", universe="NIFTY", rebalance_cadence="15m")
    ctx = _assemble_tearsheet_context(eq, ledger, rec, meta)
    assert ctx["years"] == pytest.approx(1.0 / 252.0)

    # 2. Dividends Received appears in HTML/MD reconciliation
    html_out = render_html_tearsheet(eq, ledger, rec, meta)
    assert "Dividends Received" in html_out

    # 3. NaN equity rows are filtered out of SVG chart
    eq_nan = pd.DataFrame({
        "date": pd.bdate_range("2026-04-01", periods=4),
        "equity": [100.0, np.nan, 102.0, 103.0],
    })
    svg = _build_svg_chart(eq_nan)
    assert "nan" not in svg.lower()
