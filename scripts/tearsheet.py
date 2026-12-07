"""Markdown and standalone HTML tearsheet generator for NSE backtests.

Produces every mandatory output field specified in `references/validation-audit.md`:
1. Metadata & Phase A causality/survivorship badges.
2. Core Return & Risk metrics (Gross vs. Net) + Rupee Reconciliation waterfall.
3. Trading activity (trades, roll legs, annualized turnover, friction % of gross).
4. Phase B (Rank IC, ICIR, Quintiles) & Phase C (WFE, 0x/1x/1.5x/2x cost stress,
   DSR, regime breakdown) diagnostics.
5. Zero-dependency inline SVG equity curve & drawdown chart + monthly returns grid
   in the standalone HTML export.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from validation_suite import (
    QuantileBucketReport,
    RankICReport,
    compute_benchmark_comparison,
    compute_deflated_sharpe_ratio,
    compute_equity_metrics,
    compute_regime_breakdown,
    run_cost_stress_matrix,
)

STRESS_DISPLAY_COLS = [
    "scenario", "slippage_multiplier", "cagr_pct", "ann_vol_pct", "sharpe",
    "sortino", "calmar", "max_drawdown_pct", "ending_equity_inr", "total_friction_inr",
]


@dataclass
class TearsheetMetadata:
    strategy_name: str
    universe: str
    rebalance_cadence: str
    fill_rule: str = "T+1 Open"
    roll_rule: str = "N/A"
    cost_regime: str = "current_2026"
    survivorship_status: str = "WARNING: Live constituent list (survivorship-exposed)"
    n_trials: int = 1
    n_trials_source: str = "caller-supplied (unverified; use TrialRegistry to log every variant)"
    causality_audit_passed: bool = True
    risk_free_rate: float = 0.065
    notes: list[str] = field(default_factory=list)


def _df_to_markdown(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    """Render a DataFrame to clean GitHub-flavored Markdown without requiring tabulate."""
    if df is None or df.empty:
        return "_No data available._"
    cols = [str(c) for c in df.columns]
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    lines = [header, sep]
    for _, row in df.iterrows():
        cells = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                cells.append("NaN" if not np.isfinite(val) else format(float(val), float_fmt))
            else:
                cells.append(str(val))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _df_to_html_table(df: pd.DataFrame, float_fmt: str = ".2f") -> str:
    if df is None or df.empty:
        return "<p class='muted'>No data available.</p>"
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body_rows = []
    for _, row in df.iterrows():
        tds = []
        for val in row:
            if isinstance(val, (float, np.floating)):
                txt = "NaN" if not np.isfinite(val) else format(float(val), float_fmt)
                cls = "num"
            elif isinstance(val, (int, np.integer)):
                txt = f"{int(val):,}"
                cls = "num"
            else:
                txt = str(val)
                cls = ""
            tds.append(f"<td class='{cls}'>{html.escape(txt)}</td>")
        body_rows.append("<tr>" + "".join(tds) + "</tr>")
    return f"<table><thead><tr>{ths}</tr></thead><tbody>{''.join(body_rows)}</tbody></table>"


def _compute_monthly_returns_table(
    equity_curve: pd.DataFrame,
    date_col: str = "date",
    equity_col: str = "equity",
) -> pd.DataFrame:
    df = equity_curve[[date_col, equity_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=["Year", "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "YTD"])

    df["_year"] = df[date_col].dt.year
    df["_month"] = df[date_col].dt.month
    monthly_end = (
        df.groupby(["_year", "_month"], sort=True)[equity_col]
        .last()
        .reset_index()
    )
    first_val = float(df[equity_col].iloc[0])
    m_ret = monthly_end[equity_col].pct_change()
    if len(m_ret) > 0 and first_val > 0:
        m_ret.iloc[0] = (float(monthly_end[equity_col].iloc[0]) / first_val) - 1.0

    grid = pd.DataFrame(
        {
            "year": monthly_end["_year"].to_numpy(),
            "month": monthly_end["_month"].to_numpy(),
            "ret": m_ret.to_numpy(dtype="float64") * 100.0,
        }
    )
    piv = grid.pivot(index="year", columns="month", values="ret")
    month_names = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
    }
    piv = piv.rename(columns=month_names)
    for m in month_names.values():
        if m not in piv.columns:
            piv[m] = np.nan
    piv = piv[list(month_names.values())]
    # Compound YTD per row
    ytd = []
    for _, row in piv.iterrows():
        vals = row.dropna().to_numpy(dtype="float64") / 100.0
        ytd.append((float(np.prod(1.0 + vals)) - 1.0) * 100.0 if len(vals) else np.nan)
    piv["YTD"] = ytd
    return piv.reset_index().rename(columns={"year": "Year"})


def _build_svg_chart(
    equity_curve: pd.DataFrame,
    *,
    date_col: str = "date",
    equity_col: str = "equity",
    width: int = 860,
    height: int = 290,
) -> str:
    """Build a lightweight, zero-dependency inline SVG equity + drawdown chart."""
    df = equity_curve[[date_col, equity_col]].copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).reset_index(drop=True)
    eq_raw = pd.to_numeric(df[equity_col], errors="coerce")
    df = df.loc[np.isfinite(eq_raw)].reset_index(drop=True)
    if len(df) < 2:
        return "<p class='muted'>Insufficient points to chart.</p>"

    eq = df[equity_col].to_numpy(dtype="float64")
    dd = (eq / np.maximum.accumulate(eq) - 1.0) * 100.0

    pad_l, pad_r, pad_t, pad_b = 64, 18, 16, 26
    eq_h = 168
    gap = 18
    dd_top = pad_t + eq_h + gap
    dd_h = height - dd_top - pad_b
    plot_w = width - pad_l - pad_r

    n = len(eq)
    xs = pad_l + (np.arange(n) / max(1, n - 1)) * plot_w

    eq_min, eq_max = float(np.min(eq)), float(np.max(eq))
    if eq_max == eq_min:
        eq_max = eq_min + 1.0
    eq_ys = pad_t + (1.0 - (eq - eq_min) / (eq_max - eq_min)) * eq_h

    dd_min = min(-1.0, float(np.min(dd)))
    dd_ys = dd_top + (dd / dd_min) * dd_h  # 0% at top, dd_min at bottom

    eq_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, eq_ys))
    dd_poly = (
        f"{xs[0]:.1f},{dd_top:.1f} "
        + " ".join(f"{x:.1f},{y:.1f}" for x, y in zip(xs, dd_ys))
        + f" {xs[-1]:.1f},{dd_top:.1f}"
    )

    start_lbl = df[date_col].iloc[0].strftime("%Y-%m-%d")
    mid_lbl = df[date_col].iloc[n // 2].strftime("%Y-%m-%d")
    end_lbl = df[date_col].iloc[-1].strftime("%Y-%m-%d")

    return f"""
<svg viewBox="0 0 {width} {height}" width="100%" style="max-width:{width}px;background:#ffffff;border:1px solid #e2e8f0;border-radius:8px;">
  <line x1="{pad_l}" y1="{pad_t}" x2="{width - pad_r}" y2="{pad_t}" stroke="#f1f5f9"/>
  <line x1="{pad_l}" y1="{pad_t + eq_h}" x2="{width - pad_r}" y2="{pad_t + eq_h}" stroke="#cbd5e1"/>
  <polyline fill="none" stroke="#1d4ed8" stroke-width="2" points="{eq_pts}"/>
  <text x="{pad_l - 6}" y="{pad_t + 10}" text-anchor="end" font-size="10" fill="#475569">₹{eq_max:,.0f}</text>
  <text x="{pad_l - 6}" y="{pad_t + eq_h}" text-anchor="end" font-size="10" fill="#475569">₹{eq_min:,.0f}</text>
  <text x="{pad_l + 4}" y="{pad_t + 12}" font-size="10" font-weight="600" fill="#1e293b">Net Equity Curve (INR)</text>

  <line x1="{pad_l}" y1="{dd_top}" x2="{width - pad_r}" y2="{dd_top}" stroke="#cbd5e1"/>
  <polygon fill="rgba(220,38,38,0.18)" stroke="#dc2626" stroke-width="1.2" points="{dd_poly}"/>
  <text x="{pad_l - 6}" y="{dd_top + 9}" text-anchor="end" font-size="10" fill="#475569">0%</text>
  <text x="{pad_l - 6}" y="{dd_top + dd_h}" text-anchor="end" font-size="10" fill="#dc2626">{dd_min:.1f}%</text>
  <text x="{pad_l + 4}" y="{dd_top + 12}" font-size="10" font-weight="600" fill="#991b1b">Drawdown (%)</text>

  <text x="{pad_l}" y="{height - 8}" font-size="10" fill="#64748b">{start_lbl}</text>
  <text x="{pad_l + plot_w / 2:.1f}" y="{height - 8}" text-anchor="middle" font-size="10" fill="#64748b">{mid_lbl}</text>
  <text x="{width - pad_r}" y="{height - 8}" text-anchor="end" font-size="10" fill="#64748b">{end_lbl}</text>
</svg>
""".strip()


def _assemble_tearsheet_context(
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    reconciliation: dict[str, float],
    metadata: TearsheetMetadata,
    *,
    rank_ic_report: RankICReport | None = None,
    quantile_report: QuantileBucketReport | None = None,
    walk_forward_summary: dict[str, Any] | None = None,
    regimes: dict[str, tuple[str, str]] | None = None,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> dict[str, Any]:
    eq_df = equity_curve.sort_values("date").reset_index(drop=True)
    net_metrics = compute_equity_metrics(eq_df, risk_free_rate=metadata.risk_free_rate)
    stress_df, stress_viable = run_cost_stress_matrix(
        eq_df,
        ledger,
        risk_free_rate=metadata.risk_free_rate,
    )
    gross_row = stress_df.loc[stress_df["slippage_multiplier"] == 0.0].iloc[0]

    daily_ret = eq_df["equity"].astype("float64").pct_change().dropna()
    dsr = compute_deflated_sharpe_ratio(
        daily_ret,
        n_trials=metadata.n_trials,
        risk_free_rate=metadata.risk_free_rate,
    )

    regime_df = compute_regime_breakdown(
        eq_df,
        regimes=regimes,
        risk_free_rate=metadata.risk_free_rate,
    )
    monthly_df = _compute_monthly_returns_table(eq_df)
    bench = (
        compute_benchmark_comparison(eq_df, benchmark, risk_free_rate=metadata.risk_free_rate)
        if benchmark is not None
        else None
    )

    # Trading activity summary (use unique trading dates so intraday bars don't inflate years)
    n_trading_days = (
        int(pd.to_datetime(eq_df["date"]).dt.normalize().nunique())
        if "date" in eq_df.columns and not eq_df.empty
        else len(eq_df)
    )
    years = max((n_trading_days - 1) / 252.0, 1e-6)
    avg_eq = float(eq_df["equity"].mean()) if not eq_df.empty else 1.0
    total_notional = float(ledger["notional"].sum()) if not ledger.empty else 0.0
    ann_turnover = (total_notional / (2.0 * avg_eq)) / years if avg_eq > 0 else 0.0
    roll_legs = int(ledger["reason"].astype(str).str.startswith("roll_").sum()) if not ledger.empty else 0

    gross_profit = float(reconciliation.get("gross_trading_pnl_inr", 0.0))
    total_friction = float(reconciliation.get("total_friction_inr", 0.0))
    friction_pct_of_gross = (total_friction / gross_profit * 100.0) if gross_profit > 0 else np.nan

    date_start = pd.to_datetime(eq_df["date"].iloc[0]).strftime("%Y-%m-%d") if not eq_df.empty else "N/A"
    date_end = pd.to_datetime(eq_df["date"].iloc[-1]).strftime("%Y-%m-%d") if not eq_df.empty else "N/A"

    return {
        "date_range": f"{date_start} to {date_end}",
        "years": years,
        "net_metrics": net_metrics,
        "gross_metrics": {
            "cagr_pct": float(gross_row["cagr_pct"]),
            "ann_vol_pct": float(gross_row["ann_vol_pct"]),
            "sharpe": float(gross_row["sharpe"]),
            "sortino": float(gross_row["sortino"]),
            "calmar": float(gross_row["calmar"]),
            "max_drawdown_pct": float(gross_row["max_drawdown_pct"]),
            "max_dd_duration_days": float(gross_row["max_dd_duration_days"]),
        },
        "stress_df": stress_df,
        "stress_viable": stress_viable,
        "dsr": dsr,
        "regime_df": regime_df,
        "monthly_df": monthly_df,
        "activity": {
            "total_trades": len(ledger),
            "roll_legs": roll_legs,
            "ann_one_way_turnover": ann_turnover,
            "total_notional_inr": total_notional,
            "friction_pct_of_gross_profit": friction_pct_of_gross,
        },
        "reconciliation": reconciliation,
        "benchmark": bench,
        "benchmark_name": benchmark_name,
        "rank_ic_report": rank_ic_report,
        "quantile_report": quantile_report,
        "walk_forward_summary": walk_forward_summary,
    }


def _benchmark_lines(ctx: dict[str, Any]) -> list[str]:
    """Markdown lines for the benchmark panel (always present, so the gap is visible)."""
    b, name = ctx.get("benchmark"), ctx.get("benchmark_name", "Benchmark")
    if b is None:
        return ["", "### Benchmark Comparison", "- **NOT PROVIDED:** pass `benchmark=` (index/ETF levels, ideally total return) "
                "so the tearsheet can say whether the strategy beat simply holding the index."]
    if not b.get("available"):
        return ["", f"### Benchmark Comparison (vs {name})", f"- **Unavailable:** {b.get('reason', 'insufficient data')}."]
    verdict = "YES" if b["beats_index"] else "NO"
    rows = pd.DataFrame([
        {"Metric": "CAGR (%)", "Strategy": b["strategy_cagr_pct"], name: b["benchmark_cagr_pct"]},
        {"Metric": "Sharpe", "Strategy": b["strategy_sharpe"], name: b["benchmark_sharpe"]},
        {"Metric": "Max Drawdown (%)", "Strategy": b["strategy_max_dd_pct"], name: b["benchmark_max_dd_pct"]},
    ])
    treynor = b.get("treynor_ratio")
    treynor_str = f"{treynor:.2f}%" if treynor is not None and np.isfinite(treynor) else "N/A (beta <= 0.05)"
    return [
        "",
        f"### Benchmark Comparison (vs {name}, {b['n_overlap']} overlapping days)",
        f"- **Beat the benchmark (excess CAGR > 0 and higher Sharpe)?** `{verdict}` "
        f"(excess CAGR {b['excess_cagr_pct']:+.2f} pts)",
        f"- **Beta:** `{b['beta']:.2f}` | **Alpha (ann., over Rf):** `{b['alpha_ann_pct']:+.2f}%` | "
        f"**Treynor:** `{treynor_str}` | **Correlation:** `{b['correlation']:.2f}` | "
        f"**Information ratio:** `{b['information_ratio']:.2f}`",
        f"- **Up capture:** `{b['up_capture']:.2f}` | **Down capture:** `{b['down_capture']:.2f}` "
        "(a strategy that only matches the index with higher beta is leverage, not skill)",
        "- **Caveat:** a price-only benchmark omits dividends; use a total-return series where available.",
        "",
        _df_to_markdown(rows, float_fmt=".2f"),
    ]


def plain_english_summary(
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    reconciliation: dict[str, float],
    metadata: TearsheetMetadata,
    *,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_name: str = "buy-and-hold",
    regimes: dict[str, tuple[str, str]] | None = None,
) -> str:
    """Short, jargon-light read-out of a run, ending in a *suggested* verdict.

    The verdict follows the ladder in `references/interpreting-results.md`. It can only reach
    "Reject", "Inconclusive" or "Promising"; "Paper-trade candidate" needs human judgement.
    """
    ctx = _assemble_tearsheet_context(
        equity_curve, ledger, reconciliation, metadata, regimes=regimes,
        benchmark=benchmark, benchmark_name=benchmark_name,
    )
    nm, gm, b, dsr = ctx["net_metrics"], ctx["gross_metrics"], ctx["benchmark"], ctx["dsr"]
    years = ctx["years"]
    lines = [
        f"Net of all costs the strategy made {nm['cagr_pct']:.1f}% a year (Sharpe {nm['sharpe']:.2f}, "
        f"worst fall {nm['max_drawdown_pct']:.1f}%). Before costs it was {gm['cagr_pct']:.1f}% a year.",
    ]
    fr = ctx["activity"]["friction_pct_of_gross_profit"]
    if np.isfinite(fr):
        lines.append(f"Trading costs and slippage ate {fr:.0f}% of the gross profit.")
    beat: bool | None = None
    if b is None:
        lines.append("No benchmark was supplied, so we cannot say whether this beat simply holding the index.")
    elif not b.get("available"):
        lines.append(f"The benchmark comparison is unavailable ({b.get('reason')}).")
    else:
        beat = bool(b["beats_index"])
        lines.append(
            f"The benchmark ({benchmark_name}) made {b['benchmark_cagr_pct']:.1f}% a year (Sharpe {b['benchmark_sharpe']:.2f}). "
            + ("The strategy beat it." if beat else "The strategy did NOT beat it.")
            + f" Beta {b['beta']:.2f}, alpha {b['alpha_ann_pct']:+.1f}% a year."
        )
    if not ctx["stress_viable"]:
        lines.append("It fails the cost stress test: with slippage 1.5x worse, its Sharpe drops below 0.5.")
    se = float(np.sqrt((1.0 + 0.5 * nm["sharpe"] ** 2) / years))
    lines.append(
        f"The test covers {years:.1f} years, so the Sharpe is uncertain by roughly +/-{1.96 * se:.1f}. "
        f"Probability the edge is real after {metadata.n_trials} variant(s) tried (Deflated Sharpe): {dsr['dsr_probability']:.2f}."
    )
    surv = str(metadata.survivorship_status).upper().startswith("WARNING")
    if surv:
        lines.append("The stock list is today's survivors, which flatters results (survivorship bias).")
    if not metadata.causality_audit_passed:
        verdict = "Reject - the lookahead audit failed, so the numbers are unusable."
    elif not ctx["stress_viable"] or nm["sharpe"] <= 0:
        verdict = "Reject - it does not survive realistic costs."
    elif beat is False:
        verdict = "Reject (for now) - it does not beat holding the index, so it adds no value yet."
    elif surv or years < 3 or beat is None or metadata.n_trials > 1 and dsr["dsr_probability"] < 0.5:
        verdict = "Inconclusive - too little evidence (short sample, survivorship, no benchmark, or many variants tried)."
    else:
        verdict = "Promising - needs more evidence (other regimes, out-of-sample, paper trading)."
    lines.append(f"Suggested verdict: {verdict}")
    return "\n".join(lines)


def render_markdown_tearsheet(
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    reconciliation: dict[str, float],
    metadata: TearsheetMetadata,
    *,
    rank_ic_report: RankICReport | None = None,
    quantile_report: QuantileBucketReport | None = None,
    walk_forward_summary: dict[str, Any] | None = None,
    regimes: dict[str, tuple[str, str]] | None = None,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> str:
    """Generate a structured Markdown tearsheet readable by humans and coding agents."""
    ctx = _assemble_tearsheet_context(
        equity_curve,
        ledger,
        reconciliation,
        metadata,
        rank_ic_report=rank_ic_report,
        quantile_report=quantile_report,
        walk_forward_summary=walk_forward_summary,
        regimes=regimes,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
    )
    nm = ctx["net_metrics"]
    gm = ctx["gross_metrics"]
    act = ctx["activity"]
    rec = ctx["reconciliation"]
    dsr = ctx["dsr"]
    audit_badge = "PASS" if metadata.causality_audit_passed else "FAIL"
    stress_badge = "VIABLE" if ctx["stress_viable"] else "UNVIABLE (1.5x Sharpe < 0.50)"
    recon_gap = float(rec.get("reconciliation_gap_inr", 0.0))

    core_df = pd.DataFrame(
        [
            {"Metric": "CAGR (%)", "Gross (0x)": gm["cagr_pct"], "Net (1.0x 2026)": nm["cagr_pct"]},
            {"Metric": "Annualized Volatility (%)", "Gross (0x)": gm["ann_vol_pct"], "Net (1.0x 2026)": nm["ann_vol_pct"]},
            {"Metric": f"Sharpe Ratio (Rf={metadata.risk_free_rate:.1%})", "Gross (0x)": gm["sharpe"], "Net (1.0x 2026)": nm["sharpe"]},
            {"Metric": "Sortino Ratio", "Gross (0x)": gm["sortino"], "Net (1.0x 2026)": nm["sortino"]},
            {"Metric": "Calmar Ratio", "Gross (0x)": gm["calmar"], "Net (1.0x 2026)": nm["calmar"]},
            {"Metric": "Max Drawdown (%)", "Gross (0x)": gm["max_drawdown_pct"], "Net (1.0x 2026)": nm["max_drawdown_pct"]},
            {"Metric": "Max DD Duration (Days)", "Gross (0x)": gm["max_dd_duration_days"], "Net (1.0x 2026)": nm["max_dd_duration_days"]},
        ]
    )

    recon_df = pd.DataFrame(
        [
            {"Component": "Initial Capital", "INR": rec.get("initial_capital_inr", 0.0)},
            {"Component": "Gross Trading P&L", "INR": rec.get("gross_trading_pnl_inr", 0.0)},
            {"Component": "Cash / Collateral Accrual", "INR": rec.get("cash_accrual_inr", 0.0)},
            {"Component": "Dividends Received", "INR": rec.get("dividends_received_inr", 0.0)},
            {"Component": "Statutory Fees & Brokerage (2026)", "INR": -abs(rec.get("statutory_and_brokerage_inr", 0.0))},
            {"Component": "Execution Slippage", "INR": -abs(rec.get("slippage_inr", 0.0))},
            {"Component": "Ending Net Equity", "INR": rec.get("ending_equity_inr", 0.0)},
            {"Component": "Reconciliation Gap (Must be ~0)", "INR": recon_gap},
        ]
    )

    sections = [
        f"# Backtest Tearsheet: {metadata.strategy_name}",
        "",
        "## 1. Metadata & Audit Gates",
        f"- **Date Range:** {ctx['date_range']}",
        f"- **Universe:** {metadata.universe}",
        f"- **Rebalance / Fill / Roll:** {metadata.rebalance_cadence} | {metadata.fill_rule} | {metadata.roll_rule}",
        f"- **Cost Regime:** `{metadata.cost_regime}` | **Cost Stress Gate:** `{stress_badge}`",
        f"- **Phase A Causality Audit:** `[{audit_badge}]` | **Trials Tested (`N_trials`):** `{metadata.n_trials}` ({metadata.n_trials_source})",
        f"- **Survivorship Disclosure:** {metadata.survivorship_status}",
        "",
        "## 2. Core Return & Risk (Gross vs. Net)",
        _df_to_markdown(core_df, float_fmt=".2f"),
        *_benchmark_lines(ctx),
        "",
        "## 3. Trading Activity & Rupee Reconciliation",
        f"- **Total Executed Legs:** {act['total_trades']:,} (Roll Legs: {act['roll_legs']:,})",
        f"- **Annualized One-Way Turnover:** {act['ann_one_way_turnover']:.2f}x",
        "- **Total Friction as % of Gross Profit:** "
        + (f"{act['friction_pct_of_gross_profit']:.1f}%" if np.isfinite(act["friction_pct_of_gross_profit"]) else "N/A (Gross P&L <= 0)"),
        "",
        _df_to_markdown(recon_df, float_fmt=",.2f"),
        "",
        "## 4. Cost & Slippage Stress Matrix (Post-April 2026 Statutory Rates)",
        _df_to_markdown(ctx["stress_df"][STRESS_DISPLAY_COLS], float_fmt=".2f"),
        "",
        "## 5. Statistical Significance & Overfitting Guards",
        f"- **Deflated Sharpe Ratio (DSR) Probability:** `{dsr['dsr_probability']:.3f}` "
        f"(Observed Sharpe: {dsr['observed_sharpe_ann']:.2f}, Expected Null Max SR across {int(dsr['n_trials'])} trials: {dsr['expected_max_sharpe_ann']:.2f})",
        f"- **Return Distribution:** Skewness = `{dsr['skewness']:.2f}`, Kurtosis = `{dsr['kurtosis']:.2f}`",
    ]

    if walk_forward_summary is not None:
        wf_badge = "PASS" if walk_forward_summary.get("passed_wfe") else "FLAGGED (< 0.50)"
        sections.append(
            f"- **Walk-Forward Efficiency (WFE):** `{walk_forward_summary.get('wfe', 0.0):.2f}` `[{wf_badge}]` "
            f"(Mean IS: {walk_forward_summary.get('mean_is', 0.0):.2f} vs. Mean OOS: {walk_forward_summary.get('mean_oos', 0.0):.2f} across {walk_forward_summary.get('n_folds', 0)} folds)"
        )

    if rank_ic_report is not None:
        sections.extend(
            [
                "",
                "## 6. Phase B Cross-Sectional Signal Quality",
                f"- **Mean Rank IC ({rank_ic_report.horizon}d):** `{rank_ic_report.mean_ic:.4f}` | "
                f"**ICIR:** `{rank_ic_report.icir:.2f}` | **Hit Rate:** `{rank_ic_report.hit_rate_pct:.1f}%` | "
                f"**HAC t-stat:** `{rank_ic_report.t_stat_hac:.2f}` ({rank_ic_report.n_dates} dates)",
            ]
        )

    if quantile_report is not None:
        mono_txt = "Strictly Monotonic" if quantile_report.is_strictly_monotonic else "Non-Monotonic"
        sections.extend(
            [
                f"- **Quintile Monotonicity:** `{mono_txt}` (Order Corr: `{quantile_report.spearman_bucket_order:.2f}`, "
                f"Top-Bottom Spread: `{quantile_report.long_short_mean_return_pct:.2f}%`)",
                "",
                _df_to_markdown(quantile_report.bucket_summary, float_fmt=".3f"),
            ]
        )

    if not ctx["regime_df"].empty:
        sections.extend(["", "## 7. NSE Market Regime Breakdown", _df_to_markdown(ctx["regime_df"], float_fmt=".2f")])

    if not ctx["monthly_df"].empty:
        sections.extend(["", "## 8. Monthly Returns (%)", _df_to_markdown(ctx["monthly_df"], float_fmt=".2f")])

    return "\n".join(sections) + "\n"


def render_html_tearsheet(
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    reconciliation: dict[str, float],
    metadata: TearsheetMetadata,
    *,
    rank_ic_report: RankICReport | None = None,
    quantile_report: QuantileBucketReport | None = None,
    walk_forward_summary: dict[str, Any] | None = None,
    regimes: dict[str, tuple[str, str]] | None = None,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> str:
    """Generate a self-contained standalone HTML tearsheet with inline SVG charts."""
    ctx = _assemble_tearsheet_context(
        equity_curve,
        ledger,
        reconciliation,
        metadata,
        rank_ic_report=rank_ic_report,
        quantile_report=quantile_report,
        walk_forward_summary=walk_forward_summary,
        regimes=regimes,
        benchmark=benchmark,
        benchmark_name=benchmark_name,
    )
    nm = ctx["net_metrics"]
    dsr = ctx["dsr"]
    rec = ctx["reconciliation"]
    svg_chart = _build_svg_chart(equity_curve)

    audit_cls = "badge-pass" if metadata.causality_audit_passed else "badge-fail"
    audit_txt = "PHASE A: PASS" if metadata.causality_audit_passed else "PHASE A: FAIL"
    stress_cls = "badge-pass" if ctx["stress_viable"] else "badge-fail"
    stress_txt = "1.5x STRESS: VIABLE" if ctx["stress_viable"] else "1.5x STRESS: UNVIABLE"

    recon_df = pd.DataFrame(
        [
            {"Component": "Initial Capital", "Amount (INR)": rec.get("initial_capital_inr", 0.0)},
            {"Component": "Gross Trading P&L", "Amount (INR)": rec.get("gross_trading_pnl_inr", 0.0)},
            {"Component": "Collateral Cash Accrual", "Amount (INR)": rec.get("cash_accrual_inr", 0.0)},
            {"Component": "Dividends Received", "Amount (INR)": rec.get("dividends_received_inr", 0.0)},
            {"Component": "Statutory Fees & Brokerage", "Amount (INR)": -abs(rec.get("statutory_and_brokerage_inr", 0.0))},
            {"Component": "Execution Slippage", "Amount (INR)": -abs(rec.get("slippage_inr", 0.0))},
            {"Component": "Ending Equity", "Amount (INR)": rec.get("ending_equity_inr", 0.0)},
            {"Component": "Reconciliation Gap", "Amount (INR)": rec.get("reconciliation_gap_inr", 0.0)},
        ]
    )

    extra_blocks = []
    if rank_ic_report is not None or quantile_report is not None:
        ic_html = ""
        if rank_ic_report is not None:
            ic_html = (
                f"<p><strong>Mean Rank IC ({rank_ic_report.horizon}d):</strong> {rank_ic_report.mean_ic:.4f} &nbsp;|&nbsp; "
                f"<strong>ICIR:</strong> {rank_ic_report.icir:.2f} &nbsp;|&nbsp; "
                f"<strong>Hit Rate:</strong> {rank_ic_report.hit_rate_pct:.1f}% &nbsp;|&nbsp; "
                f"<strong>HAC t-stat:</strong> {rank_ic_report.t_stat_hac:.2f}</p>"
            )
        q_html = _df_to_html_table(quantile_report.bucket_summary, float_fmt=".3f") if quantile_report is not None else ""
        extra_blocks.append(f"<section><h2>Phase B — Cross-Sectional Signal Quality</h2>{ic_html}{q_html}</section>")

    if not ctx["regime_df"].empty:
        extra_blocks.append(
            f"<section><h2>NSE Market Regime Breakdown</h2>{_df_to_html_table(ctx['regime_df'], float_fmt='.2f')}</section>"
        )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(metadata.strategy_name)} — Tearsheet</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 24px auto; max-width: 960px; padding: 0 16px; color: #0f172a; background: #f8fafc; }}
  header {{ display: flex; justify-content: space-between; align-items: flex-start; flex-wrap: wrap; gap: 12px; border-bottom: 2px solid #e2e8f0; padding-bottom: 14px; margin-bottom: 20px; }}
  h1 {{ margin: 0 0 6px 0; font-size: 22px; }}
  h2 {{ font-size: 15px; margin: 22px 0 10px 0; color: #1e293b; border-left: 3px solid #1d4ed8; padding-left: 8px; }}
  .meta {{ font-size: 12px; color: #475569; line-height: 1.5; }}
  .badges {{ display: flex; gap: 8px; flex-wrap: wrap; }}
  .badge-pass {{ background: #dcfce7; color: #166534; padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .badge-fail {{ background: #fee2e2; color: #991b1b; padding: 4px 10px; border-radius: 999px; font-size: 11px; font-weight: 700; }}
  .warn-box {{ background: #fffbeb; border: 1px solid #fde68a; color: #92400e; padding: 8px 12px; border-radius: 6px; font-size: 12px; margin-bottom: 16px; }}
  .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 10px; margin-bottom: 18px; }}
  .kpi {{ background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; padding: 12px; }}
  .kpi-label {{ font-size: 11px; color: #64748b; text-transform: uppercase; letter-spacing: 0.03em; }}
  .kpi-val {{ font-size: 20px; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 6px; overflow: hidden; font-size: 12px; }}
  th {{ background: #f1f5f9; color: #334155; text-align: left; padding: 8px 10px; border-bottom: 1px solid #cbd5e1; }}
  td {{ padding: 7px 10px; border-bottom: 1px solid #f1f5f9; }}
  td.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
  .muted {{ color: #64748b; font-size: 12px; }}
</style>
</head>
<body>
  <header>
    <div>
      <h1>{html.escape(metadata.strategy_name)}</h1>
      <div class="meta">
        {html.escape(ctx["date_range"])} &nbsp;|&nbsp; Universe: {html.escape(metadata.universe)} &nbsp;|&nbsp;
        {html.escape(metadata.rebalance_cadence)} / {html.escape(metadata.fill_rule)} / Roll: {html.escape(metadata.roll_rule)} &nbsp;|&nbsp;
        Regime: <code>{html.escape(metadata.cost_regime)}</code>
      </div>
    </div>
    <div class="badges">
      <span class="{audit_cls}">{audit_txt}</span>
      <span class="{stress_cls}">{stress_txt}</span>
    </div>
  </header>

  <div class="warn-box"><strong>Survivorship Disclosure:</strong> {html.escape(metadata.survivorship_status)}</div>

  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">Net CAGR</div><div class="kpi-val">{nm['cagr_pct']:.2f}%</div></div>
    <div class="kpi"><div class="kpi-label">Net Sharpe</div><div class="kpi-val">{nm['sharpe']:.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Max Drawdown</div><div class="kpi-val">{nm['max_drawdown_pct']:.2f}%</div></div>
    <div class="kpi"><div class="kpi-label">DSR Prob (N={metadata.n_trials})</div><div class="kpi-val">{dsr['dsr_probability']:.2f}</div></div>
    <div class="kpi"><div class="kpi-label">Ann. Turnover</div><div class="kpi-val">{ctx['activity']['ann_one_way_turnover']:.2f}x</div></div>
    <div class="kpi"><div class="kpi-label">Trades / Rolls</div><div class="kpi-val">{ctx['activity']['total_trades']} / {ctx['activity']['roll_legs']}</div></div>
  </div>

  <section>
    <h2>Net Equity Curve &amp; Drawdown</h2>
    {svg_chart}
  </section>

  <section>
    <h2>Benchmark Comparison</h2>
    <pre style="white-space:pre-wrap">{html.escape(chr(10).join(_benchmark_lines(ctx)))}</pre>
  </section>

  <section>
    <h2>Cost &amp; Slippage Stress Matrix (Post-April 2026)</h2>
    {_df_to_html_table(ctx["stress_df"][STRESS_DISPLAY_COLS], float_fmt=".2f")}
  </section>

  <section>
    <h2>Rupee Reconciliation</h2>
    {_df_to_html_table(recon_df, float_fmt=',.2f')}
  </section>

  {''.join(extra_blocks)}

  <section>
    <h2>Monthly Returns (%)</h2>
    {_df_to_html_table(ctx['monthly_df'], float_fmt='.2f')}
  </section>
</body>
</html>
"""


def export_tearsheet(
    output_dir: str | Path,
    slug: str,
    equity_curve: pd.DataFrame,
    ledger: pd.DataFrame,
    reconciliation: dict[str, float],
    metadata: TearsheetMetadata,
    *,
    formats: tuple[str, ...] = ("md", "html"),
    rank_ic_report: RankICReport | None = None,
    quantile_report: QuantileBucketReport | None = None,
    walk_forward_summary: dict[str, Any] | None = None,
    regimes: dict[str, tuple[str, str]] | None = None,
    benchmark: pd.DataFrame | pd.Series | None = None,
    benchmark_name: str = "Benchmark",
) -> dict[str, Path]:
    """Write Markdown and/or standalone HTML tearsheets to disk."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    if "md" in formats:
        md = render_markdown_tearsheet(
            equity_curve,
            ledger,
            reconciliation,
            metadata,
            rank_ic_report=rank_ic_report,
            quantile_report=quantile_report,
            walk_forward_summary=walk_forward_summary,
            regimes=regimes,
            benchmark=benchmark,
            benchmark_name=benchmark_name,
        )
        p = out / f"{slug}_tearsheet.md"
        p.write_text(md, encoding="utf-8")
        written["md"] = p

    if "html" in formats:
        doc = render_html_tearsheet(
            equity_curve,
            ledger,
            reconciliation,
            metadata,
            rank_ic_report=rank_ic_report,
            quantile_report=quantile_report,
            walk_forward_summary=walk_forward_summary,
            regimes=regimes,
            benchmark=benchmark,
            benchmark_name=benchmark_name,
        )
        p = out / f"{slug}_tearsheet.html"
        p.write_text(doc, encoding="utf-8")
        written["html"] = p

    return written
