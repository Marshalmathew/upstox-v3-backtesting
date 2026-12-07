# Zero-Lookahead Audit & Statistical Validation Protocol

Executable implementations live in:
- **Phase A:** `scripts/audit_causality.py`
- **Phase B & Phase C:** `scripts/validation_suite.py`
- **Reporting:** `scripts/tearsheet.py`
- **Regression Suite:** `tests/` (`pytest`)

Every strategy must pass **Phase A (Causality Audit)** before any performance
metrics in **Phase B** or **Phase C** are accepted.

## Phase A — Automated Causality & Integrity Audits (`scripts/audit_causality.py`)

Run `run_phase_a_audit(price_df, signal_fn, trades_df=...)` as a hard gate:

1. **Prefix-Truncation Causality Test (`audit_prefix_truncation`):**
   - Evaluates `signal_fn` at 3 regime cutoffs (default 25%, 50%, 75%) on truncated `df[date <= T_i]` vs. extended `df[date <= T_i + 100]`.
   - Asserts bit-for-bit equality (`atol=1e-12`, identical NaN masks) across all symbols and signal columns.
   - Immediately rejects full-sample scaling/z-scores, `bfill()`, `rolling(..., center=True)`, and `shift(-1)` peeks.
2. **Signal-to-Fill Alignment Check (`audit_signal_fill_alignment`):**
   - Asserts `fill_timestamp > signal_timestamp` on every executed row in `TradeLedger`.
3. **Data Hygiene (`audit_data_hygiene`) & Corporate Actions (`detect_corporate_action_jumps`):**
   - Asserts zero duplicate `(symbol, timestamp)` keys, monotonic timestamps, no `inf` or non-positive prices.
   - Flags single-day equity close jumps `< -35%` or `> +50%` for split/bonus/demerger verification.
   - Emits an explicit survivorship warning when using contemporary live constituent lists.

## Phase B — Cross-Sectional & Signal Quality (`scripts/validation_suite.py`)

Attach strictly T+1 causal target labels outside signal code via
`attach_forward_returns()` (prefixed `fwd_ret_{h}d`), then evaluate:

| Diagnostic | Function (`validation_suite.py`) | Healthy Target / Red Flag |
|---|---|---|
| **Daily / Rebalance Rank IC** | `compute_rank_ic()` | Mean Spearman Rank IC `> 0.02` (multi-day swing) with Newey-West HAC t-stat `> 2.0` |
| **Multi-Horizon IC Decay** | `compute_ic_decay_table()` | Match rebalance cadence to alpha half-life across `1d, 3d, 5d, 10d, 20d` |
| **IC Information Ratio (ICIR)** | `compute_rank_ic()` | `ICIR > 0.30` per rebalance indicates stable signal |
| **Quintile Monotonicity** | `compute_quantile_buckets()` | Strictly monotonic `Q1 < Q2 < Q3 < Q4 < Q5` (`is_strictly_monotonic == True`) |
| **Signal Autocorrelation** | `compute_signal_autocorrelation()` | High implied turnover paired with low gross IC fails under 2026 NSE costs |

## Phase C — Out-of-Sample, Stress & Overfitting Guards (`scripts/validation_suite.py`)

1. **Walk-Forward Validation (`generate_walk_forward_splits`, `compute_walk_forward_efficiency`):**
   - Rolling or anchored IS/OOS splits (e.g., 3y IS / 1y OOS) with mandatory `embargo_bars >= holding_period`.
   - Flag overfitting whenever `WFE = mean(OOS Sharpe) / mean(IS Sharpe) < 0.50`.
2. **Purged K-Fold CV (`PurgedKFold`):**
   - For tabular ML alpha pipelines: purges training bars whose forward label horizons overlap validation folds plus an `embargo_pct` buffer.
3. **Cost & Slippage Stress Matrix (`run_cost_stress_matrix`):**
   - Instant vectorized re-pricing from `equity_curve` + `ledger` across four friction levels:
     - `0.0x (Gross)`: ₹0 statutory fees, 0 bps slippage
     - `1.0x (Base 2026)`: Post-April 2026 Upstox/NSE/STT + 1.0x slippage
     - `1.5x (Stress)`: Post-April 2026 statutory + 1.5x slippage
     - `2.0x (Stress)`: Post-April 2026 statutory + 2.0x slippage
   - Flag strategy as **unviable** if net Sharpe falls below `0.50` at `1.5x` slippage.
4. **Parameter Plateau (`evaluate_parameter_plateau`) & Multiple-Testing Guard (`compute_deflated_sharpe_ratio`):**
   - Perturb each key parameter by `±20%` and reject narrow unstable peaks.
   - Track `n_trials` and report Bailey & López de Prado **Deflated Sharpe Ratio (DSR)** probability adjusted for skewness, kurtosis, and trial count.
5. **NSE Regime Attribution (`compute_regime_breakdown`):**
   - Reports CAGR, volatility, Sharpe, and max drawdown across default NSE regimes (`2016–2019 Chop`, `2020 COVID Shock & Recovery`, `2021–2024 Secular Bull`, `2024–2026 Volatility & Consolidation`).
6. **Statistical Robustness & Capacity (`scripts/robustness.py`):**
   - Use alongside `TrialRegistry` when comparing multiple parameter sets or preparing a *Paper-trade candidate*:
     - `probability_of_backtest_overfitting()` (CSCV PBO): measures how often the in-sample winner underperforms out-of-sample across `>= 4` variants.
     - `bootstrap_sharpe_ci()`: stationary block-bootstrap 95% confidence interval for annualized Sharpe.
     - `reality_check_pvalue()`: White's Reality Check p-value against a benchmark across multiple tested rules.
     - `trade_reshuffle_monte_carlo()`: resamples closed-trade order to bound path-dependent max drawdown.
     - `capacity_estimate()`: estimates maximum deployable capital from `ADV_20` participation limits.

## Mandatory Tearsheet Export (`scripts/tearsheet.py`)

Call `export_tearsheet(output_dir, slug, equity_curve, ledger, reconciliation, metadata, ...)`
to emit both agent-readable Markdown (`_tearsheet.md`) and standalone SVG HTML
(`_tearsheet.html`) reports containing:
1. Metadata, Phase A badge, `1.5x` stress viability badge, `N_trials`, and survivorship disclosure.
2. Core return & risk (Gross vs. Net 2026), inline SVG equity/drawdown chart, and monthly returns grid.
3. Trading activity (executed legs, roll legs, annualized turnover, friction `%` of gross profit) and exact rupee reconciliation waterfall.
4. Phase B (Rank IC/ICIR/quintiles) and Phase C (WFE, DSR, `0x/1x/1.5x/2x` cost stress, NSE regimes).
