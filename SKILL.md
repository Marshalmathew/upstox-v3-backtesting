---
name: upstox-v3-backtesting
description: >
  Design, clarify, ingest data for, simulate, validate, and archive local
  equities, ETF, cross-asset, futures, and multi-leg options backtests (defaulting
  to Indian NSE instruments via the Upstox V3 Historical Candle API and V2 Expired
  Instruments API). Use whenever a user proposes a trading hypothesis to backtest,
  asks to test market relationships (e.g., gold vs. equities, momentum, mean
  reversion, option selling), or writes/reviews historical fetchers, continuous
  futures stitchers, NSE 2026 cost models, event-driven engines, or zero-lookahead
  causality audits.
---

# Upstox V3 Backtesting (NSE Equities, Futures & Options)

Build reproducible, locally cached, zero-lookahead backtests for Indian NSE
cash equities, ETFs, linear futures, and multi-leg options using Upstox APIs.

## Reference Map

Load only the reference file needed for the current task:
- **API ingestion, chunking, auth, rate limits, expired F&O, holidays & calibration:** `references/upstox-v3-api.md`
- **2026 cash/futures costs, slippage models, continuous futures rolls:** `references/nse-costs-and-rolls.md`
- **Expired options, rolling cap (doc ~6m / live up to ~2y), 0.15% STT, hedged margins & expiry settlement:** `references/options-mechanics.md`
- **GS Quant-inspired engine, intraday/daily clock-gating, triggers & ledger:** `references/engine-architecture.md`
- **Phase A/B/C causality audits, Rank IC, walk-forward, DSR & tearsheets:** `references/validation-audit.md`
- **Plain-English terms and a step-by-step learning path (beginners):** `references/glossary.md`, `references/learning-path.md`
- **Which cost constants are verified vs. still unverified, with sources:** `references/verified-constants.md`. **Running against real data (your token required):** `references/real-data-runbook.md`.
- **Dividends/total return, volatility targeting, lot and share sizing:** `references/returns-and-sizing.md`
- **Reading a tearsheet: verdict ladder, thresholds, red flags, final-answer template, worked example:** `references/interpreting-results.md` (worked output: `references/examples/demo_equity_momentum_tearsheet.md`)

## Beginner Mode (when the user is new to backtesting)

Use when the user says they are starting out, asks "what does X mean", or has no clear strategy:
- Start from `templates/quickstart_trend_filter.py` (one instrument, daily, long-only) instead of the multi-asset engines.
- Explain each gate in one plain sentence when it first appears (use `references/glossary.md`); never paste raw metric tables without saying what they mean.
- Always show the **benchmark** line (did it beat buy-and-hold?) and the **trial count** before any Sharpe.
- Log every variant with `TrialRegistry`; tell the user that trying many variants lowers how much to trust the best one.
- End with `plain_english_summary()` and the reporting template. Point to `references/learning-path.md` for next steps.
- Steer away from options and futures until a cash-equity test has been done end to end, and say why: Upstox expired option history is documented as ~6 months (though live depth can reach ~2 years — check `/v2/expired-instruments/expiries` empirically, and expect occasional empty or dirty older strikes).

## Stage 0 — Ambiguity Interview (MCQ / MSQ Gate)

When a user proposes an open-ended hypothesis (e.g., *"When gold falls, equities
fall harder—can we backtest this?"*) or leaves core backtest parameters
unspecified, **STOP before calling Upstox APIs or writing simulation code** and
run a brief structured interview:

- **Skip Stage 0** if the user is in **Beginner Mode** (e.g., asking where to start or "what does X mean" — route straight to `templates/quickstart_trend_filter.py`), already specified instruments, direction, signal trigger, holding/rebalance rule, and date range, or requested a concrete utility task (e.g., running a `--demo` template, auditing an existing script, or calibrating fees).
- **Ask at most 4 concise questions** covering only the missing decisions:
  1. **Test Scope (MCQ):** Same-day co-movement study vs. causal `T+1` tradable
     backtest vs. both *(put Both first as **(Recommended)** for hypothesis prompts)*.
  2. **Instruments, Direction & Timeframe (MCQ):** Concrete NSE proxies, bar resolution
     (daily vs. intraday), and tradable direction—explicitly surfacing exchange/API
     constraints and capital/lot-size feasibility (e.g., NSE cash/ETFs are long/flat
     only with 2000+ V3 daily history; overnight shorts require futures/options under
     Upstox V2's rolling cap (documented as ~6 months, but empirically check
     `/v2/expired-instruments/expiries` — live depth can reach ~2 years, with
     occasional empty or dirty older strikes) unless archived locally; cross-exchange clocks
     like MCX 23:30 IST vs. NSE 15:30 IST must align causally).
  3. **Signal Trigger & Holding Rule (MCQ):** Concrete threshold/lookback and
     holding window vs. small parameter grid (with DSR haircut).
  4. **Validation, Hypothesis Tracking & Outputs (MSQ — select all that apply, or pick a preset):**
     Pre-register this hypothesis in `reports/hypothesis_ledger.jsonl` with
     pre-committed pass/kill criteria *(Recommended)*, Phase A causality + rupee
     reconciliation *(always mandatory)*, plus optional `0x/1x/1.5x/2x` 2026
     cost-stress & NSE regime split, Walk-Forward WFE, and standalone HTML +
     Markdown tearsheet.
- **Interaction Format:** Put the sensible default first tagged
  **`(Recommended)`**. Use interactive clickable option cards when supported by
  the host IDE/CLI; otherwise render compact labeled options (`1A/1B/1C`,
  `4A+B+C`) and let the user reply with shorthand codes or simply **`defaults`**
  to accept all Recommended choices immediately.

## Repository Layout

Install once in editable mode (`pip install -e ".[dev]"`) via `pyproject.toml`:

- `scripts/resolve_contracts.py` — Auth (`UPSTOX_ANALYTICS_TOKEN` preferred, or headless TOTP daily auto-login via `login_with_totp`), multi-window rate limiter, NSE instrument master cache, V2 expired contract resolver.
- `scripts/fetch_candles.py` — Auto-chunked V3 + V2 expired futures & spot-anchored `ATM ± N` option chain fetcher (`UDAPI1020` `1minute` -> IST resampling fallback).
- `scripts/corporate_actions.py` — Automated NSE corporate actions ledger (dividends, splits, bonuses), Total Return Index (TRI) benchmark engine, and exact rupee cash reconciliation.
- `scripts/nse_costs_and_rolls.py` — Post-April 2026 Cash/Futures/Options statutory cost calculator, option exercise settlement, pluggable slippage models (`FixedBpsSlippage`, `ATRImpactSlippage`, `OptionMoneynessSlippage`, `MicrostructuralQueueSlippage` with U-shaped TOD curve and `ExecutionStyle`), and forward ratio futures stitcher.
- `scripts/backtest_engine.py` — Contract-keyed daily + intraday `ClockGatedDataHandler`, declarative `Trigger`/`Action`/`Strategy`, `ScreeningEngine`, `EventDrivenEngine`, `ProtectiveOrder` SL/TP, and `TradeLedger`.
- `scripts/audit_causality.py` — Phase A prefix-truncation causality test, signal-to-fill alignment check, data hygiene, and corporate-action jump detector.
- `scripts/validation_suite.py` — Phase B Rank IC / IC decay / quintiles, discrete event matched-placebo testing (`evaluate_matched_placebo_event_study` with date-clustered block bootstrap), and Phase C walk-forward splits with embargo, `PurgedKFold`, `0x/1x/1.5x/2x` cost stress, DSR, parameter plateau, and NSE regimes.
- `scripts/tearsheet.py` — Agent-friendly Markdown and standalone SVG HTML tearsheet exporter, benchmark panel (`benchmark=`), and `plain_english_summary()`.
- `scripts/trial_registry.py` — Append-only `HypothesisRegistry` (pre-register hypotheses & kill criteria at Stage 0, update final verdict at Stage 5) and `TrialRegistry` (JSONL log of every variant tried; supplies an honest `N_trials` floor for Deflated Sharpe).
- `scripts/returns_and_sizing.py` — `total_return_index`, `vol_target_weight`, share/lot sizing helpers.
- `scripts/robustness.py` — Probability of Backtest Overfitting (CSCV), stationary-bootstrap Sharpe CI, White's Reality Check, trade-reshuffle Monte Carlo, capacity estimate.
- `scripts/option_greeks.py` — Black-76 pricing/Greeks, Gatheral Quasi-Explicit SVI volatility smile calibration (`fit_svi_slice`), Durrleman non-arbitrage checks, and skew-adjusted delta (`black76_smile_greeks`).
- `scripts/verify_real_data.py` — One-command real-data check (OHLC integrity, NSE calendar gaps, history depth, corporate-action jumps, bhavcopy reconciliation). Walkthrough: `references/real-data-runbook.md`.
- `scripts/nse_calendar.py` — 2016–2026 NSE holiday/Muhurat calendar with live `/v2/market/holidays` sync and exact `T-N` roll math.
- `scripts/calibrate_broker.py` — Live drift check against `/v2/charges/brokerage` and `/v2/charges/margin`.
- `scripts/archive_expired_fo.py` — Idempotent, lock-guarded cron/container CLI to archive expiring F&O data before Upstox's rolling window drops it (documented ~6 months, empirically up to ~2 years).
- `templates/` — Runnable `--demo` & live cookbooks: `quickstart_trend_filter.py` (start here), `nse_equity_momentum.py`, `nse_futures_trend.py`, `nse_options_iron_condor.py`, `nse_cross_asset_gold_equity.py`. `--demo` runs on **synthetic data** (pipeline/accounting wiring only; its metrics are not evidence of any edge) and works straight from a checkout without installing.
- `tests/` — Offline `pytest` suite (run `pytest`): accounting invariants, causality gates, API contracts, dated cost schedules, and `test_engine_golden.py` (engine results checked to the rupee against independent hand calculations).
- `evals/` — Prompts with expected behaviours (`evals.json`) plus `check_evals.py`; use them to regression-test this skill's triggering and behaviour after edits.

## Segment & Engine Decision Tree

| Task / Strategy Type | Data Source | Engine | Key Mechanics |
|---|---|---|---|
| Factor research / `±20%` plateau sweep | Cached Parquet | `ScreeningEngine` | Fast fractional weights, flat bps friction |
| NSE cash equity / ETF swing & cross-asset | V3 Historical (`fetch_candles.py`) | `EventDrivenEngine` | Integer shares, 2026 delivery STT + DP, circuit deferral, `<=1% ADV_20` cap, long/flat cash accrual |
| NSE index or stock futures trend / carry | V3 + V2 Expired (`fetch_candles.py`) | `EventDrivenEngine` | Forward ratio signal series, raw `T-3`/OI roll legs, `0.05%` STT, collateral yield |
| Multi-month NSE options (straddles/ICs) | V2 Expired ATM band (`fetch_expired_option_chain`) | `EventDrivenEngine` | Doc ~6m / live up to ~2y API depth, per-contract `lot_size` & contract-keyed legs, `0.15%` sell/exercise STT, tick-floored slippage, hedged margin, expiry settlement |

## Non-Negotiable Invariants

1. **Credentials & Auth:** Read `UPSTOX_ANALYTICS_TOKEN` (preferred for read-only historical pulls) or `UPSTOX_ACCESS_TOKEN` from environment / `.env`. Supports automated headless TOTP daily renewal via `login_with_totp()` when `UPSTOX_TOTP_SECRET`, `UPSTOX_PIN`, `UPSTOX_API_KEY`, and `UPSTOX_API_SECRET` are configured. Never hardcode tokens or log authorization headers.
2. **Strict Endpoint Routing:** Use **V3** (`/v3/historical-candle/...`) for active equities, ETFs, indices, and live contracts; use **V2** (`/v2/expired-instruments/...`) for expired F&O. Never send V3 split `unit/interval` params to V2 expired endpoints.
3. **URL & Sort Hygiene:** URL-encode `|` as `%7C`; place `to_date` **before** `from_date`; immediately sort reverse-chronological candles ascending in `Asia/Kolkata` (`+05:30`), drop duplicates, validate OHLC integrity, and strip off-session intraday ticks outside `09:15–15:29:59 IST`.
4. **Local-First Caching & Throttling:** Never fetch API data inside a strategy or parameter-sweep loop. Persist partitioned Parquet incrementally, stay below `50/s`, `500/min`, `2,000/30 min` with jittered `429` backoff, and fetch spot-anchored `ATM ± N` strike bands only for options.
5. **Dual-Series Futures Discipline:** Compute signals on **forward ratio-adjusted continuous futures** (`anchor="forward"`, bit-for-bit causal under prefix truncation); compute P&L, margin, integer lots, and explicit `roll_exit`/`roll_entry` legs on **raw contract prices**.
6. **Zero-Lookahead by Construction + Audit:** Route all reads through `ClockGatedDataHandler` (`open` blocks `high`/`low`/`close` and current-bar signal history), fill day-`t` close signals no earlier than next-bar open, and pass `audit_causality.py`'s prefix-truncation test (`atol=1e-12`) before accepting any metrics.
7. **Post-April 2026 Cost & Accounting Realism:** Use `CostRegime.CURRENT_2026` (`0.05%` futures sell STT, `0.15%` options sell/exercise STT, March 2026 NSE txn charges) as the default for forward live-viability tests, and `CostRegime.DATED` with per-trade `as_of` dates for multi-year historical attribution (inspect `dated_rate_provenance()` for low-confidence pre-2023 inputs). Always add segment-appropriate slippage and assert `abs(reconciliation_gap_inr) < 1e-6` on every `EventDrivenEngine` run.
8. **Survivorship & History Disclosure:** Emit an explicit survivorship warning when backtesting contemporary Upstox equity lists without point-in-time membership, and disclose expired F&O depth accurately (documented as ~6 months, but empirically check `/v2/expired-instruments/expiries` — live depth can reach ~2 years, with occasional empty or dirty older strikes). Also keep per-contract `lot_size` resolution rather than hardcoding static lot sizes, since NSE revises them across expiries (e.g., `KALYANKJIL`: 775 → 1,175 → 1,350 over 2 years).

## Standard Pipeline Workflow

0. **Stage 0 — Clarify & Pre-Register (if ambiguous):** Run the <=4-question MCQ/MSQ Ambiguity Interview above, confirm defaults, and log the hypothesis + pre-committed pass/kill criteria with `HypothesisRegistry.register(...)` before fetching data or writing strategy code. If the workspace already maintains a sealed OOS vault and Gate-A/Gate-B scripts (e.g., `option_backtesting` with `NSE_NIFTY_OOS_2026`), preserve that seal and integrate into the repo's existing audit log rather than bypassing it.
1. **Stage 1 — Ingestion & Calendar (`resolve_contracts.py`, `fetch_candles.py`, `nse_calendar.py`):** Resolve keys/expiries, auto-chunk pulls, normalize IST bars, align to NSE trading days, cache Parquet.
2. **Stage 2 — Signal & Phase A/B Gate (`nse_costs_and_rolls.py`, `audit_causality.py`, `validation_suite.py`):** Stitch futures (`anchor="forward"`), check equity corporate-action jumps, pass prefix-truncation causality, and verify Rank IC / quintile monotonicity.
3. **Stage 3 — Simulation (`backtest_engine.py`):** Declare a `Strategy` (`Trigger` -> `Action`), screen with `ScreeningEngine`, then validate with `EventDrivenEngine` (integer lots, explicit rolls/expiries, protective SL/TP, 2026 fees, collateral accrual, exact rupee reconciliation).
4. **Stage 4 — Phase C Stress & Tearsheet (`validation_suite.py`, `robustness.py`, `tearsheet.py`):** Run walk-forward WFE, `0x/1x/1.5x/2x` cost stress, `±20%` plateau, DSR, NSE regime breakdown, plus `robustness.py` checks (CSCV PBO, bootstrap Sharpe CI, White's Reality Check, capacity estimate) when evaluating multiple variants or production candidates, and export Markdown + HTML tearsheets. For discrete event/level studies (S/R touches, breakouts, gap fills), add `evaluate_matched_placebo_event_study()` (same-day matched placebo zones + date-clustered block bootstrap). Respect any pre-existing sealed OOS vault and Gate-A/Gate-B audit log in the workspace — never unseal or bypass it to rerun a grid.
5. **Stage 5 — Verdict & Report:** Read the tearsheet in the order given in `references/interpreting-results.md`, state a verdict (Reject / Inconclusive / Promising / Paper-trade candidate) with five key numbers, three overturning caveats and one next step, and record the outcome via `HypothesisRegistry.update_verdict(...)`. Never claim a strategy "works".

## Failure Modes to Reject Immediately

- Running a backtest on an ambiguous hypothesis without clarifying tradable direction, proxies, and causal `T+1` timing first (or presenting contemporaneous correlation as a tradable return).
- `df.shift(-1)` inside feature/signal code (allowed only for `fwd_*` target labels outside signal generation via `attach_forward_returns`).
- `from_date/to_date` reversed in Upstox URLs, or V3 `days/1` sent to V2 expired endpoints.
- Bulk-fetching all strikes of an option chain instead of a spot-anchored ATM band.
- Computing futures P&L on adjusted prices without explicit raw roll legs.
- Keying multi-leg option positions by underlying symbol instead of `contract`.
- Assuming flat 2–3 bps slippage on cheap OTM options or omitting `0.15%` ITM exercise STT.
- **Realized-vol vs. IV trap:** Treating a feature that predicts next-day realized range as a short-vol edge — predicting realized range ≠ predicting short-straddle/option-selling P&L; always compare against implied straddle width (IV may already price it in).
- **Zero-volume spot index trap:** Computing volume, VWAP, or delivery features on spot index candles (e.g., `NSE_INDEX|Nifty 50` carries zero volume/delivery data) — use futures or synthetic futures instead.
- Accepting optimistic TP-over-SL ordering when both touch inside the same OHLC bar.
- Reporting Sharpe/CAGR without net-of-2026-cost stress, rupee reconciliation check, or out-of-sample split.
- Reporting a strategy without comparing it to buy-and-hold / a benchmark, reporting `N_trials=1` after trying several variants, or changing the hypothesis post-hoc without pre-registering it in `HypothesisRegistry`.
