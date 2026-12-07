# Upstox V3 Backtesting

[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![CI](https://github.com/Marshalmathew/upstox-v3-backtesting/actions/workflows/ci.yml/badge.svg)](https://github.com/Marshalmathew/upstox-v3-backtesting/actions/workflows/ci.yml)

Reproducible, locally cached, **zero-lookahead** backtesting toolkit and AI agent skill for **Indian NSE equities, ETFs, continuous futures, and multi-leg options**, powered by the Upstox V3 Historical Candle API and V2 Expired Instruments API.

---

## Key Capabilities

- **Zero-Lookahead Causality Audits:** Prefix-truncation tests, signal-to-fill alignment checks, and corporate-action jump detection (`scripts/audit_causality.py`).
- **NSE 2026 Statutory Cost & Slippage Models:** Post-April 2026 Cash/Futures/Options statutory charges, `0.15%` STT, DP charges, option exercise settlement, and pluggable slippage models (`scripts/nse_costs_and_rolls.py`).
- **Event-Driven & Screening Engines:** Contract-keyed daily and intraday `ClockGatedDataHandler`, declarative `Trigger`/`Action`/`Strategy`, protective SL/TP orders, and exact rupee cash reconciliation (`scripts/backtest_engine.py`, `scripts/corporate_actions.py`).
- **Statistical Validation & Hypothesis Tracking:** Pre-registered `HypothesisRegistry` with kill criteria, Rank IC & IC decay, purged k-fold & walk-forward efficiency, `0x/1x/1.5x/2x` cost-stress matrix, Deflated Sharpe Ratio (DSR) with append-only `TrialRegistry`, CSCV Probability of Backtest Overfitting, and White's Reality Check (`scripts/trial_registry.py`, `scripts/validation_suite.py`, `scripts/robustness.py`).
- **Options & Volatility Smiles:** Black-76 pricing/Greeks and Gatheral Quasi-Explicit SVI smile calibration with Durrleman non-arbitrage checks (`scripts/option_greeks.py`).
- **Agent-Ready Tearsheets:** Markdown and standalone SVG HTML tearsheets with benchmark panels and plain-English summaries (`scripts/tearsheet.py`).

---

## Installation

### 1. As an AI Agent Skill (Claude Code, Antigravity, Codex, etc.)

This repository follows the open `SKILL.md` agent-skill format. Clone it into your agent's skills directory:

```bash
# Claude Code (global)
git clone https://github.com/Marshalmathew/upstox-v3-backtesting.git ~/.claude/skills/upstox-v3-backtesting

# Antigravity / universal .agents (global)
git clone https://github.com/Marshalmathew/upstox-v3-backtesting.git ~/.gemini/config/skills/upstox-v3-backtesting

# Project-local (Claude Code or Antigravity)
git clone https://github.com/Marshalmathew/upstox-v3-backtesting.git .claude/skills/upstox-v3-backtesting
# or: git clone https://github.com/Marshalmathew/upstox-v3-backtesting.git .agents/skills/upstox-v3-backtesting
```

### 2. Python Toolkit Setup

From inside your cloned `upstox-v3-backtesting` directory:

```bash
pip install -e ".[dev]"
```

---

## Quickstart (Offline)

Run the synthetic-data demo and full offline test suite without needing an Upstox token:

```bash
# 1. Run offline synthetic demo (verifies pipeline & rupee reconciliation)
python templates/quickstart_trend_filter.py --demo --output-dir reports/quickstart

# 2. Run the full offline test suite & linter
pytest -q
ruff check .

# 3. Run skill evaluation checks
python evals/check_evals.py
```

---

## Live Market Data Setup

1. Copy `.env.example` to `.env` in your research workspace:
   ```bash
   cp .env.example .env
   ```
2. Add your `UPSTOX_ANALYTICS_TOKEN` (preferred for read-only historical candle pulls) or `UPSTOX_ACCESS_TOKEN`.
3. Follow [`SKILL.md`](SKILL.md) for the full agent workflow and [`references/real-data-runbook.md`](references/real-data-runbook.md) for live data verification.

> **Note:** Upstox's V2 expired F&O API retains roughly **6 months** of rolling history. Use [`scripts/archive_expired_fo.py`](scripts/archive_expired_fo.py) to archive expiring contracts locally if you want multi-year options backtests over time.

---

## Repository Structure

```text
upstox-v3-backtesting/
├── SKILL.md                  # Agent skill instructions & workflow gates
├── pyproject.toml            # Package metadata & dependencies
├── .env.example              # Environment variable template for Upstox auth
├── scripts/                  # Core engines, fetchers, audits, cost & risk modules
├── templates/                # Runnable --demo & live strategy cookbooks
├── references/               # API, NSE cost, options, validation & beginner guides
├── tests/                    # Offline pytest suite (132 tests)
├── evals/                    # Skill triggering & behavior evaluation suite
└── .github/workflows/ci.yml  # Automated lint, test & eval CI workflow
```

---

## Disclaimer

This software is provided for **quantitative research and educational purposes only**. It does not constitute investment advice. Backtest results on historical or synthetic data do not guarantee future performance.
