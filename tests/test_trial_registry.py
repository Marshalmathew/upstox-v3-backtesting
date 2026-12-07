"""Trial registry: honest N_trials accounting."""

from __future__ import annotations

import numpy as np
import pytest
from trial_registry import HypothesisRegistry, TrialRegistry, params_hash


def test_distinct_params_count_and_reruns_do_not_inflate(tmp_path):
    reg = TrialRegistry(tmp_path / "t.jsonl")
    assert reg.n_trials("fam") == 1  # floor of one
    assert reg.log_trial("fam", {"a": 1, "b": 2}) == 1
    assert reg.log_trial("fam", {"b": 2, "a": 1}) == 1          # key order irrelevant, rerun
    assert reg.log_trial("fam", {"a": 2, "b": 2}) == 2
    assert reg.log_trial("fam", {"a": np.int64(3), "b": 2}) == 3  # numpy scalars hash like python ints
    assert reg.log_trial("other", {"a": 1, "b": 2}) == 1         # families are independent
    assert params_hash({"a": 3, "b": 2}) == params_hash({"a": np.int64(3), "b": 2})


def test_sweep_of_40_variants_is_counted_as_40(tmp_path):
    reg = TrialRegistry(tmp_path / "sweep.jsonl")
    n = 0
    for lookback in range(10, 50):
        n = reg.log_trial("sweep", {"lookback": lookback}, metrics={"net_sharpe": lookback / 100})
    assert n == 40
    assert reg.trial_sharpes("sweep").size == 40
    assert reg.best_params("sweep") == {"lookback": 49}


def test_torn_line_is_ignored_not_fatal(tmp_path):
    p = tmp_path / "torn.jsonl"
    reg = TrialRegistry(p)
    reg.log_trial("f", {"x": 1})
    with open(p, "a") as fh:
        fh.write('{"family": "f", "params_hash": "abc"')  # truncated write
    assert reg.n_trials("f") == 1
    assert reg.log_trial("f", {"x": 2}) == 2


def test_env_var_default_path(tmp_path, monkeypatch):
    monkeypatch.setenv("BACKTEST_TRIAL_REGISTRY", str(tmp_path / "env.jsonl"))
    reg = TrialRegistry()
    reg.log_trial("f", {"x": 1})
    assert (tmp_path / "env.jsonl").exists()
    assert "1 distinct trial" in reg.describe("f")


def test_nested_numpy_hash_nan_metrics_and_malformed_lines(tmp_path):
    assert params_hash({"nested": [np.int64(5), {"x": np.float64(1.5)}]}) == params_hash(
        {"nested": [5, {"x": 1.5}]}
    )

    p = tmp_path / "edge.jsonl"
    reg = TrialRegistry(p)
    reg.log_trial("f", {"id": 1}, metrics={"net_sharpe": float("nan")})
    reg.log_trial("f", {"id": 2}, metrics={"net_sharpe": 1.25})
    with open(p, "a", encoding="utf-8") as fh:
        fh.write('{"incomplete": true}\n')

    assert reg.best_params("f") == {"id": 2}
    assert reg.trial_sharpes("f").tolist() == [1.25]
    assert reg.n_trials("f") == 2


def test_hypothesis_registry_lifecycle_and_markdown(tmp_path):
    hreg = HypothesisRegistry(tmp_path / "hypotheses.jsonl")
    treg = TrialRegistry(tmp_path / "trials.jsonl")

    rec = hreg.register(
        title="Gold Drop Equity Spillover",
        statement="When MCX Gold closes down >1.5%, NIFTYBEES has negative T+1 return.",
        rationale="Risk-off liquidity spillover across domestic assets.",
        universe=("GOLDBEES", "NIFTYBEES"),
        timeframe="daily",
        success_criteria="Net Sharpe >= 0.8 after 1.5x 2026 costs",
        family="gold-equity-spillover",
        tags=("cross-asset",),
    )
    assert rec.status == "registered"
    assert rec.family == "gold-equity-spillover"

    # Duplicate explicit ID is rejected
    with pytest.raises(ValueError, match="already registered"):
        hreg.register("Dup", "Stmt", hypothesis_id=rec.hypothesis_id)

    # Log 3 parameter trials under the linked family
    for thr in (0.01, 0.015, 0.02):
        treg.log_trial("gold-equity-spillover", {"drop_thr": thr}, metrics={"net_sharpe": 0.2})

    updated = hreg.update_verdict(
        rec.hypothesis_id,
        status="rejected",
        verdict_summary="Net Sharpe 0.18; fails 1.5x cost stress.",
    )
    assert updated.status == "rejected"
    assert updated.statement == rec.statement  # original pre-registered statement preserved
    assert len(hreg.list_hypotheses(status="rejected")) == 1
    assert len(hreg.list_hypotheses(status="promising")) == 0

    md = hreg.to_markdown(trial_registry=treg)
    assert rec.hypothesis_id in md
    assert "| 3 |" in md
    assert "`rejected`" in md
