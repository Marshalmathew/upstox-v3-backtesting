"""Append-only trial registry: an honest `N_trials` for the Deflated Sharpe Ratio.

Every parameter set, universe or feature variant you evaluate is a *trial*. The Deflated Sharpe
Ratio only protects you if `n_trials` counts all of them, not just the one you report. This module
logs each evaluated variant to a JSONL file so the count comes from a record, not from memory.

Limits (be honest about them): it only counts trials that were logged through it. Anything you
tried in a notebook or by hand does not exist here. Treat the count as a *floor*.

Typical use::

    reg = TrialRegistry("reports/trial_registry.jsonl")
    n = reg.log_trial("nse_equity_momentum", {"lookback": 60, "top_n": 5}, metrics={"net_sharpe": 0.4})
    meta = TearsheetMetadata(..., n_trials=n, n_trials_source=reg.describe("nse_equity_momentum"))
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_ENV_VAR = "BACKTEST_TRIAL_REGISTRY"
DEFAULT_HYPOTHESIS_ENV_VAR = "BACKTEST_HYPOTHESIS_LEDGER"


def _sanitize(obj: Any) -> Any:
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return [_sanitize(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    return obj


def _canonical(obj: Any) -> str:
    return json.dumps(_sanitize(obj), sort_keys=True, separators=(",", ":"), default=str)


def params_hash(params: dict[str, Any]) -> str:
    """Stable 12-char hash of a parameter dict (key order and numpy types do not matter)."""
    return hashlib.sha256(_canonical(params).encode()).hexdigest()[:12]


@dataclass(frozen=True)
class TrialRecord:
    family: str
    params_hash: str
    params: dict[str, Any]
    metrics: dict[str, float]
    logged_at: str
    tags: tuple[str, ...] = ()


class TrialRegistry:
    """JSONL-backed registry. One line per logged evaluation; re-running identical params is not a new trial."""

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(path or os.environ.get(DEFAULT_ENV_VAR, "backtest_trials.jsonl"))

    # -- writing -----------------------------------------------------------------------------
    def log_trial(
        self,
        family: str,
        params: dict[str, Any],
        *,
        metrics: dict[str, float] | None = None,
        tags: Iterable[str] = (),
    ) -> int:
        """Append one evaluation and return the family's distinct-trial count afterwards."""
        rec = {
            "family": family,
            "params_hash": params_hash(params),
            "params": json.loads(_canonical(params)),
            "metrics": {k: float(v) for k, v in (metrics or {}).items()},
            "logged_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "tags": list(tags),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, sort_keys=True) + "\n"
        if self.path.exists() and self.path.stat().st_size > 0:
            with open(self.path, "rb") as fh:  # a torn previous write must not swallow this record
                fh.seek(-1, os.SEEK_END)
                if fh.read(1) != b"\n":
                    line = "\n" + line
        # Single small O_APPEND write: atomic enough for concurrent sweeps on POSIX.
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
        return self.n_trials(family)

    # -- reading -----------------------------------------------------------------------------
    def records(self, family: str | None = None) -> list[TrialRecord]:
        if not self.path.exists():
            return []
        out: list[TrialRecord] = []
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue  # ignore a torn line rather than losing the whole registry
            if not isinstance(d, dict) or "family" not in d or "params_hash" not in d:
                continue
            if family is None or d.get("family") == family:
                out.append(TrialRecord(d["family"], d["params_hash"], d.get("params", {}),
                                       d.get("metrics", {}), d.get("logged_at", ""), tuple(d.get("tags", ()))))
        return out

    def n_trials(self, family: str) -> int:
        """Distinct parameter sets logged for `family` (minimum 1)."""
        return max(1, len({r.params_hash for r in self.records(family)}))

    def trial_sharpes(self, family: str, key: str = "net_sharpe") -> np.ndarray:
        """Latest logged finite value of `key` per distinct parameter set (for dispersion checks)."""
        latest: dict[str, float] = {}
        for r in self.records(family):
            if key in r.metrics and math.isfinite(r.metrics[key]):
                latest[r.params_hash] = r.metrics[key]
        return np.asarray(list(latest.values()), dtype="float64")

    def best_params(self, family: str, key: str = "net_sharpe") -> dict[str, Any] | None:
        """Parameter set with the highest finite `key` - i.e. the one most exposed to selection bias."""
        best: tuple[float, dict[str, Any]] | None = None
        for r in self.records(family):
            val = r.metrics.get(key)
            if val is not None and math.isfinite(val) and (best is None or val > best[0]):
                best = (val, r.params)
        return best[1] if best else None

    def describe(self, family: str) -> str:
        n = self.n_trials(family)
        return f"{n} distinct trial(s) in registry `{self.path.name}` (floor: unlogged trials are not counted)"


@dataclass(frozen=True)
class HypothesisRecord:
    hypothesis_id: str
    title: str
    statement: str
    rationale: str = ""
    universe: tuple[str, ...] = ()
    timeframe: str = "daily"
    success_criteria: str = "Beat buy-and-hold net of 1.5x 2026 costs; WFE >= 0.5; DSR >= 0.95"
    family: str = ""
    status: str = "registered"
    verdict_summary: str = ""
    registered_at: str = ""
    updated_at: str = ""
    tags: tuple[str, ...] = ()


def _slugify(text: str, max_len: int = 40) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return (slug[:max_len].strip("-")) or "hypothesis"


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(payload, sort_keys=True) + "\n"
    if path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as fh:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                line = "\n" + line
    fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
    try:
        os.write(fd, line.encode("utf-8"))
    finally:
        os.close(fd)


class HypothesisRegistry:
    """Append-only pre-registration ledger for trading hypotheses.

    Designed to be populated during Stage 0 setup *before* data pulls or
    parameter sweeps, and updated with the final verdict at Stage 5.
    """

    VALID_STATUSES = (
        "registered",
        "testing",
        "rejected",
        "inconclusive",
        "promising",
        "paper_candidate",
    )

    def __init__(self, path: str | Path | None = None) -> None:
        self.path = Path(
            path or os.environ.get(DEFAULT_HYPOTHESIS_ENV_VAR, "reports/hypothesis_ledger.jsonl")
        )

    def register(
        self,
        title: str,
        statement: str,
        *,
        hypothesis_id: str | None = None,
        rationale: str = "",
        universe: Iterable[str] = (),
        timeframe: str = "daily",
        success_criteria: str = "Beat buy-and-hold net of 1.5x 2026 costs; WFE >= 0.5; DSR >= 0.95",
        family: str | None = None,
        tags: Iterable[str] = (),
    ) -> HypothesisRecord:
        """Pre-register a hypothesis before running a backtest."""
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        existing = self._latest_by_id()
        if hypothesis_id is None:
            base = f"{datetime.now(timezone.utc).strftime('%Y%m%d')}-{_slugify(title)}"
            hid = base
            idx = 2
            while hid in existing:
                hid = f"{base}-{idx}"
                idx += 1
        else:
            hid = hypothesis_id.strip()
            if not hid:
                raise ValueError("hypothesis_id cannot be empty")
            if hid in existing:
                raise ValueError(f"Hypothesis '{hid}' is already registered; use update_verdict() instead.")

        rec = HypothesisRecord(
            hypothesis_id=hid,
            title=title.strip(),
            statement=statement.strip(),
            rationale=rationale.strip(),
            universe=tuple(str(u) for u in universe),
            timeframe=timeframe.strip(),
            success_criteria=success_criteria.strip(),
            family=(family or _slugify(title)).strip(),
            status="registered",
            verdict_summary="",
            registered_at=now,
            updated_at=now,
            tags=tuple(str(t) for t in tags),
        )
        _append_jsonl(self.path, {"event": "register", **asdict(rec)})
        return rec

    def update_verdict(
        self,
        hypothesis_id: str,
        status: str,
        verdict_summary: str = "",
    ) -> HypothesisRecord:
        """Record the outcome of a registered hypothesis without altering its original statement."""
        if status not in self.VALID_STATUSES:
            raise ValueError(f"Invalid status {status!r}. Expected one of {self.VALID_STATUSES}.")
        current = self.get(hypothesis_id)
        if current is None:
            raise KeyError(f"Hypothesis '{hypothesis_id}' not found in {self.path}.")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        updated = HypothesisRecord(
            hypothesis_id=current.hypothesis_id,
            title=current.title,
            statement=current.statement,
            rationale=current.rationale,
            universe=current.universe,
            timeframe=current.timeframe,
            success_criteria=current.success_criteria,
            family=current.family,
            status=status,
            verdict_summary=verdict_summary.strip(),
            registered_at=current.registered_at,
            updated_at=now,
            tags=current.tags,
        )
        _append_jsonl(
            self.path,
            {
                "event": "verdict",
                "hypothesis_id": hypothesis_id,
                "status": status,
                "verdict_summary": updated.verdict_summary,
                "updated_at": now,
            },
        )
        return updated

    def _latest_by_id(self) -> dict[str, HypothesisRecord]:
        if not self.path.exists():
            return {}
        state: dict[str, HypothesisRecord] = {}
        for raw in self.path.read_text(encoding="utf-8").splitlines():
            raw = raw.strip()
            if not raw:
                continue
            try:
                d = json.loads(raw)
            except json.JSONDecodeError:
                continue
            if not isinstance(d, dict) or "hypothesis_id" not in d:
                continue
            hid = str(d["hypothesis_id"])
            event = d.get("event", "register")
            if event == "register" or hid not in state:
                state[hid] = HypothesisRecord(
                    hypothesis_id=hid,
                    title=str(d.get("title", "")),
                    statement=str(d.get("statement", "")),
                    rationale=str(d.get("rationale", "")),
                    universe=tuple(d.get("universe", ())),
                    timeframe=str(d.get("timeframe", "daily")),
                    success_criteria=str(d.get("success_criteria", "")),
                    family=str(d.get("family", "")),
                    status=str(d.get("status", "registered")),
                    verdict_summary=str(d.get("verdict_summary", "")),
                    registered_at=str(d.get("registered_at", "")),
                    updated_at=str(d.get("updated_at", "")),
                    tags=tuple(d.get("tags", ())),
                )
            elif event == "verdict":
                cur = state[hid]
                state[hid] = HypothesisRecord(
                    hypothesis_id=cur.hypothesis_id,
                    title=cur.title,
                    statement=cur.statement,
                    rationale=cur.rationale,
                    universe=cur.universe,
                    timeframe=cur.timeframe,
                    success_criteria=cur.success_criteria,
                    family=cur.family,
                    status=str(d.get("status", cur.status)),
                    verdict_summary=str(d.get("verdict_summary", cur.verdict_summary)),
                    registered_at=cur.registered_at,
                    updated_at=str(d.get("updated_at", cur.updated_at)),
                    tags=cur.tags,
                )
        return state

    def get(self, hypothesis_id: str) -> HypothesisRecord | None:
        return self._latest_by_id().get(hypothesis_id)

    def list_hypotheses(self, status: str | None = None) -> list[HypothesisRecord]:
        items = list(self._latest_by_id().values())
        if status is not None:
            items = [h for h in items if h.status == status]
        return items

    def to_markdown(self, trial_registry: TrialRegistry | None = None) -> str:
        """Render a concise Markdown table of all registered hypotheses and their outcomes."""
        items = self.list_hypotheses()
        if not items:
            return "_No hypotheses registered yet._\n"
        lines = [
            "| ID | Title | Timeframe | Status | Trials | Pre-Committed Criteria | Verdict |",
            "|---|---|---|---|---:|---|---|",
        ]
        for h in items:
            n_trials = str(trial_registry.n_trials(h.family)) if trial_registry and h.family else "-"
            criteria = h.success_criteria.replace("|", "/")
            verdict = (h.verdict_summary or "-").replace("|", "/")
            title = h.title.replace("|", "/")
            lines.append(
                f"| `{h.hypothesis_id}` | {title} | {h.timeframe} | `{h.status}` | {n_trials} | {criteria} | {verdict} |"
            )
        return "\n".join(lines) + "\n"
