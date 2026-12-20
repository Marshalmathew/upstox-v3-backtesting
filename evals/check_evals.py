"""Structural validator for evals/evals.json (run: python evals/check_evals.py).

It does not grade a model's behaviour. It checks that the eval file is well-formed and
that facts the evals rely on still exist in the skill, so eval drift is caught early.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
data = json.loads((ROOT / "evals" / "evals.json").read_text(encoding="utf-8"))
skill = (ROOT / "SKILL.md").read_text(encoding="utf-8")
errors: list[str] = []

ids = [e["id"] for e in data["evals"]]
if len(ids) != len(set(ids)):
    errors.append("duplicate eval ids")
for e in data["evals"]:
    for k in ("id", "name", "prompt", "expected_output", "assertions", "tags"):
        if k not in e:
            errors.append(f"eval {e.get('id')} missing {k}")
    if len(e.get("assertions", [])) < 2:
        errors.append(f"eval {e['id']} has fewer than 2 assertions")

# Facts the evals assume are present in the skill itself.
for needle in ("Stage 0", "UPSTOX_ANALYTICS_TOKEN", "to_date", "CostRegime.DATED",
               "survivorship", "6 months", "references/interpreting-results.md",
               "Beginner Mode", "TrialRegistry", "quickstart_trend_filter"):
    if needle.lower() not in skill.lower():
        errors.append(f"SKILL.md no longer mentions {needle!r}; update evals or skill")

for rel in ("references/interpreting-results.md", "scripts/archive_expired_fo.py",
            "templates/nse_equity_momentum.py", "templates/nse_futures_trend.py",
            "templates/nse_options_iron_condor.py",
            "templates/quickstart_trend_filter.py", "references/glossary.md", "references/learning-path.md",
            "references/returns-and-sizing.md", "scripts/trial_registry.py",
            "scripts/option_greeks.py", "scripts/robustness.py", "scripts/verify_real_data.py",
            "scripts/corporate_actions.py"):
    if not (ROOT / rel).exists():
        errors.append(f"missing file referenced by evals: {rel}")

# Verify every file path mentioned in SKILL.md exists on disk.
for m in sorted(set(re.findall(r"(?:references|scripts|templates|tests|evals)/[A-Za-z0-9_./-]+\.(?:py|md|json)", skill))):
    if not (ROOT / m).exists():
        errors.append(f"SKILL.md references missing path: {m}")

# Verify every template enforces benchmark comparison and TrialRegistry logging.
for tpl in sorted((ROOT / "templates").glob("*.py")):
    txt = tpl.read_text(encoding="utf-8")
    if "TrialRegistry" not in txt:
        errors.append(f"{tpl.name} must log variants with TrialRegistry")
    if "benchmark=" not in txt:
        errors.append(f"{tpl.name} must pass benchmark= to export_tearsheet")

te = data.get("trigger_evals", {})
if len(te.get("should_trigger", [])) < 5 or len(te.get("should_not_trigger", [])) < 5:
    errors.append("need >=5 should_trigger and >=5 should_not_trigger queries")

if errors:
    print("\n".join(errors))
    sys.exit(1)
print(f"OK: {len(data['evals'])} evals, {len(te['should_trigger'])}+{len(te['should_not_trigger'])} trigger queries")
