# Skill evals

`evals.json` holds two kinds of checks for this skill:

1. **Behaviour evals** (`evals`): a prompt, the expected outcome, and assertions a grader (human
   or model) can mark pass/fail from the transcript. Run each prompt in a fresh session with the
   skill installed, then grade every assertion. Tags group them: `stage0`, `survivorship`,
   `options`, `causality`, `futures`, `costs`, `api`, `security`, `honesty`, `limits`, `report`.
2. **Trigger evals** (`trigger_evals`): queries that should and should not load this skill. Use
   them to tune the `description` in `SKILL.md`.

`python evals/check_evals.py` validates structure and that the skill still states the facts the
evals depend on. It does not grade model behaviour. Re-run the behaviour evals after any change
to `SKILL.md`, the references or the cost schedules, and keep a record of the pass rate over time.

Note: evals 7 and 14 encode the dated STT history in `scripts/nse_costs_and_rolls.py`. The
2026 figures are as encoded in the skill and have not been checked against NSE/SEBI circulars here.
