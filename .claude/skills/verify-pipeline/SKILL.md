---
name: verify-pipeline
description: |
  Use before committing, before claiming a phase complete, before reporting results, and when the user invokes /verify-phase or says "run the verification". Executes lint → types → tests → smoke → optional sanity, sequentially, halting on first failure. Returns a single PASS/FAIL summary and appends to manifests/run_log.md.
  Not for: running ablations (use ablation-runner), debugging a single test, or generating coverage reports for external review.
version: 0.1.0
allowed-tools: Read, Glob, Grep, Edit(manifests/**), Write(manifests/**), Bash(uv run:*), Bash(uv run ruff:*), Bash(uv run pyright:*), Bash(uv run pytest:*), Bash(uv run python:*), Bash(git status), Bash(git log:*)
---

# Verify Pipeline

## When to Use

- Before every commit (the user should add this to a pre-commit hook for themselves later).
- Before claiming a phase complete.
- Before reporting any result.
- When the user invokes `/verify-phase` or says "run the verification".

## Procedure

Run **sequentially**, halt on first failure. Each step is gated; do not run step N+1 if step N failed.

| Step | Command | Pass criterion | Failure mode |
|---|---|---|---|
| 1. Lint | `uv run ruff check src/ tests/` | exit 0 | report file:line of first violation; suggest `uv run ruff check --fix` |
| 2. Format check | `uv run ruff format --check src/ tests/` | exit 0 | report which files would be reformatted; suggest `uv run ruff format` |
| 3. Type check | `uv run pyright src/` | exit 0 | report file:line and error code |
| 4. Unit tests | `uv run pytest -q tests/ --cov=src --cov-fail-under=70` | exit 0 and coverage ≥ 70% | report first failing test name and tail of traceback |
| 5. Smoke test | `uv run python -m epispectra.smoke` | exit 0 within 60 s | report stage that hung or errored; never let it run past 60 s |
| 6. Sanity (optional, if predictions exist) | invoke `sanity-check-suite` skill | exit 0 | report failing check ID (P1..P5) |

## Reporting format

After all steps complete (or first failure), print:

```
=== verify-pipeline summary ===
phase:          M{N}  (from CLAUDE.local.md)
git_sha:        <short SHA>
timestamp:      2026-MM-DD HH:MM
lint:           PASS | FAIL (n violations)
format:         PASS | FAIL
types:          PASS | FAIL (n errors)
tests:          PASS | FAIL (a passed / b failed, cov X%)
smoke:          PASS | FAIL (elapsed Ys)
sanity:         PASS | FAIL (Pk) | SKIPPED (no predictions)
overall:        PASS | FAIL
================================
```

## Inputs

- Implicit: current working tree.
- `--phase` (optional): override the phase recorded in the log; default = `current_phase` from `CLAUDE.local.md`.

## Outputs

- One row appended to `manifests/run_log.md` on PASS:
  ```
  | 2026-MM-DD HH:MM | <git_sha> | verify_pass | M{N} | lint+types+tests+smoke[+sanity] |
  ```
- One row to `manifests/failed_runs.md` on FAIL, with the failing step name.
- Exit code: 0 = all pass; 1..6 = first failing step number (matches step numbering above).

## Discipline after failure

- **First failure on a clean tree:** investigate, fix, re-run.
- **Second consecutive failure with the same root cause:** STOP. Revert to the last commit, `/clear`, resume from the Working Brief. Do not pile a third fix.
- All failures, including transient ones, are logged. Do not delete `manifests/failed_runs.md` rows.

## Gotchas

- (empty — populate from failures)

## See Also

- `.claude/commands/verify-phase.md` — slash command wrapping this skill
- `.claude/skills/sanity-check-suite/SKILL.md` — step 6
- `docs/v2_07_reproducibility_and_execution.md §5` — verification policy
- `CLAUDE.md` "Development discipline" — `/clear` rule, fix-fail-propose-new-fix prohibition
