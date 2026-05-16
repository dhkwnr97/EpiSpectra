---
description: Run the full lint+types+tests+smoke[+sanity] verification gate for the current phase, log the outcome, and surface failures.
argument-hint: "[--with-sanity]"
allowed-tools: Read, Glob, Grep, Edit(manifests/**), Write(manifests/**), Bash(uv run:*)
---

Invoke the `verify-pipeline` skill to run the verification gate for the current phase.

Procedure:
1. Read `CLAUDE.local.md` to identify `current_phase`.
2. Read the last row of `manifests/run_log.md` to see the previous state.
3. Invoke the `verify-pipeline` skill. If the user passed `--with-sanity` and prediction parquets exist in `epispectra_data/processed/predictions/`, include the sanity-check step.
4. Append the result row to `intfiles/phase_tracking.md` (a table with columns: `timestamp | phase | lint | format | types | tests | smoke | sanity | notes`).
5. On PASS: print the summary block and suggest the next action — either advance to the next phase (`/plan-next`) or commit the verified state.
6. On FAIL: print the failing step, the first 30 lines of relevant output, and the discipline rule from `CLAUDE.md` ("after two consecutive failures, /clear and resume from Working Brief"). Do not propose a fix; let the user direct.

Arguments: $ARGUMENTS
