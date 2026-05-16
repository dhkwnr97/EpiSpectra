---
description: Show the current EpiSpectra project state in one screen — phase, last verify outcome, failures, outstanding tasks, git status.
argument-hint: ""
allowed-tools: Read, Glob, Grep, Bash(git status), Bash(git log:*), Bash(wc:*), Bash(tail:*)
---

Print a single status block summarizing the current state of the project. Do not modify anything.

Procedure:
1. Read `CLAUDE.local.md` → `current_phase`, `phase_target_end`, `blueprint_frozen_at`.
2. Tail the last 3 rows of `manifests/run_log.md`.
3. Count rows in `manifests/failed_runs.md` (a non-zero count is a warning, not a blocker).
4. Read the latest `intfiles/phase_{N}_plan.md` (if present) and list the unchecked sub-tasks (`☐`).
5. `git status --porcelain` and `git log -n 1 --oneline` for the working-tree snapshot.
6. List the available skills (folder names under `.claude/skills/`) and sub-agents (folder names under `.claude/agents/`).

Output format:

```
=== EpiSpectra status ===
phase:               M{N} — <name>   (target end: YYYY-MM-DD)
blueprint frozen at: YYYY-MM-DD
last verify:         PASS | FAIL @ YYYY-MM-DD HH:MM (git_sha)
failed runs total:   N
outstanding tasks (phase {N}):
  ☐ ...
  ☐ ...
git status:          clean | dirty (M files)
last commit:         <hash> <subject>
skills available:    plan-phase, compute-spectral-features, run-fsusie-bridge, sanity-check-suite, ablation-runner, verify-pipeline
agents available:    stat-reviewer, code-reviewer, reproducibility-auditor
=========================
```

Arguments: $ARGUMENTS
