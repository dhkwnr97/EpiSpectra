---
name: plan-phase
description: |
  Use when entering a new phase (M1–M6), when the user asks "plan the next sub-task", or when invoking the /plan-next slash command. Use proactively after /verify-phase passes, to identify the next milestone. Synthesizes the relevant blueprint sections into a concrete ≤7-task checklist saved to intfiles/.
  Not for: writing code, running ablations, answering library API questions, or producing manuscript prose.
version: 0.1.0
allowed-tools: Read, Glob, Grep, Write(intfiles/**), Edit(intfiles/**)
---

# Plan Phase

## When to Use

- Start of any phase M1–M6.
- User asks "plan the next sub-task" or runs `/plan-next`.
- Proactively after `/verify-phase` passes — propose the next milestone before the user has to ask.

## Procedure

1. Read `CLAUDE.local.md` → identify `current_phase` and `phase_target_end`.
2. Read `docs/v2_07_reproducibility_and_execution.md §4` for the phase deliverable.
3. Read the layer specs in `docs/v2_05_system_architecture.md §2` for any of L1–L6 active in this phase.
4. Read the relevant pitfalls in `docs/v2_04_statistical_protocols.md §1` the phase will exercise.
5. Read `docs/v2_06_validation_plan.md` if this phase produces a result-reporting step.
6. Produce a checklist of **at most 7** sub-tasks, each one:
   - testable (clear pass/fail)
   - traceable to a blueprint section (cite `docs/vN_MM_*.md §X.Y`)
   - estimated in hours or days
   - assigned a priority tag: `[blocker]` / `[important]` / `[nice-to-have]`
7. Save to `intfiles/phase_{N}_plan.md` with frontmatter:
   ```yaml
   ---
   phase: M{N}
   last_updated: 2026-MM-DD
   target_end: <from CLAUDE.local.md>
   ---
   ```
8. Print the checklist to the chat with 1–2 sentence rationale per sub-task.
9. Ask the user to **confirm the ordering** before any code is written.

## Inputs

- Implicit: `current_phase` from `CLAUDE.local.md`.
- Optional: user-supplied focus area ("focus on the DFT lens", "skip the shell layer this phase").

## Outputs

- File: `intfiles/phase_{N}_plan.md` (overwrite-safe; previous version moved to `phase_{N}_plan_archived_{date}.md`).
- Chat summary: the same checklist with rationale.

## Gotchas

- (empty — populate from failures)

## See Also

- `docs/v2_07 §4` — six-month timeline with per-phase deliverable
- `docs/v2_05 §2` — per-layer specifications
- `intfiles/phase_tracking.md` — long-running progress log appended by `/verify-phase`
