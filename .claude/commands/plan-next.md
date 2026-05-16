---
description: Plan the next ≤7 sub-tasks for the current phase by invoking the plan-phase skill, anchored to the frozen blueprint.
argument-hint: "[focus_area]"
allowed-tools: Read, Glob, Grep, Write(intfiles/**), Edit(intfiles/**)
---

Invoke the `plan-phase` skill to synthesize a concrete sub-task list for the current phase from the blueprint.

Procedure:
1. Read `CLAUDE.local.md` → `current_phase`.
2. Invoke the `plan-phase` skill.
3. If the user passed a focus area as argument (e.g. `/plan-next DFT lens` or `/plan-next conformal calibration`), forward it to the skill as the focus argument; the skill will narrow the deliverable to that area but still cite the relevant blueprint sections.
4. After the skill writes `intfiles/phase_{N}_plan.md` (or `phase_{N}_plan_{focus}.md`), print the checklist to chat with 1–2 sentence rationale per sub-task.
5. End by asking the user: "Confirm this ordering, or specify a re-ordering?". Do not write any source code until the user confirms.

Arguments: $ARGUMENTS
