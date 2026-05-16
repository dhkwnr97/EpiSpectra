#!/usr/bin/env bash
# .claude/hooks/post-edit-format.sh
# PostToolUse hook on Write|Edit|MultiEdit. Auto-formats Python files using ruff.
# Non-blocking by design: a formatter failure should never block an edit.
#
# last_reviewed: 2026-05-16  ·  owner: @user
# Update when: ruff config changes, or a new file type needs formatting on edit.

set -uo pipefail

INPUT="$(cat)"
FILE="$(echo "$INPUT" | jq -r '.tool_input.file_path // .tool_input.path // ""')"

# No path → nothing to do.
if [[ -z "$FILE" ]]; then
  exit 0
fi

# Format only Python source files.
case "$FILE" in
  *.py)
    # ruff format is fast (~ms); run synchronously. Suppress all output; this hook is non-blocking.
    uv run ruff format "$FILE" >/dev/null 2>&1 || true
    uv run ruff check --fix --quiet "$FILE" >/dev/null 2>&1 || true
    ;;
  *)
    # Other file types: no auto-format. (Markdown / JSON / YAML are formatted on demand, not on every edit.)
    ;;
esac

exit 0
