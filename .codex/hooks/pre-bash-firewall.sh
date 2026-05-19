#!/usr/bin/env bash
# .claude/hooks/pre-bash-firewall.sh
# PreToolUse hook on Bash. Blocks dangerous or policy-violating commands.
# Exits 2 to block (only exit 2 blocks in Claude Code); exit 0 to allow.
#
# last_reviewed: 2026-05-16  ·  owner: @user
# Update when: a new destructive command pattern is discovered, or pyproject.toml conventions change.

set -euo pipefail

INPUT="$(cat)"
COMMAND="$(echo "$INPUT" | jq -r '.tool_input.command // ""')"

block() {
  echo "[pre-bash-firewall] BLOCKED: $1" >&2
  echo "[pre-bash-firewall] Command was: $COMMAND" >&2
  exit 2
}

# 1. Destructive filesystem operations
if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])rm[[:space:]]+(-[a-zA-Z]*r[a-zA-Z]*f|-[a-zA-Z]*f[a-zA-Z]*r|-rf|-fr)'; then
  block "rm -rf / rm -fr is forbidden. Move files to a trash dir or delete one path at a time."
fi

if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])rm[[:space:]]+(-[a-zA-Z]*r[a-zA-Z]*)'; then
  block "recursive rm is forbidden. Specify exact files."
fi

# 2. Privilege escalation
if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])sudo([[:space:]]|$)'; then
  block "sudo is forbidden. Project does not require root."
fi

# 3. Overly permissive chmod
if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])chmod[[:space:]]+(-R[[:space:]]+)?777'; then
  block "chmod 777 is forbidden. Use 644 or 755 explicitly."
fi

# 4. Wrong package manager — pip / conda / mamba are not the project standard
if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])(pip|pip3)[[:space:]]+(install|uninstall|update|upgrade)'; then
  block "Use 'uv add' / 'uv remove' / 'uv sync'. Never raw pip in this project."
fi

if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])(conda|mamba)[[:space:]]+(install|uninstall|remove|update|upgrade|create)'; then
  block "Use uv. Conda/Mamba break the uv.lock contract."
fi

# 5. Force pushes and destructive git
if echo "$COMMAND" | grep -qE 'git[[:space:]]+push[[:space:]]+(.+[[:space:]])?(--force|-f)([[:space:]]|$)'; then
  block "git push --force is forbidden. Use --force-with-lease only after manual confirmation."
fi

if echo "$COMMAND" | grep -qE 'git[[:space:]]+(reset[[:space:]]+--hard|clean[[:space:]]+-fd)'; then
  block "Destructive git reset/clean is forbidden. Use git stash + git restore."
fi

# 6. Writes into raw / processed / artifacts / docs (defense-in-depth; permissions.deny is the primary gate)
if echo "$COMMAND" | grep -qE '(>|>>|tee)[[:space:]]+(epispectra_data/raw/|epispectra_data/processed/|epispectra_data/artifacts/|docs/)'; then
  block "Redirecting output into raw/, processed/, artifacts/, or docs/ via shell is forbidden. Use the project I/O layer."
fi

# 7. Untrusted network fetches (defense-in-depth)
if echo "$COMMAND" | grep -qE '(^|[[:space:];&|])(curl|wget)[[:space:]]'; then
  block "curl/wget are gated. Use the project's I/O layer or ask the user to download manually."
fi

# 8. Reading controlled-access data path (T3 ROSMAP)
if echo "$COMMAND" | grep -qE 'epispectra_data/raw/methylation/rosmap/'; then
  block "ROSMAP data is T3 controlled-access. Not readable from automated commands."
fi

# Allowed.
exit 0
