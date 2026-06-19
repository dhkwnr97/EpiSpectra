# EpiSpectra `.claude/` — Install Cheatsheet

Drop these files into `F:\Claude_cw\EpiSpectra\` (preserving the tree under `.claude/`) and run the commands below in order. Estimated time end-to-end: ~10 minutes.

## 0. Prerequisites

- **Claude Code** ≥ 2.x (the version that supports `.claude/skills/` and per-folder `agents/`).
- **`uv`** installed (`curl -LsSf https://astral.sh/uv.sh | sh` on Mac/Linux; `winget install astral-sh.uv` on Windows).
- **Node.js** ≥ 18 (only for installing MCP servers via `claude mcp add` / `npx`).
- **R 4.4** with `susieR ≥ 0.12.35` installed in advance (the L1a SuSiE-RSS bridge will not work without this; install via R: `install.packages("susieR")`). v0.3.1 calls the R bridge via a JSON-IPC subprocess, so `reticulate` is no longer required.

## 1. Copy the folder into your project root

```bash
# from the directory containing the downloaded EpiSpectra/ folder:
cp -r EpiSpectra/* F:/Claude_cw/EpiSpectra/   # macOS/Linux/WSL syntax
# Windows PowerShell equivalent:
# Copy-Item -Recurse -Force .\EpiSpectra\* F:\Claude_cw\EpiSpectra\
```

Verify the tree:

```
F:\Claude_cw\EpiSpectra\
├── CLAUDE.md
├── CLAUDE.local.md
├── INSTALL.md
├── .gitignore
├── .claude\
│   ├── settings.json
│   ├── settings.local.json
│   ├── rules\        (4 files)
│   ├── skills\       (6 SKILL.md + 3 references)
│   ├── agents\       (3 files)
│   ├── hooks\        (2 .sh files)
│   └── commands\     (3 .md files)
└── intfiles\         (3 files; scratchpad)
```

## 2. Make the hooks executable

```bash
# macOS / Linux / WSL
chmod +x F:/Claude_cw/EpiSpectra/.claude/hooks/*.sh
```

On native Windows (no WSL), Claude Code on Windows will execute `.sh` hooks via Git Bash if installed. If you do not have Git Bash, convert the two hooks to `.ps1` (the logic is straightforward; ask in chat).

## 3. Initialize the Python project (one-time)

```bash
cd F:/Claude_cw/EpiSpectra
uv init --name epispectra --python ">=3.11"
uv add polars duckdb zarr lightgbm "flaml[automl]" "mapie>=1.0,<1.4" shap \
       "torch>=2.4" "torch-geometric>=2.6" pydantic-ai fastmcp "fastapi>=0.110" \
       "pydantic>=2.7" scipy numpy
uv add --dev pytest pytest-cov ruff pyright hypothesis
# R bridge (Python side):
uv add rpy2  # OR rely on reticulate from R; see docs/v2_03 §6
```

This produces `pyproject.toml` + `uv.lock`. **Do not** modify `uv.lock` by hand.

## 4. Install MCP servers

The `.claude/settings.json` whitelists three MCP server families (`Context7`, `sequential-thinking`, `filesystem`). Install them all:

```bash
# Context7 — library docs (mandatory; see CLAUDE.md)
claude mcp add context7 -- npx -y @upstash/context7-mcp

# sequential-thinking — structured planning aid
claude mcp add sequential-thinking -- npx -y @modelcontextprotocol/server-sequential-thinking

# filesystem — scoped to the project root
claude mcp add filesystem -- npx -y @modelcontextprotocol/server-filesystem F:/Claude_cw/EpiSpectra
```

Optional (recommended for the literature side of M1–M2):

```bash
# PubMed MCP — biomedical literature search (see docs/v2_03 §8.5)
# Verify on https://registry.modelcontextprotocol.io before adding; the exact server name may vary.

# bioRxiv MCP — preprint search
# Same: verify on the registry.

# AI Research Assistant (Semantic Scholar) — citation graph / related papers
# Same: verify on the registry.
```

After installation, confirm they appear:

```bash
claude mcp list
```

## 5. First-run sanity check

Open Claude Code in the project root:

```bash
cd F:/Claude_cw/EpiSpectra
claude
```

Then in the chat:

1. `/status` — should show phase = M1, empty plan, clean git status.
2. `/help` — confirm the three slash commands are listed (`/verify-phase`, `/status`, `/plan-next`) and the six skills appear in the Skills section.
3. `/plan-next` — Claude should read `docs/v2_07 §4` and propose a ≤7-task checklist for M1. Confirm or re-order.
4. `/verify-phase` — should pass on the empty project (lint = OK, types = OK, tests = "no tests collected" treated as OK).

If any of the four steps misbehaves, do not paper over it — investigate. The most common cause is a missed `chmod +x` on the hooks.

## 6. Plain `git` setup (suggested)

```bash
git init
git add CLAUDE.md INSTALL.md .gitignore .claude/ docs/ pyproject.toml uv.lock
git commit -m "scaffold: EpiSpectra .claude/ anatomy + uv project init"
```

Note: `CLAUDE.local.md`, `.claude/settings.local.json`, `intfiles/**`, `manifests/**` are gitignored by the included `.gitignore`. They are intentionally per-machine or per-session.

## 7. Day-to-day loop

```
/status                  # see where you are
/plan-next               # plan or re-plan the current phase
<write code with Claude> # auto-formatted on every edit via post-edit-format.sh
/verify-phase            # run lint+types+tests+smoke; pass before commit
<commit>                 # git add + commit; CLAUDE.local.md stays local
```

## 8. When something goes wrong

- **Verify fails twice on the same root cause:** STOP, `/clear`, resume from the Working Brief (per `CLAUDE.md` "Development discipline").
- **A sub-agent gave a bad finding:** the sub-agents are read-only and conservative. If you disagree, document the disagreement in `intfiles/last_session.md` and proceed.
- **A hook blocks a legitimate command:** `.claude/hooks/pre-bash-firewall.sh` is intentionally conservative. Edit the hook (it is your code) rather than passing `--dangerously-skip-permissions` — that flag is forbidden in this project.
- **MCP server is missing or stale:** `claude mcp list` to see; `claude mcp remove <name>` then re-add.

## 9. Updating the anatomy

This `.claude/` folder is itself a living document. When a new failure mode surfaces:

1. Add a Gotcha row to the relevant `SKILL.md` `## Gotchas` section.
2. If the failure crosses skills, add a sentence to the relevant `.claude/rules/*.md`.
3. If the failure is statistical, also add a corresponding check to `.claude/skills/sanity-check-suite/SKILL.md`.
4. Bump `last_reviewed:` in the header of any file you touched.
