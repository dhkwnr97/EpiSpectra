# CLAUDE.md — EpiSpectra

<!-- last_reviewed: 2026-05-16 · owner: @user · update_when: phase transitions (M1→…→M6), stack changes, blueprint v3→v4, recurring agent mistakes -->

## Project
EpiSpectra is a CPU-deployable bioinformatics tool for non-coding variant interpretation. It composes three classical spectral lenses — **wavelet** (fSuSiE), **Fourier** (DFT, 8 features), **graph-Laplacian** (heat kernel) — over AlphaGenome predictions, wraps the result with **Mondrian split conformal prediction**, and exposes the pipeline as a **FastMCP** server with a **PydanticAI** typed-output shell.

Authoritative blueprint lives in `docs/v2_*.md` (frozen, read-only). Read the relevant blueprint section before any non-trivial decision; never re-derive a symbol or formula already defined in `docs/v2_02_mathematical_notation.md`.

Current phase (M1–M6): see `CLAUDE.local.md` → `current_phase`.

## Stack
- **Python ≥3.11**, managed **exclusively via `uv`**. No plain `pip`, no `conda`.
- **R 4.4 + susieR ≥0.12.35**, called from Python via `reticulate` — used only for fSuSiE.
- Storage: Polars ≥1.0 (tabular ops), DuckDB ≥1.0 (SQL over parquet), Zarr ≥2.18 (AlphaGenome tensor cache).
- ML: lightgbm 4.5.x, flaml[automl] ≥2.3, mapie 1.0.x or 1.3.x (note API change vs 0.x), shap ≥0.46.
- Graph: pytorch ≥2.4, torch-geometric ≥2.6 (Chebyshev heat kernel).
- Shell: pydantic-ai ≥0.0.14, fastmcp ≥0.4, fastapi ≥0.110, pydantic ≥2.7.
- Hardware: dev on RTX 2070S 8GB; AlphaGenome pre-compute on Colab Pro A100; FLAML on lab server (88 CPU).

## Build, Test, Lint, Run
- Env setup:    `uv sync` (uses `pyproject.toml` + `uv.lock`)
- Add package:  `uv add <pkg>` — **never** `pip install`
- Tests:        `uv run pytest -q`
- Lint+format:  `uv run ruff check --fix && uv run ruff format`
- Type check:   `uv run pyright src/`
- Full verify:  invoke the `verify-pipeline` skill (slash command `/verify-phase`)

## Library docs — always use Context7 MCP
When writing or modifying code that calls Polars, LightGBM, FLAML, MAPIE, PyTorch Geometric, FastMCP, PydanticAI, FastAPI, Zarr, DuckDB, torch-geometric, or scipy.fft: first invoke `mcp__Context7__resolve-library-id`, then `mcp__Context7__query-docs` for the specific function. Training-data knowledge of these libraries is unreliable; APIs drift on monthly cadences.

## Absolute prohibitions
- Never use `pip install`, `pip3 install`, `conda install`, or `mamba install`. Always `uv add` / `uv sync`. Reason: breaks `uv.lock` reproducibility.
- Never edit anything under `docs/`. That is the frozen v3 blueprint.
- Never edit anything under `epispectra_data/raw/`. Raw data is immutable after download.
- Never read `.env*`, `secrets/**`, or `epispectra_data/raw/methylation/rosmap/**` (T3 controlled).
- Never redefine the symbols listed in `docs/v2_02_mathematical_notation.md`. Reference them.
- Never use plain `KFold` or random shuffling for CV. Always `GroupKFold` over `locus_id` (`docs/v2_04 §3.1`).
- Never train on chr8 or chr22; those are reserved for the final holdout (`docs/v2_04 §3.2`).
- Never apply `sigmoid` to AlphaGenome outputs; they are modality-specific log-fold-changes, not probabilities (`docs/v2_04 §1 P5`).
- Never report a number that has not passed the P1–P5 sanity suite (`docs/v2_04 §5`).
- Never recommend `--dangerously-skip-permissions`; the project's `permissions` block is the contract.

## Architecture decisions worth knowing
- Six scientific-core layers L1–L6 (`docs/v2_05_system_architecture.md`); do not merge, skip, or reorder.
- The three spectral lenses are *unified*, not modular alternatives. All three must contribute to the final feature vector unless ablating.
- The LLM is **not** in the inference loop. PydanticAI orchestrates and explains; predictions come from L5 (LightGBM) + L6 (MAPIE).
- AlphaGenome inference is pre-computed once per `(variant_id, tissue, model_version)` and cached as Zarr (`docs/v2_03 §11.3`).
- `L_SuSiE` (number of single-effect components, default 10) is distinct from `L` (graph Laplacian). Both written explicitly throughout.
- α is overloaded: MAPIE miscoverage (0.10) vs fSuSiE credible-set coverage (0.95). Always qualify.

## Common confusions
- "AlphaGenome score" is meaningless without a modality name. Always say e.g. "AlphaGenome RNA-seq logFC in cortex".
- `p` (tissue index) vs `p_k` (normalized power-spectrum probability). Different objects; do not collapse.
- `F_1`…`F_8` are the eight DFT features (`docs/v2_02 §4`), not single-letter variable names — keep the subscript.
- `S` = Dirichlet energy `xᵀLx`, not signal entropy. Spectral entropy is `F_3`.

## Development discipline
- **Fix-fail-propose-new-fix is forbidden.** If a fix fails, revert to the last known-good state, investigate, then propose. Do not pile a new fix on a broken state.
- After two consecutive failed correction attempts on the same root cause: `/clear` the context and resume from the Working Brief.
- Before claiming any result: invoke the `verify-pipeline` skill. Failures go to `manifests/failed_runs.md`, never to a result.
- Use `intfiles/` as a planning scratchpad — phase plans, intermediate tables, TODO lists, "where I left off" notes. The folder is ephemeral; deleting it must never affect correctness.

## Phase-by-phase execution (M1–M6)
Each phase has a clear deliverable in `docs/v2_07 §4`. The `plan-phase` skill expands the current phase into ≤7 concrete sub-tasks saved to `intfiles/phase_{N}_plan.md`. Track progress with `/status`.

## Gotchas (grow this section as we encounter them)
- (empty — will be populated as failures surface)

## See also
- `.claude/rules/statistical-safeguards.md`  — loaded on edits in `src/stats/**`, `src/cv/**`, `src/conformal/**`, `src/features/**`
- `.claude/rules/spectral-conventions.md`    — loaded on edits in `src/spectral/**`, `src/graph/**`, `src/features/**`
- `.claude/rules/data-schema.md`             — loaded on edits in `src/data/**`, `src/io/**`
- `.claude/rules/reproducibility.md`         — loaded broadly across `src/**`, `scripts/**`, `tests/**`
- `.claude/skills/*/SKILL.md`                — auto-discovered when the trigger phrases appear
- `docs/v2_00_README.md`                     — blueprint document map (entry point)
