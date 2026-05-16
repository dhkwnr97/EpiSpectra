---
name: run-fsusie-bridge
description: |
  Use when running, debugging, or extending the wavelet-domain SuSiE fine-mapping bridge (fSuSiE), or when the user mentions "fSuSiE", "wavelet fine-mapping", "credible set", "scale-specific effect", "L_SuSiE", or "Denault locus". Wraps the R-side susieR call from Python via reticulate, applies the project's defaults (db4 wavelet, L_SuSiE=10, α=0.95), and emits the canonical credible-set + scale-effect parquet.
  Not for: graph-Laplacian heat kernel work, DFT feature engineering, downstream LightGBM training, or any task that does not touch the R bridge.
version: 0.1.0
allowed-tools: Read, Glob, Grep, Edit(src/spectral/**), Edit(src/io/**), Write(src/spectral/**), Write(manifests/**), Bash(uv run:*), Bash(uv run python:*), Bash(uv run pytest:*), mcp__Context7__resolve-library-id, mcp__Context7__query-docs
---

# Run fSuSiE Bridge

## When to Use

- Implementing or modifying `src/spectral/fsusie_bridge.py`.
- Running fSuSiE on a new locus and persisting the output to parquet.
- Debugging convergence failures, NA credible sets, or scale-effect NaN propagation.
- The user says: "run fSuSiE on locus X", "credible set looks wrong", "scale effect θ̂ is NaN", "fall back to SuSiE-RSS".

## Procedure

1. **Read blueprint context first.**
   - `docs/v2_03_data_and_features.md §6` — fSuSiE schema and parameters
   - `docs/v2_04_statistical_protocols.md §1 P2` — LD panel alignment requirement
   - `docs/v2_06_validation_plan.md §3.2` — AD-locus replication target (Denault 2025)
2. **Verify R environment** by running `uv run python -c "from epispectra.spectral.fsusie_bridge import probe_r; probe_r()"`. Must report: R version, susieR version, reticulate version, wavelet basis catalog containing `db4`.
3. **Resolve current Polars/reticulate API** via Context7 MCP before editing any wrapper code: `mcp__Context7__resolve-library-id("polars")`, then `query-docs` for the specific operation. Same for reticulate.
4. **Defaults (do not vary without justification):**
   - `L_SuSiE = 10` (max single-effect components)
   - wavelet basis: `db4`
   - α (credible-set coverage): `0.95`
   - centered residuals; no intercept inside SuSiE
   - LD panel: must match the ancestry of the GWAS source (project default: 1000G EUR)
5. **Convergence policy.**
   - If fSuSiE does not converge in 100 iterations: log to `manifests/failed_runs.md` with locus_id, residual ELBO, last-iter delta. Do **not** silently retry with relaxed tolerance.
   - On non-convergence, fall back to **SuSiE-RSS** (summary-statistic SuSiE) only if individual-level genotypes are unavailable; document the fallback in the same log row.
6. **Output schema (parquet, one row per credible-set member):**
   ```
   variant_id          str   chr_pos_ref_alt
   locus_id            str   stable locus identifier (±500kb window of lead SNP)
   tissue              str   GTEx-style label
   pip                 f32   posterior inclusion probability ∈ [0,1]
   cs_id               i16   credible-set index 1..L_SuSiE (NaN if no CS)
   cs_size             i32   number of variants in that CS
   theta_hat_scale_1   f32   wavelet-scale effect estimate (scale 1)
   theta_hat_scale_2   f32   scale 2
   theta_hat_scale_3   f32   scale 3
   theta_hat_scale_4   f32   scale 4
   theta_hat_scale_5   f32   scale 5
   converged           bool  true iff ELBO converged within tolerance
   ```
7. **Sanity probes (mandatory before persisting):**
   - `pip ∈ [0,1]` for every row (Polars `pl.col('pip').is_between(0,1).all()`)
   - `cs_size ≥ 1` for any row with non-null `cs_id`
   - At least one row per `(locus_id, tissue)` pair the caller asked for, or an explicit "no signal" marker.
   - LD panel concordance κ ≥ 0.7 vs the population used for the GWAS (see `references/susie-troubleshooting.md` → §LD-mismatch).
8. **Persist** to `epispectra_data/processed/fsusie/{tissue}/{locus_id}.parquet`. Never to `raw/`.
9. **Append a one-line row** to `manifests/run_log.md` (timestamp, locus_id, tissue, converged, output path, git SHA).

## Inputs

- `genotypes`: path to plink2 `.pgen` (or VCF) for the locus, GRCh38, biallelic SNPs only.
- `phenotype`: path to processed methylation β-matrix parquet (`samples × cpgs`), already QC'd.
- `locus_window`: tuple `(chrom, start, end)` in GRCh38 1-based coordinates, default ±500kb of lead SNP.
- `tissue`: GTEx-style label.

## Outputs

- Parquet at `epispectra_data/processed/fsusie/{tissue}/{locus_id}.parquet` (schema above).
- A row in `manifests/run_log.md`.
- On failure: a row in `manifests/failed_runs.md` and a non-zero exit.

## Gotchas

- (empty — populate from failures)

## See Also

- `references/susie-troubleshooting.md` — convergence, LD mismatch, RSS-fallback, R-Python type marshalling pitfalls
- `docs/v2_03 §6` — feature schema
- `docs/v2_04 §1 P2` — LD-panel statistical safeguard
- `.claude/rules/statistical-safeguards.md` — auto-loaded on edits in `src/spectral/**`
