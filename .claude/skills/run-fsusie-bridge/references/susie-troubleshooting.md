# fSuSiE / susieR Troubleshooting Reference

Loaded on demand by the `run-fsusie-bridge` skill. Do not duplicate this content into `SKILL.md`.

## 1. Non-convergence

| Symptom | Likely cause | Action |
|---|---|---|
| ELBO oscillates after iter 50 | LD panel mismatch (κ < 0.7) | Switch to a matched-ancestry LD panel; if unavailable, fall back to SuSiE-RSS with `coverage = 0.95` and document. |
| ELBO monotone but slow | `L_SuSiE` too large for the locus | Reduce to `L_SuSiE = 5` only after consulting `docs/v2_03 §6`; record the change. |
| Immediate divergence | Phenotype contains constant rows (β = 0 for many samples) | Filter rows where `variance < 1e-8` upstream, in `src/data/qc.py`. |
| Convergence reached but every PIP ≈ 1/p | No signal in the locus | Mark the locus with `no_signal = true` in `manifests/run_log.md`; do NOT propagate as features. |

## 2. LD-panel concordance check (κ statistic)

Define κ as the Pearson correlation between the upper-triangle of the in-sample LD matrix and the reference-panel LD matrix on the same set of SNPs.

```python
import numpy as np
def ld_kappa(R_sample: np.ndarray, R_panel: np.ndarray) -> float:
    iu = np.triu_indices_from(R_sample, k=1)
    return float(np.corrcoef(R_sample[iu], R_panel[iu])[0, 1])
```

Threshold: `κ ≥ 0.7` to proceed; `0.5 ≤ κ < 0.7` warrants fallback to SuSiE-RSS; `κ < 0.5` is a blocker — abort and document.

## 3. R ↔ Python marshalling pitfalls (reticulate)

| Pitfall | Manifests as | Fix |
|---|---|---|
| Logical NA coerced to Python `False` | `converged = False` for runs that succeeded | Use `as.logical()` on the R side and check `is.na()` before crossing back. |
| 1-based vs 0-based indices | Off-by-one in credible-set membership lists | Convert to 0-based at the boundary; never inside SuSiE logic. |
| Implicit factor conversion of `cs_id` | `cs_id` becomes `"1"` (string) | Force `as.integer(cs_id)` before return; assert dtype on Python side. |
| Large matrices passed by value | OOM on 88-CPU server when running many loci in parallel | Use `reticulate::r_to_py(..., convert=FALSE)` and slice on the R side. |

## 4. SuSiE-RSS fallback

Use only when individual-level genotypes are unavailable or `0.5 ≤ κ < 0.7`. API drift between susieR versions: as of 0.12.35, `susie_rss(z, R, n, L, coverage)` is the signature. Verify via Context7 before calling.

```r
fit <- susieR::susie_rss(
  z        = z_scores,
  R        = ld_panel,
  n        = effective_sample_size,
  L        = 10,
  coverage = 0.95
)
```

Document every fallback in `manifests/run_log.md` with column `method = "susie_rss"` and the rationale ("κ = 0.62 with EUR panel").

## 5. Scale-effect θ̂ NaN propagation

fSuSiE returns NaN at wavelet scales where the locus has insufficient signal-to-noise. Downstream:

- Do **not** impute NaN. Carry through.
- The DFT / heat-kernel feature builders must treat NaN as "skip-this-scale" not "zero".
- LightGBM tolerates NaN natively (default behavior `use_missing=True`); do not pre-fill.

## 6. AD-locus regression test

Anchor every change to the bridge against the Denault 2025 AD locus (lead SNP rs429358, APOE region). Expected outcome with project defaults:
- ≥ 1 credible set with `cs_size ≤ 5`
- Top-PIP SNP within ±10kb of rs429358
- `converged = True`

This is the regression test in `tests/spectral/test_fsusie_bridge.py::test_apoe_locus`.

## 7. Version pins to verify before editing

| Library | Pin | Verification command |
|---|---|---|
| susieR (R) | ≥ 0.12.35 | `Rscript -e 'packageVersion("susieR")'` |
| reticulate (R) | ≥ 1.35 | `Rscript -e 'packageVersion("reticulate")'` |
| Polars | ≥ 1.0 | `uv run python -c "import polars; print(polars.__version__)"` |
| Python | ≥ 3.11 | `uv run python --version` |
