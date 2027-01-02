# The optional path `finemap.method: susie_rss`

The core path of EpiSpectra assumes one signal per locus. This optional path fits several
signals per locus with SuSiE-RSS of the R package susieR and an LD matrix that you supply.
It is not part of the core acceptance. A run with `finemap.method: abf` is not affected by it.

## Requirements

- Linux or WSL2. Native Windows and macOS are not supported.
- R with the packages susieR and jsonlite, and `Rscript` on the `PATH`. In R:
  `install.packages(c("susieR", "jsonlite"))`.
- One LD matrix per locus. EpiSpectra does not compute LD.

## Use

```yaml
finemap:
  method: susie_rss
  ld_dir: ld          # directory of the LD files
```

1. Do a dry run. It needs neither LD files nor R:

   ```bash
   epispectra run config.yaml --dry-run
   ```

   Its report lists, under `ld_files`, each locus with its ID, its interval (BED:
   0-based start, end excluded), the path of the LD file that will be looked for and whether
   that file exists.
2. Make the LD files. The variants of each locus are the rows of `m1_variants.parquet` of the
   dry run with that `locus_id`.
3. Run, in a new directory or, with `--resume`, in the one of the dry run:

   ```bash
   epispectra run config.yaml
   epispectra run config.yaml --resume
   ```

### R libraries

EpiSpectra starts `Rscript --vanilla`, which reads no `.Renviron` and no `.Rprofile`. A
library of R packages that is named only there is not found, and susieR then seems not to be
installed. Set the environment variable `R_LIBS` for the run, for example:

```bash
R_LIBS="$HOME/R/library" uv run epispectra run config.yaml
```

The candidate numbers of a dry run are estimates by the single-signal rule. The real run
chooses the candidates again.

`prior.mode: eb` cannot be used with this path, because `eb` estimates the weights from
single-signal marginal likelihoods.

### Sample size

SuSiE gets one sample size per locus: the median of `n` over the variants of the locus if
the summary statistics have that column, else `input.n_total`. With neither, the run stops
with a configuration error. For a case-control study give the total number of cases and
controls.

## The LD file

`<ld_dir>/<locus_id>.npz`, with two arrays:

| Array | Content |
| --- | --- |
| `variant_id` | A string array of `chr:pos:ref:alt` IDs (hg38, 1-based position) |
| `r` | A `float32` matrix, m by m, in the order of `variant_id`: the signed correlations of the ALT allele counts |

The correlation must count the ALT allele of the ID. EpiSpectra turns every z into the z of
the ALT allele; it cannot see a matrix that counts the other allele, which gives wrong
results. Use a reference panel of the ancestry of the study.

```python
import numpy as np
import polars as pl

variants = pl.read_parquet("runs/<run>/m1_variants.parquet")
for (locus_id,), rows in variants.group_by("locus_id", maintain_order=True):
    wanted = rows["variant_id"].to_list()
    # dosages: samples by variants, the number of ALT alleles of each variant, from your panel
    found, dosages = read_alt_dosages(wanted)  # your function
    r = np.corrcoef(dosages, rowvar=False).astype(np.float32)
    np.savez(f"ld/{locus_id}.npz", variant_id=np.array(found), r=r)
```

Leave out variants that do not vary in the panel: their correlation is NaN.

A file that is not of this form (not square, a length that differs from the IDs, repeated
IDs, NaN, asymmetric or a diagonal that is not 1, both within 1e-4, `r` not `float32`,
pickled data) stops the run with an error that names it.

A locus takes the single-signal path, with the flags `ld_missing` and
`single_signal_assumed`, when its file is missing, when its lead variant is not covered, or
when more than 10% of the variants of its window are not covered. A variant is not covered
if the file lacks it or if its effect direction is unknown (`ea_is_alt` null or the M0 flag
`direction_unknown`).

### Palindromic variants and mixed strands

With an LD matrix the sign of z matters. M0 marks every palindromic variant (A/T, C/G)
`direction_ambiguous`. They stay in the fit with the allele that M0 chose: leaving them out
would remove about one variant in seven and send most loci to the single-signal path. M0
cannot tell the strand of such a variant from its alleles. When any variant of the run matched
the reference only on the other strand, the file may mix strands, and the run gives one
warning in `m1_pass1` with that count: "The sign of palindromic variants can be wrong in a
file with mixed strands; see ld_z_lambda." A wrong sign can produce a false signal, so
check `ld_z_lambda`, or turn the file to one strand before the run.

## What the path does

SuSiE runs twice on each locus, with 10 effects (fewer if the locus has fewer variants),
prior weights proportional to `exp(prior score)` and every other argument of `susie_rss` at
its default.

1. Pass 1, with the local annotations only. The candidates are the union, over the effects
   that have a signal (`V > 1e-9`), of the variants up to a cumulative alpha of
   `sequence.candidate_coverage`, cut to `max_candidates_per_locus` by the largest alpha
   over the effects. With no such effect they are chosen as on the single-signal path.
   Variants without LD are never candidates. `max_lookups` holds for all loci together.
2. After the lookups, with the full prior score. A variant that is no candidate has lookup
   terms of 0.

## The outputs

`m5_effects.parquet` has, for each effect with a signal, a row for every candidate and for
every member of its credible set: `locus_id`, `effect` (1 to 10, the row of susieR),
`variant_id`, `lbf`, `log_z`, `log_alpha`, `alpha`, `in_cs`, `cs_purity`.
`log_alpha = lbf + prior_score - log_z`. A credible set counts only if its `cs_purity`, the
smallest absolute correlation between two members, is at least 0.5.

`m5_posterior.parquet` has one more column, `effect`, the effect with the largest alpha of
the variant. For a locus fitted by SuSiE:

| Column | Value |
| --- | --- |
| `log_bf`, `log_z_locus`, `log_alpha`, `alpha` | Those of that effect, so that `log_alpha = log_bf + prior_score - log_z_locus` |
| `pip` | `1 - prod(1 - alpha)` over the effects with a signal |
| `rank` | By `pip`, then `alpha` |
| `in_cs95` | Member of a credible set that counts |
| `alpha_uniform`, `in_cs95_uniform` | Single-signal values of `m1_bf`, as are the columns derived from them |

`effect` is null on the single-signal path and where no effect has a signal. In the latter
case `pip` is 0, and the other terms are those of the effect with the largest alpha.

The columns `alpha_uniform`, `in_cs95_uniform`, `cs95_size_uniform` and
`top_variant_uniform` assume one signal. The comparison "without the prior" of a SuSiE
locus does not use them. It is made inside an effect, with the fit held fixed, where the
alpha under equal prior weights is `softmax(lbf)`:

- `prior_dominated`: the variant has an alpha of at least 0.5 in its effect, and under
  equal prior weights less than 0.05.
- `prior_changed_top`: for some effect with a signal, the variant with the largest alpha is
  not the one with the largest log Bayes factor.

Both are false on a locus where no effect has a signal.

The card of a variant of a SuSiE locus shows no uniform-prior values: the four cells of that
column read `not computed`, and `stat.pip_uniform`, `stat.rank_uniform`,
`stat.in_cs95_uniform` and `stat.cs95_size_uniform` are null. The locus report keeps them and
heads the column of its candidate table `Uniform PIP (single signal)`.

The flag `close_competitor` compares variants of the same effect.

The card of a variant compares it inside its main effect: `ledger.effect_variants` lists the
other rows of that effect in `m5_effects`, by their alpha in it, whatever their own main
effect is.

`m5_loci.parquet` has more columns, null for a single-signal locus:

| Column | Value |
| --- | --- |
| `ld_z_lambda` | `susieR::estimate_s_rss`, the mismatch of the LD matrix and z, computed in the second fit; 0 is consistent |
| `alpha_outside_max` | The largest share of an effect's alpha, in the second fit, outside the candidates |
| `n_effects` | Effects with a signal |
| `n_no_ld`, `n_no_direction` | Window variants that were not covered |
| `alpha_max_abs_diff` | Largest difference between the alpha in the tables and susieR's |

`excluded_mass_bound` of a SuSiE locus equals `alpha_outside_max`, and above 0.05 the locus
has `coverage_low`. With no effect with a signal both are null. (`m1_loci.parquet` keeps the
bound of the single-signal rule that chose the candidates of such a locus.) `cs95_size`
counts the candidates in the union of the credible sets. `w_stable` and `theta_stable` are
null, and `w_sensitive` and `theta_sensitive` are not evaluated.

Check `ld_z_lambda`: a large value means that the LD matrix does not fit the summary
statistics, and then the effects can be false.

### The alpha of susieR

The tables use `alpha = softmax(lbf + prior_score)`. susieR releases after 0.12.35 add
`sqrt(.Machine$double.eps)` to each prior weight before the log. EpiSpectra recomputes
susieR's alpha with the formula of the installed version. If they differ by more than 1e-6,
because the alpha that susieR reports is not the softmax of its log Bayes factors and prior
weights, the run stops with an error that names the locus and the susieR version.
`finemap.method: abf` does not use susieR and avoids this path. The releases between 0.12.35 and 0.14.2 were not read; EpiSpectra assumes that
they add the constant.

## Resume

The hash of every LD file is in the stage records, as those of the other input files are, so
that `--resume` sees a file that was added, changed or removed. The files are read whole for
this each time.

## Memory and time

For a locus of m variants the matrix takes `4 m^2` bytes in the LD file and in Python (twice
that while it is reordered or cut) and `8 m^2` bytes in the exchange file in the temporary
directory:

| m | LD file | Exchange file |
| --- | --- | --- |
| 5,000 | 0.1 GB | 0.2 GB |
| 10,000 | 0.4 GB | 0.8 GB |
| 20,000 | 1.6 GB | 3.2 GB |

R holds the matrix in double precision, `8 m^2` bytes, and susieR and `estimate_s_rss` (an
eigendecomposition) make further copies. The peak memory and the run time of R have not been
measured. Loci are fitted one after the other. A fit that takes more than one hour is an
error.

## Not executed in development

R is not installed where this path was developed. The script `fit_susie_rss.R` and the tests
in `tests/m1/test_susie_r.py` have never been run. The Python side was tested with a
stand-in for susieR. Before you rely on results, run on Linux or WSL2 with R:

```bash
uv sync --extra dev --extra susie
Rscript -e 'packageVersion("susieR")'
uv run --extra dev --extra susie pytest -m susie tests/m1/test_susie_r.py -q
```

The tests are skipped without R, susieR and jsonlite, so check that they passed and were not
skipped.
