# EpiSpectra

Functionally informed fine-mapping of GWAS loci. EpiSpectra takes GWAS summary statistics and
writes, for every locus, posterior inclusion probabilities (PIP) and credible sets, an evidence
ledger that splits each posterior into its terms, and a mechanism card for each likely variant.
The prior uses the observed activity of the site, its gene links and AlphaGenome predictions of
the effect of the sequence change, and every result stands beside the uniform-prior result.

This is version 2. Version 1, an MPRA-trained variant classifier, is at commit `08f8a6d`, tag `v1-final`.

## Install

You need [uv](https://docs.astral.sh/uv/) and Git. The package is not on a package index, so
install from a clone of this repository. In its directory:

```bash
uv sync
uv run epispectra --help
```

Python 3.11 and 3.12 are supported; uv installs one if it is missing. The optional
several-signal path needs Linux or WSL2 and R.

## Quick start

A run needs an annotation bundle and the hg38 reference sequence. No record of the bundle is
published yet, so `bundle fetch` needs the ID of one in `--record` (see [Bundle](#bundle)).

```bash
uv run epispectra init config.yaml
uv run epispectra bundle fetch --record ID --reference
export ALPHAGENOME_API_KEY=your-key
uv run epispectra doctor config.yaml
uv run epispectra run config.yaml --dry-run
uv run epispectra run config.yaml
uv run epispectra report runs/RUN_ID
```

The `export` line is for bash. In PowerShell, set the key with:

```powershell
$env:ALPHAGENOME_API_KEY = "your-key"
```

- `init` writes a commented config and never overwrites a file. Fill in the entries marked
  `required`.
- The key is needed for the backend `atlas` (the default) and `live`. With
  `sequence.backend: none` a run uses no AlphaGenome score and needs no key and no network.
- For summary statistics on hg19, set `reference.chain` and add `--accept-chain-terms` to
  `bundle fetch`.
- `doctor` checks the setup and exits with 1 if something is missing. With a key and the backend
  `atlas` it sends trial lookups; `--no-network` stops that.
- `--dry-run` stops before the lookups and prints their number and expected time.
- The last line that `run` prints is the run directory. `--resume` continues the latest run of
  the same config and skips finished stages; `--stage` runs only the named stages.
- `report` writes the cards and reports of a run again from its saved stage outputs.

A run directory holds `reports/summary.md`, one report per locus, the cards under
`cards/<locus_id>/` as JSON and Markdown, `manifest.json`, `config.resolved.yaml`,
`logs/run.log` and the tables of the stages. Cards are written for the variants of each 95%
credible set with a PIP of at least `cards.min_pip`; a locus without one gets cards for its
three variants with the largest PIP. `cards.max_cards` limits their number.

The other commands are for checking and building: `validate` (validation of the method, needs
`uv run --extra dev`; inputs in [validate.yaml](design/v2/validation/validate.yaml)), `panel
fetch` and `panel fit` (estimation of the fixed prior weights,
[PANEL.md](design/v2/panel/PANEL.md)), and `bundle build` and `bundle pack`
([BUILD.md](design/v2/bundle/BUILD.md)). Each command explains itself with `--help`.

## Bundle

The bundle is a directory of tables on hg38: candidate cis-regulatory elements and their signals
in groups of biosamples (ENCODE), enhancer-gene links (ENCODE-rE2G), genes (GENCODE),
transcription factor motifs (JASPAR), the fixed prior weights and, for a run with a backend, the
transform of the AlphaGenome score. The sources have different licences. `LICENSES.md` in the
bundle lists each source with its licence and citation, and `SOURCES.tsv` lists the files that
were read. Neither the reference sequence nor the chain file is part of the bundle.

```bash
uv run epispectra bundle fetch --record ID --reference
uv run epispectra bundle verify bundle
```

- `bundle fetch` needs `--record` until a release sets a default record.
- `--reference` downloads the hg38 FASTA from UCSC. The hg19 to hg38 chain file is downloaded
  only with `--accept-chain-terms`, which accepts UCSC's licence for chain files.
- `--build-from-source` builds the components that the bundle does not ship from their
  original sources.
- `bundle verify` checks the files of a bundle and their checksums.

## Config

The config is a YAML file. The keys that a user sets most often are below; `init` writes all of
them with comments. Unknown keys are errors. Relative paths are resolved against the current
working directory, not against the config file.

| Key | Default | Meaning |
| --- | --- | --- |
| `input.sumstats` | required | GWAS summary statistics, plain or gzip; columns default to GWAS-SSF (`input.columns`) |
| `input.build` | required | `hg19` or `hg38` |
| `input.trait_type` | required | `quantitative` or `case_control` |
| `input.n_total` | `null` | total sample size, used where the file has no `n` column |
| `reference.genome` | required | hg38 FASTA |
| `reference.bundle` | required | directory of the bundle |
| `reference.chain` | `null` | chain file, required for hg19 input |
| `loci.p_threshold` | `5.0e-8` | p value below which a variant can lead a locus |
| `loci.window_kb` | `500` | kilobases on each side of a lead variant |
| `loci.exclude_regions` | `[mhc]` | `mhc`, or 1-based regions such as `chr1:1000001-1500000` |
| `finemap.method` | `abf` | `abf`, or `susie_rss` for several signals |
| `prior.mode` | `fixed` | `uniform`, `fixed` (the weights of the bundle) or `eb` (estimated from the run) |
| `context.groups` | required | `auto`, `all` or a list of biosample groups; the template of `init` has `auto` |
| `sequence.backend` | `atlas` | `atlas`, `live` or `none` |
| `sequence.max_lookups` | `60000` | largest number of lookups of the run |
| `cards.min_pip` | `0.1` | smallest PIP of a variant that gets a card |
| `runtime.out_dir` | `runs` | every run gets its own directory in here |
| `runtime.cache_dir` | `cache` | lookup results that runs share |

With `context.groups: auto` the run takes the group of biosamples that is most enriched in the
posterior of its loci outside chr8 and chr22, which are held out, and uses all biosamples when no
group stands out or those loci are too few.

## Reading a mechanism card

A card begins with the variant, its locus and its mechanism class, which is a hypothesis class,
not a validated mechanism, with the rule that the class follows. Then:

1. **Statistical evidence**: PIP, rank, membership and size of the credible set, in two columns,
   *With the prior* and *Uniform prior*; then z, p, the log Bayes factor and the
   trait-increasing allele.
2. **Evidence ledger**: one row per term, in nats and log10.
3. **Molecular effect**: AlphaGenome predictions by output type.
4. **Sequence cause**: changed motifs, transcription factors and, for variants analysed with the
   live model, in silico mutagenesis and the concordance of the reference prediction.
5. **Observed context**: the regulatory element and its signals.
6. **Target genes**: candidate genes with the source of each link.
7. **Reliability flags**, and the AlphaGenome notice where it applies.

**The identity of the ledger.** The natural log of the PIP equals the log Bayes factor, plus the
contributions of the prior terms (`ctx_active`, `e2g_linked`, `coding_splice`, `ag_impact`,
`ag_x_ctx`), minus the log of the normalizer of the locus. A run fails if this does not hold to
1e-9. In a locus fitted with several signals the total is the log of alpha of one effect. The
terms split the posterior of the model into parts; they are not measured causal contributions.

**Two columns.** The values with the prior are computed among the candidates of the locus, the
uniform ones among all variants of its window.

**Mechanism classes**, the first that holds. A strong effect is an absolute quantile of at least
0.99 (or an impact score of at least 0.9 where that is used); an active site has `ctx_active` of
at least 0.5 (`cards.thresholds`).

| Class | Rule |
| --- | --- |
| `coding` | in the coding sequence of a protein-coding gene |
| `splicing` | at a splice site, or a strong predicted effect on splicing |
| `promoter_activity` | active, promoter-like element, strong predicted effect on accessibility, histone marks or expression |
| `enhancer_activity` | the same in an enhancer-like element |
| `tf_binding` | a motif of a transcription factor is gained or lost, with a strong predicted effect on its binding |
| `effect_in_active_element` | impact score above 0 in an active site, no more specific class |
| `predicted_only` | impact score above 0, site not active in the observed data |
| `context_only` | site active, no impact score above 0 |
| `unexplained` | neither |

**Flags.** Each flag is printed on the card with its sentence.

| Flag | Meaning |
| --- | --- |
| `prior_dominated` | Without the prior this variant would not be a leading candidate. |
| `close_competitor` | Another variant of the same locus has a similar posterior. |
| `predicted_not_observed` | An effect is predicted, but the site is not active in the observed data. |
| `context_mismatch` | The cell types with the largest predicted effect are outside the trait's cell-type group. |
| `direction_conflict` | Related outputs disagree in direction. |
| `ag_ref_discordant` | The prediction for the reference allele disagrees with the observed signal. |
| `direction_ambiguous` | The allele direction is uncertain or could not be determined. |
| `backend_missing` | No AlphaGenome score is available. |
| `coverage_low` | The bound on the posterior mass left outside the candidate set is large. |
| `single_signal_assumed` | A second signal at the locus was not tested. |
| `w_sensitive` | The top variant changes when W, the prior effect variance, is changed. |
| `link_fallback` | The gene link is based on distance. |
| `theta_sensitive` | The top variant changes when the prior weights are halved or doubled. |
| `ld_missing` | No LD matrix covered this locus, so a single signal was assumed (several-signal path). |

## What the numbers do not say

The model assumes: (1) there is exactly one causal variant per locus; (2) that causal variant is
in the summary statistics; (3) the true effect of the causal variant follows a normal
distribution with mean 0 and variance W; (4) the prior probability of which variant is causal is
a log-linear function of the annotations.

- The PIP is the probability when assumptions 1 to 4 hold. If the causal variant is not in the
  summary statistics, or there are two or more signals, the interpretation differs.
- The prior turns into numbers the assumption that a site with a large sequence effect, active
  in the relevant cell type, is more likely to be causal. If cell types that do not fit the
  trait are chosen, the prior pushes in the wrong direction.
- The ledger is a decomposition inside the model. It is not a causal contribution measured by
  experiment.

## AlphaGenome terms

- The key is read only from `ALPHAGENOME_API_KEY`, never from a config file, and is never
  logged.
- The tool stores no AlphaGenome output in the repository or the bundle. The run directory and
  the cache of a run with a backend do hold it.
- Outputs of a run with a backend carry the notice:

  > By using this information, you agree to AlphaGenome Output Terms of Use found at http://deepmind.google.com/science/alphagenome/output-terms

- Set `prior.eb_include_lookup: true` only after you have confirmed that the terms that apply to
  your use allow estimating weights from AlphaGenome output. The default is `false`.
- The terms are for non-commercial use, exclude clinical use and forbid training models that
  predict variant effects on the outputs.

This is the authors' reading and not legal advice. Read the terms yourself.

## Limits

- The core path assumes one causal variant per locus and uses no LD.
- The choice of cell-type groups changes the prior, and with it the PIP.
- Results are on hg38. hg19 input is lifted over.
- Only autosomes are read, and variants with MAF below 0.005 or INFO below 0.8 are dropped. The
  MHC region is excluded by default.
- A variant that the Atlas has no score for, mainly an indel, is asked of the live model, which
  needs the key, up to `sequence.live_fill_max` variants. If it still has no score, its lookup
  annotations are the medians of the scored candidates of its locus (0 if there is none) and it
  carries the flag `backend_missing`. A run fails if more than 5% of its lookups fail.
- With `prior.mode: eb` the estimate is used only if the run has at least 30 loci outside chr8
  and chr22, and otherwise the fixed weights are. The estimate is then tested on the loci of
  chr8 and chr22; the fixed weights replace it if it is significantly worse there than the
  uniform prior and the fixed weights score higher.
  The fixed weights are also used if too much posterior mass may lie outside the candidates.

## Citation

Cite EpiSpectra with the metadata in [CITATION.cff](CITATION.cff). When you publish results,
also cite AlphaGenome, if the run used it, and the sources of the bundle as its `LICENSES.md`
lists them.

## Optional: several-signal fine-mapping

`finemap.method: susie_rss` (Linux and WSL2, with R and susieR) needs one LD file per locus,
`<finemap.ld_dir>/<locus_id>.npz`, with `variant_id` (a string array) and `r` (`float32`, the
signed correlations of the ALT allele counts in the same order). `epispectra run config.yaml --dry-run`
lists the loci. See [design/v2/susie_rss.md](design/v2/susie_rss.md).

## Running notes

- Set `runtime.cache_dir` to an absolute path on a local disk. A relative path is resolved
  against the working directory, so two runs share the cache only when started from one place.
- A killed process loses the lookup results that it received but had not written yet, up to 199;
  they are asked again.
- After Ctrl-C a run can wait for requests in flight: up to 60 s for Atlas lookups. Requests to
  the live model have no time limit of their own, so the wait can be longer.
- `config.resolved.yaml` keeps paths as you wrote them, so a run directory that you share shows
  them.
- If the FASTA has no `.fai` index, it is written beside the FASTA, which then has to be in a
  directory that can be written.
- `bundle fetch` takes some file names in its target directories for its own and overwrites or
  deletes them; `--help` of `--build-from-source` names them.
- Native Windows is supported, except for the several-signal path.

## License

Copyright 2026 Gerard Han

EpiSpectra is licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.
