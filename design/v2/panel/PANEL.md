# Running the panel

Run from the repository root on the build host, after the bundle of `design/v2/bundle/BUILD.md` has been assembled in `WORK/bundle`. `SUMSTATS` is a directory outside the repository; the summary statistics never go into it.

## 1. The list is confirmed

`panel_traits.tsv` is the panel: on 2027-01-02 the project owner approved, as they are, the 24 rows of `panel_traits.candidates.tsv` that meet the conditions (`meets_conditions` is `yes`). It has the columns, the order and the bytes of the candidates file. It was made with

```bash
awk -F'\t' 'NR == 1 || $15 == "yes"' design/v2/panel/panel_traits.candidates.tsv > design/v2/panel/panel_traits.tsv
```

A test holds the two files together, so a correction to a row of the panel (step 2) goes into both.

## 2. Fetch the summary statistics

```bash
uv run epispectra panel fetch --traits design/v2/panel/panel_traits.tsv --out SUMSTATS --checksums design/v2/panel/sumstats_checksums.tsv
```

For each trait this leaves the data file and `<trait_id>.yaml` in `SUMSTATS` and a row in `SUMSTATS/sumstats_checksums.tsv`, the record of the fetch; `--checksums` gets a copy for the repository, which keeps the rows that only it has. It takes the harmonised file if there is exactly one, and the submitted file otherwise. A trait that fails does not stop the others. `--only a,b` restricts the run to these traits. Go on to step 3 when the command ends with exit code 0.

A later run leaves a file that is there as recorded, and downloads only what is missing or changed. It keeps the choice between the harmonised and the submitted file; `--submitted <trait_id>` switches from the harmonised to the submitted one. To go back, delete the trait's files in `SUMSTATS` and its row in `SUMSTATS/sumstats_checksums.tsv`, then fetch again.

### Check the yaml files

- `columns` names the effect and the alleles you expect. In an old harmonised file these are the `hm_` columns.
- `build` is GRCh38 for a harmonised file. For a submitted file it is the build of the traits table; compare it with the file's `-meta.yaml` (`genome_assembly`, and `coordinate_system`, which must be 1-based). If the file is on another build than the table says, correct `build` in `panel_traits.tsv` and fetch again.
- For a file with an odds ratio, `standard_error` must be that of log(OR), not of the odds ratio.

The command rewrites a yaml that holds `source:`. To keep an edit of yours, delete that line.

### When a trait failed

- **No or several files to take.** The message lists the names found. If the submitted file is the right one, add `--submitted <trait_id>`. Otherwise save the file as `SUMSTATS/<trait_id>.<ending>` and write its yaml. Add its row (`sha256sum`) to `design/v2/panel/sumstats_checksums.tsv` only: a trait with a row in `SUMSTATS/sumstats_checksums.tsv` is held to that row. Leave the trait out of later `fetch` runs with `--only`.
- **No known convention.** The file is there and the message shows its header. Write `SUMSTATS/<trait_id>.yaml` and run again:

  ```yaml
  columns:
    chrom: CHR
    pos: BP
    ea: A1
    nea: A2
    beta: BETA
    se: SE
    p: P
    eaf: FRQ
  build: GRCh37
  ```

  A key that you leave out is read from the column of its GWAS-SSF name, if the file has one. There is no key for a negative log10 p-value. A GWAS-SSF file that has `neg_log_10_p_value` instead of `p_value` is recognised if it has `beta` or `odds_ratio` and `standard_error`, from which z comes; rows without a standard error are then dropped.

  A harmonised file from before GWAS-SSF has `hm_` columns beside the submitted ones, which are on the study's own build and may be for the other allele. Name every `hm_` column that the file has:

  ```yaml
  columns:
    chrom: hm_chrom
    pos: hm_pos
    ea: hm_effect_allele
    nea: hm_other_allele
    beta: hm_beta
    odds_ratio: hm_odds_ratio
    eaf: hm_effect_allele_frequency
    se: standard_error
    p: p_value
  build: GRCh38
  ```

  Leave out `beta`, `odds_ratio` or `eaf` if the file has no such `hm_` column. `fetch` and `panel fit` refuse a yaml that takes `chrom`, `pos`, `ea` or `nea` from another column than the `hm_` one, or an effect or frequency for which an `hm_` column exists.
- **Another assembly than GRCh38 for a harmonised file.** Read its `-meta.yaml`; `--submitted` takes the other file.
- **A file is there and is not recorded, or no longer has the recorded sha256.** The command replaces or removes only a file of its own: one that `SUMSTATS/sumstats_checksums.tsv` records, with that sha256. It did not touch this one. Move it away if the command should fetch the trait.
- **The study of a trait changed.** A file is kept only if the record has the accession of the traits table and its url lies under the url there. Otherwise `fetch` takes the file of the new study, replaces the old one of its own and says so; a yaml written by hand stays, and you have to check it against the new header.

`panel fit` checks each trait that has a row in `SUMSTATS/sumstats_checksums.tsv` before it reads anything: the file is the recorded one and of the study that the traits table names, it has a yaml, and it will be read on the recorded build.

## 3. Estimate the weights

```bash
uv run --extra bundle-build epispectra panel fit --traits design/v2/panel/panel_traits.tsv --sumstats-dir SUMSTATS --bundle WORK/bundle --genome HG38 --chain CHAIN --controls design/v2/panel/controls.tsv --reference-trait "Systemic lupus erythematosus" --out design/v2/panel
```

`--chain` is needed only if a file is on GRCh37: its yaml says so, or it has no `build` and the traits table does. The run writes `theta_frozen.json`, `panel_report.md` and `per_trait.tsv`; `panel_traits.tsv`, which it was given, stays as it is. Note the time per trait in `design/v2/measurements/bundle_build.md`.

If a panel condition is violated, the command exits with 1 and estimates nothing. Stop there and decide as the table of the design spec says.

## 4. Look at the result, then freeze it

Read `panel_report.md`. First the build used per file and the rows of the files (also in `per_trait.tsv`: `rows_read`, `rows_kept` and one column per reason for dropping a row). A harmonised file on the right build has about 0% of both `ref_mismatch` and `strand_flipped` (kept rows that match the reference on the other strand only). A wrong build or wrong allele or position columns give about 43% `strand_flipped` and only about 7% `ref_mismatch` among the rows read: at a position that is not the variant's own, a SNV whose alleles are not a complementary pair (A/T, C/G, about 15% of SNVs) matches directly or on the other strand with probability one half each, and a complementary pair matches neither in half the cases. `panel fit` prints these counts for every trait and stops before estimating if more than `--max-strand-flipped` (0.05) of a trait's kept rows are flipped. Raise it only for a file that you know reports alleles on mixed strands; 1 turns the stop off. Many `liftover_failed` rows also mean a wrong build; many `no_usable_statistic` or `no_variance` rows mean a wrong effect or error column. If a panel condition failed, nothing is written; `panel fit` prints the loci per trait, and a trait with very few points at the same causes.

Then `multiple_optima`, weights at a bound (a local weight is at most log 50 in size), the range of leave-one-out, the differences between ancestries, and the mean log marginal likelihood on the validation chromosomes against the uniform prior.

**Do not change the weights or the set of annotations after looking.** Write down anything unusual in the report.

Commit `theta_frozen.json`, `panel_report.md`, `panel_traits.tsv`, `per_trait.tsv` and `sumstats_checksums.tsv`, and record the commit hash and the sha256 of `theta_frozen.json` in `design/v2/measurements/decisions.md`. This commit has to come before V1 to V6 are computed for the first time.

## 5. Assemble the bundle again

```bash
mkdir -p WORK/stage/panel
cp design/v2/panel/theta_frozen.json WORK/stage/
cp design/v2/panel/panel_report.md design/v2/panel/panel_traits.tsv design/v2/panel/per_trait.tsv WORK/stage/panel/
uv run epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only assemble --force --version 2.0.0-rc2
uv run epispectra bundle verify WORK/bundle
uv run python -c "from pathlib import Path; from epispectra.bundle.reader import Bundle; print(Bundle(Path('WORK/bundle')).theta_frozen().source)"
```

`verify` reports no problem, apart from components that may not be redistributed (see `BUILD.md`), and the last command shows `'local': 'panel'`. A bundle whose weights come from a panel is refused without the three files in `panel/`.
