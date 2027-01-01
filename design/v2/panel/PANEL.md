# Running the panel

Run from the repository root on the build host, after the bundle of `design/v2/bundle/BUILD.md` has been assembled in `WORK/bundle`. `SUMSTATS` is a directory outside the repository; the summary statistics never go into it.

## 1. Confirm the list

`panel_traits.tsv` holds the confirmed rows of `panel_traits.candidates.tsv`, with the same columns. Start from the rows that meet the conditions and delete those you reject:

```bash
awk -F'\t' 'NR == 1 || $15 == "yes"' design/v2/panel/panel_traits.candidates.tsv > design/v2/panel/panel_traits.tsv
```

## 2. Fetch the summary statistics

```bash
uv run epispectra panel fetch --traits design/v2/panel/panel_traits.tsv --out SUMSTATS --checksums design/v2/panel/sumstats_checksums.tsv
```

For each trait this leaves the data file and `<trait_id>.yaml` in `SUMSTATS` and a row in the checksum table. It takes the harmonised file if there is exactly one, and the submitted file otherwise. A trait that fails does not stop the others. A second run downloads only what is missing or changed. `--only a,b` restricts the run to these traits.

Do not go on to step 3 before the command ends with exit code 0: `panel fit` would read a file without a yaml on the build of the traits table, which for a harmonised file is wrong.

### Check the yaml files

- `columns` names the effect and the alleles you expect. In an old harmonised file these are the `hm_` columns.
- `build` is GRCh38 for a harmonised file. For a submitted file it is the build of the traits table; compare it with the file's `-meta.yaml` (`genome_assembly`, and `coordinate_system`, which must be 1-based).
- For a file with an odds ratio, `standard_error` must be that of log(OR), not of the odds ratio.

The command rewrites a yaml that holds `source:`. To keep an edit of yours, delete that line.

### When a trait failed

- **No or several files to take.** The message lists the names found. If the submitted file is the right one, add `--submitted <trait_id>`, and repeat that option on every later run, which would otherwise take the harmonised file again. Otherwise save the file as `SUMSTATS/<trait_id>.<ending>`, write its yaml, add its row to the checksum table by hand (`sha256sum`), and leave the trait out of later `fetch` runs with `--only`.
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

  A key that you leave out is read from the column of its GWAS-SSF name, if the file has one. In a file with `hm_` columns, name them for `beta`, `odds_ratio` and `eaf`, or the submitted columns are taken, which may be for the other allele. There is no key for a negative log10 p-value; with an effect and its standard error, `p` is not needed.
- **Another assembly than GRCh38 for a harmonised file.** Read its `-meta.yaml`; `--submitted` takes the other file.
- **A file is there and is not recorded.** The command did not touch it. Move it away if the command should fetch the trait.

## 3. Estimate the weights

```bash
uv run --extra bundle-build epispectra panel fit --traits design/v2/panel/panel_traits.tsv --sumstats-dir SUMSTATS --bundle WORK/bundle --genome HG38 --chain CHAIN --controls design/v2/panel/controls.tsv --reference-trait "Systemic lupus erythematosus" --out design/v2/panel
```

`--chain` is needed only if a file is on GRCh37: its yaml says so, or it has no `build` and the traits table does. The run writes `theta_frozen.json`, `panel_report.md` and `per_trait.tsv`, and rewrites `panel_traits.tsv` with the traits used, without the two extra columns of the candidates table. Note the time per trait in `design/v2/measurements/bundle_build.md`.

If a panel condition is violated, the command exits with 1 and estimates nothing. Stop there and decide as the table of the design spec says.

## 4. Look at the result, then freeze it

Read `panel_report.md`: the build used per file, `multiple_optima`, weights at a bound (a local weight is at most log 50 in size), the range of leave-one-out, the differences between ancestries, and the mean log marginal likelihood on the validation chromosomes against the uniform prior.

**Do not change the weights or the set of annotations after looking.** Write down anything unusual in the report.

Commit `theta_frozen.json`, `panel_report.md`, `panel_traits.tsv`, `per_trait.tsv` and `sumstats_checksums.tsv`, and record the commit hash and the sha256 of `theta_frozen.json` in `design/v2/measurements/decisions.md`. This commit has to come before V1 to V6 are computed for the first time.

## 5. Assemble the bundle again

```bash
mkdir -p WORK/stage/panel
cp design/v2/panel/theta_frozen.json WORK/stage/
cp design/v2/panel/panel_report.md design/v2/panel/per_trait.tsv WORK/stage/panel/
uv run epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only assemble --force --version 2.0.0-rc2
uv run epispectra bundle verify WORK/bundle
uv run python -c "from pathlib import Path; from epispectra.bundle.reader import Bundle; print(Bundle(Path('WORK/bundle')).theta_frozen().source)"
```

`verify` reports no problem, apart from components that may not be redistributed (see `BUILD.md`), and the last command shows `'local': 'panel'`. A bundle whose weights come from a panel is refused without the two files in `panel/`.
