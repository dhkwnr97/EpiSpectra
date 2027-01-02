# Building the annotation bundle

`epispectra bundle build` reads a source list (`SOURCES.tsv`) and the configuration beside it (`build.yaml`). It checks both completely before it downloads anything, so everything below has to be filled in first, also for a run of a few steps.

## Fill in

1. `SOURCES.tsv`: copy `SOURCES.draft.tsv` and fill in the five empty `bytes` cells (`scripts/v2/survey_bundle_sources.py` reads the sizes). Leave `redistribution` as the draft has it: on 2027-01-02 the project owner decided to publish the ENCODE-derived tables (`ccre`, `signals`, `e2g`) in the bundle, with citation, and the draft marks their rows `yes`. The ENCODE wording does not name redistribution and ENCODE was not asked (`design/v2/measurements/bundle_sources.md`). The `compartments` rows are in `SOURCES.compartments.tsv`, because no step builds them yet; a list that holds them is refused.
2. `biosamples.tsv`: one row per biosample with `biosample_id`, `name`, `ontology_id` and `organ` (may be empty). An id may hold letters, digits, `.`, `_` and `-`. Which marks a biosample has follows from the column tables. Columns `has_<mark>` with `true` or `false` may be added and are then compared with them.
3. `columns_<mark>.tsv`: `label` (as in the matrix) and `biosample_id`. At most one column per biosample and mark; a label that is not listed is skipped, a listed one that the matrix lacks is an error.
4. `e2g_files.tsv`: `accession_or_url` and `biosample_id`, one line for every `e2g` row of the source list.
5. `build.yaml`: every value marked UNCONFIRMED.

A biosample gets the same id in all tables; that is what joins its signals and its links. The log says how many have signals only, links only and both.

## Check at the build host

The start of a file is enough to see its layout:

```bash
curl -sL -r 0-20000000 MATRIX_URL | gzip -dc 2>/dev/null | head -n 2 | cut -c 1-400
curl -sL -r 0-20000000 MATRIX_URL | gzip -dc 2>/dev/null | head -n 1 | tr '\t' '\n' > labels.txt
curl -sL LINKS_URL | gzip -dc | head -n 3
awk -F'\t' '$1 == "e2g" {print $3 "\t" $2}' SOURCES.tsv
```

- Matrix: is there a header line, which column holds the row key, and is the key `EH38E...` (`key_kind: ccre`) or `EH38D...` (`rdhs`)? If the row keys or the column labels are in files of their own, add these as `signals` rows to the source list and name their URLs as `keys_file` (then without `key_column`) and `labels_file` beside `source`. Further tokens for a missing value go into `layout.missing`.
- rE2G: the header names, whether the gene column holds Ensembl ids, and the threshold. 0 keeps every link of the thresholded files.
- cCRE BED: six columns, with the accession `EH38E...` in the fifth and the class in the sixth.

## Run

```bash
uv run epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only genes,ccre,motifs
uv run epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only biosamples,signals
uv run epispectra bundle build --sources design/v2/bundle/SOURCES.tsv --work WORK --only e2g,theta,assemble --version 2.0.0-rc1
uv run epispectra bundle verify WORK/bundle
```

- `assemble` needs all other steps, `theta` included. Without `--only` all steps run.
- Finished steps are skipped as long as nothing they depend on has changed, and an interrupted build continues when the command is given again. An earlier step that has become out of date has to run before a later one.
- Each step records the polars, NumPy and zstd versions that wrote its files, and the recipe names them. An update of these libraries makes no step run again. If the steps do not agree, `assemble` stops and names the ones to run again with `--force`. The recipe's `built_with` is read at `assemble` from the records of the steps, so a library that is upgraded after the last step and before `assemble` is not noticed. An interrupted `signals` step starts from the beginning after an update.
- An assembled bundle is replaced only with `--force`; use it with `--only assemble`, because it repeats every selected step.
- To ship other prior weights, put them at `WORK/stage/theta_frozen.json` and assemble again. The step `theta` never overwrites that file. Weights from a panel also need `panel_report.md`, `panel_traits.tsv` and `per_trait.tsv` in `WORK/stage/panel/`, copied from `design/v2/panel/`; see `design/v2/panel/PANEL.md`.
- Read `WORK/build.log` for the counts: rows dropped by reason, unmatched matrix columns and missing values.
- The build records the sha256 of every source file that it downloads, and `assemble` writes it into the `SOURCES.tsv` and the manifest of the bundle, so that every user's download is checked against it. A `sha256` column in your own list is optional; a value in it is checked.
- Changing anything of the `signals` step after `delete_matrices: true` downloads the matrices again.

## Before publishing

If `redistribution` is not `yes` for every row of a component, the component is not in the bundle. Users build it with `epispectra bundle fetch --build-from-source` from the recipe in `build_recipe.json`. Their files are byte-identical to yours only with the same EpiSpectra and library versions. `bundle verify WORK/bundle` then reports these components as not built yet, which is expected.

To try that command yourself, give it a `--work` directory of its own: it refuses `WORK`, and `bundle build` refuses a directory that it has used. It marks its directory with `user_build.json`, which names the bundle directory, and removes the directory after the build unless `--keep-work` is given.
