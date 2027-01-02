# Acceptance record of version 2.0

The criteria are the rows A1 to A13 of the design spec. Every verdict is `open` until the
evidence exists; the evidence column then names the file, the CI run and the commit.

The commands below are run from the repository root. The validation inputs are named in
`design/v2/validation/validate.yaml`, whose placeholders are filled in first, and one call of
`validate` writes one `validation_report.md` and one `acceptance.tsv` into its `--out`
directory. So judge A4 to A9 with one call:

```bash
uv run --extra dev epispectra validate --which v1,v2,v3,v4,v5,v6 --spec design/v2/validation/validate.yaml --out design/v2/validation/out
```

A2, A3 and A10 come from the run directory of the reference workload:

```bash
uv run python scripts/v2/reference_run_report.py RUN_DIR --out design/v2/measurements/reference_run.md
```

| ID | Criterion | How it is judged | Verdict | Evidence |
| --- | --- | --- | --- | --- |
| A1 | All tests of the statistical core and the integration tests pass on Windows and Linux. | The `test` job of `.github/workflows/ci.yml` (`uv run pytest -q -m "not live and not perf and not susie"`); the CI run of the release commit. | open | |
| A2 | The error of the ledger identity is at most 1e-9 for every candidate variant of the reference workload. | `reference_run_report.py`, line A2, in `reference_run.md`; M5 also stops a run that exceeds the limit. | open | |
| A3 | The reference workload finishes within 24 hours on the owner's desktop, and the measured time of every stage is recorded. | `reference_run_report.py`, line A3 and the stage table; `manifest.json` of the run. The report is made before `epispectra report` is run on the directory, which replaces the record of `m6`. | open | |
| A4 | Non-inferiority: on V1, the lower end of the 95% bootstrap interval of (AUPRC of the EpiSpectra prior minus AUPRC of AlphaGenome alone) is above -0.02. | `validate --which v1`; line A4 of `validation_report.md` and `acceptance.tsv`. | open | |
| A5 | Calibration: in V2 scenario S1, in each of the 5 PIP bins the share of variants that are causal lies inside the 99.8% binomial interval whose success probability is the mean PIP of the bin (about 99% over the 5 bins together). | `validate --which v2`; line A5 of `validation_report.md` and `acceptance.tsv`. | open | |
| A6 | In V2 scenario S3, the lower end of the 95% bootstrap interval of the difference (prior minus uniform) in the share of causal variants among those with PIP at least 0.9 is above -0.05. | `validate --which v2`; line A6 of `validation_report.md` and `acceptance.tsv`. | open | |
| A7 | In V6, over all loci of the reference workload: the lower end of the 95% locus bootstrap interval of the two-step mean log marginal likelihood difference, fixed - uniform, is at least 0. | `validate --which v6`; line A7 of `validation_report.md` and `acceptance.tsv`, which states this two-step criterion. Without `--holdout` it covers the loci outside chr8 and chr22; the hold-out run of the checklist covers all loci. | open | |
| A8 | In V3, the upper end of the 95% bootstrap interval of the difference in replication failure rate (prior minus uniform) is below 0.05. | `validate --which v3`; line A8 of `validation_report.md` and `acceptance.tsv`. | open | |
| A9 | At 3 or more of the 4 loci of V5, the class, context and gene of the card agree with the known mechanism. | A person judges. `validate --which v5` lays the cards beside `design/v2/validation/v5_expected.yaml`; `validation_report.md`. | open | |
| A10 | Peak memory is at most 24 GB and no GPU is used. | `reference_run_report.py`, line A10. A run records its memory but not GPU use, so the owner states it with `--gpu none` or `--gpu used`. The report is made before `epispectra report` is run on the directory, which replaces the record of `m6`. | open | |
| A11 | The secret tests pass, and outputs that hold AlphaGenome output carry the notice. | CI: `tests/integration/test_secrets.py` and the notice tests in `tests/m6/`. | open | |
| A12 | Fixed in advance: the panel estimate used odd-numbered autosomes only; the values and hashes of `theta_frozen` and `ag_transform` are in a commit made before V1 to V6 were first computed and have not changed since, or the reasons and the number of changes are recorded; the hold-out result on chr8 and chr22 is computed once, after the final confirmation. | Git history: `git log --follow -- design/v2/panel/theta_frozen.json` and the same for `design/v2/bundle/ag_transform.json`; the hashes, and the reasons of any change, in `design/v2/measurements/decisions.md`; `design/v2/measurements/holdout_log.tsv`. Neither file exists before there is something to record. | open | |
| A13 | The local weights of `theta_frozen` are the panel estimates, and `panel_report.md` and `panel_traits.tsv` are in the bundle. | `uv run epispectra bundle verify DIR` (for panel weights it requires `panel/panel_report.md` and `panel/per_trait.tsv`), and a look for `panel_traits.tsv` in the bundle, which `verify` does not require. | open | |

If A4 fails, there is no release. A change of the annotations or of the weights after a failed
A4 follows the procedure of A12. If A7 fails, the weights are not changed: the report says that
there is no evidence that the prior improves the fit for that trait, and the owner decides
about the release.

## Release checklist

The owner confirms each item.

- [ ] Licence: `pyproject.toml`, `CITATION.cff` and `LICENSE` say Apache-2.0.
- [ ] Authors: `CITATION.cff` and `design/v2/bundle/zenodo_metadata.json` name "EpiSpectra
      contributors"; replace this with the people to be credited. The `## License` section of
      `README.md` states the copyright holder.
- [ ] Repository address: `pyproject.toml` and `CITATION.cff` give the address that the
      release will be published at.
- [ ] The v1 files at the repository root (`INSTALL.md`, `configs/`): keep, move or delete.
- [ ] Authors and copyright: the copyright line of the licence section of `README.md` is kept
      from v1 unchanged; decide it together with the authors.
- [ ] The licence of the Zenodo record is chosen.
- [ ] Trial upload of `design/v2/bundle/zenodo_metadata.json` to Zenodo's sandbox
      (sandbox.zenodo.org) before the record is made.
- [ ] Hold-out run, once, after everything above and A1 to A13 are confirmed. Its results are
      reported separately, and no weight or annotation is changed because of them:
      `uv run --extra dev epispectra validate --which v1,v3,v6 --holdout --spec design/v2/validation/validate.yaml --out design/v2/validation/holdout`
- [ ] Zenodo record: its licence is set before it is published (the metadata file names none,
      and Zenodo then fills in a default); the citations in
      `design/v2/bundle/SOURCES.draft.tsv` are complete (the cCRE row names one paper only);
      the GWAS of the panel weights are credited; the DOI and the record number go into
      `src/epispectra/bundle/fetch.py` (`DEFAULT_RECORD`) and `README.md`; `bundle fetch` from
      the published record passes `bundle verify`.
- [ ] Tag `v2.0.0`, and the pull request, when the owner asks for them.
