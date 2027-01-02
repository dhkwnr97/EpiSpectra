# Changelog

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [2.0.0] - unreleased

EpiSpectra 2 is a command-line tool and Python library that takes GWAS summary statistics and
writes, for every locus, posterior inclusion probabilities and credible sets, an evidence
ledger that splits each posterior into its terms, and a mechanism card per likely variant. It
replaces the classifier of version 1. Version 1 is at commit `08f8a6d`, tag `v1-final`.

### Added

- The commands `init`, `doctor`, `bundle`, `run`, `report`, `validate` and `panel`.
- Single-signal fine-mapping with Wakefield approximate Bayes factors and a log-linear prior,
  with the uniform-prior result beside every result.
- The evidence ledger, mechanism classes, reliability flags, cards, locus reports and a run
  summary.
- AlphaGenome scores looked up from the Atlas or from the live model, with a local cache; a
  run without a backend needs no network.
- An annotation bundle (regulatory elements and their signals, enhancer-gene links, genes,
  motifs and fixed prior weights) with checksums and licences.
- Validation of the method (`validate`, items V1 to V6).
- An optional several-signal path with SuSiE-RSS (`finemap.method: susie_rss`).

### Changed

- AlphaGenome is queried for the candidate variants of the loci, and no model is trained on
  its output.
- The licence of the package metadata is Apache-2.0, as the `LICENSE` file says.
- The wavelet, Fourier and graph methods are no longer part of the core; they are kept in the
  `research` extra.

### Removed

- The MPRA-trained classifier with its training, feature, cross-validation, ablation,
  statistics and conformal prediction modules, and the v1 scripts.
- The v1 modules `data`, `ingest`, `reporting`, `alphagenome` and `facade`.
- `Dockerfile`, `docker-compose.yml` and the Conda `environment.yaml`.
- The v1 agent shell is not connected to version 2: importing it raises `ImportError`.
