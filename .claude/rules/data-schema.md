---
description: "Canonical parquet column schemas, directory layout, and Zarr key convention. All data I/O code must conform verbatim."
paths:
  - "src/data/**"
  - "src/io/**"
  - "src/features/**"
  - "src/ingest/**"
  - "tests/test_data*"
  - "tests/test_io*"
---

# Data Schema & Layout

<!-- last_reviewed: 2026-05-16 · owner: @user · update_when: docs/v2_03_data_sources.md §11 is revised, or a new data source is added to manifests/data_versions.yaml -->

Source of truth: `docs/v2_03_data_sources.md §11`. Adopt the layout exactly — all downstream code assumes these paths.

## Directory layout (fixed; do not rename without updating the blueprint)

```
epispectra_data/
├── manifests/
│   ├── data_versions.yaml       # pinned download dates, accessions, model versions
│   ├── checksums.sha256         # SHA256 of every raw file + Zarr store
│   ├── access_log.md            # audit trail for T3 controlled data
│   ├── run_log.md               # per-run record (seed, FLAML config, P1-P5)
│   ├── failed_runs.md           # entries failing P1-P5 sanity (NOT results)
│   └── liftover_failures.tsv    # hg19→hg38 drops
├── raw/                         # IMMUTABLE; ISO-dated download subfolders
│   ├── variant/{clinvar,gnomad,dbsnp,gwas}/
│   ├── epigenome/{encode,roadmap,chipatlas}/
│   ├── contact/{4dn,encode_hic,geo_gse130306}/
│   ├── methylation/{rosmap,godmc,ewas_catalog}/    # rosmap is T3, encrypted at rest
│   ├── annotation/{gencode,jaspar,hocomoco,fantom5,ensembl_regulatory,cadd,ucsc_conservation}/
│   ├── pathway/{kegg,reactome,string,go}/
│   └── disease_specific/{cellage,senequest,ad_knowledge_portal}/
├── interim/
│   ├── parquet/                 # per-source Polars-friendly conversions
│   ├── duckdb/epispectra.duckdb # central SQL query engine over all parquet
│   └── zarr/alphagenome_cache/  # see §Zarr key below
├── processed/
│   ├── features/{train,calibration,test}.parquet
│   ├── labels/ground_truth.parquet
│   └── splits/locus_groups.parquet     # GroupKFold mapping
└── artifacts/
    ├── lightgbm_final.txt       # native format
    ├── lightgbm_final.onnx      # for deployment
    └── mapie_calibrator.pkl
```

## Canonical parquet column schemas (use names verbatim)

### `variants`

| Column | Type | Notes |
|---|---|---|
| `variant_id` | `str` | `chr{N}_{pos}_{ref}_{alt}` (1-based, GRCh38) |
| `chromosome` | `str` | `chr1`…`chr22`, `chrX`, `chrY` |
| `position` | `int64` | 1-based |
| `ref` | `str` | reference allele |
| `alt` | `str` | alternate allele |
| `rsid` | `str?` | dbSNP rsID, nullable |
| `gnomad_maf` | `float64?` | MAF across populations |
| `phylop_100way` | `float32?` | mean over ±100 bp |
| `phastcons_100way` | `float32?` | mean over ±100 bp |
| `vep_consequence` | `str?` | top VEP consequence term |
| `clinvar_significance` | `str?` | if present |
| `source_dataset` | `str` | provenance tag |

### `epigenome_signal` (long format; one row per (variant, mark, tissue, bin))

| Column | Type | Notes |
|---|---|---|
| `variant_id` | `str` | |
| `tissue` | `str` | |
| `mark` | `str` | `H3K27ac`, `H3K9ac`, `ATAC`, `H3K9me3`, etc. |
| `bin_offset` | `int32` | bin index relative to variant; for 1 Mb window at 1 kb → `{−500, …, +499}` |
| `signal` | `float32` | |

### `contact_edges` (E-P graph per tissue)

| Column | Type | Notes |
|---|---|---|
| `tissue` | `str` | |
| `node_a` | `str` | regulatory-element ID |
| `node_b` | `str` | |
| `weight` | `float32` | KR-normalized contact count |
| `resolution_bp` | `int32` | typically 5000 or 10000 |

### `methylation_mqtl`

`variant_id`, `cpg_id`, `tissue`, `beta` (float32), `se` (float32), `p_value` (float64), `n_samples` (int32)

### `gwas_sumstats`

`study_id` (e.g. `GCST90027158`), `variant_id`, `effect_allele`, `other_allele`, `beta` (float64), `se` (float64), `p_value` (float64), `eaf` (float32), `n` (int32)

## Zarr cache key convention (AlphaGenome)

```
zarr/alphagenome_cache/{model_version}/{variant_id}/{tissue}/
    rna.zarr        # shape (1, num_bins)
    atac.zarr
    h3k27ac.zarr
    contact.zarr
```

- `model_version` comes from the AlphaGenome API response; pin in cache key + `manifests/data_versions.yaml`.
- Re-running with the same key returns the cached tensor.
- Every Zarr store gets a SHA256 line in `manifests/checksums.sha256`.

## Genome build (GRCh38 throughout)

- Any hg19 / GRCh37 source must be lifted over with UCSC `liftOver` + `hg19ToHg38.over.chain.gz`.
- Lifted records carry a `source_build` column.
- Failed liftovers are dropped and logged to `manifests/liftover_failures.tsv` — never silent drops.

## File-handling hygiene

- Never write to `epispectra_data/raw/`. After download it is immutable.
- Every leaf folder under `raw/<source>/<accession>/` has a `README.md` (provenance) and entries in `manifests/checksums.sha256`.
- Use **Polars** for parquet/CSV in code; **pandas** only as a last-resort interop layer with libraries that require DataFrames (and document why).
- Use **DuckDB** for cross-table SQL queries; never load all parquet into RAM.
- Use `scan_parquet` (lazy) where possible; materialize only when needed.

## Provenance README template (paste into each leaf folder)

```markdown
# <Accession>
- Source: <URL>
- Download date (ISO): 2026-MM-DD
- Downloader: <initials>
- Original filename(s): ...
- File format: <BED / VCF / mcool / ...>
- Genome build: GRCh38 (or GRCh37 with note)
- License: <CC-BY-4.0 / ENCODE DUA / NIH GDS / ...>
- Access tier: T1 / T2 / T3
- Pre-processing: <none / decompressed / lifted-over>
- SHA256: <see manifests/checksums.sha256>
```
