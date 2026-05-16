# 03 — Data Sources & Raw-Data Schema

**Purpose of this file.** EpiSpectra is data-intensive: it composes variants, multi-tissue epigenomic tracks, chromatin contacts, methylation, and pathway knowledge. This file is the **practical collection manual** for a single researcher gathering data manually. For every database it documents (a) what data type is provided, (b) the access tier, (c) the file formats you will see on download, (d) what other researchers typically use it for, (e) what EpiSpectra specifically needs from it, and (f) URL.

The directory schema in §11 is the canonical layout — adopt it as-is so that all later code in `05_system_architecture.md` works without path translation.

---

## 1. Access Tiers (read this first)

| Tier | Meaning | Examples | Lead time |
|------|---------|----------|-----------|
| **T1 — Fully Open** | No registration; direct HTTP / FTP download | ENCODE, ClinVar, GWAS Catalog, KEGG, STRING, ChIP-Atlas, 4DN | minutes |
| **T2 — Free Registration** | Free account required (email confirmation only) | GEO programmatic access, Synapse (public portion), AlphaGenome API | hours |
| **T3 — Data Access Committee (DAC)** | Application + DUC (Data Use Certification) + IRB letter | ROSMAP individual-level, GTEx individual-level via dbGaP, UK Biobank | weeks to months |

EpiSpectra is **designed to be runnable on T1 + T2 alone** for senescence loci (using GSE130306 + public ENCODE/Roadmap/ChIP-Atlas tracks). T3 data improves AD-locus validation but is not strictly required for proof-of-concept.

---

## 2. Variant & Genome-Wide Association (GWAS) Data

### 2.1 GWAS Catalog (EBI)
- **URL:** `https://www.ebi.ac.uk/gwas/`
- **Access tier:** T1
- **Data type:** GWAS summary statistics (sumstats), study metadata, fine-mapped credible sets for some studies.
- **File formats:** TSV (sumstats), JSON (metadata), VCF (lead variants in some studies).
- **What others use it for:** Phenome-wide variant lookup; building polygenic risk scores; identifying loci for follow-up.
- **What EpiSpectra needs:**
  - Sumstats for Alzheimer's disease (AD): Bellenguez 2022 (the current largest meta-analysis), Wightman 2021, Kunkle 2019.
  - Senescence does not have a single GWAS; instead, use cellular-senescence-associated genes from CellAge (§9.1) and intersect with eQTLs.
- **Recommended accession to download first:** Bellenguez 2022 (`GCST90027158`).

### 2.2 Open Targets Platform
- **URL:** `https://platform.opentargets.org` and downloads at `https://platform.opentargets.org/downloads`
- **Access tier:** T1
- **Data type:** Integrated variant–trait–target associations, evidence types, drug targets. Open Targets Genetics was merged into the Platform in 2023.
- **File formats:** Parquet (recommended; native), JSON.
- **What others use it for:** Target identification for drug discovery; variant-to-gene (V2G) mapping; locus-to-gene scoring.
- **What EpiSpectra needs:** L2G (locus-to-gene) scores as an auxiliary feature; useful for sanity-checking fSuSiE credible sets.

### 2.3 ClinVar
- **URL:** `https://www.ncbi.nlm.nih.gov/clinvar/` (FTP: `https://ftp.ncbi.nlm.nih.gov/pub/clinvar/`)
- **Access tier:** T1
- **Data type:** Clinical interpretation of human variants (Pathogenic, Likely pathogenic, Benign, Likely benign, VUS — Variant of Uncertain Significance).
- **File formats:** VCF (`clinvar.vcf.gz`), XML, TSV.
- **What others use it for:** Variant classification benchmarks; ACMG-AMP curation; ground truth for pathogenicity classifiers.
- **What EpiSpectra needs:** Held-out non-coding ClinVar variants for the final benchmark (`06_validation_plan.md §Decision Criteria`). Filter to `clinvar_review_status ∈ {practice_guideline, reviewed_by_expert_panel, criteria_provided_multiple_submitters_no_conflicts}`.

### 2.4 dbSNP
- **URL:** `https://www.ncbi.nlm.nih.gov/snp/` (FTP: `https://ftp.ncbi.nlm.nih.gov/snp/`)
- **Access tier:** T1
- **Data type:** Variant identifiers (rsIDs), positions across genome builds, basic frequency info.
- **File formats:** VCF, JSON, BED.
- **What others use it for:** Variant ID harmonization; cross-database joins.
- **What EpiSpectra needs:** rsID ↔ `chr:pos:ref:alt` harmonization across GWAS sumstats and ENCODE.

### 2.5 gnomAD
- **URL:** `https://gnomad.broadinstitute.org/`
- **Access tier:** T1 (downloads via Google Cloud Storage / Azure are free and require no auth)
- **Data type:** Allele frequencies across populations; constraint metrics (LOEUF, pLI, missense Z); structural variants.
- **File formats:** VCF, Hail tables (`.ht`).
- **What others use it for:** Filtering out common variants in clinical pipelines; population stratification; constraint-based gene scoring.
- **What EpiSpectra needs:** Minor allele frequency (MAF) and population frequencies as covariates in the LightGBM feature table; constraint scores for the variant's host gene/element.

---

## 3. Epigenomic Tracks (ChIP-seq, ATAC-seq, DNase-seq, RNA-seq)

### 3.1 ENCODE (Encyclopedia of DNA Elements)
- **URL:** `https://www.encodeproject.org/`
- **Access tier:** T1
- **Data type:** ChIP-seq for >100 marks, ATAC-seq, DNase-seq, RNA-seq, Hi-C, eCLIP, across hundreds of tissues / cell lines / primary cells.
- **File formats:** BAM, BED narrowPeak/broadPeak, BigWig, FASTQ.
- **What others use it for:** Reference epigenome lookup; cell-type-specific functional element annotation; foundation-model training corpora.
- **What EpiSpectra needs:**
  - **For the DFT lens (Fourier):** ATAC-seq BigWig signal in target tissue, binned to 1 kb.
  - **For the wavelet lens via fSuSiE:** H3K9ac peaks (BED) and H3K27ac peaks.
  - **For variant–enhancer overlap:** cCRE (candidate cis-regulatory elements) BED file.
- **Recommended starter set:** Brain (cortex) ATAC + H3K27ac + H3K9ac for AD validation; IMR-90 fibroblast (proliferating + senescent) tracks for senescence.

### 3.2 Roadmap Epigenomics
- **URL:** `https://egg2.wustl.edu/roadmap/web_portal/`
- **Access tier:** T1
- **Data type:** 111 reference epigenomes (chromatin states from ChromHMM, histone marks, DNA methylation).
- **File formats:** BED (ChromHMM 15-state and 18-state), BigWig.
- **What others use it for:** Chromatin-state-based enrichment analysis; LDSC-SEG cell-type-specific heritability partitioning.
- **What EpiSpectra needs:** ChromHMM state at each variant as a categorical covariate.

### 3.3 ChIP-Atlas
- **URL:** `https://chip-atlas.org/`
- **Access tier:** T1
- **Data type:** Uniformly re-processed peaks from ALL public ChIP-seq / ATAC-seq in SRA (Sequence Read Archive) — over 600,000 experiments.
- **File formats:** BED (peaks), BigWig (fold-enrichment).
- **What others use it for:** When ENCODE does not have your exact factor × cell-type combination; transcription-factor-target enrichment tests.
- **What EpiSpectra needs:** Fill-in for tissue–mark combinations missing from ENCODE; particularly H3K9me3, H4K20me3 for senescence-associated heterochromatin foci (SAHF).

### 3.4 GEO (Gene Expression Omnibus) + ArrayExpress
- **URL:** `https://www.ncbi.nlm.nih.gov/geo/` and `https://www.ebi.ac.uk/biostudies/arrayexpress`
- **Access tier:** T1
- **Data type:** Primary deposition of every published functional genomics dataset.
- **File formats:** FASTQ (raw), SOFT/MINiML (metadata), often supplementary processed files (BED, BigWig).
- **What others use it for:** Reproducing published analyses; locating datasets cited in papers.
- **What EpiSpectra needs:**
  - **GSE130306** — Sati 2020 senescence Hi-C + ChIP (essential for the senescence case study).
  - **GSE111038** — KDM4 senescence data (referenced in `01 §3.1`).
  - Any tissue-specific mQTL studies not in ROSMAP.

### 3.5 IHEC (International Human Epigenome Consortium)
- **URL:** `http://ihec-epigenomes.org/`
- **Access tier:** T1
- **Data type:** Federated portal pointing to ENCODE, Roadmap, BLUEPRINT, DEEP, CEEHRC.
- **What EpiSpectra needs:** Use only if a tissue is missing from ENCODE/Roadmap directly (e.g. BLUEPRINT for immune cells).

---

## 4. Chromatin Contact (Hi-C / Micro-C / ChIA-PET)

### 4.1 4D Nucleome (4DN) Data Portal
- **URL:** `https://data.4dnucleome.org/`
- **Access tier:** T1
- **Data type:** Hi-C, Micro-C, ChIA-PET, SPRITE, GAM contact maps; processed `.hic` and `.mcool` files at multiple resolutions.
- **File formats:** `.hic` (Juicer), `.mcool` (cooler), `.pairs` (4DN pairs format).
- **What others use it for:** TAD calling; loop calling; building enhancer–promoter (E-P) contact graphs.
- **What EpiSpectra needs:** Tissue-matched Hi-C `.mcool` at 5 kb or 10 kb resolution for building the E-P graph $G$ used in the heat-kernel lens (`01 §4`).
- **Sample selection rule:** prefer Micro-C (higher resolution) over Hi-C when available; require ≥ 500 M valid contacts for stable graph construction.

### 4.2 ENCODE Hi-C (subset of 3.1)
- Same access as ENCODE. Search filter: assay = `Hi-C` or `intact Hi-C`.

### 4.3 3D Genome Browser
- **URL:** `http://3dgenome.fsm.northwestern.edu/`
- **Access tier:** T1
- **Data type:** Pre-computed TAD calls, A/B compartments, contact heatmaps; mostly visualization.
- **What EpiSpectra needs:** Cross-reference / sanity check; not primary input.

---

## 5. DNA Methylation & mQTL

### 5.1 ROSMAP (Religious Orders Study and Memory and Aging Project)
- **URL:** `https://adknowledgeportal.synapse.org/` (Synapse IDs `syn3164` and successor projects)
- **Access tier:** **T3** (DUC + IRB letter required; submit via Sage Bionetworks)
- **Data type:** Whole-genome methylation (Illumina 450K and EPIC arrays), mQTL summary statistics, paired with clinical AD phenotypes.
- **File formats:** IDAT (raw arrays), TSV (processed beta values), VCF.
- **What others use it for:** AD epigenome-wide association (EWAS); mQTL discovery in dorsolateral prefrontal cortex (DLPFC).
- **What EpiSpectra needs (when access is granted):** Raw mQTL sumstats for the fSuSiE wavelet lens on AD loci. Without access, substitute with GoDMC (§5.4).

### 5.2 GTEx (Genotype-Tissue Expression)
- **URL:** `https://gtexportal.org/` (open summary), dbGaP `phs000424` (controlled individual-level)
- **Access tier:** T1 (summary eQTL/sQTL); T3 (individual-level via dbGaP).
- **Data type:** eQTL and splicing-QTL across 49+ tissues; gene expression matrices.
- **What EpiSpectra needs:** Tissue-specific eQTL p-values for the variant; tissue expression context.

### 5.3 EWAS Atlas / EWAS Catalog
- **URL:** `https://ngdc.cncb.ac.cn/ewas/` and `http://www.ewascatalog.org/`
- **Access tier:** T1
- **Data type:** Curated published EWAS associations (CpG ↔ trait).
- **What EpiSpectra needs:** Sanity check whether candidate variant locus harbors a previously-reported disease-associated CpG.

### 5.4 GoDMC (Genetics of DNA Methylation Consortium)
- **URL:** `http://www.godmc.org.uk/`
- **Access tier:** T1 (mQTL summary statistics in blood)
- **Data type:** Genome-wide mQTL sumstats from 27,000+ individuals (whole blood).
- **What EpiSpectra needs:** Tissue-mismatched but large-N mQTL when brain mQTL (ROSMAP) is unavailable. **Note tissue mismatch in any downstream conclusion.**

### 5.5 TCGA Methylation (legacy)
- **URL:** GDC portal `https://portal.gdc.cancer.gov/`
- **Access tier:** T1 (open level)
- **What EpiSpectra needs:** Optional cross-disease validation (cancer epigenome) in extended ablations.

---

## 6. Variant Functional & Conservation Annotation

### 6.1 Ensembl VEP (Variant Effect Predictor)
- **URL:** `https://www.ensembl.org/info/docs/tools/vep/`
- **Access tier:** T1 (REST API or download)
- **Data type:** Consequence terms, gene/transcript mapping, regulatory feature overlap.
- **What EpiSpectra needs:** Run VEP on every candidate variant; keep the regulatory-feature column.

### 6.2 CADD (Combined Annotation Dependent Depletion)
- **URL:** `https://cadd.gs.washington.edu/`
- **Access tier:** T1 (academic download)
- **Data type:** Pre-computed CADD scores for every possible SNV in the genome.
- **What EpiSpectra needs:** PHRED-scaled CADD score as a single auxiliary feature; do not rely on it for non-coding variants beyond a baseline.

### 6.3 PhastCons / PhyloP (UCSC)
- **URL:** `https://genome.ucsc.edu/` → Downloads → 30-way / 100-way Multiz alignments.
- **Access tier:** T1
- **Data type:** Per-base conservation scores across vertebrates.
- **File format:** BigWig.
- **What EpiSpectra needs:** Mean PhyloP and PhastCons over the variant's ±100 bp window.

---

## 7. Transcription-Factor & Regulatory-Element Annotation

### 7.1 JASPAR
- **URL:** `https://jaspar.genereg.net/`
- **Access tier:** T1
- **Data type:** Curated transcription-factor binding-site matrices (Position Weight Matrices, PWMs).
- **File format:** MEME, TRANSFAC, raw matrix.
- **What EpiSpectra needs:** Motif-disruption score for variants overlapping TF binding sites (auxiliary feature).

### 7.2 HOCOMOCO
- **URL:** `https://hocomoco11.autosome.org/`
- **Access tier:** T1
- **What EpiSpectra needs:** Alternative motif source; cross-validate JASPAR hits.

### 7.3 FANTOM5
- **URL:** `https://fantom.gsc.riken.jp/5/`
- **Access tier:** T1
- **Data type:** CAGE-defined promoters and enhancers across hundreds of cell types.
- **File format:** BED (enhancers, promoters).
- **What EpiSpectra needs:** Enhancer / promoter overlap annotation for the variant; nodes of the E-P graph (`04_statistical_protocols.md`).

### 7.4 Ensembl Regulatory Build
- **URL:** `https://www.ensembl.org/info/genome/funcgen/regulatory_build.html`
- **Access tier:** T1
- **What EpiSpectra needs:** Regulatory feature class (`promoter`, `enhancer`, `CTCF-binding`, etc.) as a categorical covariate.

### 7.5 GENCODE
- **URL:** `https://www.gencodegenes.org/`
- **Access tier:** T1
- **Data type:** Comprehensive gene annotation (genes, transcripts, exons, UTRs).
- **File format:** GFF3, GTF.
- **What EpiSpectra needs:** Authoritative gene coordinates for variant-to-gene assignment. Pin version (e.g. v45 for hg38).

---

## 8. Pathway & Knowledge Bases (for the LLM Shell)

These feed the **Knowledge MCP servers** in the usability shell (`05_system_architecture.md §Knowledge MCPs`), not the scientific core.

### 8.1 KEGG
- **URL:** `https://www.genome.jp/kegg/` (REST: `https://rest.kegg.jp/`)
- **Access tier:** T1 (free academic via REST; bulk download requires license)
- **Data type:** Curated pathway maps, gene-pathway membership, drug targets.
- **What EpiSpectra needs:** Pathway context for the gene affected by the variant; surfaced by the PydanticAI agent.

### 8.2 Reactome
- **URL:** `https://reactome.org/`
- **Access tier:** T1 (open data)
- **Data type:** Hand-curated pathway hierarchy.
- **What EpiSpectra needs:** Cross-source pathway lookup alternative to KEGG.

### 8.3 STRING
- **URL:** `https://string-db.org/`
- **Access tier:** T1
- **Data type:** Protein–protein interaction networks with evidence channels (experimental, database, text-mining, coexpression).
- **What EpiSpectra needs:** Network neighbors of the variant-affected gene; surfaced by the agent.

### 8.4 Gene Ontology (GO)
- **URL:** `http://geneontology.org/`
- **Access tier:** T1
- **What EpiSpectra needs:** Functional annotation for narrative generation.

### 8.5 PubMed / PMC (PubMed Central)
- **URL:** `https://pubmed.ncbi.nlm.nih.gov/` (E-utilities API)
- **Access tier:** T1 (E-utilities, with rate limits; T2 if using API key)
- **What EpiSpectra needs:** Literature evidence for a variant or gene, surfaced by the agent via the PubMed MCP.

---

## 9. Disease-Specific Datasets (Validation Cases)

### 9.1 Cellular Senescence

| Resource | URL | Tier | What it provides | EpiSpectra use |
|----------|-----|------|------------------|----------------|
| **CellAge** | `https://genomics.senescence.info/cells/` | T1 | Curated senescence-associated genes | Positive-label gene list |
| **SeneQuest** | `https://senequest.net/` | T1 | Senescence-modulating gene database | Cross-source verification |
| **GenAge** | `https://genomics.senescence.info/genes/` | T1 | Human aging-related genes | Auxiliary gene set |
| **SASP Atlas** | `http://www.saspatlas.com/` | T1 | Senescence-associated secretory phenotype proteins | Secretome context |
| **GSE130306** | GEO accession | T1 | Sati 2020 Hi-C + ChIP-seq in proliferating vs. senescent IMR-90 | **Primary senescence dataset** |

### 9.2 Alzheimer's Disease (AD)

| Resource | URL | Tier | What it provides |
|----------|-----|------|------------------|
| **AD Knowledge Portal** | `https://adknowledgeportal.synapse.org/` | T2 (catalog) / T3 (individual-level) | Catalog of ROSMAP, MAYO, MSBB datasets |
| **Bellenguez 2022 sumstats** | GWAS Catalog `GCST90027158` | T1 | Largest AD meta-analysis sumstats |
| **AlzData** | `http://www.alzdata.org/` | T1 | Integrated AD multi-omics |

---

## 10. AlphaGenome (the substrate model, not a database)

- **Access:** Google DeepMind API. Free tier with rate limits; institutional access via Google Cloud. T2 (requires API key).
- **What EpiSpectra needs:** Per-variant inference on a 1 Mb window across configured modalities (RNA-seq fold-change, ATAC, H3K27ac, contact). Outputs are **modality-specific log-fold-changes, NOT probabilities** (see `04_statistical_protocols.md §Pitfall P5`).
- **Caching strategy:** All inferences are stored to a Zarr store keyed by `(variant_id, tissue, model_version)`. Re-running with the same key returns the cached tensor. See §11.3.
- **Pinning:** record `model_version` string in the cache filename and in `manifests/data_versions.yaml`.

---

## 11. Canonical Raw-Data Directory Schema

> **Adopt this layout exactly.** All later code in `05_system_architecture.md` assumes these paths.

```
epispectra_data/
├── README.md                          # Overall lab notebook entry
├── manifests/
│   ├── data_versions.yaml             # Authoritative version registry (§11.5)
│   ├── checksums.sha256               # SHA256 of every raw file
│   └── access_log.md                  # Audit trail for T3 controlled data
├── raw/                               # IMMUTABLE — never edit after download
│   ├── variant/
│   │   ├── clinvar/
│   │   │   └── 2026-05-15/            # ISO download date
│   │   │       ├── clinvar.vcf.gz
│   │   │       ├── clinvar.vcf.gz.tbi
│   │   │       └── README.md          # Provenance: URL, date, SHA256
│   │   ├── gnomad/v4.1/
│   │   ├── dbsnp/b156/
│   │   └── gwas/
│   │       ├── ad_bellenguez_2022/    # one folder per study
│   │       │   ├── GCST90027158_buildGRCh38.tsv.gz
│   │       │   └── README.md
│   │       └── ...
│   ├── epigenome/
│   │   ├── encode/
│   │   │   └── ENCSR000ABC/           # one folder per ENCODE accession
│   │   │       ├── peaks.bed.gz
│   │   │       ├── signal.bigwig
│   │   │       └── metadata.json      # ENCODE-provided JSON
│   │   ├── roadmap/
│   │   │   └── E007_DLPFC/            # epigenome ID
│   │   │       ├── 15_state_segmentation.bed.gz
│   │   │       └── README.md
│   │   └── chipatlas/
│   │       └── SRX{accession}/
│   ├── contact/
│   │   ├── 4dn/
│   │   │   └── 4DNESxxxxx/            # 4DN accession
│   │   │       ├── contact_map.mcool
│   │   │       └── metadata.json
│   │   ├── encode_hic/
│   │   └── geo_gse130306/             # Sati senescence
│   ├── methylation/
│   │   ├── rosmap/                    # ⚠ T3 controlled — encrypted at rest
│   │   │   └── syn{number}/
│   │   ├── godmc/
│   │   └── ewas_catalog/
│   ├── annotation/
│   │   ├── gencode/v45/
│   │   │   └── gencode.v45.annotation.gff3.gz
│   │   ├── jaspar/2024/
│   │   ├── hocomoco/v12/
│   │   ├── fantom5/
│   │   ├── ensembl_regulatory/
│   │   ├── cadd/v1.7/
│   │   └── ucsc_conservation/
│   │       ├── phastCons100way.bw
│   │       └── phyloP100way.bw
│   ├── pathway/
│   │   ├── kegg/                      # Cached REST snapshots
│   │   ├── reactome/
│   │   ├── string/v12/
│   │   └── go/
│   └── disease_specific/
│       ├── cellage/
│       ├── senequest/
│       ├── ad_knowledge_portal/
│       └── ...
├── interim/                           # Processed but not feature-ready
│   ├── parquet/                       # Per-source Polars-friendly conversions
│   │   ├── encode_peaks_hg38.parquet
│   │   ├── clinvar_noncoding.parquet
│   │   └── ...
│   ├── duckdb/
│   │   └── epispectra.duckdb          # Central query engine over all parquet
│   └── zarr/
│       └── alphagenome_cache/
│           ├── senescence_loci/
│           │   └── {model_version}/   # one zarr per AlphaGenome version
│           └── ad_loci/
├── processed/                         # Final feature-ready tables
│   ├── features/
│   │   ├── train.parquet              # Training fold variants
│   │   ├── calibration.parquet        # Conformal calibration variants
│   │   └── test.parquet               # Chromosome-holdout test variants
│   ├── labels/
│   │   └── ground_truth.parquet
│   └── splits/
│       └── locus_groups.parquet       # GroupKFold mapping
└── artifacts/                         # Trained models
    ├── lightgbm_final.txt             # LightGBM native format
    ├── lightgbm_final.onnx            # ONNX export for deployment
    └── mapie_calibrator.pkl
```

### 11.1 Canonical Parquet column schemas (use these column names verbatim)

**`variants`** (one row per candidate variant):

| Column | Type | Description |
|--------|------|-------------|
| `variant_id` | `str` | `chr{N}_{pos}_{ref}_{alt}` (1-based, GRCh38) |
| `chromosome` | `str` | `chr1` … `chr22`, `chrX`, `chrY` |
| `position` | `int64` | 1-based start |
| `ref` | `str` | reference allele |
| `alt` | `str` | alternate allele |
| `rsid` | `str?` | dbSNP rsID (nullable) |
| `gnomad_maf` | `float64?` | MAF across populations |
| `phylop_100way` | `float32?` | mean over ±100 bp |
| `phastcons_100way` | `float32?` | mean over ±100 bp |
| `vep_consequence` | `str?` | top VEP consequence term |
| `clinvar_significance` | `str?` | if present in ClinVar |
| `source_dataset` | `str` | provenance tag |

**`epigenome_signal`** (long format; one row per (variant, mark, tissue, bin)):

| Column | Type |
|--------|------|
| `variant_id` | `str` |
| `tissue` | `str` |
| `mark` | `str` (e.g. `H3K27ac`, `H3K9ac`, `ATAC`, `H3K9me3`) |
| `bin_offset` | `int32` (bin index relative to variant, $\in \{-500, …, +499\}$ for 1 Mb window at 1 kb) |
| `signal` | `float32` |

**`contact_edges`** (E-P graph edges per tissue):

| Column | Type |
|--------|------|
| `tissue` | `str` |
| `node_a` | `str` (regulatory-element ID) |
| `node_b` | `str` |
| `weight` | `float32` (KR-normalized contact count or similar) |
| `resolution_bp` | `int32` |

**`methylation_mqtl`**:

| Column | Type |
|--------|------|
| `variant_id` | `str` |
| `cpg_id` | `str` (e.g. Illumina `cg00000029`) |
| `tissue` | `str` |
| `beta` | `float32` |
| `se` | `float32` |
| `p_value` | `float64` |
| `n_samples` | `int32` |

**`gwas_sumstats`**:

| Column | Type |
|--------|------|
| `study_id` | `str` (e.g. `GCST90027158`) |
| `variant_id` | `str` |
| `effect_allele` | `str` |
| `other_allele` | `str` |
| `beta` | `float64` |
| `se` | `float64` |
| `p_value` | `float64` |
| `eaf` | `float32` (effect allele frequency) |
| `n` | `int32` |

### 11.2 `manifests/data_versions.yaml` (template)

```yaml
# Pin every external data source. Update only on intentional refresh.
download_dates_iso:
  clinvar: 2026-05-15
  gnomad: 2026-04-30
  bellenguez_2022: 2026-05-10

versions:
  gencode: v45
  jaspar: 2024
  hocomoco: v12
  string: v12.0
  cadd: v1.7
  gnomad: v4.1
  alphagenome_model: alphagenome-1.0.2

accessions:
  senescence_hic: GSE130306
  ad_gwas: GCST90027158
  encode_brain_atac: [ENCSR123ABC, ENCSR456DEF]

checksums_file: manifests/checksums.sha256
```

### 11.3 Zarr cache key convention (AlphaGenome)

Cache entries are keyed by `(variant_id, tissue, model_version)`:

```
zarr/alphagenome_cache/{model_version}/{variant_id}/{tissue}/
    rna.zarr          # shape: (1, num_bins)
    atac.zarr
    h3k27ac.zarr
    contact.zarr
```

A SHA256 of each Zarr store is recorded in `manifests/checksums.sha256`.

### 11.4 SHA256 record format

Every file in `raw/` and every Zarr store in `interim/zarr/` has a line in `manifests/checksums.sha256`:

```
<sha256>  <relative_path_from_epispectra_data_root>
```

Generated by:

```bash
find raw/ interim/zarr/ -type f -exec sha256sum {} \; > manifests/checksums.sha256
```

### 11.5 Provenance README inside each leaf folder

Every leaf folder under `raw/*/<source>/<accession>/` contains a `README.md` with at minimum:

```markdown
# <Accession>
- Source: <URL>
- Download date (ISO): 2026-05-15
- Downloader: <your initials>
- Original filename(s): ...
- File format: <BED narrowPeak / VCF / mcool / ...>
- Genome build: GRCh38 (or GRCh37 with note)
- License: <e.g. CC-BY-4.0 / ENCODE Data Use / NIH GDS>
- Access tier: T1 / T2 / T3
- Notes on pre-processing: <none / decompressed / liftOver-ed>
- SHA256: <see manifests/checksums.sha256>
```

---

## 12. Genome-Build Harmonization (mandatory)

Mixing GRCh37 (hg19) and GRCh38 (hg38) is a recurrent failure mode. EpiSpectra works in **GRCh38 throughout**.

- Any GRCh37 source must be lifted over with UCSC `liftOver` plus the appropriate chain file (`hg19ToHg38.over.chain.gz`).
- Lifted records are stored in `interim/parquet/` with a column `source_build` recording the original build.
- Variants that fail liftOver (`liftOver` returns no mapping or maps to a different chromosome) are dropped and logged.

---

## 13. Minimal Starter Set (Week 1)

To produce the Day-1 smoke test in `07_reproducibility_and_execution.md §Week 1`, download only:

1. **ClinVar VCF** (T1, ~200 MB) — for held-out validation labels.
2. **GSE130306** (T1, ~10 GB) — Sati senescence Hi-C + ChIP.
3. **ENCODE IMR-90 ATAC + H3K27ac BigWig** (T1, ~2 GB) — for DFT lens prototyping.
4. **GENCODE v45 GFF3** (T1, ~50 MB) — gene coordinates.
5. **gnomAD v4.1 genomes sites VCF, chr1** (T1, ~5 GB) — single-chromosome MAF lookup test.

Total: ~17 GB. Everything else can be added incrementally.

---

## 14. Cross-Reference Map

| If you need… | Go to |
|---------------|-------|
| Statistical pitfalls (LD mismatch, exchangeability, spectral leakage) | `04_statistical_protocols.md` |
| How features are assembled from these raw sources | `05_system_architecture.md §L1–L4` |
| Train/calibration/test split protocol | `04_statistical_protocols.md §Data Splitting Protocol` |
| Reproducibility manifest (software pins, seeds) | `07_reproducibility_and_execution.md` |

---

*Next: `04_statistical_protocols.md` for required statistical mitigations (Pitfalls P1–P5) and hyperparameter defaults.*
