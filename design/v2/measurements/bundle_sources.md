# Bundle source survey (Task 3)

All pages and API answers below were read on 2027-01-01. The survey was done with web scrape and search tools, because the development machine's shell cannot reach the data hosts. `scripts/v2/survey_bundle_sources.py` has therefore not been run against the network; it is tested only against hand-made answers.

Each number is marked **[read]** (taken from a page or API answer, or summed from one) or **[est]** (estimated, with the method). GB means 10^9 bytes. Sizes that a web listing or page shows rounded, with K, M or G, are marked "rounded". Their unit base is not stated: this document writes them as shown, and where one enters a sum it reads M as 10^6 and gives the 1024-based reading beside it. Directory listings are probably 1024-based (938M would then be about 984 million bytes).

## Decisions in brief

1. **P15 triggers.** H3K4me1 and H3K27me3 fold-change bigWigs are over 300 GB under every file selection tried. Both stay null in bundle 2.0.
2. **Build from ENCODE's cCRE signal matrices, not bigWigs.** DNase, H3K4me3, H3K27ac and CTCF matrices exist (28.6 GB together). There is none for ATAC, H3K4me1 or H3K27me3.
3. **Owner decision needed on redistribution.** The ENCODE wording permits download, analysis and publication of results without restrictions, but does not name redistribution. By the "do not guess" rule every ENCODE-derived row is `unknown`, which under the plan (Task 20) keeps cCREs, signals, links and compartments out of the published bundle. See question 4.

   **Decided, 2027-01-02 00:48 UTC, by the project owner.** The question was whether the tables derived from ENCODE data may be included in the bundle that is published on Zenodo; the answer is **include them, with citation** (not chosen: ask ENCODE first; do not redistribute). The recommendation given with the question was Claude's reading of the ENCODE wording, not legal advice. Not established: the wording still does not name redistribution, ENCODE was not asked, and the wenglab pages that serve the cCRE BED state no licence. In `SOURCES.draft.tsv` the `ccre` (1), `signals` (4) and `e2g` (1,460) rows are now `redistribution` = `yes`, with their `license` cells unchanged; `SOURCES.compartments.tsv` is unchanged. The rest of this survey describes the state before the decision.

## 1. cCRE registry

- Current: Registry V4. No V5 was seen. **[read]** SCREEN site release r3.2026.4. Registry paper: Moore et al., Nature 2026, doi:10.1038/s41586-025-09909-9.
- Human cCREs: **2,348,854** in 1,888 cell types. **[read]**
- Eight classes. **[read]** The counts sum to 2,348,854 (checked).

| Class | Count |
|---|---|
| PLS | 47,532 |
| pELS | 249,464 |
| dELS | 1,469,205 |
| CA-CTCF | 126,034 |
| CA-H3K4me3 | 79,246 |
| CA-TF | 26,102 |
| CA | 245,985 |
| TF | 105,286 |

- File: `https://downloads.wenglab.org/Registry-V4/GRCh38-cCREs.bed`, 129.1 MB rounded. **[read]** CTCF binding is a separate file, `https://downloads.wenglab.org/GRCh38-cCREs.CTCF-bound.bed` (948,642 elements, 63.0 MB rounded). **[read]**
- The ENCODE portal's "all" cCRE annotation is the old version 2 set, so take the wenglab file.
- URLs: https://screen.wenglab.org/downloads , https://screen-v4.wenglab.org/downloads , https://screen.wenglab.org/about , https://screen.wenglab.org/about/versions

## 2. Per-biosample, per-cCRE signal matrices

**They exist** for four of the six marks. ENCODE annotation type "regulatory elements signal matrix": 10 annotations for GRCh38, 5 for V4 and 5 for V3. **[read]** Lab: Weng. The V4 files were created 2023-02-17.

| Mark | Signal matrix (bytes) | md5 | z-score matrix (bytes) |
|---|---|---|---|
| DNase | ENCFF434ORT, 13,345,844,746 | 2fe3f34b0e79444eb1c1b28036e9df9a | ENCFF833CSA, 32,592,051,901 |
| H3K4me3 | ENCFF015SIE, 6,256,009,092 | 6ea37ddedef3a548d2af91d1606ac5a2 | ENCFF508PCP, 15,445,847,306 |
| H3K27ac | ENCFF701TDA, 5,780,686,463 | e4aa08414cb597c42db5885ca5b2a4f6 | ENCFF560UZM, 14,452,634,612 |
| CTCF | ENCFF590RSL, 3,193,771,642 | fbc4e8a518b8bf1765e52ef37103aece | ENCFF392IXG, 8,040,888,037 |

- All **[read]**. Signal matrices total 28,576,311,943 bytes (28.6 GB); z-score matrices 70,531,421,856 bytes (70.5 GB).
- URL form: `https://www.encodeproject.org/files/ENCFF434ORT/@@download/ENCFF434ORT.txt.gz`
- The bundle's quantile is a rank within one biosample and mark, so the signal matrices are enough. **[est]** (The z-scores are described as a within-biosample transform; that they keep the rank order was not verified.)
- A fifth V4 matrix (transcription factor peaks, ENCFF257UKO, 122,739,576 bytes) is not needed.
- **Not readable without downloading:** the number of columns (biosamples), what the column labels are, and which accession identifies the rows. The two format documents attached to ENCFF434ORT answer HTTP 403. The matrices date from February 2023, so confirm that their rows match the 2,348,854-element BED. The about page says cCREs found only with multi-mapping reads have no signal.
- URLs: https://www.encodeproject.org/search/?type=Annotation&annotation_type=regulatory+elements+signal+matrix&assembly=GRCh38 , https://www.encodeproject.org/files/ENCFF434ORT/?format=json

## 3. bigWig counts and sizes (GRCh38, released)

Histone and CTCF rows are "fold change over control"; DNase is "read-depth normalized signal"; ATAC is "fold change over control". "One per experiment" takes the file marked preferred_default, else the one with the most replicates, else the largest; that rule is ours, not ENCODE's.

| Mark | Files | All files (bytes) | Experiments | Biosample terms | One per experiment (bytes) |
|---|---|---|---|---|---|
| H3K4me1 | 1,476 | 1,817,476,419,947 | 561 | 217 | 804,377,880,312 |
| H3K27me3 | 1,518 | 1,687,055,022,935 | 587 | 219 | 777,474,992,101 |
| H3K27ac | 1,494 | 1,619,634,652,443 | 623 | 213 | 706,478,269,174 |
| H3K4me3 | 2,011 | 1,528,979,821,638 | 706 | 257 | 605,394,950,870 |
| CTCF | 1,307 | 1,162,899,356,345 | 457 | 168 | 501,604,783,423 |
| DNase | 6,712 | 3,305,630,856,609 | 3,144 | 447 | 1,589,260,072,719 |
| ATAC | 841 | 919,095,960,012 | 464 | 206 | 659,979,747,300 |

All **[read]** (sums over the API's `file_size`).

**P15 verdict for H3K4me1 plus H3K27me3:**

| Selection | Bytes | Times 300 GB |
|---|---|---|
| All files | 3,504,531,442,882 | 11.7 |
| One per experiment | 1,581,852,872,413 | 5.3 |
| Smallest file per biosample term (the least possible that covers every term) | 364,098,935,800 | 1.2 |

The last row is 188,003,681,591 (H3K4me1) plus 176,095,254,209 (H3K27me3): each mark alone would fit, the two together do not. P15 speaks of the two marks' raw data, so **both are null in bundle 2.0**. At one file per experiment, 48 hours would need 9.2 MB/s of sustained download alone. **[est]** (1,581,852,872,413 / 172,800 s).

URL pattern (change `target.label`): https://www.encodeproject.org/search/?type=File&file_format=bigWig&assembly=GRCh38&output_type=fold+change+over+control&target.label=H3K4me1&status=released . DNase: `output_type=read-depth+normalized+signal&assay_title=DNase-seq`. ATAC: `assay_title=ATAC-seq`.

## 4. ENCODE-rE2G thresholded predictions

- Location: ENCODE portal annotations, type "element gene regulatory interaction predictions", software `distal-regulation-encode_re2g`: **1,460 annotation sets, 369 biosample terms**, released 2025-04-24. **[read]**
- Thresholded links, BED: 2,920 files, 14,216,993,822 bytes. **[read]** One file per set is marked preferred_default: 1,460 files, **5,110,279,843 bytes (5.11 GB)**, 2,737,009 to 18,392,229 bytes each. **[read]**
- The preferred file checked (ENCFF781YPO) was submitted from the `dhs_only` ENCODE-rE2G model. The other file of each set is about the ABC model (9,106,713,979 bytes in total). That all preferred files are `dhs_only` is **[est]** from this one example.
- Unthresholded preferred files: 466,190,063,564 bytes. Not needed.
- The paper (https://www.nature.com/articles/s41586-026-10781-4 , article licence CC BY 4.0) reports 92,176,227 links over 1,458 biosamples and 369 cell types, with the threshold at 70% recall on the CRISPR training data. **[read]** The portal has 1,460 sets; the difference of two is unexplained.
- **Redistribution: `unknown`.** The wording, at https://www.encodeproject.org/help/citing-encode/ (updated 2019-01-30) and https://registry.opendata.aws/encode-project/ : "External data users may freely download, analyze and publish results based on any ENCODE data without restrictions." It does not name redistribution of the files. The paper's CC BY covers the article, not the portal files.
- The owner can settle it: either decide that the sentence covers a bundle of derived tables, or ask ENCODE (encode-help@lists.stanford.edu, listed on the AWS page). The same answer applies to cCRE signals and compartments. The cCRE BED comes from wenglab, whose pages state no licence, so ask about it too.
- **What `unknown` or `no` means under the plan** (Task 20): those rows are not put into the published bundle. `bundle_manifest.json` lists them under `fetch_from_source`, and `bundle fetch` (with the same conversion code as `bundle build`) downloads them from their source and converts them on the user's machine. As the TSV stands, each user would download about **33.8 GB** for the cCRE BED, the four signal matrices and the preferred rE2G files (33,815,691,786 bytes, taking the BED's rounded 129.1 MB as 10^6; 33.8 GB either way), plus 0.25 GB if compartments are wanted. P7 aimed at a download of about 2 GB. The hg38 FASTA and chain file are fetched from UCSC with `--reference` in any case (P2).
- Search URL: https://www.encodeproject.org/search/?type=Annotation&annotation_type=element+gene+regulatory+interaction+predictions&assembly=GRCh38&status=released&software_used.software.name=distal-regulation-encode_re2g

## 5. GENCODE

- Current release: **50** (GRCh38.p14). **[read]** Pin release 50.
- File: `https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/gencode.v50.basic.annotation.gtf.gz`, 76M rounded, listing dated 2026-06-09. **[read]** An `MD5SUMS` file is in the same folder. The comprehensive file is 119M rounded.
- Terms: EMBL-EBI, which hosts the files (revised 2026-10-14, https://www.ebi.ac.uk/about/terms-of-use): "EMBL-EBI itself places no additional restrictions on the use or redistribution of the data available via its Data Resources and Tools other than those provided by the original data owners, unless otherwise specified in these Terms of Use." The data owner's own statement, "All the GENCODE project data is open access" (https://www.gencodegenes.org/pages/data_access.html), adds no restriction on that page. Redistribution: `yes`.
- Why this differs from ENCODE: the EMBL-EBI sentence names redistribution; the ENCODE sentence (question 4) does not. The same page warns that third parties may claim rights in contributed data and expects attribution. Nothing restrictive was found, so GENCODE is not part of the owner's question.
- URLs: https://www.gencodegenes.org/human/ , https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_50/

## 6. JASPAR

- Release: **JASPAR 2026**. CORE vertebrates non-redundant: **1,019 matrices** (879 in the previous release). **[read]**
- License: **CC BY 4.0** (site metadata on the downloads and FAQ pages). Redistribution: `yes`.
- File: `https://jaspar.elixir.no/download/data/2026/CORE/JASPAR2026_CORE_vertebrates_non-redundant_pfms_jaspar.txt`. Size not shown.
- URLs: https://jaspar.elixir.no/downloads/ , https://jaspar.elixir.no/api/v1/matrix/?collection=CORE&tax_group=vertebrates&version=latest&release=2026&page_size=1&format=json , paper http://fulir.irb.hr/11297/1/gkaf1209.pdf (doi:10.1093/nar/gkaf1209)

## 7. A/B compartments

**Processed data exists**, so `compartments.parquet` can be built (it stays optional).

- ENCODE output type "genome compartments", bigWig, GRCh38, released: 1,064 files, 2,089,085,431 bytes (the assay facet lists intact Hi-C 564, in situ Hi-C 364 and dilution Hi-C 24, which leaves 112 without a listed assay). **[read]**
- preferred_default only: **97 files, 246,463,656 bytes**, 86 experiments, 47 biosample terms. **[read]** These are the 97 rows of `SOURCES.compartments.tsv`; they are kept out of the draft because no build step makes them yet.
- Not checked: bin size, and what the sign of the value means.
- URL: https://www.encodeproject.org/search/?type=File&assembly=GRCh38&status=released&output_type=genome+compartments

## 8. 1000 Genomes high-coverage EAS genotypes (for V2)

- Folder: https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/working/20220422_3202_phased_SNV_INDEL_SV/
- Per chromosome `1kGP_high_coverage_Illumina.chrN.filtered.SNV_INDEL_SV_phased_panel.vcf.gz` plus `.tbi`, 3,202 samples, dated 2022-04-25. **[read]** Autosomes add up to about 27.7 in the listing's G unit, that is 27.7 GB if G is 10^9 and about 29.7 GB if it is 1024^3. **[est]** (sum of 22 rounded sizes). chrX is a `v2` file of 2.5G.
- Sample list with population codes, used to select EAS: https://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000G_2504_high_coverage/20130606_g1k_3202_samples_ped_population.txt (95K rounded).
- Terms: https://www.internationalgenome.org/IGSR_disclaimer and the data reuse README in the collection folder (`20200526_1000G_2504plus698_high_cov_data_reuse_README.txt`): cite Byrska-Bishop et al.
- Validation input only, so it has no row in the TSV.

## 9. Zenodo limits

- Per record: up to 100 files and **50 GB** (50,000,000,000 bytes); up to 200 GB by a quota request. **[read]**
- Files of a published record can be edited within 30 days of publication; after that only in justified cases. **[read]** This differs from the spec (see (c)).
- URL: https://help.zenodo.org/docs/deposit/manage-files/

## 10. UCSC reference files

| File | Size (rounded) | Date | Redistribution |
|---|---|---|---|
| https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz | 938M | 2014-01-15 | unknown |
| https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz | 220K | 2026-12-15 | no |

- All **[read]**. `md5sum.txt` files are in both folders.
- The chain file was **replaced on 2026-12-15** (the 2013 file is kept with a `.replaced` name). Pin its md5.
- The chain README says the files are property of the Regents of the University of California, free for non-commercial use by independent researchers and nonprofit organizations; other use needs a commercial licence; downloading or using them indicates acceptance of https://genome.ucsc.edu/license/EULA.pdf ; redistribution must include the README. So `epispectra bundle fetch --reference` would make the user accept a licence by downloading. **The owner should decide how that is shown to the user before Task 20.**
- **Why the chain file is `no`:** the licence does allow redistribution, but only on conditions: the files are for non-commercial use by independent researchers and nonprofit organizations (other use needs a commercial licence), and "redistribution of UCSC Chain Files by you must include this README file with these license restrictions, in the same archive or directory with the chain files". `no` is the conservative value, because a bundle published for anyone cannot keep it to non-commercial users.
- The FASTA page says NCBI places no restrictions on GenBank data, but some submitters may claim rights.

## 11. cCRE BED layout

- The V4 `GRCh38-cCREs.bed` has **6 columns**: chrom, start, end, rDHS accession (EH38D...), cCRE accession (EH38E...), class. So the accession is column 5 and the class column 6. **[read]** from a published analysis that loads the file with extra columns `Accession1`, `Accession2`, `Annotation` and prints rows such as `chr1 10034 10250 EH38D4327497 EH38E2776516 pELS`: https://greenleaflab.github.io/HDMA/code/04-enhancers/07-overlap_ENCODE_cCREs.html
- Classes are the eight plain names. The separate CTCF-bound file uses forms such as `pELS,CTCF-bound`. A text excerpt on the same page shows the older V3-style class strings; do not use it as the V4 layout.
- The builder (`bundle_build/ccre.py`) takes the last two columns as accession and class, so the 6-column file fits.
- This is a third-party reading; confirm on the downloaded file.

## 12. AlphaGenome downloadable artifacts

- Page: https://deepmind.google.com/science/alphagenome/downloads . Terms: https://deepmind.google.com/science/alphagenome/terms (modified 2026-11-06). The page shows two groups. Sizes below are the page's rounded values. **[read]** from the page's embedded data.

| Group | File | Size | Format and content (page's words) |
|---|---|---|---|
| Permissive Use | `atlas/avi_scores_snvs_tabix.zip` | 88.5 GB | Tabix; AlphaGenome 1 Variant Impact and Phred-scaled scores |
| Permissive Use | `atlas/motifs/source_motifs.parquet` | 286 MB | Parquet |
| Permissive Use | `source_motif_phred30_norms_raw_ism.parquet`, `..._active_ism.parquet` | 5 MB, 4 MB | Parquet |
| Permissive Use | `compendium_motifs.parquet`, `compendium_motif_annotations.parquet` | 2 MB, 1 MB | Parquet |
| Permissive Use | `MOTIFS_README.md` | 24 KB | Markdown |
| Non-commercial only | `v2/alphagenome2_predictions.zip` | **3.2 GB** | zip; AlphaGenome 2 variant effect predictions and enhancer-gene links |
| Non-commercial only | `atlas/combined_splicing_snvs_tabix.zip` | 20.6 GB | Tabix |
| Non-commercial only | `atlas/avi_feature_importances_snvs_tabix.zip` | 283.9 GB | Tabix |
| Non-commercial only | `atlas/motifs/*.tar` instance archives | 1.80 TB (rounded-mantissa set), 2.56 TB (full set) | Hive-partitioned Parquet in tar |

  Full URLs are `https://deepmind.google.com/science/alphagenome/_/download/<path>`. No file was downloaded.
- **The AlphaGenome 2 file is not Permissive Use.** It is in the non-commercial group.
- Assembly: GRCh38. For AG2, the preprint says every scored variant matches the GRCh38 reference (https://biorxiv.org/content/10.64898/2026.11.11.765857v1.full , data availability and methods). For the AVI file the official page read does not state it; a third party (https://just-dna.life/just-dna-compiler/probes/ALPHAGENOME_ATLAS) says the build is not written in the file and the API and docs use hg38.
- AG2 content, from the preprint: a filtered set of enhancer-gene links over 640 primary human conditions and variant scores over 510 conditions for trait-associated and common SNVs (6,825,839 scored before filtering). **[read]**
- Columns: **not published on the pages read.** For AVI, the third party above reports `#CHROM POS REF ALT raw_score PHRED` from a downloaded copy (not verified here). The AG2 file's schema was not found; tried the downloads page, the learning page (only its terminology section rendered) and the preprint.
- Terms wording that governs redistribution (quoted):
  - "Subject to your compliance with the Terms, you may access, use and modify the AlphaGenome Assets and distribute Output and Derivatives."
  - "You must not share Output or Derivatives with any commercial organization ... aside from indirectly via a scientific publication, open source release or to support journalism."
  - Except for Permissive Use files, distribution must carry "conspicuous notice that any Output or Derivatives you publish or distribute are provided under and subject to AlphaGenome Output Terms of Use", and any added terms must keep the Use Restrictions.
  - "AVI Scores and other artifacts that are made available for download within the 'Permissive Use Downloadable Artifact' section ... may be used for commercial use and in connection with any commercial organisations."
- The AlphaGenome 2 preprint text is CC BY-NC 4.0; that licence is for the article.
- Consistent with the plan, none of these files goes into the bundle and none has a TSV row.

## 13. GENCODE attributes and the "basic" set

- GTF attributes: `gene_id`, `transcript_id`, `gene_type`, `gene_name`, `transcript_type`, `level`, and repeated `tag` entries such as `tag "basic"`. Coordinates are 1-based. **[read]** https://www.gencodegenes.org/pages/data_format.html
- Current short definition: basic "prioritises full-length protein coding transcripts over partial or non-protein coding transcripts within the same gene" (https://www.gencodegenes.org/pages/tags.html). It is a priority rule, not a promise.
- Detailed selection rules (GENCODE track description for release 30, https://cgl.gi.ucsc.edu/data/cactus/241-mammalian-2020v2-hub/documentation/gencodeV30.html): coding and non-coding transcripts of a locus are selected independently; all full-length coding transcripts except problem and nonsense-mediated-decay ones; else the partial coding transcript with the largest CDS; full-length non-coding transcripts with a well characterised biotype; else the largest non-coding one; else the longest problem transcript.
- So **yes, a basic transcript of a protein-coding gene can have a `transcript_type` other than `protein_coding`** (for example a well characterised non-coding biotype). This rests on release 30 documentation; confirm on the v50 file.
- `bundle_build/gencode.py` filters on `tag "basic"` and `gene_type`. For P8 (coding = CDS of basic protein-coding transcripts) non-coding transcripts have no CDS lines. If exons or splice sites should come from protein-coding transcripts only, add a `transcript_type` filter.
- From release 44 the chromosome Y pseudoautosomal genes have their own IDs and a `PAR` tag, so the `_PAR_Y` handling is no longer needed.

## (a) Disk and time against P15

**Download, recommended route** (matrices, preferred links, preferred compartments):

| Part | Bytes | Running total | Source |
|---|---|---|---|
| Four signal matrices | 28,576,311,943 | 28,576,311,943 | read |
| rE2G thresholded, preferred | 5,110,279,843 | 33,686,591,786 | read |
| Compartments, preferred | 246,463,656 | 33,933,055,442 | read |
| cCRE BED | 129,100,000 | 34,062,155,442 | read, rounded |
| GENCODE basic GTF | 76,000,000 | 34,138,155,442 | read, rounded |
| hg38 FASTA (if the build needs it) | 938,000,000 | 35,076,155,442 | read, rounded |

JASPAR's file and the chain file are a few MB or less and are left out. **[est]** The total was summed twice (the running column, and once in Python): **35.1 GB**. Reading the three rounded sizes as 1024-based instead (cCRE 135,371,162; GENCODE 79,691,776; FASTA 983,564,288 bytes) gives 35,131,682,668 bytes, still **35.1 GB**.

**Disk [est]:** 35.1 GB of inputs, under 10 GB of outputs (the spec's 2–6 GB signals and 1–3 GB links), and room for scratch: under 80 GB even if nothing is deleted. Using z-score matrices as well adds 70.5 GB (105.6 GB of inputs). Well within 300 GB.

**Time [est]:** download of 35.1 GB takes 0.97 h at 10 MB/s and 3.25 h at 3 MB/s (bandwidth is unknown). Processing has not been measured; allow 1–6 h for reading the gzipped matrices, ranking and writing. Total about 2–10 h, within 48 h.

**bigWig route, for comparison:** one file per experiment for H3K27ac, H3K4me3, CTCF, DNase and ATAC is 4,062,717,823,486 bytes, which is 113 h of download at 10 MB/s. **[est]** It fails both limits in total volume, although deleting per biosample would limit the disk in use.

**What the matrix route gives up:** accessibility from ATAC only (no ATAC matrix; the number of biosamples affected is unknown), and H3K4me1 and H3K27me3 (null by P15).

## (b) To confirm with the survey script (and by hand)

Run `uv run python scripts/v2/survey_bundle_sources.py --out design/v2/measurements/bundle_sources.json`.

**What it computes:**

- For each file in its table: HTTP status, size and last-modified date (when the server sends them). The table holds the cCRE BED and CTCF-bound BED, the eight matrix files, the GENCODE GTF and MD5SUMS, the JASPAR file, the hg38 FASTA and chain file, two UCSC md5 lists, the 1000 Genomes sample list and the chromosome 1–22 VCF and index files. This gives the sizes for the five empty `bytes` cells.
- For each of the seven bigWig sets of question 3: file count, total bytes, experiments, biosample terms, and the preferred_default and one-per-experiment sums.
- For the signal matrix annotations and the rE2G annotations: annotation count, biosample terms, and file count and bytes by output type (files are listed one by one only when there are 100 or fewer).
- For compartments: the file count, bytes, experiments and biosample terms of all files, and the file count and bytes of the preferred_default ones.
- The number of cCRE annotation objects on the portal (not the number of cCREs).

An answer that is cut off, or has a file without a size, is listed under `failed`.

**What it does not compute:**

- The smallest-file-per-biosample-term sum (364 GB) in question 3.
- The 86 experiments and 47 biosample terms of the preferred compartment files, and the split by Hi-C assay.
- The cCRE count and class counts, the GENCODE and JASPAR release numbers and matrix count, the Zenodo limits and any licence text.

It reads no file contents, so these need a person with the files:

- Matrix columns (biosample labels), row accession type and row set against the cCRE BED.
- The cCRE BED's six columns (first lines are enough).
- That the preferred rE2G files are all `dhs_only`.
- GENCODE v50: which `transcript_type` values occur on basic transcripts of protein-coding genes.
- Compartment bigWig bin size and sign convention.
- AlphaGenome file schemas (reading them is subject to the terms, which is the owner's choice).
- AlphaGenome sizes: the script deliberately does not probe those links.
- Redistribution of ENCODE and wenglab files (question 4).

## (c) What contradicts an assumption of the plan or spec

1. **TSV `bytes`.** The brief says to leave unknown sizes empty, but `bundle_build.sources.load_sources` rejects an empty `bytes`. Five rows are empty (cCRE BED, GENCODE, JASPAR, FASTA, chain); the draft does not load until the script's numbers are filled in. Every other column loads.
2. **Redistribution of ENCODE data.** The spec treats only rE2G as unconfirmed. By the licence text, every ENCODE-derived component is equally unconfirmed. With `unknown`, Task 20 would publish little more than gene and motif tables, and each user would download and convert about 33.8 GB (question 4).
3. **H3K4me1 and H3K27me3** are in the spec's `ccre_signal/` list; they exceed P15 and have no matrix.
4. **Per-biosample download** (spec "Build", and P7 and Task 19 as far as they assume bigWigs): the matrices replace it. Task 19's single `SignalSource` should be the matrix reader. The matrices are one file per mark, so per-biosample delete and resume does not apply.
5. **Accessibility "DNase or ATAC":** the matrix route covers DNase only.
6. **Zenodo:** the spec says published files cannot be changed; the help page allows edits for 30 days. Keeping the spec's caution is still sensible.
7. **Chain file:** P2 avoids redistribution, but downloading it still carries a non-commercial licence and an EULA.
8. **AlphaGenome 2 predictions** are non-commercial only, not in the Permissive Use group.
9. **Compartments:** processed data exists, so the optional file need not be dropped.
10. **rE2G rows:** the TSV lists the files one by one so the downloader can fetch them; the biosample and annotation accession are in the `source` column.
11. **URL names:** every TSV URL ends in a distinct file name, so no generic `content` name occurs. The AlphaGenome URLs are not rows.
