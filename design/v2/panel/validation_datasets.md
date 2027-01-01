# Validation datasets dossier (candidates)

Status: candidate list for owner confirmation. No summary-statistics or data files were downloaded.
"Read (URL)" means the fact was read at that address on 2027-01-01. "Not confirmed" means it was not.

## 1. GCST90011866 (reference workload; excluded from the panel)

| Fact | Value | Status |
|---|---|---|
| Paper | Wang YF et al. 2021, doi 10.1038/s41467-021-21049-y, PMID 33536424 | read (https://www.ebi.ac.uk/gwas/rest/api/v2/studies/GCST90011866; https://pmc.ncbi.nlm.nih.gov/articles/PMC7858632/) |
| Trait | Systemic lupus erythematosus | read (API URL above) |
| Ancestry | East Asian, Han Chinese (Hong Kong, Guangzhou, central China) | read |
| Sample | 4,222 cases, 8,431 controls (12,653) | read |
| Variants | 5,719,137 | read |
| Licence | EMBL-EBI Terms of Use (not CC0) | read (study record terms_of_license; https://www.ebi.ac.uk/about/terms-of-use/) |
| Files | http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90011001-GCST90012000/GCST90011866/ | read |
| Raw file build | GRCh37 (GCST90011866_buildGRCh37.tsv) | read (file name in the listing) |
| Harmonised file | harmonised/33536424-GCST90011866-EFO_0002690.h.tsv.gz | read (listing) |
| Harmonised file build | GRCh38 is expected from GWAS Catalog convention | **not confirmed** (neither the file name nor any metadata read states it) |

A second file in harmonised/ ends in "-Build37.f.tsv.gz"; it is a formatted build 37 file, not the harmonised one.

## 2. V1 TraitGym

| Fact | Value | Status |
|---|---|---|
| Location | https://huggingface.co/datasets/songlab/TraitGym | read |
| Version | commit 1fde19555fe8c0a55b1382bdf4c6f7082209f566, last modified 2025-03-25 | read (https://huggingface.co/api/datasets/songlab/TraitGym) |
| Licence | MIT | read (dataset card and API tags) |
| Complex-trait file | complex_traits_matched_9/test.parquet (411,336 bytes) | read (repository listing) |
| Paper | Benegas et al. 2025, doi 10.1101/2025.02.11.637758 (bioRxiv; preprint text is CC BY-NC-ND) | read (bioRxiv record) |
| 1,140 positives with 9x matched controls | figure taken from the design spec | **not confirmed** against the data file or paper |

## 3. V3 candidate cohort pairs

P16 asks for the same trait and ancestry, two non-overlapping cohorts, both with public full summary statistics, and at least 50 significant loci each on the validation chromosomes (even autosomes except chr8 and chr22). **No pair is confirmed to meet all of this**, because Taiwan Biobank per-trait counts on those chromosomes were not read.

Taiwan Biobank source: Chen CY et al. 2023, doi 10.1016/j.xgen.2023.100436 (correction 10.1016/j.xgen.2024.100640), PMID 38116116. Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC10726425/ and GWAS Catalog records): the Taiwan-only GWAS (n = 92,615) are CC0 with full summary statistics; 229 genome-wide loci for height is the per-trait maximum and the median is 48. Use the Taiwan-only accessions, not the TWB+BBJ meta-analyses (GCST90278651 to GCST90278674), which contain BBJ.

BBJ source: Sakaue et al. 2021, doi 10.1038/s41588-021-00931-x (CC0). BBJ locus counts below are our counts from Supplementary Table 4.

| Priority | Trait | Cohort A | Cohort B | BBJ loci (total / validation chr) | TWB loci | Assessment |
|---|---|---|---|---|---|---|
| 1 | Height (EAS, quantitative) | BBJ GCST90018739 (n = 165,056) | TWB GCST90278637 (n = 92,615) | 388 / 162 | 229 total; validation-chromosome count not read | Most likely to pass. Different biobanks and countries; height is not a panel trait |
| 2 | Platelet count (EAS, quantitative) | BBJ GCST90018749 (n = 148,623) | TWB GCST90278640 (n = 92,615) | 136 / 57 | not read | Marginal on the BBJ side and doubtful on the TWB side. BBJ trait is also a panel row, so only validation-chromosome loci may be used |
| 3 | A disease (EUR) | UK Biobank, for example asthma GCST010042 (145 loci total) | FinnGen | not applicable | not applicable | FinnGen counts not read; see below |

Not suitable: MCV (no TWB-only MCV study found among the Catalog records), BMI (BBJ 44 validation-chromosome loci) and red blood cell count (BBJ 38).

FinnGen: https://www.finngen.fi/en/access_results (read) says download instructions are sent after filling in an online form. Nothing was submitted or accessed. The page says results may be freely used, and gives data freeze 13 with 500,186 individuals. Whether to fill in the form is the owner's decision. Per-endpoint licence wording and locus counts are **not confirmed**.

## 4. V4 MPRA data (Siraj et al.)

| Fact | Value | Status |
|---|---|---|
| Published paper | Nature 2026, doi 10.1038/s41586-026-10121-6, PMID 41741648 (article CC BY 4.0) | read (PubMed and publisher page) |
| Preprint | doi 10.1101/2024.05.05.592437 (CC BY-NC 4.0) | read (bioRxiv record) |
| Scope | 221,412 variants, 5 cell types, 13,121 regulatory variants | read |
| Processed data | Zenodo doi 10.5281/zenodo.15297965; open access; includes tables.zip (26 MB), data_MPRA.zip (929 MB), data_satmut.zip | read (Zenodo API record) |
| Data licence | **CC BY-NC 4.0** | read (Zenodo API record) |
| Raw data | ENCODE and GEO accessions in Supplementary Table 29 | read (data availability statement) |
| Variant-level calls | Expression-modulating variant calls are reported in the supplementary tables and the Zenodo deposit | partly read; the files were not opened, so columns and content are **not confirmed** |

Concern: the non-commercial term limits redistribution. Decide before any of these calls or values go into a bundled or published artifact.

## 5. V5 positive-control loci

Coordinates are GRCh38 from the Ensembl REST API, https://rest.ensembl.org/variation/human/RSID?content-type=application/json (read). No coordinate was converted by hand.

| Locus | Lead variant and GRCh38 position | GWAS to use | Cell-type group on the card | Target gene on the card |
|---|---|---|---|---|
| SORT1 | rs12740374, 1:109274968, G/T | GLGC LDL, EUR GCST90239658 (EAS alternative GCST90239657) | hepatocyte | SORT1 |
| FTO | rs1421085, 16:53767042, T/C | BMI, TWB+BBJ GCST90278654 (EAS, n = 256,450, CC0) | adipocyte (preadipocyte) | IRX3 and IRX5, not FTO |
| BCL11A enhancer | rs1427407, 2:60490908 (Ensembl alleles T/C/G) | MCV, BBJ GCST90018746 or BCX GCST90002334 | erythroid | BCL11A |
| TNFAIP3 | TT>A: rs148314165 (6:137908902-137908906, TTTTT/TTTT) with rs200820567 (6:137908903, T/A) | SLE GCST90011866, restricted to the locus | b_cell | TNFAIP3 |

### Known mechanisms

- **SORT1** (Musunuru et al. 2010, doi 10.1038/nature09266): rs12740374 creates a C/EBP binding site and changes hepatic SORT1 expression. Sort1 modulates hepatic VLDL secretion and plasma LDL cholesterol.
- **FTO** (Claussnitzer et al. 2015, doi 10.1056/NEJMoa1502214): the C allele of rs1421085 disrupts an ARID5B repressor motif, derepressing a preadipocyte enhancer and roughly doubling IRX3 and IRX5 expression.
- **BCL11A** (Bauer et al. 2013, doi 10.1126/science.1242088; also Canver et al. 2015, doi 10.1038/nature15521): in an erythroid-specific enhancer, the T allele of rs1427407 disrupts a GATA1/TAL1 composite motif, lowering BCL11A expression and raising fetal haemoglobin.
- **TNFAIP3** (Adrianto et al. 2011, doi 10.1038/ng.766; Wang S et al. 2013, doi 10.1371/journal.pgen.1003750): the TT>A variant about 42 kb downstream of the TNFAIP3 promoter reduces NF-kB binding and lowers TNFAIP3 (A20) expression. The enhancer binds NF-kB and SATB1 and loops to the promoter. The B-cell assignment rests on EBV-transformed B-cell lines; monocytic lines were also used, so a judge may accept monocyte.

### What is not confirmed for V5

- That each lead variant is present and genome-wide significant in the proposed GWAS file. No summary statistics were opened. V5 applies no p threshold and takes the largest |z| in the restricted interval, so the computed lead may differ from the published causal variant.
- That GCST90011866 contains the TT>A indel or rs200820567. Its paper's main text does not mention TNFAIP3.
- For BCL11A, a fetal haemoglobin GWAS would be the closer match; none was searched. MCV is a practical substitute.
- For FTO, the WHRadjBMI panel GWAS cannot be used: Pulit et al. report no association of rs1421085 with WHRadjBMI (P = 0.40).
- SORT1 is on chromosome 1, an estimation chromosome, so its window must be excluded from panel estimation. FTO (chr16), BCL11A (chr2) and TNFAIP3 (chr6) are on validation chromosomes.
