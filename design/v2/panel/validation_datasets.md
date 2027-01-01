# Validation datasets dossier (candidates)

Status: candidate list for owner confirmation. No summary-statistics or data files were downloaded.
"Read (URL)" means the fact was read at that address on 2027-01-01. "Not confirmed" means it was not. Assessments and concerns are our judgement, not read facts.

## 1. GCST90011866 (reference workload; excluded from the panel)

| Fact | Value | Status |
|---|---|---|
| Paper | Wang YF et al. 2021, doi 10.1038/s41467-021-21049-y, PMID 33536424 | read (https://www.ebi.ac.uk/gwas/rest/api/v2/studies/GCST90011866; https://pmc.ncbi.nlm.nih.gov/articles/PMC7858632/) |
| Trait | Systemic lupus erythematosus | read (API URL above) |
| Ancestry | East Asian, Han Chinese (Hong Kong, Guangzhou, central China) | read (study record and paper URLs in the first row) |
| Sample | 4,222 cases, 8,431 controls (12,653) | read (study record and paper URLs in the first row) |
| Variants | 5,719,137 | read (study record and paper URLs in the first row) |
| Licence | EMBL-EBI Terms of Use (not CC0) | read (study record terms_of_license; https://www.ebi.ac.uk/about/terms-of-use/) |
| Files | http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90011001-GCST90012000/GCST90011866/ | read (study record and paper URLs in the first row) |
| Raw file build | GRCh37 (GCST90011866_buildGRCh37.tsv) | read (file name in the listing at the Files URL) |
| Harmonised file | harmonised/33536424-GCST90011866-EFO_0002690.h.tsv.gz | read (listing under the Files URL, harmonised/) |
| Harmonised file build | GRCh38 | read (http://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST90011001-GCST90012000/GCST90011866/harmonised/33536424-GCST90011866-EFO_0002690.h.tsv.gz-meta.yaml, genome_assembly) |

A second file in harmonised/ ends in "-Build37.f.tsv.gz"; by its name it is a formatted build 37 file, not the harmonised one (listing read; contents not confirmed).

## 2. V1 TraitGym

| Fact | Value | Status |
|---|---|---|
| Location | https://huggingface.co/datasets/songlab/TraitGym | read |
| Version | commit 1fde19555fe8c0a55b1382bdf4c6f7082209f566, last modified 2025-03-25 | read (https://huggingface.co/api/datasets/songlab/TraitGym) |
| Licence | MIT | read (https://huggingface.co/datasets/songlab/TraitGym; https://huggingface.co/api/datasets/songlab/TraitGym) |
| Complex-trait file | complex_traits_matched_9/test.parquet (411,336 bytes) | read (https://huggingface.co/datasets/songlab/TraitGym file listing) |
| Paper | Benegas et al. 2025, doi 10.1101/2025.02.11.637758 (bioRxiv; preprint text is CC BY-NC-ND) | read (https://www.biorxiv.org/content/10.1101/2025.02.11.637758v1) |
| 1,140 positives with 9x matched controls | figure taken from the design spec | **not confirmed** against the data file or paper |

## 3. V3 candidate cohort pairs

P16 asks for the same trait and ancestry, two non-overlapping cohorts, both with public full summary statistics, and at least 50 significant loci each on the validation chromosomes (even autosomes except chr8 and chr22). **No pair is confirmed to meet all of this**, because Taiwan Biobank per-trait counts on those chromosomes were not read.

Taiwan Biobank source: Chen CY et al. 2023, doi 10.1016/j.xgen.2023.100436 (correction 10.1016/j.xgen.2024.100640), PMID 38116116. Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC10726425/ and GWAS Catalog records): the Taiwan-only GWAS (n = 92,615) are CC0 with full summary statistics; 229 genome-wide loci for height is the per-trait maximum and the median is 48. Use the Taiwan-only accessions, not the TWB+BBJ meta-analyses (GCST90278651 to GCST90278674), which contain BBJ.

BBJ source: Sakaue et al. 2021, doi 10.1038/s41588-021-00931-x; CC0 read (https://www.ebi.ac.uk/gwas/rest/api/v2/studies/GCST90018739 and /GCST90018749). BBJ locus counts below are our counts from Supplementary Table 4 (read, https://static-content.springer.com/esm/art%3A10.1038%2Fs41588-021-00931-x/MediaObjects/41588_2021_931_MOESM3_ESM.xlsx). TWB sample sizes and accessions were read from the GWAS Catalog records (https://www.ebi.ac.uk/gwas/rest/api/v2/studies/GCST90278637 and /GCST90278640).

| Priority | Trait | Cohort A | Cohort B | BBJ loci (total / validation chr) | TWB loci | Assessment |
|---|---|---|---|---|---|---|
| 1 | Height (EAS, quantitative) | BBJ GCST90018739 (n = 165,056) | TWB GCST90278637 (n = 92,615) | 388 / 162 | 229 total; validation-chromosome count not read | Most likely to pass. Different biobanks and countries; height is not a panel trait |
| 2 | Platelet count (EAS, quantitative) | BBJ GCST90018749 (n = 148,623) | TWB GCST90278640 (n = 92,615) | 136 / 57 | not read | Marginal on the BBJ side and doubtful on the TWB side. BBJ trait is also a panel row, so only validation-chromosome loci may be used |
| 3 | A disease (EUR) | UK Biobank; no candidate confirmed. Asthma GCST010042 is **mixed ancestry**, not a EUR GWAS (see below) | FinnGen | not applicable | not applicable | FinnGen counts not read; see below |

Asthma GCST010042 (Han et al. 2020, doi 10.1038/s41467-020-15649-3): the paper included all UK Biobank subjects regardless of ancestry (most European), with 64,538 cases, 329,321 controls (total 393,859) and 145 loci (read, https://pmc.ncbi.nlm.nih.gov/articles/PMC7160128/). The GWAS Catalog record says European and 239,321 controls (read, https://www.ebi.ac.uk/gwas/rest/api/v2/studies/GCST010042), which looks like a typo. It can be a V3 UK Biobank side only if the owner accepts a mixed-ancestry GWAS.

Not suitable: MCV (no TWB-only MCV study found among the Catalog records), BMI (BBJ 44 validation-chromosome loci) and red blood cell count (BBJ 38).

FinnGen: https://www.finngen.fi/en/access_results (read) says download instructions are sent after filling in an online form. Nothing was submitted or accessed. The page says results may be freely used, and gives data freeze 13 with 500,186 individuals. Whether to fill in the form is the owner's decision. Per-endpoint licence wording and locus counts are **not confirmed**.

## 4. V4 MPRA data (Siraj et al.)

| Fact | Value | Status |
|---|---|---|
| Published paper | Nature 2026, doi 10.1038/s41586-026-10121-6, PMID 41741648 (article CC BY 4.0) | read (https://pubmed.ncbi.nlm.nih.gov/41741648/; https://www.nature.com/articles/s41586-026-10121-6) |
| Preprint | doi 10.1101/2024.05.05.592437 (CC BY-NC 4.0) | read (https://www.biorxiv.org/content/10.1101/2024.05.05.592437) |
| Scope | 221,412 variants, 5 cell types, 13,121 regulatory variants | read (https://www.nature.com/articles/s41586-026-10121-6) |
| Processed data | Zenodo doi 10.5281/zenodo.15297965; open access; includes tables.zip (26 MB), data_MPRA.zip (929 MB), data_satmut.zip | read (https://zenodo.org/api/records/15297965) |
| Data licence | **CC BY-NC 4.0** | read (https://zenodo.org/api/records/15297965) |
| Raw data | ENCODE and GEO accessions in Supplementary Table 29 | read (data availability statement, https://www.nature.com/articles/s41586-026-10121-6) |
| Variant-level calls | Expression-modulating variant calls are reported in the supplementary tables and the Zenodo deposit | partly read (article and Zenodo record above); the files were not opened, so columns and content are **not confirmed** |

Concern: the non-commercial term limits redistribution. Decide before any of these calls or values go into a bundled or published artifact.

## 5. V5 positive-control loci

Coordinates are GRCh38, read from the Ensembl REST API on 2027-01-01 at https://rest.ensembl.org/variation/human/RSID?content-type=application/json with RSID replaced by rs12740374, rs1421085, rs1427407, rs148314165 and rs200820567. No coordinate was converted by hand. The GWAS, cell-type group and target gene columns are proposals, supported by the mechanisms below. GWAS accessions were read from their Catalog records (https://www.ebi.ac.uk/gwas/rest/api/v2/studies/ followed by the accession).

| Locus | Lead variant and GRCh38 position | GWAS to use | Cell-type group on the card | Target gene on the card |
|---|---|---|---|---|
| SORT1 | rs12740374, 1:109274968, G/T | GLGC LDL, EUR GCST90239658 (EAS alternative GCST90239657) | hepatocyte | SORT1 |
| FTO | rs1421085, 16:53767042, T/C | BMI, TWB+BBJ GCST90278654 (EAS, n = 256,450, CC0) | adipocyte (preadipocyte) | IRX3 and IRX5, not FTO |
| BCL11A enhancer | rs1427407, 2:60490908 (Ensembl alleles T/C/G) | MCV, BBJ GCST90018746 or BCX GCST90002334 | erythroid | BCL11A |
| TNFAIP3 | TT>A: rs148314165 (6:137908902-137908906, TTTTT/TTTT) with rs200820567 (6:137908903, T/A) | SLE GCST90011866, restricted to the locus | b_cell | TNFAIP3 |

### Known mechanisms

All papers below were read on 2027-01-01.

- **SORT1** (Musunuru et al. 2010, doi 10.1038/nature09266): rs12740374 creates a C/EBP binding site and changes hepatic SORT1 expression; Sort1 modulates hepatic VLDL secretion and plasma LDL cholesterol. Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC3062476/).
- **FTO** (Claussnitzer et al. 2015, doi 10.1056/NEJMoa1502214): the T-to-C change at rs1421085 disrupts an ARID5B repressor motif, derepresses a preadipocyte enhancer and doubles IRX3 and IRX5 expression in early adipocyte differentiation. Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC4959911/).
- **BCL11A** (Bauer et al. 2013, doi 10.1126/science.1242088): the minor T allele of rs1427407, in an erythroid enhancer, disrupts a sequence resembling a half E-box/GATA composite motif; GATA1 and TAL1 bound the T allele less often than the G allele. The paper links the variant to modestly lower BCL11A expression and higher fetal haemoglobin. Read, full text, not only the abstract (https://pmc.ncbi.nlm.nih.gov/articles/PMC4018826/). Canver et al. 2015 (doi 10.1038/nature15521) dissects the same erythroid enhancer; read as abstract only (https://pubmed.ncbi.nlm.nih.gov/26375006/), which does not name rs1427407.
- **TNFAIP3**: Adrianto et al. 2011 (doi 10.1038/ng.766) found that the TT>A variant binds NF-kB with reduced avidity (monocyte lines THP1 and U937) and that the risk haplotype lowers TNFAIP3 mRNA and A20 protein (transformed B-cell lines). Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC3103780/). Wang S et al. 2013 (doi 10.1371/journal.pgen.1003750) found that the variants, 42 kb downstream of the promoter, lie in an enhancer that binds NF-kB and SATB1 and loops to the TNFAIP3 promoter (EBV-transformed B-cell lines). Read (https://pmc.ncbi.nlm.nih.gov/articles/PMC3764111/). The b_cell group is our judgement; a judge may also accept monocyte.

### What is not confirmed for V5

- That each lead variant is present and genome-wide significant in the proposed GWAS file. No summary statistics were opened. V5 applies no p threshold and takes the largest |z| in the restricted interval, so the computed lead may differ from the published causal variant.
- That GCST90011866 contains the TT>A indel or rs200820567. A search of its paper's main text found no mention of TNFAIP3 (read, https://pmc.ncbi.nlm.nih.gov/articles/PMC7858632/).
- For BCL11A, a fetal haemoglobin GWAS would be the closer match; none was searched. MCV is a practical substitute.
- For FTO, the WHRadjBMI panel GWAS cannot be used: Pulit et al. 2019 (doi 10.1093/hmg/ddy327) report no association of rs1421085 with WHRadjBMI (P = 0.40) despite a very strong association with WHR (read, https://pmc.ncbi.nlm.nih.gov/articles/PMC6298238/).
- By the design spec's chromosome split, SORT1 is on chromosome 1, an estimation chromosome, so its window must be excluded from panel estimation. FTO (chr16), BCL11A (chr2) and TNFAIP3 (chr6) are on validation chromosomes.
