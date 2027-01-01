# Biosample groups of the annotation bundle

`group_rules.yaml` maps ENCODE ontology ids to the curated groups. `epispectra.bundle_build.biosamples.draft_groups` applies it.

## Criterion

A biosample belongs to a curated group when its dominant cell type is the lineage of the group. That covers:

- primary cells of the lineage,
- cells differentiated to it in vitro,
- tissues that the lineage dominates,
- the standard model cell lines of the lineage.

Left out, and therefore in an automatic group:

- mixed samples without one dominant lineage,
- precursors that are not yet the cell type (preadipocytes, islet precursors),
- cancer and transformed lines that are not a standard model of a lineage. The one transformed family that is in is the EBV-transformed lymphoblastoid line, as the standard model of B cells.

## Automatic groups

A biosample that no rule names goes to `auto_<organ>`, where `<organ>` is the slug of its organ, or to `auto_other` without an organ. The family is the same slug and `curated` is false. The draft is coarse on purpose: the group table has one row per group and cCRE.

## Limits of the data today (ENCODE, read on 2027-01-01)

- `megakaryocyte`: ENCODE has no human DNase, H3K27ac, H3K4me3 or CTCF data for megakaryocytes or their progenitors. The experiments on the term `megakaryocyte` are from mouse. The one human biosample of the group is the CMK line, with DNase only, so the group has accessibility from one cancer line and no H3K27ac.
- `pancreatic_islet`: the term `endocrine pancreas` has histone data (H3K27ac among them) but no DNase. Accessibility and CTCF come from one sample of in vitro differentiated type B pancreatic cells.
- The signal matrices date from February 2023, so their biosamples can differ from what the portal lists today. Which biosamples they hold is known only after the files are opened.
- Ontology ids do not name a species. The build must take human biosamples only.
- Lymphoblastoid lines that have only ATAC-seq are not listed: the bundle takes accessibility from DNase-seq, so they would add no signal.

## Sources

Ids and term names were read on 2027-01-01 from the ENCODE portal:

- <https://www.encodeproject.org/search/?type=BiosampleType&format=json&limit=all&field=term_id&field=term_name&field=classification&field=organ_slims&field=cell_slims>
- the experiment search with `format=json` (facet `biosample_ontology.term_name` of human DNase-seq, Histone ChIP-seq, TF ChIP-seq, Mint-ChIP-seq and ATAC-seq experiments), and single experiment searches for `NTR:0000662`, `NTR:0000664`, the megakaryocyte terms and the islet terms.

No id in the table is unverified. The kind column lists the classifications that ENCODE gives the id. A note that says there is no data refers to human data of that date; the rule is kept in case the matrices hold such a biosample.

## Curated biosample terms

| Group | Family | Ontology ID | ENCODE term name | Kind | Note |
| --- | --- | --- | --- | --- | --- |
| b_cell | blood_immune | CL:0000236 | B cell | primary cell |  |
| b_cell | blood_immune | CL:0000788 | naive B cell | primary cell |  |
| b_cell | blood_immune | CL:0000787 | memory B cell | primary cell |  |
| b_cell | blood_immune | CL:0001053 | IgD-negative memory B cell | primary cell |  |
| b_cell | blood_immune | NTR:0000506 | activated B cell | primary cell |  |
| b_cell | blood_immune | NTR:0000661 | stimulated activated naive B cell | primary cell |  |
| b_cell | blood_immune | NTR:0000662 | stimulated activated memory B cell | primary cell |  |
| b_cell | blood_immune | UBERON:0010754 | germinal center | tissue | doubtful: a tissue; B cells dominate it but T follicular helper and dendritic cells are in it |
| b_cell | blood_immune | EFO:0002783 | GM06990 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005333 | GM08714 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005334 | GM10248 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005335 | GM10266 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005336 | GM10847 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005353 | GM12801 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005337 | GM12864 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005338 | GM12865 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005339 | GM12866 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0001159 | GM12872 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0001160 | GM12873 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0001161 | GM12874 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0001162 | GM12875 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002784 | GM12878 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002785 | GM12891 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002786 | GM12892 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005345 | GM13976 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005346 | GM13977 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005347 | GM15510 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005332 | GM18505 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002787 | GM18507 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005348 | GM18526 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005349 | GM18951 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005350 | GM19099 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005351 | GM19193 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002788 | GM19238 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002789 | GM19239 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0002790 | GM19240 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | EFO:0005352 | GM20000 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | CLO:0027146 | GM19238 | cell line | EBV-transformed lymphoblastoid line |
| b_cell | blood_immune | CLO:0027144 | GM19239 | cell line | EBV-transformed lymphoblastoid line |
| t_cell | blood_immune | NTR:0000499 | activated CD4-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000495 | activated CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000896 | activated CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0004148 | activated CD4-positive, CD25-positive, alpha-beta regulatory T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000504 | activated CD8-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | CL:0000906 | activated CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000660 | activated effector memory CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000672 | activated gamma-delta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000497 | activated naive CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000502 | activated naive CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000537 | activated T-cell | primary cell |  |
| t_cell | blood_immune | NTR:0000633 | activated T-helper 1 cell | primary cell |  |
| t_cell | blood_immune | NTR:0000635 | activated T-helper 17 cell | primary cell |  |
| t_cell | blood_immune | NTR:0000634 | activated T-helper 2 cell | primary cell |  |
| t_cell | blood_immune | NTR:0000670 | activated T-helper 9 cell | primary cell |  |
| t_cell | blood_immune | CL:0000897 | CD4-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000498 | CD4-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | CL:0000624 | CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000792 | CD4-positive, CD25-positive, alpha-beta regulatory T cell | primary cell |  |
| t_cell | blood_immune | CL:0000909 | CD8-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000503 | CD8-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | CL:0000625 | CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000904 | central memory CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000907 | central memory CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0001044 | effector CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0001050 | effector CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000905 | effector memory CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000913 | effector memory CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000895 | naive thymus-derived CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0000900 | naive thymus-derived CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000663 | stimulated activated CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000669 | stimulated activated CD8-positive, alpha-beta memory T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000668 | stimulated activated effector memory CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | NTR:0000667 | stimulated activated naive CD8-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | CL:0002038 | T follicular helper cell | primary cell |  |
| t_cell | blood_immune | CL:0000084 | T-cell | primary cell |  |
| t_cell | blood_immune | CL:0000545 | T-helper 1 cell | primary cell |  |
| t_cell | blood_immune | CL:0000899 | T-helper 17 cell | primary cell |  |
| t_cell | blood_immune | CL:0000546 | T-helper 2 cell | primary cell |  |
| t_cell | blood_immune | CL:0001042 | T-helper 22 cell | primary cell |  |
| t_cell | blood_immune | CL:0002061 | T-helper 9 cell | primary cell |  |
| t_cell | blood_immune | NTR:0000664 | stimulated activated naive CD4-positive, alpha-beta T cell | primary cell |  |
| t_cell | blood_immune | UBERON:0002370 | thymus | tissue | doubtful: thymus is mostly developing thymocytes, not mature T cells |
| t_cell | blood_immune | CLO:0007045 | Jurkat, Clone E6-1 | cell line | T-ALL line, the standard T cell model |
| t_cell | blood_immune | EFO:0002796 | Jurkat | cell line | second id of Jurkat; no human DNase, histone or TF ChIP data in ENCODE today |
| nk_cell | blood_immune | CL:0000623 | natural killer cell | primary cell |  |
| nk_cell | blood_immune | CL:0000823 | immature natural killer cell | primary cell |  |
| nk_cell | blood_immune | CLO:0008177 | NK-92 | cell line | doubtful: a line from an NK lymphoma |
| monocyte | blood_immune | CL:0001054 | CD14-positive monocyte | primary cell |  |
| monocyte | blood_immune | CL:0000576 | monocyte | primary cell | no human DNase, histone or TF ChIP data in ENCODE today |
| monocyte | blood_immune | EFO:0001253 | THP-1 | cell line | monocytic leukaemia line, the standard monocyte model |
| macrophage | blood_immune | CL:0000235 | macrophage | primary cell | no human DNase, histone or TF ChIP data in ENCODE today |
| macrophage | blood_immune | CL:0000863 | inflammatory macrophage | primary cell |  |
| macrophage | blood_immune | CL:0000862 | suppressor macrophage | primary cell |  |
| macrophage | blood_immune | CL:0000091 | Kupffer cell | primary cell | liver macrophage; no human DNase, histone or TF ChIP data in ENCODE today |
| dendritic_cell | blood_immune | CL:0000451 | dendritic cell | primary cell, in vitro differentiated cells |  |
| dendritic_cell | blood_immune | NTR:0000505 | dendritic cell | primary cell |  |
| dendritic_cell | blood_immune | CL:0002399 | CD1c-positive myeloid dendritic cell | primary cell |  |
| neutrophil | blood_immune | CL:0000775 | neutrophil | primary cell |  |
| haematopoietic_progenitor | blood_immune | CL:0000037 | hematopoietic stem cell | primary cell | no human DNase, histone or TF ChIP data in ENCODE today |
| haematopoietic_progenitor | blood_immune | CL:2000095 | cord blood hematopoietic stem cell | primary cell | no human DNase, histone or TF ChIP data in ENCODE today |
| haematopoietic_progenitor | blood_immune | CL:0001059 | common myeloid progenitor, CD34-positive | primary cell | doubtful: CD34-positive myeloid progenitors, already myeloid-committed |
| haematopoietic_progenitor | blood_immune | CL:0000837 | hematopoietic multipotent progenitor cell | in vitro differentiated cells |  |
| megakaryocyte | blood_immune | CL:0000556 | megakaryocyte | primary cell | no human DNase, H3K27ac, H3K4me3 or CTCF data in ENCODE today (its experiments are mouse) |
| megakaryocyte | blood_immune | CL:0000553 | megakaryocyte progenitor cell | primary cell | doubtful: a progenitor; no human data of a built mark today |
| megakaryocyte | blood_immune | EFO:0003037 | CMK | cell line | doubtful: megakaryoblastic leukaemia line, and the only human chromatin data of this group (DNase) |
| erythroid | erythroid | CL:0000765 | erythroblast | primary cell, in vitro differentiated cells |  |
| erythroid | erythroid | CL:0000038 | erythroid progenitor cell | primary cell, in vitro differentiated cells | no human DNase, histone or TF ChIP data in ENCODE today |
| erythroid | erythroid | NTR:0000752 | HUDEP-2 | cell line | immortalised erythroid progenitor line |
| erythroid | erythroid | EFO:0002067 | K562 | cell line | doubtful: chronic myeloid leukaemia line, erythroid model that can also turn megakaryocytic |
| hepatocyte | liver | CL:0000182 | hepatocyte | primary cell, in vitro differentiated cells |  |
| hepatocyte | liver | UBERON:0002107 | liver | tissue | doubtful for fetal samples, where blood cell formation takes place in the liver |
| hepatocyte | liver | UBERON:0001114 | right lobe of liver | tissue |  |
| hepatocyte | liver | UBERON:0001115 | left lobe of liver | tissue |  |
| hepatocyte | liver | EFO:0001187 | HepG2 | cell line | hepatoblastoma line, the standard hepatocyte model |
| hepatocyte | liver | EFO:0005384 | HuH-7 | cell line | doubtful: hepatocellular carcinoma line |
| hepatocyte | liver | EFO:0005704 | HuH-7.5 | cell line | doubtful: derivative of HuH-7 |
| adipocyte | adipose | CL:0000136 | adipocyte | in vitro differentiated cells |  |
| adipocyte | adipose | CL:0000448 | white fat cell | in vitro differentiated cells | no human DNase, histone or TF ChIP data in ENCODE today |
| adipocyte | adipose | UBERON:0001013 | adipose tissue | tissue | doubtful: bulk adipose tissue; adipocytes are most of its volume but probably not most of its nuclei |
| adipocyte | adipose | UBERON:0014455 | subcutaneous abdominal adipose tissue | tissue | doubtful: bulk adipose tissue; adipocytes are most of its volume but probably not most of its nuclei |
| adipocyte | adipose | UBERON:0002190 | subcutaneous adipose tissue | tissue | doubtful: bulk adipose tissue; adipocytes are most of its volume but probably not most of its nuclei |
| adipocyte | adipose | UBERON:0010414 | omental fat pad | tissue | doubtful: bulk adipose tissue; adipocytes are most of its volume but probably not most of its nuclei |
| adipocyte | adipose | UBERON:0015143 | mesenteric fat pad | tissue | doubtful: bulk adipose tissue; adipocytes are most of its volume but probably not most of its nuclei |
| pancreatic_islet | pancreas | UBERON:0000016 | endocrine pancreas | tissue | ENCODE term of its islet histone data; no DNase |
| pancreatic_islet | pancreas | UBERON:0000006 | islet of Langerhans | tissue | no data of a built mark in ENCODE today |
| pancreatic_islet | pancreas | CL:0000169 | type B pancreatic cell | in vitro differentiated cells | in vitro differentiated beta cells; doubtful: maturity |

## Doubtful calls for the project owner

In a curated group, confirm or remove:

1. `adipocyte`: bulk adipose tissue (`UBERON:0001013`, `UBERON:0014455`, `UBERON:0002190`, `UBERON:0010414`, `UBERON:0015143`). Adipocytes are a large part of the volume but probably a minority of the nuclei, which is what chromatin assays count.
2. `hepatocyte`: whole liver tissue, including any fetal sample; the hepatocellular carcinoma line HuH-7 and its derivative HuH-7.5.
3. `erythroid`: K562, a multipotent leukaemia line with very many experiments.
4. `megakaryocyte`: the CMK line is the only human data. Options are to keep it, to drop the group, or to add another line (UT-7, K562).
5. `pancreatic_islet`: in vitro differentiated beta cells; `endocrine pancreas` as the islet tissue term.
6. `t_cell`: thymus.
7. `b_cell`: germinal center tissue; all lymphoblastoid lines (they are B cells, but EBV transformation changes their regulation).
8. `nk_cell`: NK-92.
9. `haematopoietic_progenitor`: CD34-positive common myeloid progenitors.

Left out, add if wanted:

1. Peripheral blood mononuclear cells and `mononuclear cell` (`CL:2000001`, `CL:0000842`): mixed, with T cells the largest share.
2. Spleen, bone marrow and Peyer's patch tissue: mixed.
3. B-lineage lymphoma and myeloma lines (DOHH2, Karpas-422, OCI-LY1, OCI-LY3, OCI-LY7, SU-DHL-6, Raji, NAMALWA, MM.1S, KMS-11, NCI-H929, RPMI8226) and BLaER1 (a B cell leukaemia line that is turned into macrophages).
4. T cell leukaemia lines other than Jurkat (DND-41, KOPT-K1, Loucy).
5. Myeloid leukaemia lines (HL-60, NB4, KG1, Kasumi-1, OCI-AML2 and others), UT-7 and TF-1.
6. Islet precursor cells and progenitor cells of the endocrine pancreas (`NTR:0001484`, `CL:0002351`); whole pancreas, which is mostly acinar.
7. Hepatic stellate cells, mesenchymal stem cells.
