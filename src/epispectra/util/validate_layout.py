r"""Raw-data layout validator.

EpiSpectra never auto-downloads raw data. The user collects files manually per
`docs/v2_03 §11 + §13` and places them under `epispectra_data/raw/...`.
`validate_raw_layout()` returns a structured report (present / missing /
remediation hints) for the CLI and the `EpiSpectra.validate_data()` API.

`REQUIRED_FILES` is empty in M0 and populated in M1 once the variant universe
is frozen (per `docs/implementation_roadmap.md §2.4 D1.2`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from epispectra.util.paths import DATA_ROOT


@dataclass(frozen=True)
class RequiredFile:
    r"""One row of the data-availability manifest.

    Attributes
    ----------
    relative_path:
        Path relative to `data_root/raw/`, e.g.
        `"variant/clinvar/2026-05-15/clinvar.vcf.gz"`.
    source:
        Source label, matching `epispectra.data.sources.Source`.
    download_url_hint:
        Human-readable URL printed in the remediation message.
    required_for_phase:
        Phase label, e.g. `"M1"`. Used by the CLI to filter the report.
    optional:
        If True, listed in the report but the run can proceed without it.
    """

    relative_path: str
    source: str
    download_url_hint: str
    required_for_phase: str
    optional: bool = False


# Smoke-test data manifest for alphaready.csv cell lines:
#   IMR-90 (senescence primary), GM12878/LCL, HepG2, HCT116.
#
# Design rules:
#   - No cortex/brain files: AlphaGenome only supports rna_seq for cortex
#     (UBERON:0001870 absent from ATAC + chip_histone sections of
#     docs/alphagenome_biosamples.csv). Cortex BigWig reinstated in M6 AD
#     case study if a brain ATAC proxy (e.g. DLPFC H3K27ac) is obtained.
#   - ENCODE folder names use real accession IDs, not placeholders, so
#     manifests/checksums.sha256 can be tied back to a specific experiment.
#   - GENCODE path has no version sub-folder; version lives in the filename
#     only (e.g. gencode.v49.annotation.gff3.gz). Rename locally if needed.
#   - ClinVar path includes the download-date sub-folder for audit.
#     Change the date segment to match your actual download date.
#   - Hi-C for IMR-90 is optional: pass --skip-graph to
#     compute_features_for_all_variants.py to bypass without it.
REQUIRED_FILES: tuple[RequiredFile, ...] = (
    # ===== Variant catalogs (M1) =================================================
    RequiredFile(
        relative_path="variant/clinvar/clinvar.vcf.gz",
        source="clinvar",
        download_url_hint=(
            "https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/ "
            "(clinvar.vcf.gz + .tbi; update the date sub-folder to your download date)"
        ),
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="variant/clinvar/clinvar.vcf.gz.tbi",
        source="clinvar",
        download_url_hint="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/ (tabix index, same folder as VCF)",
        required_for_phase="M1",
    ),
    # This is for smoke test only because GCST90027158 related with cortex -> which organ is not available in AlphaGenome.
    RequiredFile(
        relative_path="variant/gwas/ad_bellenguez_2022/GCST90027158_buildGRCh38.tsv.gz",
        source="gwas_GCST90027158",
        download_url_hint=(
            "https://www.ebi.ac.uk/gwas/studies/GCST90027158 ; "
            "NOTE: raw file is VCF-format TSV, not a standard GWAS sumstats. "
            "Run scripts/prepare_bellenguez_for_epispectra.py to convert before use."
        ),
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="variant/gnomad/gnomad.genomes.v4.1.1.sites.chr1.vcf.bgz",
        source="gnomad",
        download_url_hint=(
            "https://gnomad.broadinstitute.org/downloads "
            "(GRCh38 v4.1 genomes → per-chromosome VCF; chr1 is sufficient for smoke test)"
        ),
        required_for_phase="M1",
        optional=True,
    ),
    # ===== Annotation (M1) ========================================================
    RequiredFile(
        relative_path="annotation/gencode/gencode.v49.annotation_Release49GRCh38.p14.gff3.gz",
        source="gencode",
        download_url_hint=(
            "https://www.gencodegenes.org/human/ "
            "(download comprehensive GFF3 for latest GRCh38 release, e.g. v49; "
            "rename to gencode.annotation.gff3.gz to keep path version-agnostic)"
        ),
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="annotation/ucsc_conservation/hg19ToHg38.over.chain.gz",
        source="ucsc_conservation",
        download_url_hint=(
            "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz "
            "(only needed if any raw input file is hg19-based)"
        ),
        required_for_phase="M1",
        optional=True,
    ),
    # ===== IMR-90 epigenome (M2) — senescence primary cell line ==================
    # AlphaGenome supports IMR-90 for: rna_seq, atac, chip_histone, contact_maps
    # (EFO:0001196; confirmed in docs/alphagenome_biosamples.csv)
    RequiredFile(
        relative_path="epigenome/encode/IMR90/ATAC/ENCFF770EAV.bigWig",
        source="encode",
        download_url_hint=(
            "https://www.encodeproject.org/experiments/ENCSR200OML/ "
            "(IMR-90 ATAC-seq GRCh38, Snyder lab Stanford; "
            "download 'fold change over control' BigWig, output type = signal p-value or fold change)"
        ),
        required_for_phase="M2",
    ),
    # ===== GM12878 / LCL epigenome (M2) — ENCODE tier-1 reference ================
    # AlphaGenome key: EFO:0002784 (LCL); EpiSpectra tissue label: LCL
    RequiredFile(
        relative_path="epigenome/encode/GM12878/ATAC/ENCFF180ZAY.bigWig",
        source="encode",
        download_url_hint=(
            "https://www.encodeproject.org/experiments/ENCSR095QNB/ "
            "(GM12878 ATAC-seq GRCh38, Snyder lab Stanford; "
            "download fold-change-over-control BigWig)"
        ),
        required_for_phase="M2",
    ),
    # ===== HepG2 epigenome (M2) — liver cell line, training diversity =============
    # AlphaGenome key: EFO:0001187; supports rna_seq, atac, chip_histone, contact_maps
    RequiredFile(
        relative_path="epigenome/encode/HepG2/H3K27ac/ENCFF493VUL.bigWig",
        source="encode",
        download_url_hint=(
            "https://www.encodeproject.org/experiments/ENCSR000AMO/ "
            "(HepG2 H3K27ac ChIP-seq; on the experiment page filter Files by "
            "Assembly=GRCh38, Output type=signal p-value, File format=bigWig)"
        ),
        required_for_phase="M2",
    ),
    # ===== HCT116 epigenome (M2) — colon cancer cell line, training diversity ====
    # AlphaGenome key: EFO:0002824; supports rna_seq, atac, chip_histone, contact_maps
    RequiredFile(
        relative_path="epigenome/encode/HCT116/H3K27ac/ENCFF758DHJ.bigWig",
        source="encode",
        download_url_hint=(
            "https://www.encodeproject.org/experiments/ENCSR661KMA/ "
            "(HCT116 H3K27ac ChIP-seq, Bernstein lab Broad; "
            "filter Files by Assembly=GRCh38, Output type=signal p-value, File format=bigWig)"
        ),
        required_for_phase="M2",
    ),
    # ===== GSE130306 IMR-90 senescence BigWig — DFT lens supplement (optional) ===
    # Use this as the --bigwig input for IMR-90 if you prefer a histone mark
    # over ATAC (e.g. to match the senescence biology of the Sati 2020 paper).
    # Download from: https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE130306
    # Recommended file: GSE130306_ChIP_RS_Senescent_H3K27me3_rpm.bw
    #   (replicative-senescence IMR-90, H3K27me3 RPM-normalised BigWig, hg19)
    # NOTE: this file is hg19-based — liftover to hg38 required before use
    #   (use annotation/ucsc_conservation/hg19ToHg38.over.chain.gz).
    RequiredFile(
        relative_path="epigenome/geo/gse130306/chip/GSE130306_ChIP_RS_Senescent_H3K27me3_rpm.bw",
        source="geo_gse130306",
        download_url_hint=(
            "https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE130306 "
            "(Supplementary file: GSE130306_ChIP_RS_Senescent_H3K27me3_rpm.bw; "
            "hg19 — must liftover to hg38 with hg19ToHg38.over.chain.gz)"
        ),
        required_for_phase="M2",
        optional=True,
    ),
    # ===== IMR-90 Hi-C contact map (M2) — L4 graph Laplacian =====================
    # Source: 4D Nucleome experiment 4DNEXODC6CI1 (in situ Hi-C, MboI, IMR-90)
    # Processed .mcool accession: 4DNFI8RH55DO (GRCh38, multi-resolution)
    # Download: https://data.4dnucleome.org/experiments-hi-c/4DNEXODC6CI1/
    #   → Files tab → select .mcool processed file → download
    # OPTIONAL: if unavailable, pass --skip-graph to
    #   compute_features_for_all_variants.py (disables L4 graph lens for IMR-90)
    RequiredFile(
        relative_path="epigenome/4dndataportal/IMR90_4DNFIR1JDZH7/4DNFIR1JDZH7.mcool",
        source="hic_4dn",
        download_url_hint=(
            "https://data.4dnucleome.org/experiments-hi-c/4DNEXODC6CI1/ "
            "(in situ Hi-C IMR-90 MboI; Files tab → .mcool processed file "
            "e.g. 4DNFI8RH55DO; rename to contact_map.mcool)"
        ),
        required_for_phase="M2",
        optional=True,
    ),
    # ===== GoDMC mQTL — methylation fallback if ROSMAP T3 unavailable (M2) ======
    RequiredFile(
        relative_path="methylation/godmc/assoc_meta_all.csv.gz",
        source="godmc",
        download_url_hint=(
            "https://mqtldb.godmc.org.uk/downloads "
            "(assoc_meta_all.csv.gz ~5.9 GB; NOT the GitHub analysis repo)"
        ),
        required_for_phase="M2",
        optional=True,
    ),
)


def validate_raw_layout(
    data_root: Path = DATA_ROOT,
    required: tuple[RequiredFile, ...] = REQUIRED_FILES,
) -> dict[str, list[str]]:
    """Audit user-placed raw files.

    Parameters
    ----------
    data_root:
        Project data root (default `epispectra_data/`).
    required:
        Manifest to check against. Defaults to `REQUIRED_FILES`.

    Returns
    -------
    dict
        Keys: ``present``, ``missing``, ``remediation``. Lists of strings each.
        Never raises; missing-root is reported as remediation rather than an error.
    """
    raw_root = data_root / "raw"
    present: list[str] = []
    missing: list[str] = []
    remediation: list[str] = []

    if not raw_root.exists():
        remediation.append(
            f"Create the raw-data root: mkdir -p {raw_root.as_posix()}  "
            "(then place files per docs/v2_03 §11.)"
        )

    for entry in required:
        target = raw_root / entry.relative_path
        if target.exists():
            present.append(str(target))
        else:
            missing.append(str(target))
            tag = " [OPTIONAL]" if entry.optional else ""
            remediation.append(
                f"[{entry.required_for_phase}]{tag} {entry.source}: download from "
                f"{entry.download_url_hint} and place at {target.as_posix()}"
            )

    return {"present": present, "missing": missing, "remediation": remediation}
