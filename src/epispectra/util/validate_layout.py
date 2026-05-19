"""Raw-data layout validator.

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
    """One row of the data-availability manifest.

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


# Week-1 starter set per `docs/v2_03 §13` + AD case-study additions.
# Paths intentionally include the ISO-date or version directory so the user
# remembers to record when they downloaded each file. Override the date / version
# segment if your local copy uses a different one.
REQUIRED_FILES: tuple[RequiredFile, ...] = (
    # --- Variant catalogs ---
    RequiredFile(
        relative_path="variant/clinvar/2026-05-15/clinvar.vcf.gz",
        source="clinvar",
        download_url_hint="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/",
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="variant/clinvar/2026-05-15/clinvar.vcf.gz.tbi",
        source="clinvar",
        download_url_hint="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/",
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="variant/gnomad/v4.1/gnomad.genomes.v4.1.sites.chr1.vcf.bgz",
        source="gnomad",
        download_url_hint="https://gnomad.broadinstitute.org/downloads (v4.1 genomes)",
        required_for_phase="M1",
        optional=True,  # one chromosome is enough for the smoke test
    ),
    RequiredFile(
        relative_path="variant/gwas/ad_bellenguez_2022/GCST90027158_buildGRCh38.tsv.gz",
        source="gwas_GCST90027158",
        download_url_hint="https://www.ebi.ac.uk/gwas/studies/GCST90027158",
        required_for_phase="M1",
    ),
    # --- Annotation ---
    RequiredFile(
        relative_path="annotation/gencode/v45/gencode.v45.annotation.gff3.gz",
        source="gencode",
        download_url_hint="https://www.gencodegenes.org/human/release_45.html",
        required_for_phase="M1",
    ),
    # --- Epigenomic tracks (Week-1 starter: brain cortex + IMR-90) ---
    RequiredFile(
        relative_path="epigenome/encode/ENCSR000_cortex_atac/signal.bigWig",
        source="encode",
        download_url_hint="https://www.encodeproject.org (search: tissue=cortex, assay=ATAC-seq, GRCh38, BigWig signal-p-value)",
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="epigenome/encode/ENCSR000_cortex_atac/metadata.json",
        source="encode",
        download_url_hint="ENCODE accession metadata; download together with BigWig",
        required_for_phase="M1",
    ),
    RequiredFile(
        relative_path="epigenome/encode/ENCSR000_imr90_atac/signal.bigWig",
        source="encode",
        download_url_hint="https://www.encodeproject.org (biosample=IMR-90, assay=ATAC-seq, GRCh38)",
        required_for_phase="M2",
        optional=True,
    ),
    RequiredFile(
        relative_path="epigenome/encode/ENCSR000_cortex_h3k27ac/signal.bigWig",
        source="encode",
        download_url_hint="https://www.encodeproject.org (tissue=cortex, target=H3K27ac, GRCh38)",
        required_for_phase="M2",
    ),
    # --- Hi-C ---
    RequiredFile(
        relative_path="contact/4dn/4DNES_cortex_hic/contact_map.mcool",
        source="hic_4dn",
        download_url_hint="https://data.4dnucleome.org (filter: tissue=brain cortex, assay=Hi-C, processed file=.mcool)",
        required_for_phase="M2",
    ),
    # --- Senescence dataset ---
    RequiredFile(
        relative_path="contact/geo_gse130306/GSE130306_supplementary.tar.gz",
        source="geo_gse130306",
        download_url_hint="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE130306",
        required_for_phase="M2",
    ),
    # --- Methylation (GoDMC fallback if ROSMAP T3 unavailable) ---
    RequiredFile(
        relative_path="methylation/godmc/godmc_phase2_assoc.tsv.gz",
        source="godmc",
        download_url_hint="http://www.godmc.org.uk/downloads.html",
        required_for_phase="M2",
        optional=True,  # only if you don't have ROSMAP access
    ),
    # --- Liftover chain (only if any hg19 file is present) ---
    RequiredFile(
        relative_path="annotation/ucsc_conservation/hg19ToHg38.over.chain.gz",
        source="ucsc_conservation",
        download_url_hint="https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz",
        required_for_phase="M1",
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
