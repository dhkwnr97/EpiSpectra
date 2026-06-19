"""Canonical enums for data sources and access tiers (`docs/v2_03 §1, §11`).

Used as provenance tags on every parquet row and every `RequiredFile` entry.
Never raise — these are pure data declarations.
"""

from __future__ import annotations

from enum import StrEnum


class AccessTier(StrEnum):
    """Data-access tier per `docs/v2_03 §1`.

    T1 = fully open (HTTP/FTP, no auth).
    T2 = free registration (email confirmation only).
    T3 = Data Access Committee approval required (DUC + IRB).
    """

    T1 = "T1"
    T2 = "T2"
    T3 = "T3"


class Source(StrEnum):
    """Stable provenance tag written into every parquet `source_dataset` cell."""

    # Variant catalogs
    CLINVAR = "clinvar"
    GNOMAD = "gnomad"
    DBSNP = "dbsnp"

    # GWAS
    GWAS_BELLENGUEZ_2022 = "gwas_GCST90027158"

    # Epigenomic tracks
    ENCODE = "encode"
    ROADMAP = "roadmap"
    CHIPATLAS = "chipatlas"

    # Chromatin contact
    HIC_4DN = "hic_4dn"
    HIC_ENCODE = "hic_encode"
    GEO_GSE130306 = "geo_gse130306"

    # Methylation / mQTL
    ROSMAP = "rosmap"           # T3
    GODMC = "godmc"             # T1
    EWAS_CATALOG = "ewas_catalog"

    # Annotation
    GENCODE = "gencode"
    JASPAR = "jaspar"
    HOCOMOCO = "hocomoco"
    FANTOM5 = "fantom5"
    ENSEMBL_REG = "ensembl_regulatory"
    CADD = "cadd"
    UCSC_CONSERVATION = "ucsc_conservation"

    # Disease-specific gene lists
    CELLAGE = "cellage"
    SENEQUEST = "senequest"

    # AlphaGenome (substrate; not a "raw data" source per se but tracked here for completeness)
    ALPHAGENOME = "alphagenome"


# Tier map for fast lookup; aligned with `docs/v2_03 §1`.
SOURCE_TIERS: dict[Source, AccessTier] = {
    Source.CLINVAR: AccessTier.T1,
    Source.GNOMAD: AccessTier.T1,
    Source.DBSNP: AccessTier.T1,
    Source.GWAS_BELLENGUEZ_2022: AccessTier.T1,
    Source.ENCODE: AccessTier.T1,
    Source.ROADMAP: AccessTier.T1,
    Source.CHIPATLAS: AccessTier.T1,
    Source.HIC_4DN: AccessTier.T1,
    Source.HIC_ENCODE: AccessTier.T1,
    Source.GEO_GSE130306: AccessTier.T1,
    Source.ROSMAP: AccessTier.T3,
    Source.GODMC: AccessTier.T1,
    Source.EWAS_CATALOG: AccessTier.T1,
    Source.GENCODE: AccessTier.T1,
    Source.JASPAR: AccessTier.T1,
    Source.HOCOMOCO: AccessTier.T1,
    Source.FANTOM5: AccessTier.T1,
    Source.ENSEMBL_REG: AccessTier.T1,
    Source.CADD: AccessTier.T1,
    Source.UCSC_CONSERVATION: AccessTier.T1,
    Source.CELLAGE: AccessTier.T1,
    Source.SENEQUEST: AccessTier.T1,
    Source.ALPHAGENOME: AccessTier.T2,  # API key required
}


def tier_for(source: Source) -> AccessTier:
    """Return the access tier for a `Source`. Total over the enum."""
    return SOURCE_TIERS[source]
