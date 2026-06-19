r"""ClinVar VCF parser → canonical `variants` schema (`docs/v2_03 §11.1`).

The user places `clinvar.vcf.gz` + index manually under
`epispectra_data/raw/variant/clinvar/<date>/`. We never download.

Non-coding filter: VEP `MC` (molecular consequence) field, with the
"non-coding-favored" terms whitelisted. Reviewer-status filter follows
`docs/v2_03 §2.3` (two-star or better).
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import polars as pl
import pysam

from epispectra.data.sources import Source
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

# ClinVar review-status whitelist per docs/v2_03 §2.3.
# String values follow ClinVar's CLNREVSTAT INFO field.
DEFAULT_REVIEW_STATUS_WHITELIST: tuple[str, ...] = (
    "practice_guideline",
    "reviewed_by_expert_panel",
    "criteria_provided,_multiple_submitters,_no_conflicts",
)

# Non-coding-favored VEP MC terms. A variant whose top consequence falls in this
# set is retained as a candidate non-coding variant. We deliberately err on the
# side of inclusion at this stage; downstream gating in M3 uses GENCODE overlap.
NONCODING_CONSEQUENCE_TERMS: frozenset[str] = frozenset({
    "intron_variant",
    "intergenic_variant",
    "5_prime_UTR_variant",
    "3_prime_UTR_variant",
    "regulatory_region_variant",
    "TF_binding_site_variant",
    "upstream_gene_variant",
    "downstream_gene_variant",
    "non_coding_transcript_variant",
    "non_coding_transcript_exon_variant",
    "mature_miRNA_variant",
})


def _is_simple_snv(rec: Any) -> bool:
    r"""True if record is a single-base substitution with exactly one ALT.

    EpiSpectra ingests SNVs only; multi-allelic and indels are skipped in the
    variant universe (`docs/implementation_roadmap.md §2.4 D1.2`).
    """
    ref = rec.ref
    alts = rec.alts
    if ref is None or alts is None or len(alts) != 1:
        return False
    alt = alts[0]
    if alt is None or len(ref) != 1 or len(alt) != 1:
        return False
    return str(ref).upper() in "ACGT" and str(alt).upper() in "ACGT"


def _passes_review(
    rec: Any, whitelist: tuple[str, ...]
) -> bool:
    r"""Reviewer-status filter on the CLNREVSTAT INFO field."""
    rev = rec.info.get("CLNREVSTAT")
    if rev is None:
        return False
    # CLNREVSTAT can be tuple-of-str or str depending on htslib version.
    if isinstance(rev, (tuple, list)):
        rev_list = [str(v) for v in rev]
    else:
        rev_list = [str(rev)]

    # htslib/pysam may split comma-containing ClinVar strings such as
    # "criteria_provided,_multiple_submitters,_no_conflicts" into a tuple.
    # Keep both the observed tokens and the comma-joined canonical form.
    normalized = set(rev_list)
    if len(rev_list) > 1:
        normalized.add(",".join(rev_list))
    return any(token in whitelist for token in normalized)


def _is_noncoding(rec: Any) -> bool:
    r"""True if any MC (molecular consequence) term is in our non-coding set."""
    mc = rec.info.get("MC")
    if mc is None:
        return False
    terms = mc if isinstance(mc, (tuple, list)) else [mc]
    for token in terms:
        # ClinVar MC entries look like "SO:0001627|intron_variant"; split on |
        parts = str(token).split("|")
        if len(parts) >= 2 and parts[1] in NONCODING_CONSEQUENCE_TERMS:
            return True
    return False


def _ensure_chr_prefix(chrom: str) -> str:
    r"""ClinVar VCF uses bare chromosome names (`"1"`); the project uses `"chr1"`."""
    return chrom if chrom.startswith("chr") else f"chr{chrom}"


def _iter_clinvar_records(
    vcf_path: Path,
    review_status_whitelist: tuple[str, ...],
    noncoding_only: bool,
) -> Iterator[dict[str, object]]:
    r"""Internal: stream filtered ClinVar records as canonical-row dicts."""
    variant_file = getattr(pysam, "VariantFile")
    with variant_file(str(vcf_path)) as vcf:
        for rec in vcf:
            if not _is_simple_snv(rec):
                continue
            if not _passes_review(rec, review_status_whitelist):
                continue
            if noncoding_only and not _is_noncoding(rec):
                continue

            chrom = _ensure_chr_prefix(str(rec.chrom))
            ref_raw = rec.ref
            alts = rec.alts
            if ref_raw is None or alts is None or alts[0] is None:
                continue
            ref = str(ref_raw).upper()
            alt = str(alts[0]).upper()
            pos = int(rec.pos)
            variant_id = f"{chrom}_{pos}_{ref}_{alt}"

            clnsig = rec.info.get("CLNSIG")
            if isinstance(clnsig, (tuple, list)):
                clnsig_str = ";".join(str(s) for s in clnsig)
            else:
                clnsig_str = str(clnsig) if clnsig is not None else None

            yield {
                "variant_id": variant_id,
                "chromosome": chrom,
                "position": pos,
                "ref": ref,
                "alt": alt,
                "rsid": str(rec.id) if rec.id is not None else None,
                "clinvar_significance": clnsig_str,
                "source_dataset": Source.CLINVAR.value,
            }


def load_clinvar_noncoding(
    vcf_path: Path,
    review_status_whitelist: tuple[str, ...] = DEFAULT_REVIEW_STATUS_WHITELIST,
    noncoding_only: bool = True,
) -> pl.DataFrame:
    r"""Read a ClinVar VCF and return rows conforming to the `variants` schema.

    Parameters
    ----------
    vcf_path:
        Path to a `clinvar.vcf.gz` placed manually by the user.
    review_status_whitelist:
        CLNREVSTAT values to retain. Default = two-star or better.
    noncoding_only:
        If True (default), keep only variants whose MC term is non-coding.

    Returns
    -------
    pl.DataFrame
        Columns: `variant_id`, `chromosome`, `position`, `ref`, `alt`, `rsid`,
        `clinvar_significance`, `source_dataset`. Numeric fields that have no
        ClinVar mapping (`gnomad_maf`, `phylop_100way`, …) are filled in
        downstream by `data.gnomad` / `data.encode` joins.

    Notes
    -----
    Streams the entire file (no `fetch` region call), so this is suitable for
    full-genome ClinVar VCFs. For chromosome-restricted sweeps use
    `pysam.VariantFile.fetch` directly in your own script.
    """
    if not vcf_path.exists():
        raise FileNotFoundError(f"ClinVar VCF not found: {vcf_path}")
    _LOG.info("Loading ClinVar VCF: %s", vcf_path)

    rows = list(_iter_clinvar_records(vcf_path, review_status_whitelist, noncoding_only))
    _LOG.info("ClinVar: %d variants retained after filters", len(rows))

    schema: dict[str, type[pl.DataType] | pl.DataType] = {
        "variant_id": pl.String,
        "chromosome": pl.String,
        "position": pl.Int64,
        "ref": pl.String,
        "alt": pl.String,
        "rsid": pl.String,
        "clinvar_significance": pl.String,
        "source_dataset": pl.String,
    }
    return pl.DataFrame(rows, schema=schema)
