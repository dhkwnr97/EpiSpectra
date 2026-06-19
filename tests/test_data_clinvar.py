"""ClinVar VCF parser unit tests using a synthetic VCF.

We construct a tiny pysam-writable VCF with three records exercising:
- a passing two-star non-coding SNV (kept)
- a coding SNV (dropped by `noncoding_only=True`)
- a multi-allelic record (dropped by `_is_simple_snv`)
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pysam
import pytest

from epispectra.data.clinvar import (
    DEFAULT_REVIEW_STATUS_WHITELIST,
    load_clinvar_noncoding,
)
from epispectra.data.sources import Source


def _make_synthetic_clinvar(tmp_path: Path) -> Path:
    """Write a minimal ClinVar-shaped VCF (no index needed; we iterate, not fetch)."""
    header = pysam.VariantHeader()
    header.add_line("##fileformat=VCFv4.2")
    header.info.add("CLNREVSTAT", ".", "String", "ClinVar review status")
    header.info.add("CLNSIG", ".", "String", "ClinVar clinical significance")
    header.info.add("MC", ".", "String", "Molecular consequence (SO_id|term)")
    header.contigs.add("1", length=250_000_000)
    header.contigs.add("2", length=250_000_000)

    vcf_path = tmp_path / "synthetic_clinvar.vcf"
    with pysam.VariantFile(str(vcf_path), "w", header=header) as vcf:
        # Non-coding SNV, two-star review — KEEP
        rec = vcf.new_record(
            contig="1",
            start=99,
            stop=100,
            alleles=("A", "G"),
            id="rs1",
            info={
                "CLNREVSTAT": ("criteria_provided,_multiple_submitters,_no_conflicts",),
                "CLNSIG": ("Pathogenic",),
                "MC": ("SO:0001627|intron_variant",),
            },
        )
        vcf.write(rec)

        # Coding SNV (missense) — DROP under noncoding_only=True
        rec = vcf.new_record(
            contig="1",
            start=199,
            stop=200,
            alleles=("C", "T"),
            id="rs2",
            info={
                "CLNREVSTAT": ("reviewed_by_expert_panel",),
                "CLNSIG": ("Pathogenic",),
                "MC": ("SO:0001583|missense_variant",),
            },
        )
        vcf.write(rec)

        # Multi-allelic — DROP regardless
        rec = vcf.new_record(
            contig="2",
            start=299,
            stop=300,
            alleles=("A", "G", "T"),
            id="rs3",
            info={
                "CLNREVSTAT": ("reviewed_by_expert_panel",),
                "CLNSIG": ("Pathogenic",),
                "MC": ("SO:0001627|intron_variant",),
            },
        )
        vcf.write(rec)

        # Low review status (single submitter) — DROP
        rec = vcf.new_record(
            contig="2",
            start=399,
            stop=400,
            alleles=("G", "A"),
            id="rs4",
            info={
                "CLNREVSTAT": ("criteria_provided,_single_submitter",),
                "CLNSIG": ("Pathogenic",),
                "MC": ("SO:0001627|intron_variant",),
            },
        )
        vcf.write(rec)

    return vcf_path


def test_clinvar_filters_keep_only_passing_noncoding_snv(tmp_path: Path) -> None:
    vcf_path = _make_synthetic_clinvar(tmp_path)
    df = load_clinvar_noncoding(vcf_path)

    assert df.height == 1, f"expected 1 surviving variant, got {df.height}"
    row = df.row(0, named=True)
    assert row["variant_id"] == "chr1_100_A_G"
    assert row["chromosome"] == "chr1"
    assert row["position"] == 100
    assert row["ref"] == "A"
    assert row["alt"] == "G"
    assert row["rsid"] == "rs1"
    assert "Pathogenic" in row["clinvar_significance"]
    assert row["source_dataset"] == Source.CLINVAR.value


def test_clinvar_noncoding_only_false_keeps_coding(tmp_path: Path) -> None:
    """With `noncoding_only=False`, the missense SNV survives the SNV filter
    plus review filter and must be retained."""
    vcf_path = _make_synthetic_clinvar(tmp_path)
    df = load_clinvar_noncoding(vcf_path, noncoding_only=False)
    assert df.height == 2  # intron + missense
    assert "chr1_200_C_T" in df["variant_id"].to_list()


def test_clinvar_review_whitelist_is_strict(tmp_path: Path) -> None:
    """A whitelist that does not include the record's CLNREVSTAT drops it."""
    vcf_path = _make_synthetic_clinvar(tmp_path)
    df = load_clinvar_noncoding(
        vcf_path,
        review_status_whitelist=("practice_guideline",),
    )
    assert df.height == 0


def test_clinvar_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_clinvar_noncoding(tmp_path / "absent.vcf.gz")


def test_clinvar_emits_canonical_schema(tmp_path: Path) -> None:
    vcf_path = _make_synthetic_clinvar(tmp_path)
    df = load_clinvar_noncoding(vcf_path)
    assert df.columns == [
        "variant_id",
        "chromosome",
        "position",
        "ref",
        "alt",
        "rsid",
        "clinvar_significance",
        "source_dataset",
    ]
    assert isinstance(df.schema["position"], pl.Int64)


def test_default_review_whitelist_matches_blueprint() -> None:
    """Two-star or better per docs/v2_03 §2.3."""
    assert "reviewed_by_expert_panel" in DEFAULT_REVIEW_STATUS_WHITELIST
    assert "practice_guideline" in DEFAULT_REVIEW_STATUS_WHITELIST
    assert "criteria_provided,_single_submitter" not in DEFAULT_REVIEW_STATUS_WHITELIST
