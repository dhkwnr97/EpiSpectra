"""Provenance README writer + SHA256 checksum manager."""

from __future__ import annotations

from pathlib import Path

import pytest

from epispectra.data.sources import AccessTier, Source
from epispectra.ingest.manifest import (
    compute_sha256,
    update_checksums,
    write_provenance_readme,
)


def test_provenance_readme_contains_all_template_fields(tmp_path: Path) -> None:
    leaf = tmp_path / "raw" / "variant" / "clinvar" / "2026-05-15"
    written = write_provenance_readme(
        leaf_dir=leaf,
        accession="2026-05-15",
        source=Source.CLINVAR,
        url="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/",
        date_iso="2026-05-15",
        downloader="abc",
        file_format="VCF (bgzipped) + Tabix index",
        license_string="Public domain (NCBI)",
        filenames=["clinvar.vcf.gz", "clinvar.vcf.gz.tbi"],
    )
    assert written.exists()
    text = written.read_text(encoding="utf-8")
    for field in (
        "2026-05-15",
        "clinvar",
        "abc",
        "VCF (bgzipped)",
        "Public domain",
        "GRCh38",
        "T1",
        "clinvar.vcf.gz.tbi",
    ):
        assert field in text, f"README missing field {field!r}"


def test_provenance_readme_respects_tier_override(tmp_path: Path) -> None:
    leaf = tmp_path / "leaf"
    write_provenance_readme(
        leaf_dir=leaf,
        accession="ROSMAP-test",
        source=Source.ROSMAP,
        url="https://adknowledgeportal.synapse.org/",
        date_iso="2026-05-15",
        downloader="abc",
        file_format="IDAT",
        license_string="Controlled access",
        access_tier=AccessTier.T3,
    )
    text = (leaf / "README.md").read_text(encoding="utf-8")
    assert "T3" in text


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    """Streaming SHA matches single-shot hashlib for a small file."""
    import hashlib

    target = tmp_path / "blob.bin"
    payload = b"hello, EpiSpectra\n" * 1024
    target.write_bytes(payload)
    expected = hashlib.sha256(payload).hexdigest()
    assert compute_sha256(target) == expected


def test_update_checksums_writes_and_dedupes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    a = tmp_path / "a.txt"
    a.write_text("hello", encoding="utf-8")
    b = tmp_path / "b.txt"
    b.write_text("world", encoding="utf-8")

    checksum_file = tmp_path / "manifests" / "checksums.sha256"
    update_checksums([a, b], checksum_file=checksum_file, repo_root=tmp_path)

    content_first = checksum_file.read_text(encoding="utf-8").strip().splitlines()
    non_comment = [line for line in content_first if line and not line.startswith("#")]
    assert len(non_comment) == 2

    # Re-run: same two files → should not duplicate.
    update_checksums([a, b], checksum_file=checksum_file, repo_root=tmp_path)
    content_after = checksum_file.read_text(encoding="utf-8").strip().splitlines()
    non_comment_after = [line for line in content_after if line and not line.startswith("#")]
    assert len(non_comment_after) == 2


def test_update_checksums_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        update_checksums(
            [tmp_path / "nope.bin"],
            checksum_file=tmp_path / "manifests" / "checksums.sha256",
            repo_root=tmp_path,
        )
