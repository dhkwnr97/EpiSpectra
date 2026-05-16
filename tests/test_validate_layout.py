"""`validate_raw_layout()` reports present / missing files + actionable remediation
hints. M0 ships an empty `REQUIRED_FILES`; this test injects a synthetic manifest
to exercise the full code path.
"""

from __future__ import annotations

from pathlib import Path

from epispectra.util.validate_layout import RequiredFile, validate_raw_layout


def test_empty_manifest_returns_empty_present_and_missing(tmp_data_root: Path) -> None:
    report = validate_raw_layout(data_root=tmp_data_root, required=())
    assert report["present"] == []
    assert report["missing"] == []
    assert report["remediation"] == []


def test_missing_file_reports_remediation(tmp_data_root: Path) -> None:
    manifest = (
        RequiredFile(
            relative_path="variant/clinvar/2026-05-15/clinvar.vcf.gz",
            source="clinvar",
            download_url_hint="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/",
            required_for_phase="M1",
        ),
    )
    report = validate_raw_layout(data_root=tmp_data_root, required=manifest)
    assert len(report["present"]) == 0
    assert len(report["missing"]) == 1
    assert len(report["remediation"]) == 1
    assert "M1" in report["remediation"][0]
    assert "clinvar" in report["remediation"][0]
    assert "clinvar.vcf.gz" in report["missing"][0]


def test_present_file_recognized(tmp_data_root: Path) -> None:
    target = tmp_data_root / "raw" / "variant" / "clinvar" / "2026-05-15" / "clinvar.vcf.gz"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"")  # zero-byte placeholder is enough for existence check

    manifest = (
        RequiredFile(
            relative_path="variant/clinvar/2026-05-15/clinvar.vcf.gz",
            source="clinvar",
            download_url_hint="https://ftp.ncbi.nlm.nih.gov/pub/clinvar/vcf_GRCh38/",
            required_for_phase="M1",
        ),
    )
    report = validate_raw_layout(data_root=tmp_data_root, required=manifest)
    assert len(report["present"]) == 1
    assert len(report["missing"]) == 0
    assert str(target) in report["present"]


def test_missing_raw_root_reported_as_remediation(tmp_path: Path) -> None:
    """`raw/` doesn't exist yet — remediation hint must include `mkdir`."""
    report = validate_raw_layout(data_root=tmp_path / "absent", required=())
    assert any("mkdir" in msg for msg in report["remediation"])


def test_optional_files_tagged_in_remediation(tmp_data_root: Path) -> None:
    manifest = (
        RequiredFile(
            relative_path="optional/foo.tsv",
            source="foo",
            download_url_hint="https://example.com",
            required_for_phase="M2",
            optional=True,
        ),
    )
    report = validate_raw_layout(data_root=tmp_data_root, required=manifest)
    assert "OPTIONAL" in report["remediation"][0]
