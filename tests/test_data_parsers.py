"""Smaller parser modules (GENCODE, ENCODE validator, gnomAD signature)."""

from __future__ import annotations

import gzip
from pathlib import Path

import polars as pl
import pytest

from epispectra.data.encode import EncodeValidation, validate_encode_accession_dir
from epispectra.data.gencode import _parse_attributes, load_gencode_v45
from epispectra.data.gwas import load_bellenguez_2022

# -------- GENCODE --------


def test_parse_attributes_simple() -> None:
    attrs = _parse_attributes(
        "ID=gene1;gene_id=ENSG000001.5;gene_name=AAA;gene_type=protein_coding"
    )
    assert attrs == {
        "ID": "gene1",
        "gene_id": "ENSG000001.5",
        "gene_name": "AAA",
        "gene_type": "protein_coding",
    }


def test_parse_attributes_handles_empty_tokens() -> None:
    attrs = _parse_attributes(";gene_id=X;;gene_name=Y;")
    assert attrs == {"gene_id": "X", "gene_name": "Y"}


def test_load_gencode_handles_gz(tmp_path: Path) -> None:
    """A minimal GFF3 with one gene + one transcript + one exon."""
    target = tmp_path / "gencode.gff3.gz"
    rows = "\n".join(
        [
            "##gff-version 3",
            "chr1\tHAVANA\tgene\t11869\t14409\t.\t+\t.\tID=gene1;gene_id=ENSG000001.5;gene_name=AAA;gene_type=protein_coding",
            "chr1\tHAVANA\ttranscript\t11869\t14409\t.\t+\t.\tID=tx1;gene_id=ENSG000001.5;transcript_id=ENST001.1;transcript_type=protein_coding",
            "chr1\tHAVANA\texon\t11869\t12227\t.\t+\t.\tID=exon1;gene_id=ENSG000001.5;transcript_id=ENST001.1",
        ]
    )
    with gzip.open(target, "wt", encoding="utf-8") as fh:
        fh.write(rows + "\n")

    df = load_gencode_v45(target)
    assert df.height == 3
    assert df.columns == [
        "feature",
        "chromosome",
        "start",
        "end",
        "strand",
        "gene_id",
        "gene_name",
        "gene_type",
        "transcript_id",
        "transcript_type",
    ]
    assert set(df["feature"].to_list()) == {"gene", "transcript", "exon"}
    assert df.filter(pl.col("feature") == "gene")["gene_name"][0] == "AAA"


def test_load_gencode_missing_file_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_gencode_v45(tmp_path / "absent.gff3.gz")


def test_load_gencode_feature_whitelist(tmp_path: Path) -> None:
    target = tmp_path / "tiny.gff3"
    target.write_text(
        "\n".join(
            [
                "chr1\tHAVANA\tgene\t1\t100\t.\t+\t.\tgene_id=A",
                "chr1\tHAVANA\texon\t1\t100\t.\t+\t.\tgene_id=A",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = load_gencode_v45(target, feature_whitelist=("gene",))
    assert df.height == 1
    assert df["feature"][0] == "gene"


# -------- GWAS --------


def test_load_bellenguez_ready_tsv_uses_harmonized_columns(tmp_path: Path) -> None:
    target = tmp_path / "Bellenguez_GRCh38_ready.tsv"
    target.write_text(
        "\n".join(
            [
                "hm_chrom\thm_pos\thm_other_allele\thm_effect_allele\thm_beta\tstandard_error\tp_value\thm_effect_allele_frequency\tN\tn_cases\tn_controls",
                "1\t101\tA\tG\t0.2\t0.05\t1e-6\t0.12\t487511\t85934\t401577",
                "X\t102\tC\tT\t0.1\t0.04\t1e-7\t0.22\t487511\t85934\t401577",
                "Y\t103\tG\tA\t-0.1\t0.03\t1e-8\t0.32\t487511\t85934\t401577",
                "GL000220.1\t202\tC\tT\t0.3\t0.07\t1e-7\t0.08\t487511\t85934\t401577",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = load_bellenguez_2022(target, p_value_max=1e-5)

    assert df.height == 3
    assert df["variant_id"][0] == "chr1_101_A_G"
    assert df["variant_id"].to_list()[1:] == ["chrX_102_C_T", "chrY_103_G_A"]
    assert df["effect_allele"][0] == "G"
    assert df["other_allele"][0] == "A"
    assert df["beta"][0] == pytest.approx(0.2)
    assert df["n"][0] == 487511
    assert isinstance(df.schema["eaf"], pl.Float32)
    assert isinstance(df.schema["n"], pl.Int32)


def test_load_bellenguez_ready_tsv_does_not_infer_chromosome_as_integer(
    tmp_path: Path,
) -> None:
    target = tmp_path / "Bellenguez_GRCh38_ready.tsv"
    header = "hm_chrom\thm_pos\thm_other_allele\thm_effect_allele\thm_beta\tstandard_error\tp_value\thm_effect_allele_frequency\tN"
    autosomal_rows = [f"1\t{i}\tA\tG\t0.2\t0.05\t1e-6\t0.12\t487511" for i in range(1, 10002)]
    target.write_text(
        "\n".join(
            [
                header,
                *autosomal_rows,
                "X\t20001\tC\tT\t0.1\t0.04\t1e-7\t0.22\t487511",
                "1_KI270766v1_alt\t20002\tG\tA\t0.3\t0.07\t1e-7\t0.08\t487511",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    df = load_bellenguez_2022(target, p_value_max=1e-5)

    assert "chrX_20001_C_T" in df["variant_id"].to_list()
    assert not df["chromosome"].str.contains("KI270766").any()


# -------- ENCODE validator --------


def test_encode_validator_missing_folder(tmp_path: Path) -> None:
    result = validate_encode_accession_dir(tmp_path / "ENCSR_absent")
    assert isinstance(result, EncodeValidation)
    assert not result.ok
    assert any("does not exist" in issue for issue in result.issues)


def test_encode_validator_no_metadata(tmp_path: Path) -> None:
    leaf = tmp_path / "ENCSR000ABC"
    leaf.mkdir()
    (leaf / "signal.bigWig").write_bytes(b"")
    result = validate_encode_accession_dir(leaf)
    assert result.has_bigwig
    assert not result.has_metadata_json
    assert any("metadata.json missing" in issue for issue in result.issues)


def test_encode_validator_wrong_build(tmp_path: Path) -> None:
    leaf = tmp_path / "ENCSR000XYZ"
    leaf.mkdir()
    (leaf / "signal.bigWig").write_bytes(b"")
    (leaf / "metadata.json").write_text(
        '{"assembly": "hg19"}',
        encoding="utf-8",
    )
    result = validate_encode_accession_dir(leaf)
    assert result.genome_build == "hg19"
    assert any("hg19" in issue or "GRCh38" in issue for issue in result.issues)


def test_encode_validator_ok_grch38(tmp_path: Path) -> None:
    leaf = tmp_path / "ENCSR000GOOD"
    leaf.mkdir()
    (leaf / "signal.bigWig").write_bytes(b"")
    (leaf / "metadata.json").write_text(
        '{"assembly": "GRCh38"}',
        encoding="utf-8",
    )
    result = validate_encode_accession_dir(leaf)
    assert result.ok, f"unexpected issues: {result.issues}"
    assert result.genome_build == "GRCh38"
    assert result.has_bigwig
