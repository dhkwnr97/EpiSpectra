# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of reading, harmonizing and filtering summary statistics."""

import gzip
import logging
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.special import ndtri_exp
from scipy.stats import norm

from epispectra.config import InputConfig, config_hash, load_config
from epispectra.m0.harmonize import (
    GWAS_SSF,
    SECTIONS,
    STAGE,
    STANDARD,
    Filters,
    harmonize,
    inputs,
    read_sumstats,
    run,
    too_many_strand_flipped,
)
from epispectra.m0.refseq import RefGenome
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M0_VARIANTS
from tests.conftest import frame, write_cfg
from tests.fixtures.genome import make_genome
from tests.fixtures.sumstats import SynthLocus, synth_sumstats

_COMPLEMENT = {"A": "T", "C": "G", "G": "C", "T": "A"}


def ref_at(genome: RefGenome, pos: int, chrom: str = "chr1") -> str:
    return genome.fetch(chrom, pos - 1, pos)


def other_base(base: str) -> str:
    """A base that is neither ``base`` nor its complement."""
    return next(b for b in "ACGT" if b not in (base, _COMPLEMENT[base]))


def mismatch_alleles(genome: RefGenome, pos: int) -> dict[str, str]:
    """Two alleles of which neither matches the reference, also not after complementing."""
    ref = ref_at(genome, pos)
    ea, nea = (b for b in "ACGT" if b not in (ref, _COMPLEMENT[ref]))
    return {"ea": ea, "nea": nea}


def rows(genome: RefGenome, data: Sequence[dict[str, Any]]) -> pl.DataFrame:
    """A raw table; a row without alleles gets NEA = reference base and EA = another one."""
    filled: list[dict[str, Any]] = []
    for row in data:
        name = str(row["chrom"]).removeprefix("chr")
        ref = ref_at(genome, row["pos"]) if name in ("1", "2", "8", "22") else "A"
        filled.append({"ea": other_base(ref), "nea": ref, **row})
    return frame(filled)


def snv(genome: RefGenome, pos: int, **fields: Any) -> dict[str, Any]:
    """One chr1 SNV row with a usable beta and SE."""
    ref = ref_at(genome, pos)
    return {"chrom": "1", "pos": pos, "ea": other_base(ref), "nea": ref, "beta": 0.1, "se": 0.02} | fields


def test_common_sumstats_quirks(genome, ssf_cfg):               # Review Focus 1
    raw = rows(genome, [
        dict(chrom="1",    pos=101_000, beta=0.5,  se=0.01, p=0.0),              # p underflow
        dict(chrom="chr1", pos=102_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="23",   pos=103_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="X",    pos=104_000, beta=0.1,  se=0.02, p=5.7e-7),
        dict(chrom="1",    pos=105_000, beta=0.2,  se=0.0,  p=1e-3, eaf=0.3),    # SE 0: p에서 |z|, V는 근사
        dict(chrom="1",    pos=106_000, beta=-0.2, se=None, p=1e-3, eaf=0.3),    # SE 없음
        dict(chrom="1",    pos=107_000, beta=None, odds_ratio=1.2, se=0.05, p=2.6e-4),
        dict(chrom="1",    pos=108_000, beta=None, se=None, p=0.0),              # 쓸 수 없음
        dict(chrom="1",    pos=109_000, ea="I", nea="D", beta=0.1, se=0.02, p=5.7e-7),
    ])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    z = dict(zip(out["pos"], out["z"]))  # noqa: B905
    assert z[101_000] == pytest.approx(50.0) and z[107_000] == pytest.approx(math.log(1.2) / 0.05)
    assert z[105_000] == pytest.approx(norm.isf(5e-4)) and z[106_000] == pytest.approx(-norm.isf(5e-4))
    assert out.filter(pl.col("pos") == 105_000)["v"][0] == pytest.approx(1 / (2 * 1e5 * 0.3 * 0.7))
    assert why == {"non_autosomal": 2, "no_usable_statistic": 1, "unsupported_allele": 1}
    assert out.columns[:13] == list(M0_VARIANTS) and out["chrom"].unique().to_list() == ["chr1"]


def test_allele_orientation(genome, ssf_cfg):
    ref = genome.fetch("chr1", 199_999, 200_000); alt = other_base(ref)  # noqa: E702
    out, why = harmonize(frame([
        dict(chrom="1", pos=200_000, ea=alt, nea=ref, beta=0.1, se=0.02),                 # EA가 ALT
        dict(chrom="1", pos=200_000 + 10, ea=ref_at(genome, 200_010), nea=other_base(ref_at(genome, 200_010)), beta=0.1, se=0.02),
        dict(chrom="1", pos=200_020, ea="N", nea="N", beta=0.1, se=0.02),
        dict(chrom="1", pos=200_030, **mismatch_alleles(genome, 200_030), beta=0.1, se=0.02),
    ]), ssf_cfg, genome, None)
    assert out["ea_is_alt"].to_list() == [True, False]
    assert out["variant_id"][0] == f"chr1:200000:{ref}:{alt}"
    assert why == {"unsupported_allele": 1, "ref_mismatch": 1}


def test_effect_allele_statistics_are_not_reoriented(genome, ssf_cfg):
    ref = ref_at(genome, 210_000)
    raw = frame([dict(chrom="1", pos=210_000, ea=ref, nea=other_base(ref), beta=0.1, se=0.02, eaf=0.7)])
    row = harmonize(raw, ssf_cfg, genome, None)[0].row(0, named=True)
    assert row["ea_is_alt"] is False and (row["ref"], row["alt"]) == (ref, other_base(ref))
    assert (row["beta"], row["eaf"], row["se"]) == (0.1, 0.7, 0.02) and row["z"] == pytest.approx(5.0)


def test_strand_flip_and_indels(genome, ssf_cfg):
    ref = ref_at(genome, 220_000)
    flipped = dict(chrom="1", pos=220_000, ea=_COMPLEMENT[other_base(ref)], nea=_COMPLEMENT[ref])
    long_ref = genome.fetch("chr1", 220_099, 220_103)
    deletion = dict(chrom="1", pos=220_100, ea=long_ref[0], nea=long_ref)
    raw = frame([flipped | {"beta": 0.1, "se": 0.02}, deletion | {"beta": 0.1, "se": 0.02}])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    assert why == {}
    assert out["variant_id"][0] == f"chr1:220000:{ref}:{other_base(ref)}"
    assert "strand_flipped" in out["flags"][0].to_list()
    assert (out["ref"][1], out["alt"][1], out["ea_is_alt"][1]) == (long_ref, long_ref[0], True)


def test_indel_is_not_retried_on_the_other_strand(genome, ssf_cfg):
    long_ref = genome.fetch("chr1", 230_099, 230_103)
    reverse = long_ref.translate(str.maketrans("ACGT", "TGCA"))[::-1]
    assert reverse != long_ref
    alleles = {"ea": _COMPLEMENT[long_ref[0]], "nea": reverse}  # match only once complemented
    raw = frame([{"chrom": "1", "pos": 230_100, "beta": 0.1, "se": 0.02} | alleles])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    assert why == {"ref_mismatch": 1} and out.height == 0


def _indel(genome: RefGenome, pos: int, ea: str, nea: str) -> tuple[pl.DataFrame, dict[str, int]]:
    ssf = InputConfig(sumstats=Path("unused"), build="hg38", trait_type="quantitative", n_total=1000)
    raw = frame([{"chrom": "1", "pos": pos, "ea": ea, "nea": nea, "beta": 0.1, "se": 0.02, "eaf": 0.3}])
    return harmonize(raw, ssf, genome, None)


@pytest.mark.parametrize("ea_is_long", [False, True])
def test_indel_with_the_long_allele_on_the_reference(genome, ea_is_long):
    long = genome.fetch("chr1", 250_099, 250_103)
    short = long[0]  # a prefix, so it matches the reference too
    ea, nea = (long, short) if ea_is_long else (short, long)
    out, why = _indel(genome, 250_100, ea, nea)
    assert why == {} and out["variant_id"].to_list() == [f"chr1:250100:{long}:{short}"]
    assert out["ea_is_alt"].to_list() == [not ea_is_long]
    assert out["flags"].to_list() == [["indel_ref_ambiguous"]]
    assert (out["beta"][0], out["z"][0], out["eaf"][0]) == (0.1, pytest.approx(5.0), 0.3)


@pytest.mark.parametrize("ea_is_long", [False, True])
def test_insertion_whose_long_allele_is_not_the_reference(genome, ea_is_long):
    ref = genome.fetch("chr1", 260_099, 260_103)
    short, long = ref[0], ref[0] + _COMPLEMENT[ref[1]] + "AC"
    ea, nea = (long, short) if ea_is_long else (short, long)
    out, why = _indel(genome, 260_100, ea, nea)
    assert why == {} and out["variant_id"].to_list() == [f"chr1:260100:{short}:{long}"]
    assert out["ea_is_alt"].to_list() == [ea_is_long]
    assert out["flags"].to_list() == [[]]


@pytest.mark.parametrize("ea_is_long", [False, True])
def test_indel_with_neither_allele_on_the_reference(genome, ea_is_long):
    ref = genome.fetch("chr1", 270_099, 270_103)
    short = _COMPLEMENT[ref[0]]
    long = short + ref[1:]
    ea, nea = (long, short) if ea_is_long else (short, long)
    assert _indel(genome, 270_100, ea, nea)[1] == {"ref_mismatch": 1}


def test_chromosome_missing_from_the_genome_is_an_error(tmp_path):
    ctx = _context(tmp_path, input={"columns": {}})  # this genome has chr1 only
    ctx.cfg.input.sumstats.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\n"
        "2\t100\tA\tC\t0.1\t0.02\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"chr2.*chr1") as error:
        run(ctx)
    assert str(tmp_path) not in str(error.value)
    assert not ctx.path("m0_variants.parquet").exists()


def _p_only_file(tmp_path: Path, genome: RefGenome, p: str, beta: str = "NA") -> pl.DataFrame:
    ref = ref_at(genome, 240_000)
    path = tmp_path / "p.tsv"
    header = "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tp_value\teffect_allele_frequency"
    row = f"1\t240000\t{other_base(ref)}\t{ref}\t{beta}\t{p}\t0.3"
    path.write_text(f"{header}\n{row}\n", encoding="utf-8")
    return read_sumstats(path, {})


@pytest.mark.parametrize(
    ("p", "ln_p"),
    [
        ("1e-400", -400 * math.log(10)),
        ("2.5E-400", math.log(2.5) - 400 * math.log(10)),
        ("0." + "0" * 399 + "1", -400 * math.log(10)),
        ("1e-320", -320 * math.log(10)),  # a subnormal float has lost precision
    ],
)
def test_p_below_the_float_range_is_read_from_the_text(tmp_path, genome, ssf_cfg, p, ln_p):
    expected = -ndtri_exp(ln_p - math.log(2))
    out, why = harmonize(_p_only_file(tmp_path, genome, p), ssf_cfg, genome, None)
    assert why == {} and out["z"][0] == pytest.approx(expected, rel=1e-9)
    assert "direction_unknown" in out["flags"][0].to_list()
    out, why = harmonize(_p_only_file(tmp_path, genome, p, beta="-0.2"), ssf_cfg, genome, None)
    assert why == {} and out["z"][0] == pytest.approx(-expected, rel=1e-9)
    assert "direction_unknown" not in out["flags"][0].to_list()


@pytest.mark.parametrize("p", ["0", "0.0", "0e0", "-0", "-1e-400", "-0.5", "1.5", "nan", "x", "NA"])
def test_unusable_p(tmp_path, genome, ssf_cfg, p):
    _, why = harmonize(_p_only_file(tmp_path, genome, p), ssf_cfg, genome, None)
    assert why == {"no_usable_statistic": 1}


@pytest.mark.parametrize("p", [5e-8, 1e-3, 0.5, 0.999, 1e-300])
def test_ordinary_p_agrees_with_isf(tmp_path, genome, ssf_cfg, p):
    for raw in (_p_only_file(tmp_path, genome, repr(p)), frame([snv(genome, 240_000, beta=None, se=None, p=p, eaf=0.3)])):
        out, _ = harmonize(raw, ssf_cfg, genome, None)
        assert abs(out["z"][0]) == pytest.approx(norm.isf(p / 2), rel=1e-9)


def test_direction_ambiguous_flag(genome, ssf_cfg):
    sequence = genome.fetch("chr1", 300_000, 301_000)
    p1, p2, p3, p4, p5 = [300_001 + i for i, base in enumerate(sequence) if base == "A"][:5]
    raw = frame([
        dict(chrom="1", pos=p1, ea="T", nea="A", beta=0.1, se=0.02, eaf=0.5),
        dict(chrom="1", pos=p2, ea="T", nea="A", beta=0.1, se=0.02, eaf=0.2),
        dict(chrom="1", pos=p3, ea="G", nea="A", beta=0.1, se=0.02, eaf=0.5),
        dict(chrom="1", pos=p4, ea="T", nea="A", beta=0.1, se=0.02, eaf=0.6),
        dict(chrom="1", pos=p5, ea="T", nea="A", beta=0.1, se=0.02),
    ])
    out, _ = harmonize(raw, ssf_cfg, genome, None)
    assert out["flags"].to_list() == [
        ["direction_ambiguous"],
        [],
        [],
        ["direction_ambiguous"],
        ["direction_ambiguous", "eaf_missing"],
    ]


def test_filters_and_duplicates(genome, ssf_cfg):
    raw = frame([
        snv(genome, 400_000, eaf=0.004),
        snv(genome, 400_010, eaf=0.996),
        snv(genome, 400_020, eaf=0.005, info=0.8),
        snv(genome, 400_030, eaf=0.3, info=0.79),
        snv(genome, 400_040, eaf=0.3, n=50_000, beta=0.2),
        snv(genome, 400_040, eaf=0.3, n=100_000, beta=0.3),
        snv(genome, 400_050, eaf=0.3, beta=0.4),
        snv(genome, 400_050, eaf=0.3, beta=0.5),
    ])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    assert why == {"low_maf": 2, "low_info": 1, "duplicate": 2}
    assert out["pos"].to_list() == [400_020, 400_040, 400_050]
    assert out["n"].to_list() == [100_000, 100_000, 100_000] and out["beta"].to_list()[1:] == [0.3, 0.4]
    loose, why = harmonize(raw, ssf_cfg, genome, None, Filters(min_maf=0.0, min_info=0.0))
    assert why == {"duplicate": 2} and loose.height == 6


def test_duplicate_without_any_sample_size_ranks_lowest(genome, ssf_cfg):
    cfg = ssf_cfg.model_copy(update={"n_total": None})
    raw = frame([snv(genome, 410_000, beta=0.2), snv(genome, 410_000, beta=0.3, n=10)])
    out, why = harmonize(raw, cfg, genome, None)
    assert why == {"duplicate": 1} and out["beta"].to_list() == [0.3] and out["n"].to_list() == [10]


def test_bad_positions_and_chromosomes(genome, ssf_cfg):
    base = {"ea": "A", "nea": "C", "beta": 0.1, "se": 0.02}
    raw = frame([
        {"chrom": "1", "pos": "0", **base},
        {"chrom": "1", "pos": "1.5", **base},
        {"chrom": "1", "pos": "NA", **base},
        {"chrom": "1", "pos": "1e30", **base},
        {"chrom": "MT", "pos": "5", **base},
        {"chrom": "0", "pos": "5", **base},
        {"chrom": None, "pos": "5", **base},
        {"chrom": "1", "pos": "5", **base, "ea": "C"},
        {"chrom": "1", "pos": "5", **base, "ea": "<DEL>"},
    ])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    assert why == {"bad_position": 4, "non_autosomal": 3, "unsupported_allele": 2}
    assert out.height == 0 and out.schema["pos"] == pl.Int64 and out.schema["flags"] == pl.List(pl.String)


def test_sex_and_mitochondrial_chromosomes_are_kept_on_request(tmp_path, ssf_cfg):
    genome = RefGenome(make_genome(tmp_path, {"chr1": 100, "chrX": 100, "chrY": 100, "chrM": 100}))
    names = ["MT", "24", "25", "chrX", "1", "23"]
    positions = [10, 10, 20, 30, 10, 10]
    chroms = ["chrM", "chrY", "chrX", "chrX", "chr1", "chrX"]
    data = []
    for name, pos, chrom in zip(names, positions, chroms, strict=True):
        ref = ref_at(genome, pos, chrom)
        data.append({"chrom": name, "pos": pos, "ea": other_base(ref), "nea": ref, "se": 0.1, "beta": 0.1})
    out, why = harmonize(frame(data), ssf_cfg, genome, None, Filters(autosomes_only=False))
    assert why == {}
    assert out["chrom"].to_list() == ["chr1", "chrX", "chrX", "chrX", "chrY", "chrM"]


def test_rows_are_ordered_by_chromosome_number(genome, ssf_cfg):
    data = [
        {"chrom": c, "pos": 1000, "ea": other_base(ref_at(genome, 1000, f"chr{c}")),
         "nea": ref_at(genome, 1000, f"chr{c}"), "beta": 0.1, "se": 0.02}
        for c in ("22", "8", "2", "1")
    ]
    out, _ = harmonize(frame(data), ssf_cfg, genome, None)
    assert out["chrom"].to_list() == ["chr1", "chr2", "chr8", "chr22"]
    again, _ = harmonize(frame(data[::-1]), ssf_cfg, genome, None)
    assert_frame_equal(out, again)


def test_z_column_and_sign_without_beta(genome, ssf_cfg):
    raw = frame([
        snv(genome, 500_000, z=-3.0),
        snv(genome, 500_010, beta=None, se=None, p=1e-3, eaf=0.3),
        snv(genome, 500_020, beta=0.0, se=None, p=1e-3, eaf=0.3),
    ])
    out, why = harmonize(raw, ssf_cfg, genome, None)
    assert why == {}
    assert out["z"].to_list() == pytest.approx([-3.0, norm.isf(5e-4), norm.isf(5e-4)])
    assert ["direction_unknown" in f for f in out["flags"].to_list()] == [False, True, False]
    assert out["beta"].to_list() == [0.1, None, 0.0] and out["se"].to_list() == [0.02, None, None]


def test_variance_is_always_finite_and_positive(genome, ssf_cfg):
    cfg = ssf_cfg.model_copy(update={"n_total": None})
    raw = frame([
        snv(genome, 600_000, se=None, p=1e-3, n=1000),                 # no EAF
        snv(genome, 600_010, se=None, p=1e-3, eaf=0.0, n=1000),
        snv(genome, 600_020, se=None, p=1e-3, eaf=1.0, n=1000),
        snv(genome, 600_030, se=None, p=1e-3, eaf=1.5, n=1000),
        snv(genome, 600_040, se=None, p=1e-3, eaf=0.3),                # no sample size
        snv(genome, 600_050, se=None, p=1e-3, eaf=0.3, n=0),
        snv(genome, 600_060, se=-1.0, p=1e-3, eaf=0.3, n=1000),
        snv(genome, 600_070, se=1e-200, p=1e-3),                       # SE squared is zero
    ])
    out, why = harmonize(raw, cfg, genome, None)
    assert why == {"no_variance": 7}
    assert out["pos"].to_list() == [600_060] and out["v"][0] == pytest.approx(1 / (2 * 1000 * 0.21))


def test_case_control_variance(genome, ssf_cfg):
    cfg = ssf_cfg.model_copy(update={"trait_type": "case_control", "case_fraction": 0.2})
    out, _ = harmonize(frame([snv(genome, 610_000, se=None, p=1e-3, eaf=0.3)]), cfg, genome, None)
    assert out["v"][0] == pytest.approx(1 / (2 * 1e5 * 0.2 * 0.8 * 0.3 * 0.7))


def test_case_control_without_se_needs_case_fraction(genome, ssf_cfg):
    cfg = ssf_cfg.model_copy(update={"trait_type": "case_control"})
    raw = frame([snv(genome, 620_000, se=None, p=1e-3, eaf=0.3)])
    with pytest.raises(ValueError, match="case_fraction"):
        harmonize(raw, cfg, genome, None)
    # A file that has standard errors drops only the rows without one.
    mixed = frame([snv(genome, 620_000, se=None, p=1e-3, eaf=0.3), snv(genome, 620_010)])
    out, why = harmonize(mixed, cfg, genome, None)
    assert why == {"no_variance": 1} and out["pos"].to_list() == [620_010]


def test_missing_required_column(genome, ssf_cfg):
    with pytest.raises(ValueError, match="nea"):
        harmonize(frame(chrom=["1"], pos=[5], ea=["A"]), ssf_cfg, genome, None)


def test_hg19_without_a_lifter_is_an_error(genome, ssf_cfg):
    cfg = ssf_cfg.model_copy(update={"build": "hg19"})
    with pytest.raises(ValueError, match="chain"):
        harmonize(frame([snv(genome, 1000)]), cfg, genome, None)


def _table(sep: str) -> str:
    header = ["chromosome", "base_pair_location", "effect_allele", "other_allele", "BETA", "standard_error", "extra"]
    body = [["1", "100", "A", "C", "0.5", "0.1", "x"], ["2", "200", "G", "T", "NA", "0.2", "y"]]
    return "".join(sep.join(line) + "\n" for line in [header, *body])


@pytest.mark.parametrize("sep", ["\t", ",", " ", "   "])
@pytest.mark.parametrize("compress", [False, True])
def test_read_sumstats_mapping_and_gzip(tmp_path: Path, sep: str, compress: bool) -> None:
    path = tmp_path / ("통계 file.txt.gz" if compress else "통계 file.txt")
    data = _table(sep).encode("utf-8-sig")
    path.write_bytes(gzip.compress(data) if compress else data)
    out = read_sumstats(path, {"beta": "BETA"})  # wins over GWAS_SSF's "beta"
    assert out.columns == list(STANDARD)
    assert out["chrom"].to_list() == ["1", "2"] and out["ea"].to_list() == ["A", "G"]
    assert out["beta"].to_list() == [0.5, None] and out["se"].to_list() == [0.1, 0.2]
    assert out["p"].to_list() == [None, None]


def test_read_sumstats_column_errors(tmp_path: Path) -> None:
    path = tmp_path / "s.tsv"
    path.write_text(_table("\t"), encoding="utf-8")
    with pytest.raises(ValueError, match="nosuch"):
        read_sumstats(path, {"beta": "nosuch"})
    with pytest.raises(ValueError, match="bta"):
        read_sumstats(path, {"bta": "BETA"})
    path.write_text("chromosome\tbase_pair_location\teffect_allele\n1\t5\tA\n", encoding="utf-8")
    with pytest.raises(ValueError, match="other_allele"):
        read_sumstats(path, {})


def test_read_sumstats_takes_z_only_through_the_mapping(tmp_path: Path) -> None:
    path = tmp_path / "s.tsv"
    path.write_text(
        "chromosome\tbase_pair_location\teffect_allele\tother_allele\tzscore\n1\t5\tA\tC\t2.5\n",
        encoding="utf-8",
    )
    assert "z" not in GWAS_SSF
    assert read_sumstats(path, {})["z"].to_list() == [None]
    assert read_sumstats(path, {"z": "zscore"})["z"].to_list() == [2.5]


def test_read_sumstats_rejects_a_ragged_whitespace_line(tmp_path: Path) -> None:
    path = tmp_path / "s.txt"
    path.write_text(_table(" ") + "1 300 A C 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="fields"):
        read_sumstats(path, {})


def test_synthetic_sumstats_survive_harmonize(genome, ssf_cfg):
    loci = [SynthLocus("chr1", 1_000_000, 8.0, n_variants=50), SynthLocus("chr2", 2_000_000, -7.0, n_variants=50)]
    raw = synth_sumstats(genome, loci, n_background=500)
    assert raw.columns == list(GWAS_SSF.values()) and raw.height == 600
    assert_frame_equal(raw, synth_sumstats(genome, loci, n_background=500))
    out, why = harmonize(raw.rename({v: k for k, v in GWAS_SSF.items()}), ssf_cfg, genome, None)
    assert why == {} and out.height == 600 and out["ea_is_alt"].all()
    z = dict(zip(out["variant_id"].str.split(":").list.get(1).cast(pl.Int64), out["z"], strict=True))
    assert z[1_000_000] == pytest.approx(8.0) and z[2_000_000] == pytest.approx(-7.0)


@pytest.mark.parametrize("sep", ["\t", ",", " "])
def test_windows_line_ends_and_header_only_files(tmp_path: Path, sep: str) -> None:
    path = tmp_path / "s.txt"
    path.write_bytes(_table(sep).replace("\n", "\r\n").encode("utf-8"))
    assert read_sumstats(path, {"beta": "BETA"})["se"].to_list() == [0.1, 0.2]
    path.write_text(_table(sep).splitlines(keepends=True)[0], encoding="utf-8")
    assert read_sumstats(path, {"beta": "BETA"}).height == 0


def test_no_rows_give_an_empty_table_with_types(genome, ssf_cfg):
    empty = frame(chrom=[], pos=[], ea=[], nea=[])
    out, why = harmonize(empty, ssf_cfg, genome, None)
    assert why == {} and out.height == 0 and out.columns == list(M0_VARIANTS)
    one, _ = harmonize(frame([snv(genome, 1000)]), ssf_cfg, genome, None)
    assert out.schema == one.schema


def test_position_past_the_chromosome_end_is_a_mismatch(genome, ssf_cfg):
    raw = frame([{"chrom": "1", "pos": 4_000_001, "ea": "A", "nea": "C", "se": 0.1, "beta": 0.1}])
    assert harmonize(raw, ssf_cfg, genome, None)[1] == {"ref_mismatch": 1}


def _context(tmp_path: Path, **sections: dict[str, Any]) -> RunContext:
    genome_path = make_genome(tmp_path, {"chr1": 1000})
    cfg = load_config(write_cfg(tmp_path, reference={"genome": str(genome_path)}, **sections))
    return RunContext(cfg=cfg, run_dir=tmp_path / "run", log=logging.getLogger("test_m0"))


def test_run_writes_the_table_and_returns_the_record(tmp_path, caplog):
    ctx = _context(tmp_path, input={"columns": {}, "n_total": 1000})
    genome = RefGenome(ctx.cfg.reference.genome)
    data = [snv(genome, 100), snv(genome, 200, chrom="X"), snv(genome, 300, eaf=0.001)]
    header = ["chromosome", "base_pair_location", "effect_allele", "other_allele", "beta", "standard_error", "effect_allele_frequency"]
    keys = ["chrom", "pos", "ea", "nea", "beta", "se", "eaf"]
    lines = [header, *([str(row.get(k, "NA")) for k in keys] for row in data)]
    ctx.cfg.input.sumstats.write_text("".join("\t".join(x) + "\n" for x in lines), encoding="utf-8")

    with caplog.at_level(logging.INFO, logger="test_m0"):
        rec = run(ctx)

    assert STAGE == "m0" and SECTIONS == ("input", "reference")
    assert inputs(ctx) == {"sumstats": ctx.cfg.input.sumstats, "genome": ctx.cfg.reference.genome}
    assert (rec.stage, rec.status) == ("m0", "ok")
    assert rec.input_hashes == {k: sha256_file(p) for k, p in inputs(ctx).items()}
    assert rec.config_hash == config_hash(ctx.cfg, SECTIONS)
    out = ctx.path("m0_variants.parquet")
    assert rec.outputs == {"m0_variants.parquet": sha256_file(out)}
    assert rec.rows == {"m0_variants.parquet": 1}
    assert rec.warnings == ["excluded low_maf: 1", "excluded non_autosomal: 1"]
    assert all(w in caplog.messages for w in rec.warnings)
    assert pl.read_parquet(out).columns == list(M0_VARIANTS)
    assert not (ctx.run_dir / "stages").exists()  # the pipeline writes the record


def test_inputs_include_the_chain_only_for_hg19(tmp_path):
    chain = tmp_path / "a.chain"
    genome_path = make_genome(tmp_path, {"chr1": 1000})
    reference = {"genome": str(genome_path), "chain": str(chain)}
    for build, names in (("hg19", ["sumstats", "genome", "chain"]), ("hg38", ["sumstats", "genome"])):
        cfg = load_config(write_cfg(tmp_path, input={"build": build}, reference=reference))
        ctx = RunContext(cfg=cfg, run_dir=tmp_path, log=logging.getLogger("test_m0"))
        assert list(inputs(ctx)) == names



# --- the stop on a file that is read on the wrong genome build ---------------------


@pytest.mark.parametrize(
    ("flipped", "kept", "limit", "stops"),
    [
        (19, 100, 0.05, False),
        (19, 19, 0.0, False),  # below the floor, whatever the share
        (20, 100, 0.05, True),
        (20, 20, 1.0, False),  # 1 turns the stop off
        (20, 100, 0.2, False),  # exactly at the limit
        (21, 100, 0.2, True),
        (29, 100, 0.29, False),  # 0.29 * 100 is below 29 in floating point
        (0, 0, 0.0, False),
    ],
)
def test_rule_on_the_share_of_flipped_rows(flipped, kept, limit, stops):
    assert too_many_strand_flipped(flipped, kept, limit) is stops


def _flipped_file(tmp_path: Path, flipped: int, **settings: Any) -> RunContext:
    """A run on 100 rows that are all kept, the first ``flipped`` on the other strand."""
    ctx = _context(tmp_path, input={"columns": {}, "n_total": 1000} | settings)
    genome = RefGenome(ctx.cfg.reference.genome)
    lines = ["chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error"]
    for i in range(100):
        row = snv(genome, 101 + i)
        ea, nea = row["ea"], row["nea"]
        if i < flipped:
            ea, nea = _COMPLEMENT[ea], _COMPLEMENT[nea]
        lines.append(f"1\t{row['pos']}\t{ea}\t{nea}\t0.1\t0.02")
    ctx.cfg.input.sumstats.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ctx.run_dir.mkdir()
    return ctx


@pytest.mark.parametrize(("flipped", "limit"), [(0, 0.05), (19, 0.05), (20, 0.2)])
def test_stage_records_the_flipped_rows_of_a_run_that_goes_on(tmp_path, caplog, flipped, limit):
    ctx = _flipped_file(tmp_path, flipped, max_strand_flipped=limit)
    with caplog.at_level(logging.INFO, logger="test_m0"):
        rec = run(ctx)
    assert rec.counts == {"strand_flipped": flipped}
    assert rec.rows == {"m0_variants.parquet": 100}
    assert f"strand_flipped: {flipped} of 100 kept rows" in caplog.messages


@pytest.mark.parametrize(
    ("flipped", "limit", "share"), [(20, 0.05, "20.0%"), (21, 0.2, "21.0%")]
)
def test_stage_stops_on_too_many_flipped_rows(tmp_path, flipped, limit, share):
    ctx = _flipped_file(tmp_path, flipped, max_strand_flipped=limit)
    with pytest.raises(ValueError, match=r"input\.max_strand_flipped") as error:
        run(ctx)
    message = str(error.value)
    for part in (f"{flipped} of 100 kept rows", share, f"({limit:g})", "input.build", "columns"):
        assert part in message, message
    assert str(tmp_path) not in message and "sumstats" not in message
    assert not ctx.path("m0_variants.parquet").exists() and ctx.written == []


@pytest.mark.parametrize("compress", [False, True])
@pytest.mark.parametrize("sep", ["\t", ",", " "])
def test_old_mac_line_ends_are_named(tmp_path: Path, sep: str, compress: bool) -> None:
    data = _table(sep).replace("\n", "\r").encode("utf-8")
    path = tmp_path / "s.txt"
    path.write_bytes(gzip.compress(data) if compress else data)
    with pytest.raises(ValueError, match=r"s\.txt has lines that end with a carriage return only"):
        read_sumstats(path, {"beta": "BETA"})


@pytest.mark.parametrize("data", [b"", b"\n\n"])
def test_an_empty_file_is_named(tmp_path: Path, data: bytes) -> None:
    path = tmp_path / "s.txt"
    path.write_bytes(data)
    with pytest.raises(ValueError, match=r"s\.txt is empty"):
        read_sumstats(path, {})


_HEADER = "chromosome\tbase_pair_location\teffect_allele\tother_allele\tbeta\tstandard_error\n"


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ("", r"s\.tsv has a header line but no data row"),
        (
            "X\t100\tA\tC\t0.1\t0.1\nY\t100\tA\tC\t0.1\t0.1\n1\t100\tA\tC\tNA\tNA\n",
            r"none of the 3 rows of s\.tsv was kept; rows dropped by reason: "
            r"non_autosomal 2, no_usable_statistic 1$",
        ),
    ],
)
def test_stage_fails_without_a_row_to_go_on_with(tmp_path: Path, rows: str, message: str) -> None:
    sumstats = tmp_path / "s.tsv"
    ctx = _context(tmp_path, input={"sumstats": str(sumstats), "n_total": 1000})
    sumstats.write_text(_HEADER + rows, encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        run(ctx)
    assert not ctx.path("m0_variants.parquet").exists()
