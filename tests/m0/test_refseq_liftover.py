# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the reference sequence reader, the coordinate lifter and liftover in harmonize."""

from pathlib import Path

import pytest

from epispectra.config import InputConfig
from epispectra.m0.harmonize import GWAS_SSF, Filters, harmonize
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from tests.conftest import frame
from tests.fixtures.genome import make_chain, make_genome

_COMPLEMENT = str.maketrans("ACGT", "TGCA")


def revcomp(sequence: str) -> str:
    return sequence.translate(_COMPLEMENT)[::-1]


@pytest.fixture
def hg19_cfg(tmp_path: Path) -> InputConfig:
    return InputConfig(
        sumstats=tmp_path / "sumstats.tsv",
        build="hg19",
        trait_type="quantitative",
        n_total=100_000,
        columns=GWAS_SSF,
    )


def test_fetch_and_lengths(tmp_path: Path) -> None:
    path = tmp_path / "게놈 dir" / "g.fa"
    path.parent.mkdir()
    path.write_text(">chr1 description\nacgtACGT\nnnAC\n>chr2\nGGGG\n", encoding="ascii", newline="\n")
    genome = RefGenome(path)
    assert genome.lengths() == {"chr1": 12, "chr2": 4}
    assert genome.fetch("chr1", 0, 12) == "ACGTACGTNNAC"
    assert genome.fetch("chr1", 3, 6) == "TAC" and genome.fetch("chr2", 2, 10) == "GG"
    with pytest.raises(KeyError):
        genome.fetch("chr3", 0, 1)
    with pytest.raises(ValueError, match="interval"):
        genome.fetch("chr1", -1, 4)


def test_make_genome_defaults_and_seed(tmp_path: Path) -> None:
    genome = RefGenome(make_genome(tmp_path))
    assert genome.lengths() == dict.fromkeys(("chr1", "chr2", "chr8", "chr22"), 4_000_000)
    assert set(genome.fetch("chr1", 0, 1000)) == set("ACGT")
    small = [make_genome(tmp_path / str(i), {"chr1": 200}, seed=s) for i, s in enumerate((1, 1, 2))]
    first, same, different = (path.read_bytes() for path in small)
    assert first == same and first != different


def test_lifter_ambiguous_and_unknown(tmp_path: Path) -> None:
    chain = make_chain(
        tmp_path,
        [("chr1", 0, 100, "chr1", 500, "+"), ("chr1", 50, 100, "chr2", 900, "+"),
         ("chr1", 200, 100, "chr2", 300, "-")],
    )
    lifter = Lifter(chain)
    assert lifter.lift("chr1", 60) is None  # two targets
    assert lifter.lift("chr3", 1) is None  # unknown chromosome
    assert lifter.lift("chr1", 201) == ("chr2", 400, "-") and lifter.lift("chr1", 300) == ("chr2", 301, "-")


def test_liftover_and_strand(tmp_path, genome, hg19_cfg):
    chain = make_chain(tmp_path, [("chr1", 0, 1000, "chr1", 500_000, "+"), ("chr1", 2000, 1000, "chr2", 300_000, "-")])
    lifter = Lifter(chain)
    assert lifter.lift("chr1", 1) == ("chr1", 500_001, "+") and lifter.lift("chr1", 5000) is None
    # "-" block의 행은 allele이 reverse complement된 뒤 REF와 맞아 남는다. Block 밖의 행은 liftover_failed
    plus_ref = genome.fetch("chr1", 500_009, 500_010)
    plus_alt = "A" if plus_ref != "A" else "C"
    position = lifter.lift("chr1", 2011)
    assert position is not None and position[::2] == ("chr2", "-")
    minus_ref = genome.fetch("chr2", position[1] - 1, position[1])
    minus_alt = "A" if minus_ref != "A" else "C"
    base = {"chrom": "1", "beta": 0.1, "se": 0.02}
    raw = frame([
        base | {"pos": 10, "ea": plus_alt, "nea": plus_ref},
        base | {"pos": 2011, "ea": revcomp(minus_alt), "nea": revcomp(minus_ref)},
        base | {"pos": 5000, "ea": "A", "nea": "C"},
        base | {"pos": 2020, "ea": "A", "nea": "AT"},  # indel on the "-" block
    ])
    out, why = harmonize(raw, hg19_cfg, genome, lifter)
    assert why == {"liftover_failed": 2}
    assert out["variant_id"].to_list() == [
        f"chr1:500010:{plus_ref}:{plus_alt}",
        f"chr2:{position[1]}:{minus_ref}:{minus_alt}",
    ]
    assert all("strand_flipped" not in f for f in out["flags"].to_list())


def test_indel_lifts_on_a_plus_block(tmp_path, genome, hg19_cfg):
    lifter = Lifter(make_chain(tmp_path, [("chr1", 0, 1000, "chr1", 500_000, "+")]))
    ref = genome.fetch("chr1", 500_099, 500_102)
    raw = frame([{"chrom": "1", "pos": 100, "ea": ref[0], "nea": ref, "beta": 0.1, "se": 0.02}])
    out, why = harmonize(raw, hg19_cfg, genome, lifter)
    assert why == {} and out["variant_id"].to_list() == [f"chr1:500100:{ref}:{ref[0]}"]


def test_lift_to_unusable_contig(tmp_path: Path, genome: RefGenome, hg19_cfg: InputConfig) -> None:
    chain = make_chain(
        tmp_path,
        [("chr1", 0, 100, "chr1_KI270706v1_random", 0, "+"), ("chr1", 200, 100, "chrX", 0, "+")],
    )
    raw = frame([
        {"chrom": "1", "pos": pos, "ea": "A", "nea": "C", "beta": 0.1, "se": 0.02} for pos in (10, 210)
    ])
    out, why = harmonize(raw, hg19_cfg, genome, Lifter(chain))
    assert why == {"liftover_failed": 2} and out.height == 0
    # With sex chromosomes kept, the chrX target is usable; the genome must then hold chrX.
    with_x = RefGenome(make_genome(tmp_path / "with_x", {"chr1": 1000, "chrX": 1000}))
    ref = with_x.fetch("chrX", 9, 10)
    alt = "A" if ref != "A" else "C"
    raw = frame([
        {"chrom": "1", "pos": 10, "ea": "A", "nea": "C", "beta": 0.1, "se": 0.02},
        {"chrom": "1", "pos": 210, "ea": alt, "nea": ref, "beta": 0.1, "se": 0.02},
    ])
    out, why = harmonize(raw, hg19_cfg, with_x, Lifter(chain), Filters(autosomes_only=False))
    assert why == {"liftover_failed": 1} and out["variant_id"].to_list() == [f"chrX:10:{ref}:{alt}"]
