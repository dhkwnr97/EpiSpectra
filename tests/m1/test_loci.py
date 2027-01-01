# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the locus definition."""

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from epispectra.config import LociConfig
from epispectra.m1.loci import assign_variants, define_loci, z_threshold
from tests.m1.conftest import variant_frame


def test_z_threshold():
    assert z_threshold(5e-8) == pytest.approx(5.4513, abs=1e-3)


@given(st.lists(st.tuples(st.sampled_from(["chr1", "chr2", "chr6"]), st.integers(1, 60_000_000), st.floats(5.5, 30)),
                min_size=1, max_size=80, unique_by=lambda t: (t[0], t[1])))
def test_loci_partition_significant_variants(sig):      # spec test 12
    loci = define_loci(variant_frame(sig), LociConfig())
    for _, g in loci.sort(["chrom", "start"]).group_by("chrom", maintain_order=True):
        assert all(a <= b for a, b in zip(g["end"][:-1], g["start"][1:]))  # noqa: B905
    for chrom, pos, _ in sig:
        inside = loci.filter((pl.col("chrom") == chrom) & (pl.col("start") < pos) & (pos <= pl.col("end")))
        assert inside.height == 1


def test_absorb_and_midpoint_cut():
    one = define_loci(variant_frame([("chr1", 1_000_000, 9.0), ("chr1", 1_400_000, 8.0)]), LociConfig())
    assert one.height == 1 and one["locus_id"][0] == "chr1_1000000" and (one["start"][0], one["end"][0]) == (499_999, 1_500_000)
    two = define_loci(variant_frame([("chr1", 1_000_000, 9.0), ("chr1", 1_600_000, 7.0)]), LociConfig()).sort("start")
    assert two["end"][0] == 1_300_000 and two["start"][1] == 1_300_000


def test_mhc_lead_takes_its_spill_with_it():            # P11
    loci = define_loci(variant_frame([("chr6", 33_900_000, 12.0), ("chr6", 34_200_000, 6.0)]), LociConfig())
    assert loci["status"].to_list() == ["excluded_region"]


def test_max_loci_keeps_most_significant():
    v = variant_frame([(f"chr{c}", 1_000_000, 6.0 + c) for c in range(1, 6)])
    loci = define_loci(v, LociConfig(max_loci=3))
    assert sorted(loci.filter(pl.col("status") == "kept")["chrom"]) == ["chr3", "chr4", "chr5"]
    assert loci.filter(pl.col("status") == "over_max").height == 2


def test_no_significant_variant_gives_empty_frame():
    loci = define_loci(variant_frame([("chr1", 1_000_000, 3.0)]), LociConfig())
    assert loci.height == 0 and "locus_id" in loci.columns


def test_restrict_to_ignores_p_threshold():             # P10
    v = variant_frame([("chr1", 1_100_000, 2.0), ("chr1", 1_200_000, -3.0), ("chr1", 3_000_000, 9.0)])
    loci = define_loci(v, LociConfig(restrict_to=["chr1:1000001-1500000"]))
    assert loci["locus_id"].to_list() == ["chr1_1200000"] and (loci["start"][0], loci["end"][0]) == (1_000_000, 1_500_000)


def test_restrict_to_region_without_variants_is_an_error():
    v = variant_frame([("chr1", 1_100_000, 9.0)])
    with pytest.raises(ValueError, match="chr2:1-1000"):
        define_loci(v, LociConfig(restrict_to=["chr2:1-1000"]))


def test_loci_are_ordered_by_lead_strength_then_chromosome_number():
    v = variant_frame([("chr10", 1_000_000, 8.0), ("chr2", 1_000_000, -8.0), ("chr1", 1_000_000, 6.0)])
    loci = define_loci(v, LociConfig())
    assert loci["locus_id"].to_list() == ["chr2_1000000", "chr10_1000000", "chr1_1000000"]
    assert loci["rank"].to_list() == [1, 2, 3] and loci["lead_z"].to_list() == [-8.0, 8.0, 6.0]
    assert loci["lead_variant"][0] == "chr2:1000000:A:C" and loci["lead_pos"][0] == 1_000_000
    assert_frame_equal(define_loci(v.reverse(), LociConfig()), loci)


def test_assign_variants_follows_the_intervals_of_kept_loci():
    v = variant_frame([
        ("chr1", 499_999, 0.0),    # just left of the BED start
        ("chr1", 500_000, 0.0),    # first position inside
        ("chr1", 1_000_000, 7.0),
        ("chr1", 1_500_000, 0.0),  # last position inside
        ("chr1", 1_500_001, 0.0),
        ("chr2", 1_000_000, 9.0),
        ("chr6", 30_000_000, 20.0),  # MHC
    ])
    loci = define_loci(v, LociConfig())
    out = assign_variants(v.reverse(), loci)
    assert out.columns == [*v.columns, "locus_id"]
    assert out.select("locus_id", "pos").rows() == [
        ("chr2_1000000", 1_000_000),
        ("chr1_1000000", 500_000),
        ("chr1_1000000", 1_000_000),
        ("chr1_1000000", 1_500_000),
    ]
    empty = assign_variants(v, loci.clear())
    assert empty.height == 0 and empty.schema == out.schema
