# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Tests of the gene links (stage ``m4``)."""

import logging
from pathlib import Path

import numpy as np
import polars as pl
import pytest

import epispectra.m4.links as links_module
from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import E2G_SCHEMA, Bundle
from epispectra.config import config_hash, load_config
from epispectra.m3.context import run as run_m3
from epispectra.m4.links import SECTIONS, STAGE, annotate_links, inputs, run
from epispectra.pipeline import RunContext
from epispectra.provenance import sha256_file
from epispectra.schemas import M4_LINKS
from tests.conftest import variant_at, write_cfg
from tests.fixtures.mini_bundle import MiniBundle

_VARIANT_COLUMNS = (
    "variant_id",
    "e2g_linked",
    "coding_splice",
    "in_cds",
    "near_splice",
    "link_fallback",
)


def links_at(mini, key, groups=("b_cell",)):
    chrom, pos = mini.spots[key]
    return annotate_links(variant_at(chrom, pos), Bundle(mini.root), list(groups))


def test_in_context_link(mini):
    links, v = links_at(mini, "linked_enhancer")
    assert v["e2g_linked"][0] == 1 and v["link_fallback"][0] is False
    top = links.sort("rank").row(0, named=True)
    assert top["link_source"] == "re2g" and top["in_context"] is True and top["rank"] == 1 and top["n_biosamples"] >= 1


def test_link_only_in_other_group(mini):
    links, v = links_at(mini, "linked_elsewhere")
    assert v["e2g_linked"][0] == 0 and v["link_fallback"][0] is False
    assert links["link_source"].unique().to_list() == ["re2g"] and not links["in_context"].any()
    assert links_at(mini, "linked_elsewhere", ("all",))[1]["e2g_linked"][0] == 1


def test_distance_fallback(mini):
    links, v = links_at(mini, "no_ccre")
    assert v["link_fallback"][0] is True and links.height == 3
    assert links["link_source"].unique().to_list() == ["distance"] and links["score"].null_count() == 3
    assert links.sort("rank")["distance_to_tss"].is_sorted()


def test_coding_and_splice(mini):
    for key, col in (("cds", "in_cds"), ("splice_site", "near_splice")):
        links, v = links_at(mini, key)
        assert v["coding_splice"][0] == 1 and v[col][0] is True
        assert links.sort("rank")["link_source"][0] == "coding"
    assert links_at(mini, "active_enhancer")[1]["coding_splice"][0] == 0


def test_columns_and_coverage(mini, synth_m0):
    links, v = annotate_links(synth_m0, Bundle(mini.root), ["b_cell"])
    assert links.columns[:8] == list(M4_LINKS) and v.height == synth_m0.height
    assert set(links["variant_id"]) == set(synth_m0["variant_id"])        # 모든 variant가 행을 하나 이상 갖는다


# --- planted tables --------------------------------------------------------------

# Biosample 0 and 1 are b_cell, 3 is t_cell, 5 is hepatocyte.


def _set_links(mini: MiniBundle, chrom: str, rows: list[tuple[int, int, str, int, float]]) -> None:
    table = pl.DataFrame(rows, schema=E2G_SCHEMA, orient="row")
    table.write_parquet(mini.root / "e2g_links" / f"{chrom}.parquet")


def _set_tss(mini: MiniBundle, genes: list[tuple[str, str, int]], gene_type: str = "protein_coding") -> None:
    """Replace the genes by ``(gene_id, chrom, 1-based TSS)``; one row of ``tss`` per item."""
    unique = dict((gene_id, chrom) for gene_id, chrom, _ in genes)
    pl.DataFrame(
        [(g, f"SYM_{g}", c, 0, 1, "+", gene_type) for g, c in unique.items()],
        schema=["gene_id", "gene_symbol", "chrom", "start", "end", "strand", "gene_type"],
        orient="row",
    ).write_parquet(mini.root / "genes.parquet")
    pl.DataFrame(
        [(g, c, p, "+") for g, c, p in genes],
        schema=["gene_id", "chrom", "pos", "strand"],
        orient="row",
    ).write_parquet(mini.root / "tss.parquet")


def _at(mini: MiniBundle, pos: int, ref: str = "A", groups: tuple[str, ...] = ("b_cell",)):
    return annotate_links(variant_at("chr1", pos, ref=ref), Bundle(mini.root), list(groups))


def test_types_and_nulls(mini):
    links, v = links_at(mini, "linked_enhancer")
    assert links.columns == [*M4_LINKS, "in_context"]
    assert v.columns == list(_VARIANT_COLUMNS)
    assert v.schema["e2g_linked"] == pl.UInt8 and v.schema["coding_splice"] == pl.UInt8
    assert v.schema["link_fallback"] == pl.Boolean
    for key in ("cds", "no_ccre"):
        other = links_at(mini, key)[0]
        assert other.schema == links.schema
        for column in ("in_context", "score", "n_biosamples"):
            assert other[column].null_count() == other.height, column
        assert other["distance_to_tss"].null_count() == 0


def test_coding_and_linked_variant_and_rank_order(mini):
    chrom, pos = "chr1", 2_212_201  # the splice_site spot
    _set_links(
        mini,
        chrom,
        [
            (pos - 10, pos + 10, "ENSGMINI00003", 0, 0.5),
            (pos - 10, pos + 10, "ENSGMINI00002", 1, 0.5),
            (pos - 10, pos + 10, "ENSGMINI00001", 0, 0.9),
            # Out of context: left out beside in-context links.
            (pos - 10, pos + 10, "ENSGMINI00004", 5, 1.0),
            (pos - 10, pos + 10, "ENSGMINI00001", 5, 1.0),
        ],
    )
    links, v = _at(mini, pos)
    coding = links.filter(link_source="coding")["gene_id"].to_list()
    assert len(coding) == 1
    assert links["link_source"].to_list() == ["coding", "re2g", "re2g", "re2g"]
    assert links["gene_id"].to_list()[1:] == ["ENSGMINI00001", "ENSGMINI00002", "ENSGMINI00003"]
    assert links["score"].to_list()[1:] == pytest.approx([0.9, 0.5, 0.5])
    assert links["n_biosamples"].to_list() == [None, 1, 1, 1]
    assert links["in_context"].to_list() == [None, True, True, True]
    assert links["rank"].to_list() == [1, 2, 3, 4]
    assert v.row(0)[1:] == (1, 1, False, True, False)


def test_coding_genes_are_ordered_by_gene_id(mini):
    chrom, pos = mini.spots["cds"]
    exons = [(g, chrom, pos - 1, pos, True) for g in ("ENSGB", "ENSGA", "ENSGB")]
    exons.append(("ENSGC", chrom, pos - 1, pos, False))  # not CDS
    pl.DataFrame(
        exons, schema=["gene_id", "chrom", "start", "end", "is_cds"], orient="row"
    ).write_parquet(mini.root / "exons.parquet")
    links, v = links_at(mini, "cds")
    assert links["gene_id"].to_list() == ["ENSGA", "ENSGB"]
    assert links["link_source"].to_list() == ["coding", "coding"]
    # Genes that neither the gene table nor the TSS table holds.
    assert links["gene_symbol"].null_count() == 2 and links["distance_to_tss"].null_count() == 2
    assert v["in_cds"][0] is True and v["link_fallback"][0] is False


def test_n_biosamples_counts_biosamples_once(mini):
    pos = 500_000
    _set_links(
        mini,
        "chr1",
        [
            (pos - 5, pos + 5, "ENSGMINI00001", 0, 0.2),
            (pos - 1, pos + 1, "ENSGMINI00001", 0, 0.7),  # the same biosample again
            (pos - 5, pos + 5, "ENSGMINI00001", 1, 0.4),
            (pos - 5, pos + 5, "ENSGMINI00001", 3, 0.8),
        ],
    )
    row = _at(mini, pos)[0].row(0, named=True)
    assert (row["n_biosamples"], row["in_context"]) == (2, True)
    assert row["score"] == pytest.approx(0.7)
    # No biosample of hepatocyte has a link: all biosamples, out of context.
    links, v = _at(mini, pos, groups=("hepatocyte",))
    row = links.row(0, named=True)
    assert (links.height, row["n_biosamples"], row["in_context"]) == (1, 3, False)
    assert row["score"] == pytest.approx(0.8) and v["e2g_linked"][0] == 0
    assert _at(mini, pos, groups=("all",))[0]["n_biosamples"].to_list() == [3]
    assert _at(mini, pos, groups=("b_cell", "all"))[0]["in_context"].to_list() == [True]


def test_multi_base_ref_at_an_element_edge(mini):
    _set_links(mini, "chr1", [(500_000, 500_100, "ENSGMINI00001", 0, 0.5)])

    def linked(start0: int, end0: int) -> int:
        return _at(mini, start0 + 1, ref="A" * (end0 - start0))[1]["e2g_linked"][0]

    assert linked(499_990, 500_000) == 0
    assert linked(499_990, 500_001) == 1
    assert linked(499_990, 500_200) == 1  # the element is inside the allele
    assert linked(500_099, 500_100) == 1
    assert linked(500_100, 500_105) == 0


def test_multi_base_ref_at_a_tss(mini):
    _set_tss(mini, [("G1", "chr1", 1001)])  # 0-based base 1000

    def distance(start0: int, length: int) -> int:
        return _at(mini, start0 + 1, ref="A" * length)[0]["distance_to_tss"].item()

    assert distance(990, 10) == 1  # ends just before the TSS base
    assert distance(990, 11) == 0
    assert distance(1000, 5) == 0
    assert distance(1001, 5) == 1
    assert distance(1500, 1) == 500  # abs(pos - tss_pos)
    assert distance(500, 1) == 500


def test_nearest_genes_by_their_nearest_tss_with_ties(mini):
    _set_tss(
        mini,
        [
            ("GF", "chr1", 10_101),  # distance 100, both sides tie with GB
            ("GB", "chr1", 9_901),
            ("GA", "chr1", 9_901 - 200),  # a far TSS of GA and a near one
            ("GA", "chr1", 10_051),
            ("GE", "chr1", 10_201),
            ("GD", "chr1", 10_201),
            ("GC", "chr1", 10_201),
            ("GZ", "chr2", 10_001),  # another chromosome
        ],
    )
    links, v = _at(mini, 10_001)
    assert links["gene_id"].to_list() == ["GA", "GB", "GF"]
    assert links["distance_to_tss"].to_list() == [50, 100, 100]
    assert links["gene_symbol"].to_list() == ["SYM_GA", "SYM_GB", "SYM_GF"]
    assert links["rank"].to_list() == [1, 2, 3] and v["link_fallback"][0] is True
    # At a shared TSS position the smaller gene_id wins.
    assert _at(mini, 10_201)[0]["gene_id"].to_list() == ["GC", "GD", "GE"]
    # All bases of a long allele are distance 0, whatever their order along it.
    long_allele = _at(mini, 9_901, ref="A" * 400)[0]
    assert long_allele["gene_id"].to_list() == ["GA", "GB", "GC"]
    assert long_allele["distance_to_tss"].to_list() == [0, 0, 0]


def test_distance_takes_protein_coding_genes_only(mini):
    _set_tss(mini, [("G1", "chr1", 1001)], gene_type="lncRNA")
    links, v = _at(mini, 1001)
    assert links.height == 0 and v["link_fallback"][0] is True
    assert v.row(0)[1:] == (0, 0, False, False, True)


def test_a_linked_gene_without_a_tss(mini):
    _set_links(mini, "chr1", [(500_000, 500_100, "ENSGMINI00001", 0, 0.5)])
    path = mini.root / "tss.parquet"
    pl.read_parquet(path.read_bytes()).filter(  # bytes: the same file is written below
        pl.col("gene_id") != "ENSGMINI00001"
    ).write_parquet(path)
    row = _at(mini, 500_050)[0].row(0, named=True)
    assert row["distance_to_tss"] is None and row["gene_symbol"] == "MINI1"
    assert "ENSGMINI00001" not in _at(mini, 1_101)[0]["gene_id"].to_list()


def test_a_chromosome_without_genes(mini):
    variants = pl.concat([variant_at("chr3", 100), variant_at("chr1", 1_101), variant_at("chr3", 50)])
    links, v = annotate_links(variants, Bundle(mini.root), ["b_cell"])
    assert v["variant_id"].to_list() == variants["variant_id"].to_list()
    assert v["link_fallback"].to_list() == [True, True, True]
    assert links["variant_id"].unique().to_list() == ["chr1:1101:A:C"]


def test_no_variant(mini):
    bundle = Bundle(mini.root)
    one = annotate_links(variant_at("chr1", 1), bundle, ["b_cell"])
    none = annotate_links(variant_at("chr1", 1).clear(), bundle, ["b_cell"])
    for table, empty in zip(one, none, strict=True):
        assert empty.height == 0 and empty.schema == table.schema


def test_unknown_group(mini):
    with pytest.raises(BundleError, match="b_cell"):
        links_at(mini, "no_ccre", ("bcell",))


@pytest.mark.parametrize("pairs_per_chunk", [1, 7, 10_000])
def test_overlapping_elements_against_brute_force(mini, monkeypatch, pairs_per_chunk):
    """Random nested elements, long alleles, unsorted variants and gaps above 1 Mb."""
    monkeypatch.setattr(links_module, "_PAIRS_PER_CHUNK", pairs_per_chunk)
    rng = np.random.default_rng(5)
    elements = []
    for _ in range(60):
        start = int(rng.choice([0, 2_500_000])) + int(rng.integers(0, 2_000))
        end = start + int(rng.integers(1, 300))
        gene = f"ENSGMINI{int(rng.integers(1, 6)):05d}"
        elements.append((start, end, gene, int(rng.integers(6)), float(rng.random())))
    _set_links(mini, "chr1", elements)
    places = [
        (int(rng.choice([0, 2_500_000])) + int(rng.integers(0, 2_300)), int(rng.choice([1, 1, 5, 80])))
        for _ in range(150)
    ]
    variants = pl.concat(
        [variant_at("chr1", b + 1, ref="A" * n, alt=f"C{i}") for i, (b, n) in enumerate(places)]
    )
    links, v = annotate_links(variants, Bundle(mini.root), ["b_cell"])

    stored = pl.read_parquet(mini.root / "e2g_links" / "chr1.parquet")
    expected: list[tuple[str, str, float, int, bool]] = []
    for variant_id, (begin, length) in zip(variants["variant_id"], places, strict=True):
        hit = stored.filter((pl.col("start") < begin + length) & (pl.col("end") > begin))
        inside = hit.filter(pl.col("biosample_idx").is_in([0, 1, 2]))
        chosen = inside if inside.height else hit
        genes = chosen.group_by("gene_id").agg(
            pl.col("score").max(), pl.col("biosample_idx").n_unique()
        )
        expected += [
            (variant_id, gene, score, n, inside.height > 0)
            for gene, score, n in genes.sort("score", "gene_id", descending=[True, False]).iter_rows()
        ]
    got = links.filter(link_source="re2g")
    assert got.select("variant_id", "gene_id", "score", "n_biosamples", "in_context").rows() == expected
    assert 0 < got["in_context"].sum() < got.height
    assert v["e2g_linked"].sum() == got.filter("in_context")["variant_id"].n_unique()


# --- run ------------------------------------------------------------------------


def _context(tmp_path: Path, mini: MiniBundle, keys: list[str]) -> RunContext:
    cfg = load_config(
        write_cfg(tmp_path, reference={"bundle": str(mini.root)}, context={"groups": ["b_cell"]})
    )
    ctx = RunContext(cfg=cfg, run_dir=tmp_path / "run", log=logging.getLogger("test_m4"))
    m0 = pl.concat([variant_at(*mini.spots[key]) for key in keys])
    ctx.write("m0_variants.parquet", m0, m0.columns)
    bf = m0.select("variant_id", "chrom", "pos").select(
        pl.lit("locus").alias("locus_id"),
        "variant_id",
        "chrom",
        "pos",
        pl.lit(0.0).alias("log_bf"),
        pl.lit(1 / len(keys)).alias("alpha_uniform"),
    )
    ctx.write("m1_bf.parquet", bf, bf.columns)
    return ctx


def test_run_writes_the_tables_and_the_record(tmp_path, mini):
    keys = ["no_ccre", "linked_enhancer", "cds", "linked_elsewhere"]
    ctx = _context(tmp_path, mini, keys)
    run_m3(ctx)
    record = run(ctx)

    m0 = pl.read_parquet(ctx.path("m0_variants.parquet"))
    links, variants = annotate_links(m0, Bundle(mini.root), ["b_cell"])
    assert pl.read_parquet(ctx.path("m4_links.parquet")).equals(links)
    assert pl.read_parquet(ctx.path("m4_variant.parquet")).equals(variants)
    assert links["variant_id"].unique(maintain_order=True).to_list() == m0["variant_id"].to_list()
    assert variants["e2g_linked"].to_list() == [0, 1, 0, 0]
    assert variants["coding_splice"].to_list() == [0, 0, 1, 0]

    assert STAGE == record.stage == "m4" and record.status == "ok"
    files = inputs(ctx)
    assert files == {
        "m1_bf": ctx.path("m1_bf.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_groups": ctx.path("m3_groups.json"),
        "bundle_manifest": mini.root / "bundle_manifest.json",
    }
    assert record.input_hashes == {name: sha256_file(path) for name, path in files.items()}
    assert SECTIONS == ("reference",)
    assert record.config_hash == config_hash(ctx.cfg, SECTIONS)
    names = ("m4_links.parquet", "m4_variant.parquet")
    assert record.outputs == {name: sha256_file(ctx.path(name)) for name in names}
    assert record.rows == {"m4_links.parquet": links.height, "m4_variant.parquet": 4}
    assert record.warnings == []
    assert not (ctx.run_dir / "stages").exists()


def test_run_takes_the_groups_of_m3(tmp_path, mini):
    ctx = _context(tmp_path, mini, ["linked_elsewhere"])
    ctx.write_json("m3_groups.json", {"groups": ["hepatocyte"]})
    run(ctx)
    assert pl.read_parquet(ctx.path("m4_variant.parquet"))["e2g_linked"].to_list() == [1]


def test_run_without_a_kept_locus(tmp_path, mini):
    ctx = _context(tmp_path, mini, ["no_ccre"])
    ctx.write_json("m3_groups.json", {"groups": ["all"]})
    empty = pl.read_parquet(ctx.path("m1_bf.parquet").read_bytes()).clear()
    ctx.write("m1_bf.parquet", empty, empty.columns)
    record = run(ctx)
    assert record.status == "ok"
    assert record.rows == {"m4_links.parquet": 0, "m4_variant.parquet": 0}
    links, variants = links_at(mini, "no_ccre")
    assert pl.read_parquet(ctx.path("m4_links.parquet")).schema == links.schema
    assert pl.read_parquet(ctx.path("m4_variant.parquet")).schema == variants.schema


def test_run_fails_for_a_variant_that_m0_lacks(tmp_path, mini):
    ctx = _context(tmp_path, mini, ["no_ccre"])
    ctx.write_json("m3_groups.json", {"groups": ["all"]})
    ctx.write("m0_variants.parquet", variant_at("chr8", 5), ("variant_id", "ref"))
    with pytest.raises(ValueError, match="m0_variants"):
        run(ctx)
    assert not ctx.path("m4_links.parquet").exists()
