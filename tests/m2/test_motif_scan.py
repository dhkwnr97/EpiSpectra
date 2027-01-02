"""The local motif scan of the card variants, and stage ``m2_motifs``."""

import json
import logging
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal

from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import Bundle
from epispectra.config import Config
from epispectra.m0.refseq import RefGenome
from epispectra.m2.fake import FakeBackend
from epispectra.m2.motifs import (
    MotifSet,
    load_motifs,
    motif_changes,
    pfm_to_logodds,
    scan_variant,
)
from epispectra.m2.motifs import (
    run as motifs_stage,
)
from epispectra.m6.cards import select_card_variants
from epispectra.pipeline import RunContext, run_pipeline
from epispectra.provenance import sha256_file
from epispectra.schemas import M2_MOTIFS
from tests.fixtures.genome import make_genome
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.runs import with_patch

_STAGES = ["m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs"]
_CONSENSUS = "ACGTTGCAAC"


def motif_set(*consensus: str) -> MotifSet:
    """Matrices "M1", "M2", ... of the consensus words; the threshold is their score - 2."""
    matrices = [
        pfm_to_logodds(np.array([[97.0 if b == base else 1.0 for b in "ACGT"] for base in word]))
        for word in consensus
    ]
    lengths = np.array([len(m) for m in matrices], dtype=np.int64)
    return MotifSet(
        ids=[f"M{i}" for i in range(1, len(matrices) + 1)],
        tf_names=[[f"TF{i}"] for i in range(1, len(matrices) + 1)],
        lengths=lengths,
        offsets=np.cumsum(lengths) - lengths,
        thresholds=np.array(
            [np.rint(m.max(axis=1) / 0.01).sum() * 0.01 - 2 for m in matrices], dtype=np.float32
        ),
        logodds=np.concatenate(matrices),
    )


M = motif_set(_CONSENSUS)


def revcomp(word: str) -> str:
    return word[::-1].translate(str.maketrans("ACGT", "TGCA"))


def scan_snv(motifs: MotifSet, *, left: str, ref: str, alt: str, right: str) -> pl.DataFrame:
    """``scan_variant`` of a substitution, with nine T on both sides."""
    head, tail = "T" * 9 + left, right + "T" * 9
    return scan_variant(head + ref + tail, head + alt + tail, len(head), len(ref), len(alt), motifs)


def test_gain_and_loss_on_planted_motif():  # spec test 16
    gain = scan_snv(M, left="ACGT", ref="A", alt="T", right="GCAAC")  # ALT completes it
    assert gain.select("motif_id", "change", "strand", "offset").rows() == [("M1", "gain", "+", -4)]
    assert gain["score_alt"][0] > gain["score_ref"][0]
    assert gain["tf_names"].to_list() == [["TF1"]]
    loss = scan_snv(M, left="ACGT", ref="T", alt="A", right="GCAAC")
    assert loss["change"].to_list() == ["loss"]


def test_reverse_strand_hit():
    # The middle of revcomp(ACGTTGCAAC) changes. The plan's literal had REF and ALT swapped.
    out = scan_snv(M, left=revcomp("GCAAC"), ref="A", alt="T", right=revcomp("ACGT"))
    assert out.select("change", "strand").rows() == [("loss", "-")]


def test_no_report_when_both_alleles_score_the_same():  # spec test 16
    assert scan_snv(M, left="GGGG", ref="A", alt="T", right="GGGGG").height == 0  # both below
    outside = scan_snv(M, left=_CONSENSUS + "GGG", ref="A", alt="C", right="GGG")
    assert outside.height == 0  # a change outside the motif


def test_deletion_breaking_a_motif():
    out = scan_variant(
        ref_seq="T" * 9 + "ACGTTGCAAC" + "T" * 9,
        alt_seq="T" * 9 + "ACGTGCAAC" + "T" * 9,
        var_start=12,
        ref_len=2,
        alt_len=1,
        motifs=M,
    )
    assert out["change"].to_list() == ["loss"]
    assert out["offset"].to_list() == [-3]


def test_windows_with_n_are_skipped():
    assert scan_snv(M, left="ACNT", ref="A", alt="T", right="GCAAC").height == 0


def test_scores_are_the_rounded_sums():
    out = scan_snv(M, left="ACGT", ref="A", alt="T", right="GCAAC")
    per_position = np.rint(M.logodds.astype(np.float64) / 0.01)
    assert out["score_alt"][0] == pytest.approx(per_position.max(axis=1).sum() * 0.01)
    ref_sum = sum(per_position[i, "ACGT".index(b)] for i, b in enumerate("ACGTAGCAAC"))
    assert out["score_ref"][0] == pytest.approx(ref_sum * 0.01)


def test_a_score_of_exactly_the_threshold_passes():
    best = float(np.rint(M.logodds.max(axis=1) / 0.01).sum() * 0.01)
    exact = MotifSet(
        M.ids, M.tf_names, M.lengths, M.offsets, np.array([best], dtype=np.float32), M.logodds
    )
    out = scan_snv(exact, left="ACGT", ref="A", alt="T", right="GCAAC")
    assert out["change"].to_list() == ["gain"]


@pytest.mark.parametrize(("above", "changes"), [(0.4, []), (-0.4, ["gain"])])
def test_a_threshold_between_two_steps_needs_the_upper_one(above: float, changes: list[str]):
    best = np.rint(M.logodds.max(axis=1) / 0.01).sum()  # the score of the consensus, in steps
    threshold = np.array([(best + above) * 0.01], dtype=np.float32)
    between = MotifSet(M.ids, M.tf_names, M.lengths, M.offsets, threshold, M.logodds)
    out = scan_snv(between, left="ACGT", ref="A", alt="T", right="GCAAC")
    assert out["change"].to_list() == changes


def test_thresholds_of_whole_steps_stay_whole_in_float32():
    steps = np.arange(-20_000, 20_001)
    count = len(steps)
    motifs = MotifSet(
        ids=[""] * count,
        tf_names=[[]] * count,
        lengths=np.ones(count, dtype=np.int64),
        offsets=np.zeros(count, dtype=np.int64),
        thresholds=(steps * 0.01).astype(np.float32),
        logodds=np.zeros((1, 4), dtype=np.float32),
    )
    np.testing.assert_array_equal(motifs._threshold_steps, steps)  # pyright: ignore[reportPrivateUsage]


def test_ties_take_the_plus_strand_then_the_smaller_offset():
    # ACGT is its own reverse complement, so both strands score alike.
    out = scan_snv(motif_set("ACGT"), left="AC", ref="A", alt="G", right="T")
    assert out.select("strand", "offset").rows() == [("+", -2)]
    # Two windows of AA hold the variant once it is an A.
    out = scan_snv(motif_set("AA"), left="A", ref="C", alt="A", right="A")
    assert out.select("strand", "offset").rows() == [("+", -1)]


def test_motifs_of_several_lengths_come_out_in_id_order():
    motifs = motif_set(_CONSENSUS, "GTTGCA", "CCCCCCC")
    out = scan_snv(motifs, left="ACGT", ref="A", alt="T", right="GCAAC")
    assert out.select("motif_id", "change", "offset").rows() == [
        ("M1", "gain", -4),
        ("M2", "gain", -2),
    ]


def _variants(*rows: tuple[str, int, str, str]) -> pl.DataFrame:
    return pl.DataFrame(
        [(f"{c}:{p}:{r}:{a}", c, p, r, a) for c, p, r, a in rows],
        schema={
            "variant_id": pl.String,
            "chrom": pl.String,
            "pos": pl.Int64,
            "ref": pl.String,
            "alt": pl.String,
        },
        orient="row",
    )


@pytest.fixture
def short_genome(tmp_path: Path) -> tuple[RefGenome, str]:
    """A contig of 30 bases that starts and ends with the consensus."""
    path = make_genome(tmp_path, {"chr1": 30})
    sequence = _CONSENSUS + "GGGGGGGGGG" + _CONSENSUS
    path.write_bytes(f">chr1\n{sequence}\n".encode("ascii"))
    return RefGenome(path), sequence


def test_variants_at_the_contig_ends_are_scanned_with_what_there_is(
    short_genome: tuple[RefGenome, str],
):
    genome, _ = short_genome
    out = motif_changes(_variants(("chr1", 1, "A", "G"), ("chr1", 30, "C", "G")), genome, M)
    assert out.columns == list(M2_MOTIFS)
    # The last base is outside every other window, and the first one is too.
    assert out.select("variant_id", "change", "strand", "offset", "source").rows() == [
        ("chr1:1:A:G", "loss", "+", 0, "local_scan"),
        ("chr1:30:C:G", "loss", "+", -9, "local_scan"),
    ]


def test_variants_that_the_genome_does_not_hold_are_left_out(
    short_genome: tuple[RefGenome, str],
):
    genome, _ = short_genome
    variants = _variants(
        ("chr1", 1, "T", "G"),  # the reference has A
        ("chr1", 30, "CA", "C"),  # runs over the end
        ("chr9", 1, "A", "G"),  # no such contig
        ("chr1", 31, "A", "G"),  # behind the end
    )
    out = motif_changes(variants, genome, M)
    assert out.height == 0 and out.columns == list(M2_MOTIFS)


def test_no_variant_gives_an_empty_table(short_genome: tuple[RefGenome, str]):
    out = motif_changes(_variants(), short_genome[0], M)
    assert out.height == 0 and out.columns == list(M2_MOTIFS)
    assert out.schema["tf_names"] == pl.List(pl.String)


def test_load_motifs_leaves_out_the_excluded_matrices(mini: MiniBundle):
    table = pl.read_parquet(mini.root / "motifs" / "motifs.parquet")
    table = table.with_columns(
        excluded=pl.col("motif_id") == "MINI0002",
        threshold=pl.when(pl.col("motif_id") != "MINI0002").then("threshold"),
    )
    table.write_parquet(mini.root / "motifs" / "motifs.parquet")
    motifs = load_motifs(Bundle(mini.root))
    assert motifs.ids == ["MINI0001", "MINI0003"]
    assert motifs.tf_names == [["JUN", "FOS"], ["MYC", "MAX"]]
    assert motifs.lengths.tolist() == [7, 11] and motifs.offsets.tolist() == [0, 16]
    assert motifs.logodds.shape == (27, 4) and motifs.logodds.dtype == np.float32
    assert motifs.thresholds.dtype == np.float32
    # The offsets still point at the matrix of each motif.
    best = motifs.logodds[16:27].argmax(axis=1)
    assert "".join("ACGT"[i] for i in best) == "GGCCACGTGCC"


def test_load_motifs_names_a_broken_file(mini: MiniBundle):
    (mini.root / "motifs" / "pwms.npz").write_bytes(b"not a zip")
    with pytest.raises(BundleError, match=r"motifs/pwms\.npz"):
        load_motifs(Bundle(mini.root))


def test_stage_scans_only_card_variants(fake_cfg: Config, with_fake: FakeBackend):
    rd = run_pipeline(fake_cfg, stages=_STAGES)
    cards = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet"))
    mot = pl.read_parquet(rd / "m2_motifs.parquet")
    assert set(mot["variant_id"]) <= set(cards["variant_id"])
    assert (mot["source"] == "local_scan").all()


def _plant_motifs(root: Path, motifs: MotifSet) -> None:
    """Replace the motif files of the bundle in ``root`` and their manifest entries."""
    directory = root / "motifs"
    pl.DataFrame(
        {
            "motif_id": motifs.ids,
            "tf_names": motifs.tf_names,
            "length": motifs.lengths,
            "offset": motifs.offsets,
            "threshold": motifs.thresholds.astype(np.float64),
            "excluded": [False] * len(motifs.ids),
        }
    ).write_parquet(directory / "motifs.parquet")
    with (directory / "pwms.npz").open("wb") as handle:
        np.savez(handle, logodds=motifs.logodds)
    path = root / "bundle_manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    for name in ("motifs/motifs.parquet", "motifs/pwms.npz"):
        file = root / name
        manifest["files"][name] = {"sha256": sha256_file(file), "bytes": file.stat().st_size}
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_stage_finds_planted_motifs_of_card_variants_only(fake_cfg: Config, with_fake: FakeBackend):
    cfg = with_patch(fake_cfg, cards={"max_cards": 2})  # so that some candidates get no card
    rd = run_pipeline(cfg, stages=_STAGES[:-1])
    posterior = pl.read_parquet(rd / "m5_posterior.parquet")
    cards = select_card_variants(posterior, max_cards=2)["variant_id"].to_list()
    other = next(v for v in posterior["variant_id"].to_list() if v not in cards)
    m0 = pl.read_parquet(rd / "m0_variants.parquet")
    genome = RefGenome(cfg.reference.genome)

    def word(variant_id: str, allele: str) -> str:
        """Eleven bases with the ``ref`` or ``alt`` of the variant in the middle."""
        row = m0.row(by_predicate=pl.col("variant_id") == variant_id, named=True)
        at = row["pos"] - 1
        left = genome.fetch(row["chrom"], at - 5, at)
        return left + row[allele] + genome.fetch(row["chrom"], at + 1, at + 6)

    # M1 is lost by the first card, M2 gained by the second, M3 sits on a non-card variant.
    _plant_motifs(
        cfg.reference.bundle,
        motif_set(word(cards[0], "ref"), word(cards[1], "alt"), word(other, "ref")),
    )
    first = run_pipeline(cfg, stages=_STAGES)
    second = run_pipeline(cfg, stages=_STAGES)
    a, b = (pl.read_parquet(run / "m2_motifs.parquet") for run in (first, second))
    assert a.columns == list(M2_MOTIFS)
    assert a.select("variant_id", "motif_id", "change", "strand", "offset").rows() == sorted(
        [(cards[0], "M1", "loss", "+", -5), (cards[1], "M2", "gain", "+", -5)],
        key=lambda row: posterior.row(by_predicate=pl.col("variant_id") == row[0], named=True)[
            "locus_id"
        ],
    )
    assert_frame_equal(a, b)


def test_stage_without_card_variants_writes_an_empty_table(offline_cfg_null: Config):
    rd = run_pipeline(offline_cfg_null, stages=_STAGES)
    mot = pl.read_parquet(rd / "m2_motifs.parquet")
    assert mot.height == 0 and mot.columns == list(M2_MOTIFS)


def test_stage_counts_the_card_variants_that_it_cannot_scan(
    fake_cfg: Config, with_fake: FakeBackend
):
    rd = run_pipeline(fake_cfg, stages=_STAGES[:-1])
    m0 = pl.read_parquet(rd / "m0_variants.parquet")
    wrong = m0.with_columns(ref=pl.lit("N"))  # no genome base matches
    wrong.write_parquet(rd / "m0_variants.parquet")
    ctx = RunContext(fake_cfg, rd, logging.getLogger("test"))
    record = motifs_stage(ctx)
    n_cards = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet")).height
    assert record.counts == {"card_variants": n_cards, "not_scanned": n_cards}
    assert record.warnings == [
        f"not scanned, the reference genome does not have the REF allele: {n_cards}"
    ]
    assert pl.read_parquet(rd / "m2_motifs.parquet").height == 0
