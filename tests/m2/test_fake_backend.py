import subprocess
import sys
from collections.abc import Iterator, Sequence

import numpy as np
import polars as pl
import pytest

from epispectra.m2.backend import (
    SCORER_OUTPUT_TYPE,
    ScorerBlock,
    TrackTable,
    VariantScores,
    reduce_rows,
)
from epispectra.m2.fake import FakeBackend
from tests.fixtures.mini_bundle import MiniBundle
from tests.m2.contract import check_backend_contract

IDS = [f"chr1:{1000 + i}:A:G" for i in range(50)]


def one(backend: FakeBackend, variant_id: str) -> VariantScores:
    return next(iter(backend.score_variants([variant_id])))


def block(scores: VariantScores, scorer: str) -> ScorerBlock:
    return next(b for b in scores.blocks if b.scorer == scorer)


def quantiles(scores: VariantScores, scorer: str) -> np.ndarray:
    values = block(scores, scorer).quantile
    assert values is not None
    return values


def test_fake_backend_meets_contract_and_is_deterministic():
    ids = [f"chr1:{1000 + i}:A:G" for i in range(50)]
    check_backend_contract(FakeBackend(seed=1), ids)
    a = {s.variant_id: s for s in FakeBackend(seed=1).score_variants(ids)}
    b = {s.variant_id: s for s in FakeBackend(seed=1).score_variants(ids[::-1])}
    assert all(np.array_equal(a[i].blocks[0].raw, b[i].blocks[0].raw) for i in ids)


def test_fake_failure_modes():
    fb = FakeBackend(missing={"chr1:5:AT:A"}, fail={"chr1:6:A:G": 2}, fail_after=3)
    st = lambda v: next(iter(fb.score_variants([v]))).status  # noqa: E731  # pyright: ignore
    assert st("chr1:5:AT:A") == "not_in_backend"
    assert [st("chr1:6:A:G") for _ in range(2)] == ["error", "error"]
    assert st("chr1:7:A:G") == "error" and fb.calls == 4  # 세 개를 처리한 뒤로는 모두 error


def test_a_failing_variant_succeeds_after_its_failures():
    fb = FakeBackend(fail={"chr1:6:A:G": 1})
    first, second = one(fb, "chr1:6:A:G"), one(fb, "chr1:6:A:G")
    assert (first.status, first.blocks, first.avi) == ("error", (), None) and first.error
    assert second.status == "ok" and second.blocks


def test_one_variant_failing_does_not_stop_the_others():
    fb = FakeBackend(missing={IDS[1]}, fail={IDS[2]: 9})
    status = {s.variant_id: s.status for s in fb.score_variants(IDS[:4])}
    assert status == dict(zip(IDS[:4], ["ok", "not_in_backend", "error", "ok"], strict=True))
    check_backend_contract(FakeBackend(missing={IDS[1]}, fail={IDS[2]: 9}), IDS[:4])


def test_scores_depend_on_seed_and_variant_and_quantiles_are_bounded():
    a, b, c = one(FakeBackend(1), IDS[0]), one(FakeBackend(2), IDS[0]), one(FakeBackend(1), IDS[1])
    assert not np.array_equal(a.blocks[0].raw, b.blocks[0].raw) and a.avi != b.avi
    assert not np.array_equal(a.blocks[0].raw, c.blocks[0].raw) and a.avi != c.avi
    values = np.concatenate(
        [
            q
            for s in FakeBackend().score_variants(IDS)
            for x in s.blocks
            if (q := x.quantile) is not None
        ]
    )
    assert -1 <= values.min() < -0.9 and 0.9 < values.max() <= 1


def test_track_table_and_its_hash():
    table = FakeBackend().track_table()
    frame = table.frame
    assert set(frame["scorer"]) == set(SCORER_OUTPUT_TYPE)
    assert all(
        SCORER_OUTPUT_TYPE[s] == t for s, t in frame.select("scorer", "output_type").iter_rows()
    )
    assert frame["track_id"].n_unique() == frame.height == 6 * len(SCORER_OUTPUT_TYPE)
    assert TrackTable(frame.sample(fraction=1.0, shuffle=True, seed=3)).hash() == table.hash()
    assert TrackTable(frame.select(frame.columns[::-1])).hash() == table.hash()
    assert FakeBackend(seed=5).track_table().hash() == table.hash()
    assert FakeBackend(tracks_per_scorer=5).track_table().hash() != table.hash()
    changed = frame.with_columns(pl.col("biosample").str.to_uppercase())
    assert TrackTable(changed).hash() != table.hash()


def test_model_version_follows_the_seed_and_not_the_failures():
    assert FakeBackend(1).model_version != FakeBackend(2).model_version
    assert FakeBackend(fail_after=1, missing={"x"}).model_version == FakeBackend().model_version


def test_track_biosamples_match_the_mini_bundle(mini: MiniBundle):
    known = dict(
        pl.read_parquet(mini.root / "biosamples.parquet").select("group", "ontology_id").iter_rows()
    )
    pairs = FakeBackend().track_table().frame.select("biosample", "ontology_curie").unique()
    assert dict(pairs.iter_rows()) == known


def test_plant_sets_one_track_per_scorer_and_biosample():
    v = "chr1:1000:A:G"
    plain, fb = one(FakeBackend(), v), FakeBackend()
    fb.plant(v, quantiles={("CHIP_TF", "hepatocyte"): 0.995, ("DNASE", "b_cell"): -0.97})
    fb.plant(v, avi=0.95)
    planted = one(fb, v)
    assert planted.avi == pytest.approx(0.95)
    frame = fb.track_table().frame
    for scorer, biosample, value in (("CHIP_TF", "hepatocyte", 0.995), ("DNASE", "b_cell", -0.97)):
        tracks = frame.filter(scorer=scorer, biosample=biosample)["track_index"]
        got = quantiles(planted, scorer)
        assert got[tracks[0]] == np.float32(value)
        assert np.sign(block(planted, scorer).raw[tracks[0]]) == np.sign(value)
        changed = np.flatnonzero(got != quantiles(plain, scorer))
        assert changed.tolist() == [tracks[0]]
    # Nothing else of this variant competes with the planted values (the lookup tests need this).
    others = frame.filter(scorer="CHIP_TF", biosample="hepatocyte")["track_index"][1:]
    assert all(abs(quantiles(planted, "CHIP_TF")[i]) < 0.99 for i in others)
    access = np.concatenate([quantiles(planted, s) for s in ("ATAC", "DNASE")])
    assert np.sort(np.abs(access))[-2] < 0.97 - 1e-6
    assert one(fb, IDS[3]).avi == one(FakeBackend(), IDS[3]).avi


def test_plant_rejects_what_the_backend_does_not_have():
    with pytest.raises(ValueError, match="DNASE"):
        FakeBackend().plant("v", quantiles={("DNASE", "neuron"): 0.5})
    with pytest.raises(ValueError, match="avi"):
        FakeBackend(has_avi=False).plant("v", avi=0.5)


def test_backend_without_avi():
    fb = FakeBackend(has_avi=False)
    assert fb.has_avi is False and one(fb, IDS[0]).avi is None
    check_backend_contract(fb, IDS[:3])


class _Broken(FakeBackend):
    """Breaks one rule of the interface, named by ``how``."""

    def __init__(self, how: str) -> None:
        super().__init__()
        self.how = how

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for scores in super().score_variants(variant_ids):
            head, *tail = scores.blocks
            if self.how == "short":
                head = ScorerBlock(head.scorer, head.raw[:-1], head.quantile)
            elif self.how == "float64":
                head = ScorerBlock(head.scorer, head.raw.astype(np.float64), head.quantile)  # pyright: ignore
            elif self.how == "unstable":
                head = ScorerBlock(head.scorer, head.raw + self.calls, head.quantile)
            yield VariantScores(scores.variant_id, "ok", (head, *tail), scores.avi)
            if self.how == "twice":
                yield scores


@pytest.mark.parametrize("how", ["short", "float64", "unstable", "twice"])
def test_contract_check_catches_a_broken_backend(how: str):
    with pytest.raises(AssertionError):
        check_backend_contract(_Broken(how), IDS[:2])


def test_rows_are_reduced_to_the_largest_absolute_quantile_per_track():
    raw = np.array([[0.1, -0.2], [0.5, 0.1], [-0.3, 0.4]])
    quantile = np.array([[0.2, -0.9], [0.8, 0.1], [-0.5, 0.3]])
    r, q = reduce_rows(raw, quantile)
    assert r.dtype == np.float32 and q is not None and q.dtype == np.float32
    assert r.tolist() == pytest.approx([0.5, -0.2]) and q.tolist() == pytest.approx([0.8, -0.9])


def test_rows_without_quantiles_are_chosen_by_raw():
    r, q = reduce_rows(np.array([[1.0, np.nan], [-3.0, 2.0]]), None)
    assert q is None and r.tolist() == [-3.0, 2.0]
    # A track whose quantiles are all missing is chosen by raw as well.
    r, q = reduce_rows(
        np.array([[1.0, 5.0], [-3.0, 2.0]]), np.array([[np.nan, 0.1], [np.nan, 0.9]])
    )
    assert q is not None and r.tolist() == [-3.0, 2.0] and np.isnan(q[0])
    assert q[1] == pytest.approx(0.9)


def test_no_rows_or_no_values_give_missing():
    r, q = reduce_rows(np.empty((0, 2)), np.empty((0, 2)))
    assert np.isnan(r).all() and r.shape == (2,) and q is not None and np.isnan(q).all()
    r, q = reduce_rows(np.full((2, 1), np.nan), None)
    assert np.isnan(r).all() and q is None


def test_rows_of_different_shapes_are_refused():
    with pytest.raises(ValueError, match="shape"):
        reduce_rows(np.zeros((2, 3)), np.zeros((1, 3)))


def test_m2_core_does_not_import_alphagenome():
    code = (
        "import sys, epispectra.m2.backend, epispectra.m2.fake, epispectra.m2.cache, "
        "epispectra.m2.transform; print('alphagenome' in sys.modules)"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "False"
