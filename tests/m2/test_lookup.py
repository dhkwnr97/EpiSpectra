# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportUnknownLambdaType=false, reportUnknownMemberType=false
"""Tests of the cached lookup: retries, missing variants, scores and stored tracks."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import Bundle
from epispectra.m0.refseq import RefGenome
from epispectra.m2.backend import (
    BackendAuthError,
    ScorerBlock,
    SequenceBackend,
    TrackTable,
    VariantScores,
)
from epispectra.m2.cache import LookupCache
from epispectra.m2.fake import FakeBackend
from epispectra.m2.lookup import (
    LookupFailed,
    LookupResult,
    run_lookup,
    select_tracks,
    track_in_context,
)
from epispectra.m2.transform import AgTransform
from epispectra.m5.integrate import assemble_annotations
from epispectra.schemas import M2_TRACKS, M2_VARIANT
from tests.conftest import frame as make_frame
from tests.fixtures.mini_bundle import make_mini_bundle

T_AVI = AgTransform(version="test", source="avi", input_scale="quantile")
T_CTX = AgTransform(version="test", source="context_max", input_scale="quantile")
T_PHRED = AgTransform(version="test", source="avi", input_scale="phred")
MINI_BUNDLE: Bundle  # set by _mini_bundle before any test of this module

LOCAL_COLS = make_frame(
    variant_id=[f"v{i}" for i in range(5)],
    ctx_active=[1.0, 0.5, 0.0, 1.0, 1.0],
    e2g_linked=[0, 0, 0, 0, 0],
    coding_splice=[0, 0, 0, 0, 0],
)

_OPEN: list[LookupCache] = []


def frame(**columns: list[Any]) -> pl.DataFrame:
    """The candidates (``locus=``) or the lookup table (``ag_impact=``) of variants v0, v1, ..."""
    ids = [f"v{i}" for i in range(len(next(iter(columns.values()))))]
    table = make_frame(variant_id=ids, **columns)
    if "locus" in columns:
        return table.rename({"locus": "locus_id"})
    return table.with_columns(backend_missing=pl.col("ag_impact").is_null())


def new_cache(directory: Path, backend: SequenceBackend | None = None) -> LookupCache:
    backend = backend or FakeBackend()
    cache = LookupCache(
        directory / "lookups.sqlite",
        backend.name,
        backend.model_version,
        backend.track_table().hash(),
    )
    _OPEN.append(cache)
    return cache


@pytest.fixture(autouse=True)
def _close_caches() -> Iterator[None]:  # pyright: ignore[reportUnusedFunction]
    yield
    while _OPEN:
        _OPEN.pop().close()


@pytest.fixture(scope="module", autouse=True)
def _mini_bundle(tmp_path_factory: pytest.TempPathFactory, genome: RefGenome) -> None:  # pyright: ignore[reportUnusedFunction]
    global MINI_BUNDLE  # noqa: PLW0603 - the brief's tests read it as a module name
    MINI_BUNDLE = Bundle(make_mini_bundle(tmp_path_factory.mktemp("lookup"), genome).root)  # pyright: ignore[reportConstantRedefinition]


def candidates(n: int) -> pl.DataFrame:
    """``n`` candidates whose ``alpha_pass1`` is not in their order."""
    alpha = np.random.default_rng(1).permutation(n) + 1
    return pl.DataFrame(
        {
            "locus_id": ["chr1_1000"] * n,
            "variant_id": [f"chr1:{1000 + i}:A:G" for i in range(n)],
            "alpha_pass1": alpha / alpha.sum(),
        }
    )


@pytest.fixture
def cands() -> pl.DataFrame:
    return candidates(20)


@pytest.fixture
def cands100() -> pl.DataFrame:
    return candidates(100)


@pytest.fixture
def ctx_all() -> np.ndarray:
    return np.ones(FakeBackend().track_table().frame.height, dtype=np.bool_)


# --- the test bodies of the brief ---


def test_second_run_hits_cache_only(cands, ctx_all, tmp_path):
    fb = FakeBackend()
    cache = new_cache(tmp_path, fb)
    r1 = run_lookup(cands, fb, cache, T_AVI, ctx_all)
    n = fb.calls
    r2 = run_lookup(cands, fb, cache, T_AVI, ctx_all)
    assert (
        n == cands.height
        and fb.calls == n
        and r2.stats["cache_hits"] == n
        and r2.stats["lookups"] == 0
    )
    assert r1.variant.equals(r2.variant) and r1.tracks.equals(r2.tracks)


def test_transient_errors_are_retried_with_backoff(cands, ctx_all, tmp_path):
    v = cands["variant_id"][0]
    fb = FakeBackend(fail={v: 2})
    slept = []
    r = run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all, sleep=slept.append)
    assert r.stats["failed"] == 0 and slept == [1.0, 2.0]


def test_failure_fraction_boundary(cands100, ctx_all, tmp_path):
    ids = cands100["variant_id"].to_list()
    ok = run_lookup(
        cands100,
        FakeBackend(fail={v: 99 for v in ids[:5]}),
        new_cache(tmp_path / "a"),
        T_AVI,
        ctx_all,
        sleep=lambda s: None,
    )
    assert ok.stats["failed"] == 5 and ok.variant.filter("backend_missing").height == 5
    with pytest.raises(LookupFailed, match="6 of 100"):
        run_lookup(
            cands100,
            FakeBackend(fail={v: 99 for v in ids[:6]}),
            new_cache(tmp_path / "b"),
            T_AVI,
            ctx_all,
            sleep=lambda s: None,
        )


def test_missing_variants_are_not_failures_and_get_live_fill(cands100, ctx_all, tmp_path):
    ids = cands100.sort("alpha_pass1", descending=True)["variant_id"].to_list()
    fb, live = FakeBackend(missing=set(ids[:4])), FakeBackend(seed=9)
    r = run_lookup(
        cands100, fb, new_cache(tmp_path, fb), T_AVI, ctx_all, live_fill=live, live_fill_max=3
    )
    assert (
        r.stats == {**r.stats, "failed": 0, "not_in_backend": 4, "live_filled": 3}
        and live.calls == 3
    )
    miss = r.variant.filter("backend_missing")
    assert miss["variant_id"].to_list() == [ids[3]] and miss["ag_impact"][0] is None


def test_imputation_uses_locus_median_or_zero():  # spec test 17
    cand = frame(locus=["L1"] * 4 + ["L2"], ctx_active=[1.0, 0.5, 0.0, 1.0, 1.0])
    m2v = frame(
        ag_impact=[0.2, 0.6, 1.0, None, None]
    )  # L1의 조회된 ag_impact 중앙값 0.6, ag_x_ctx (0.2, 0.3, 0.0)의 중앙값 0.2
    a = assemble_annotations(cand, LOCAL_COLS, m2v)
    assert (a["ag_impact"][3], a["ag_x_ctx"][3]) == pytest.approx((0.6, 0.2))
    assert (a["ag_impact"][4], a["ag_x_ctx"][4]) == (0.0, 0.0)
    assert a["ag_x_ctx"][1] == pytest.approx(0.3)


def test_track_selection_rules(tmp_path):
    fb = FakeBackend()
    v = "chr1:1000:A:G"
    fb.plant(v, quantiles={("CHIP_TF", "hepatocyte"): 0.995, ("DNASE", "b_cell"): -0.97})
    tt = fb.track_table()
    inctx = track_in_context(tt, MINI_BUNDLE, ["b_cell"])
    t = select_tracks(next(iter(fb.score_variants([v]))), tt, inctx)
    by = lambda name: t.filter(pl.col("selected_by").str.contains(name))  # noqa: E731
    assert (
        by("top20").height == 20
        and by("context").height == int(inctx.sum())
        and by("context")["in_context"].all()
    )
    assert (
        by("tf_strong").filter(pl.col("biosample") == "hepatocyte").height == 1
        and (by("tf_strong")["quantile_score"].abs() >= 0.99).all()
    )
    assert by("top_output").filter(pl.col("output_type") == "accessibility")["quantile_score"][
        0
    ] == pytest.approx(-0.97)
    assert t["track_id"].n_unique() == t.height and t.columns[:8] == list(M2_TRACKS)[1:]


def test_ag_impact_sources(cands, tmp_path):
    fb = FakeBackend()
    v = cands["variant_id"][0]
    fb.plant(v, avi=0.95, quantiles={("DNASE", "b_cell"): 1.0})
    inctx = track_in_context(fb.track_table(), MINI_BUNDLE, ["b_cell"])
    get = lambda T, d: (  # noqa: E731, N803
        run_lookup(cands, fb, new_cache(tmp_path / d, fb), T, inctx)
        .variant.filter(pl.col("variant_id") == v)
        .row(0, named=True)
    )
    assert get(T_AVI, "a")["ag_impact"] == pytest.approx(0.5) and get(T_AVI, "a")[
        "avi"
    ] == pytest.approx(0.95)
    assert get(T_CTX, "b")["ag_impact"] == pytest.approx(1.0)


def test_avi_source_without_avi_fails_before_any_call(cands, ctx_all, tmp_path):
    fb = FakeBackend(has_avi=False)
    with pytest.raises(ValueError, match="context_max"):
        run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all)
    assert fb.calls == 0


# --- further rules ---


class _Recording(FakeBackend):
    """Records the batches it is asked for."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.batches: list[list[str]] = []

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        self.batches.append(list(variant_ids))
        yield from super().score_variants(variant_ids)


class _Edited(FakeBackend):
    """A fake whose results ``edit`` changes before they are handed out."""

    def __init__(self, edit: Callable[[VariantScores], VariantScores], **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._edit = edit

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for scores in super().score_variants(variant_ids):
            yield self._edit(scores)


def _with_quantiles(
    scores: VariantScores, change: Callable[[str, np.ndarray], np.ndarray | None]
) -> VariantScores:
    blocks = tuple(
        ScorerBlock(b.scorer, b.raw, change(b.scorer, np.array(b.quantile))) for b in scores.blocks
    )
    return VariantScores(scores.variant_id, scores.status, blocks, avi=scores.avi)


def _lookup(
    directory: Path, table: pl.DataFrame, backend: FakeBackend, **kwargs: Any
) -> LookupResult:
    mask = kwargs.pop("in_context", None)
    if mask is None:
        mask = np.ones(backend.track_table().frame.height, dtype=np.bool_)
    kwargs.setdefault("sleep", lambda s: None)
    transform = kwargs.pop("transform", T_AVI)
    cache = new_cache(directory, backend)
    try:
        return run_lookup(table, backend, cache, transform, mask, **kwargs)
    finally:
        cache.close()  # as the caller of run_lookup does


def _row(result: LookupResult, variant_id: str) -> dict[str, Any]:
    return result.variant.filter(pl.col("variant_id") == variant_id).row(0, named=True)


def test_tables_have_one_row_per_variant_in_candidate_order(cands, tmp_path):
    doubled = pl.concat([cands, cands.head(3).with_columns(locus_id=pl.lit("chr1_2000"))])
    fb = _Recording()
    r = _lookup(tmp_path, doubled, fb)
    assert r.variant.columns == [*M2_VARIANT, "status", "n_tracks_stored"]
    assert r.variant["variant_id"].to_list() == cands["variant_id"].to_list()
    assert fb.calls == 20 and r.stats == {
        "candidates": 20,
        "cache_hits": 0,
        "lookups": 20,
        "not_in_backend": 0,
        "live_filled": 0,
        "failed": 0,
        "no_score": 0,
    }
    assert r.tracks.columns == [*M2_TRACKS, "scorer", "target"]
    assert (
        r.tracks["variant_id"].unique(maintain_order=True).to_list()
        == cands["variant_id"].to_list()
    )
    stored = r.tracks.group_by("variant_id", maintain_order=True).len()
    assert stored["len"].to_list() == r.variant["n_tracks_stored"].to_list()
    first = r.variant.row(0, named=True)
    assert (first["ag_source"], first["backend"], first["model_version"]) == (
        "avi",
        "fake",
        "fake-1-seed0",
    )
    assert first["status"] == "ok" and not first["backend_missing"]


def test_no_candidates_give_empty_tables(tmp_path):
    fb = FakeBackend()
    r = _lookup(tmp_path, candidates(0), fb)
    full = _lookup(tmp_path / "other", candidates(1), FakeBackend())
    assert (r.variant.height, r.tracks.height, fb.calls) == (0, 0, 0)
    assert r.variant.schema == full.variant.schema and r.tracks.schema == full.tracks.schema


def test_only_uncached_variants_are_asked_in_batches_of_500(tmp_path):
    table = candidates(1_150)
    fb = _Recording()
    cache = new_cache(tmp_path, fb)
    mask = np.zeros(60, dtype=np.bool_)
    run_lookup(table.slice(200, 100), fb, cache, T_AVI, mask)
    fb.batches.clear()
    r = run_lookup(table, fb, cache, T_AVI, mask)
    ids = table["variant_id"].to_list()
    assert [len(b) for b in fb.batches] == [500, 500, 50]
    assert [v for batch in fb.batches for v in batch] == ids[:200] + ids[300:]
    assert (r.stats["cache_hits"], r.stats["lookups"]) == (100, 1_050)
    assert r.variant["variant_id"].to_list() == ids


def test_the_order_of_the_backend_results_does_not_matter(cands, tmp_path):
    class Reversed(FakeBackend):
        def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
            yield from reversed(list(super().score_variants(variant_ids)))

    a = _lookup(tmp_path / "a", cands, FakeBackend())
    b = _lookup(tmp_path / "b", cands, Reversed())
    assert a.variant.equals(b.variant) and a.tracks.equals(b.tracks)


def test_a_backend_that_leaves_a_variant_out_is_refused(cands, tmp_path):
    class Short(FakeBackend):
        def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
            yield from list(super().score_variants(variant_ids))[:-1]

    with pytest.raises(RuntimeError, match="no result for 1"):
        _lookup(tmp_path, cands, Short())


def test_results_are_cached_as_they_arrive(cands, tmp_path):
    class Refused(FakeBackend):
        def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
            for number, scores in enumerate(super().score_variants(variant_ids)):
                if number == 7:
                    raise BackendAuthError("refused")
                yield scores

    fb = Refused()
    cache = new_cache(tmp_path, fb)
    with pytest.raises(BackendAuthError):
        run_lookup(cands, fb, cache, T_AVI, np.ones(60, dtype=np.bool_))
    assert cache.stats()["rows"] == 7


def test_retries_are_limited_and_the_failed_variant_is_not_cached(cands100, tmp_path):
    v = cands100["variant_id"][3]
    fb, slept = _Recording(fail={v: 99}), list[float]()
    r = _lookup(tmp_path, cands100, fb, sleep=slept.append)
    assert slept == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert fb.batches[1:] == [[v]] * 5 and fb.calls == 105
    row = _row(r, v)
    assert (row["status"], row["backend_missing"], row["avi"], row["ag_impact"]) == (
        "error",
        True,
        None,
        None,
    )
    assert row["n_tracks_stored"] == 0 and r.tracks.filter(pl.col("variant_id") == v).is_empty()
    again = _lookup(tmp_path, cands100, FakeBackend())
    assert (again.stats["cache_hits"], again.stats["lookups"], again.stats["failed"]) == (99, 1, 0)


def test_retries_and_backoff_can_be_set(cands100, tmp_path):
    v = cands100["variant_id"][0]
    fb, slept = _Recording(fail={v: 99}), list[float]()
    _lookup(tmp_path, cands100, fb, retries=2, backoff=lambda k: 10.0 + k, sleep=slept.append)
    assert slept == [10.0, 11.0] and fb.calls == 102


def test_too_many_failures_stop_the_remaining_lookups(tmp_path):
    fb = FakeBackend(fail_after=120)
    cache = new_cache(tmp_path, fb)
    with pytest.raises(LookupFailed, match="61 of 1200"):
        run_lookup(
            candidates(1_200), fb, cache, T_AVI, np.zeros(60, dtype=np.bool_), sleep=lambda s: None
        )
    # The first batch: 500, then the 380 errors 4 more times, then 61 of the last round.
    assert fb.calls == 500 + 4 * 380 + 61
    assert cache.stats()["rows"] == 120


def test_missing_score_is_null_and_the_tracks_are_kept(cands, tmp_path):
    v = cands["variant_id"][0]

    def edit(scores: VariantScores) -> VariantScores:
        avi = float("nan") if scores.variant_id == v else scores.avi
        return VariantScores(scores.variant_id, scores.status, scores.blocks, avi=avi)

    r = _lookup(tmp_path, cands, _Edited(edit))
    row = _row(r, v)
    assert (row["status"], row["backend_missing"], row["avi"], row["ag_impact"]) == (
        "ok",
        True,
        None,
        None,
    )
    assert row["n_tracks_stored"] > 0
    assert r.variant["backend_missing"].sum() == 1 and r.variant["ag_impact"].null_count() == 1


def test_a_missing_quantile_never_wins(cands, tmp_path):
    def edit(scores: VariantScores) -> VariantScores:
        def change(scorer: str, quantile: np.ndarray) -> np.ndarray:
            if scorer in ("ATAC", "CHIP_TF"):
                quantile[:] = np.nan
            else:
                quantile[0] = np.nan
            return quantile

        return _with_quantiles(scores, change)

    r = _lookup(tmp_path, cands.head(1), _Edited(edit), transform=T_CTX)
    t = r.tracks
    ranked = t.filter(pl.col("selected_by").str.contains("top|tf_strong"))
    assert ranked["quantile_score"].null_count() == 0
    # Every track is in the context; those without a quantile are stored for that only.
    assert t.height == 60 and set(t.filter(pl.col("quantile_score").is_null())["selected_by"]) == {
        "context"
    }
    assert t.filter(pl.col("selected_by").str.contains("top20")).height == 20
    assert "tf_binding" not in ranked["output_type"].to_list()
    assert t["raw_score"].null_count() == 0
    assert _row(r, cands["variant_id"][0])["avi"] == pytest.approx(t["quantile_score"].abs().max())


def test_context_max_without_a_quantile_in_context_is_missing(cands, tmp_path):
    def edit(scores: VariantScores) -> VariantScores:
        return _with_quantiles(scores, lambda scorer, q: np.full_like(q, np.nan))

    r = _lookup(tmp_path, cands, _Edited(edit), transform=T_CTX)
    assert r.variant["backend_missing"].all() and r.variant["ag_impact"].null_count() == 20
    assert r.variant["avi"].null_count() == 20
    assert set(r.tracks["selected_by"]) == {"context"}


def test_a_scorer_without_quantiles_is_stored_for_the_context_only(cands, tmp_path):
    def edit(scores: VariantScores) -> VariantScores:
        return _with_quantiles(scores, lambda scorer, q: None if scorer == "CHIP_TF" else q)

    r = _lookup(tmp_path, cands, _Edited(edit))
    tf = r.tracks.filter(pl.col("scorer") == "CHIP_TF")
    assert tf.height == 20 * 6 and set(tf["selected_by"]) == {"context"}
    assert tf["quantile_score"].null_count() == tf.height and tf["raw_score"].null_count() == 0


def test_selected_by_joins_the_sorted_rule_names(tmp_path):
    fb, v = FakeBackend(), "chr1:1000:A:G"
    fb.plant(v, quantiles={("CHIP_TF", "b_cell"): 1.0, ("DNASE", "t_cell"): 0.3})
    inctx = track_in_context(fb.track_table(), MINI_BUNDLE, ["b_cell"])
    t = select_tracks(next(iter(fb.score_variants([v]))), fb.track_table(), inctx)
    planted = t.filter(track_id="CHIP_TF:0")
    assert planted["selected_by"].to_list() == ["context,tf_strong,top20,top_output"]
    assert planted["raw_score"].to_list() == [1.0] and planted["target"].to_list() == ["TF0"]
    assert (
        t.filter(pl.col("selected_by").str.contains("top_output")).height == 5
    )  # one per output type


def test_strong_threshold_is_inclusive_in_float32(tmp_path):
    fb, v = FakeBackend(), "chr1:1000:A:G"
    fb.plant(v, quantiles={("CHIP_TF", "b_cell"): -0.9})
    scores = next(iter(fb.score_variants([v])))
    t = select_tracks(scores, fb.track_table(), np.zeros(60, dtype=np.bool_), strong=0.9)
    assert "tf_strong" in t.filter(track_id="CHIP_TF:0")["selected_by"].item()


def test_ties_do_not_depend_on_the_order_of_the_track_table(tmp_path):
    fb, v = FakeBackend(), "chr1:1000:A:G"
    scores = _with_quantiles(next(iter(fb.score_variants([v]))), lambda s, q: np.full_like(q, 0.5))
    tt = fb.track_table()
    mask = np.zeros(60, dtype=np.bool_)
    a = select_tracks(scores, tt, mask)
    b = select_tracks(scores, TrackTable(tt.frame.reverse()), mask)
    assert a.equals(b) and a.filter(pl.col("selected_by").str.contains("top20")).height == 20


def test_select_tracks_of_a_variant_without_scores_is_empty():
    fb = FakeBackend()
    t = select_tracks(
        VariantScores("x", "not_in_backend"), fb.track_table(), np.ones(60, dtype=np.bool_)
    )
    assert t.height == 0 and t.columns == [*M2_TRACKS[1:], "scorer", "target"]


def test_wrong_mask_length_is_refused(cands, tmp_path):
    fb = FakeBackend()
    with pytest.raises(ValueError, match="in_context"):
        run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, np.ones(59, dtype=np.bool_))
    assert fb.calls == 0


def test_without_store_context_only_the_context_rule_is_off(cands, tmp_path):
    fb = FakeBackend()
    inctx = track_in_context(fb.track_table(), MINI_BUNDLE, ["b_cell"])
    with_context = _lookup(tmp_path / "a", cands, fb, in_context=inctx, transform=T_CTX)
    without = _lookup(
        tmp_path / "b", cands, fb, in_context=inctx, transform=T_CTX, store_context=False
    )
    assert without.variant.drop("n_tracks_stored").equals(
        with_context.variant.drop("n_tracks_stored")
    )
    expected = with_context.tracks.filter(pl.col("selected_by") != "context").with_columns(
        selected_by=pl.col("selected_by").str.strip_prefix("context,")
    )
    assert without.tracks.equals(expected) and without.tracks["in_context"].any()
    assert without.tracks.height < with_context.tracks.height
    scores = next(iter(fb.score_variants([cands["variant_id"][0]])))
    alone = select_tracks(scores, fb.track_table(), inctx, store_context=False)
    assert alone.equals(without.tracks.filter(variant_id=cands["variant_id"][0]).drop("variant_id"))


def test_track_in_context_follows_the_ontology_terms_of_the_groups():
    tt = FakeBackend(groups=("b_cell", "t_cell", "hepatocyte", "erythroid")).track_table()
    biosample = tt.frame["biosample"]
    for groups in (["b_cell"], ["b_cell", "hepatocyte"]):
        mask = track_in_context(tt, MINI_BUNDLE, groups)
        assert mask.dtype == np.bool_ and mask.tolist() == biosample.is_in(groups).to_list()
    assert track_in_context(tt, MINI_BUNDLE, ["all"]).all()
    with pytest.raises(BundleError, match="valid names"):
        track_in_context(tt, MINI_BUNDLE, ["b_cel"])


def test_live_fill_with_another_track_table_is_refused_before_any_call(cands, tmp_path):
    fb, live = FakeBackend(), FakeBackend(tracks_per_scorer=7)
    with pytest.raises(ValueError, match="track table"):
        _lookup(tmp_path, cands, fb, live_fill=live)
    assert fb.calls == 0 and live.calls == 0


def test_live_results_are_named_and_not_cached(cands100, tmp_path):
    ids = cands100.sort("alpha_pass1", descending=True)["variant_id"].to_list()
    fb, live = FakeBackend(missing=set(ids[10:14])), _Recording(seed=9)
    live.name = "fake-live"
    cache = new_cache(tmp_path, fb)
    mask = np.ones(60, dtype=np.bool_)
    r = run_lookup(cands100, fb, cache, T_AVI, mask, live_fill=live)
    assert live.batches == [ids[10:14]]  # by falling alpha_pass1
    row = _row(r, ids[10])
    assert (row["backend"], row["model_version"], row["status"]) == (
        "fake-live",
        "fake-1-seed9",
        "ok",
    )
    assert row["ag_impact"] is not None and row["n_tracks_stored"] > 0
    assert _row(r, ids[0])["backend"] == "fake"
    cached = cache.get_many(ids[10:14])
    assert [scores.status for scores in cached.values()] == ["not_in_backend"] * 4
    again = run_lookup(cands100, fb, cache, T_AVI, mask, live_fill=live)
    assert (again.stats["cache_hits"], again.stats["lookups"], again.stats["live_filled"]) == (
        100,
        0,
        4,
    )
    assert live.calls == 8 and again.variant.equals(r.variant) and again.tracks.equals(r.tracks)


def test_without_live_fill_a_missing_variant_keeps_the_main_backend(cands, tmp_path):
    v = cands["variant_id"][2]
    r = _lookup(tmp_path, cands, FakeBackend(missing={v}))
    row = _row(r, v)
    assert (row["status"], row["backend"], row["backend_missing"]) == (
        "not_in_backend",
        "fake",
        True,
    )
    assert (row["avi"], row["ag_impact"], row["n_tracks_stored"]) == (None, None, 0)
    assert (r.stats["not_in_backend"], r.stats["live_filled"]) == (1, 0)


def test_a_live_result_without_the_score_keeps_its_tracks(cands, tmp_path):
    v = cands["variant_id"][0]
    r = _lookup(
        tmp_path, cands, FakeBackend(missing={v}), live_fill=FakeBackend(seed=9, has_avi=False)
    )
    row = _row(r, v)
    assert (row["status"], row["backend_missing"], row["avi"], row["ag_impact"]) == (
        "ok",
        True,
        None,
        None,
    )
    assert row["n_tracks_stored"] > 0 and r.stats["live_filled"] == 1


def test_live_errors_are_retried_and_count_as_failures(cands100, tmp_path):
    ids = cands100.sort("alpha_pass1", descending=True)["variant_id"].to_list()
    fb, slept = FakeBackend(missing=set(ids[:3])), list[float]()
    live = FakeBackend(seed=9, fail={ids[0]: 2, ids[1]: 99})
    r = _lookup(tmp_path / "a", cands100, fb, live_fill=live, sleep=slept.append)
    assert (r.stats["failed"], r.stats["live_filled"], r.stats["not_in_backend"]) == (1, 2, 3)
    assert slept == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert (_row(r, ids[1])["status"], _row(r, ids[1])["backend_missing"]) == ("error", True)
    main_fail = {v: 99 for v in ids[50:55]}
    with pytest.raises(LookupFailed, match="6 of 100"):
        _lookup(
            tmp_path / "b",
            cands100,
            FakeBackend(missing={ids[0]}, fail=main_fail),
            live_fill=FakeBackend(seed=9, fail={ids[0]: 99}),
        )


def test_live_fill_leaves_a_variant_that_it_lacks_too(cands, tmp_path):
    v = cands["variant_id"][0]
    r = _lookup(
        tmp_path, cands, FakeBackend(missing={v}), live_fill=FakeBackend(seed=9, missing={v})
    )
    row = _row(r, v)
    assert (row["status"], row["backend"], r.stats["live_filled"]) == ("not_in_backend", "fake", 0)


# --- progress ---------------------------------------------------------------------


def test_progress_is_reported_after_each_backend_batch(ctx_all, tmp_path):
    cands = candidates(1200)
    ids = cands["variant_id"].to_list()
    fb = FakeBackend(missing={ids[0], ids[700]}, fail={ids[1]: 99, ids[1100]: 99})
    seen: list[tuple[int, ...]] = []
    run_lookup(
        cands,
        fb,
        new_cache(tmp_path, fb),
        T_AVI,
        ctx_all,
        sleep=lambda s: None,
        on_batch=lambda p: seen.append(tuple(p)),
    )
    # (with a result, candidates, failed, not in backend) after 500, 500 and 200.
    assert seen == [(499, 1200, 1, 1), (999, 1200, 1, 2), (1198, 1200, 2, 2)]


def test_progress_counts_the_cache_and_is_silent_without_a_backend_batch(ctx_all, tmp_path):
    cands = candidates(1200)
    fb = FakeBackend(missing={cands["variant_id"][0]})
    cache = new_cache(tmp_path, fb)
    run_lookup(cands.head(600), fb, cache, T_AVI, ctx_all)
    seen: list[tuple[int, ...]] = []

    def run() -> None:
        run_lookup(cands, fb, cache, T_AVI, ctx_all, on_batch=lambda p: seen.append(tuple(p)))

    run()
    assert seen == [(1100, 1200, 0, 1), (1200, 1200, 0, 1)]
    seen.clear()
    run()
    assert seen == []


def test_progress_is_reported_for_the_batch_that_ends_the_lookups(cands100, ctx_all, tmp_path):
    fb = FakeBackend(fail_after=10)
    seen: list[tuple[int, ...]] = []
    with pytest.raises(LookupFailed):
        run_lookup(
            cands100,
            fb,
            new_cache(tmp_path, fb),
            T_AVI,
            ctx_all,
            sleep=lambda s: None,
            on_batch=lambda p: seen.append(tuple(p)),
        )
    assert len(seen) == 1 and seen[0][:2] == (10, 100) and seen[0][2] > 5


# --- results that do not fit the track table --------------------------------------

_KINDS = ("short", "no_quantile_fit", "lacks_a_scorer", "unknown_scorer", "twice")


def _spoil(scores: VariantScores, kind: str) -> VariantScores:
    """``scores`` with its first block, that of ATAC, made wrong in one way."""
    first, *rest = scores.blocks
    assert first.scorer == "ATAC" and first.quantile is not None
    blocks = {
        "short": (ScorerBlock("ATAC", first.raw[:2], first.quantile[:2]), *rest),
        "no_quantile_fit": (ScorerBlock("ATAC", first.raw, first.quantile[:2]), *rest),
        "lacks_a_scorer": tuple(rest),
        "unknown_scorer": (ScorerBlock("NEW", first.raw, first.quantile), *scores.blocks),
        "twice": (first, *scores.blocks),
    }[kind]
    return VariantScores(scores.variant_id, "ok", blocks, avi=scores.avi)


class _Spoiling(FakeBackend):
    """Gives a result that does not fit for each variant of ``bad``, that many times."""

    def __init__(self, bad: dict[str, int], kind: str = "short") -> None:
        super().__init__()
        self.bad, self.kind = dict(bad), kind
        self.asked: list[str] = []

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        self.asked += variant_ids
        for scores in super().score_variants(variant_ids):
            if self.bad.get(scores.variant_id, 0) > 0:
                self.bad[scores.variant_id] -= 1
                yield _spoil(scores, self.kind)
            else:
                yield scores


@pytest.mark.parametrize("kind", _KINDS)
def test_a_result_that_does_not_fit_is_a_failed_lookup(cands100, ctx_all, tmp_path, kind):
    v = cands100["variant_id"][3]
    fb = _Spoiling({v: 99}, kind)
    cache = new_cache(tmp_path, fb)
    slept: list[float] = []
    r = run_lookup(cands100, fb, cache, T_AVI, ctx_all, sleep=slept.append)
    assert r.stats["failed"] == 1 and slept == [1.0, 2.0, 4.0, 8.0, 16.0]
    assert fb.asked.count(v) == 6 and fb.calls == 105
    row = _row(r, v)
    assert (row["status"], row["backend_missing"], row["n_tracks_stored"]) == ("error", True, 0)
    assert cache.get_many([v]) == {} and cache.stats()["rows"] == 99


def test_a_result_that_fits_on_a_retry_is_kept(cands, ctx_all, tmp_path):
    v = cands["variant_id"][0]
    fb = _Spoiling({v: 2})
    r = run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all, sleep=lambda s: None)
    assert r.stats["failed"] == 0 and _row(r, v)["status"] == "ok" and fb.asked.count(v) == 3


def test_results_that_do_not_fit_count_against_the_limit(cands100, ctx_all, tmp_path):
    bad = dict.fromkeys(cands100["variant_id"].to_list()[:6], 99)
    fb = _Spoiling(bad)
    cache = new_cache(tmp_path, fb)
    with pytest.raises(LookupFailed, match="6 of 100"):
        run_lookup(cands100, fb, cache, T_AVI, ctx_all, sleep=lambda s: None)
    assert cache.get_many(list(bad)) == {}


# The cache itself refuses a block whose quantile and raw scores differ in number.
@pytest.mark.parametrize("kind", [k for k in _KINDS if k != "no_quantile_fit"])
def test_a_cached_entry_that_does_not_fit_is_asked_for_again(cands, ctx_all, tmp_path, kind):
    fb = _Spoiling({})
    cache = new_cache(tmp_path, fb)
    first = run_lookup(cands, fb, cache, T_AVI, ctx_all)
    v = cands["variant_id"][5]
    cache.put(_spoil(next(iter(FakeBackend().score_variants([v]))), kind))
    fb.asked.clear()
    again = run_lookup(cands, fb, cache, T_AVI, ctx_all)
    assert fb.asked == [v]
    assert again.stats["cache_hits"] == cands.height - 1 and again.stats["lookups"] == 1
    assert again.variant.equals(first.variant) and again.tracks.equals(first.tracks)
    fb.asked.clear()
    run_lookup(cands, fb, cache, T_AVI, ctx_all)
    assert fb.asked == []


def test_each_kind_of_misfit_is_told_once(cands100, ctx_all, tmp_path):
    ids = cands100["variant_id"].to_list()
    fb = _Spoiling(dict.fromkeys(ids[:3], 99))
    cache = new_cache(tmp_path, fb)
    for v in ids[10:13]:
        cache.put(_spoil(next(iter(FakeBackend().score_variants([v]))), "lacks_a_scorer"))
    told: list[str] = []
    run_lookup(cands100, fb, cache, T_AVI, ctx_all, sleep=lambda s: None, on_misfit=told.append)
    assert len(told) == 2
    cached, received = told
    assert "cache" in cached and "no block for scorer 'ATAC'" in cached
    assert "backend 'fake'" in received and "scorer 'ATAC' has 2 values for 6 tracks" in received


def test_avi_source_without_avi_names_the_config_key(cands, ctx_all, tmp_path):
    fb = FakeBackend(has_avi=False)
    with pytest.raises(ValueError, match=r"prior\.ag_source: context_max"):
        run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all)
    assert fb.calls == 0


# --- an AVI score that cannot be a quantile -----------------------------------------


def test_an_avi_score_outside_the_quantile_scale_stops_the_lookups(cands, ctx_all, tmp_path):
    fb = FakeBackend()
    fb.plant("chr1:1003:A:G", avi=37.5)
    cache = new_cache(tmp_path, fb)
    with pytest.raises(ValueError, match=r"ag_transform\.json") as caught:
        run_lookup(cands, fb, cache, T_AVI, ctx_all)
    text = str(caught.value)
    assert '"quantile"' in text and "37.5" in text and "chr1:1003:A:G" in text
    assert fb.calls == 4  # the lookups stopped at the fourth variant
    # The bundle's file is corrected; what was received is in the cache.
    again = run_lookup(cands, fb, cache, T_PHRED, ctx_all)
    assert fb.calls == cands.height and again.stats["cache_hits"] == 4
    assert again.stats["failed"] == 0


def test_a_score_outside_the_scale_from_the_cache_stops_too(cands, ctx_all, tmp_path):
    fb = FakeBackend()
    fb.plant("chr1:1003:A:G", avi=37.5)
    cache = new_cache(tmp_path, fb)
    run_lookup(cands, fb, cache, T_PHRED, ctx_all)
    with pytest.raises(ValueError, match=r"ag_transform\.json"):
        run_lookup(cands, fb, cache, T_AVI, ctx_all)


@pytest.mark.parametrize("avi", [0.0, 1.0, 1.0000005, 0.5])
def test_a_quantile_within_rounding_is_accepted(cands, ctx_all, tmp_path, avi):
    fb = FakeBackend()
    fb.plant("chr1:1003:A:G", avi=avi)
    result = run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all)
    assert result.stats["failed"] == 0


@pytest.mark.parametrize("avi", [1.001, -0.5, 2.0])
def test_a_score_beyond_rounding_is_refused(cands, ctx_all, tmp_path, avi):
    fb = FakeBackend()
    fb.plant("chr1:1003:A:G", avi=avi)
    with pytest.raises(ValueError, match=r"ag_transform\.json"):
        run_lookup(cands, fb, new_cache(tmp_path, fb), T_AVI, ctx_all)


def test_the_scale_is_not_checked_for_another_source_or_scale(cands, ctx_all, tmp_path):
    fb = FakeBackend()
    fb.plant("chr1:1003:A:G", avi=37.5)
    run_lookup(cands, fb, new_cache(tmp_path / "a", fb), T_CTX, ctx_all)
    run_lookup(cands, fb, new_cache(tmp_path / "b", fb), T_PHRED, ctx_all)


class _WithoutSomeAvi(FakeBackend):
    """Finds every variant, but gives no AVI score for those in ``bare``."""

    def __init__(self, bare: set[str], missing: set[str]) -> None:
        super().__init__(missing=missing)
        self.bare = bare

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for scores in super().score_variants(variant_ids):
            yield replace(scores, avi=None) if scores.variant_id in self.bare else scores


def test_found_variants_without_the_score_of_the_prior_are_counted(cands, ctx_all, tmp_path):
    ids = cands["variant_id"].to_list()
    # Two more are absent from the backend, which is another count.
    fb = _WithoutSomeAvi(set(ids[:3]), missing=set(ids[3:5]))
    cache = new_cache(tmp_path, fb)
    for _ in range(2):  # from the backend, then from the cache
        stats = run_lookup(cands, fb, cache, T_AVI, ctx_all).stats
        assert (stats["no_score"], stats["not_in_backend"], stats["failed"]) == (3, 2, 0)
    # The tracks of the group give the score of the other source.
    assert run_lookup(cands, fb, cache, T_CTX, ctx_all).stats["no_score"] == 0
    nothing = np.zeros_like(ctx_all)
    assert run_lookup(cands, fb, cache, T_CTX, nothing).stats["no_score"] == 18
