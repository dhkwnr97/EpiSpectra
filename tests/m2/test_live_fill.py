# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOptionalMemberAccess=false, reportUnknownLambdaType=false
# pyright: reportOperatorIssue=false, reportOptionalSubscript=false
"""The conformed view of the live backend, its own cache and its place in the lookup stage."""

import json
import logging
import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

import grpc
import numpy as np
import polars as pl
import pytest
from alphagenome.models.v1 import dna_client

from epispectra.m2 import lookup
from epispectra.m2.backend import TrackTable, VariantScores
from epispectra.m2.cache import LookupCache
from epispectra.m2.fake import FakeBackend
from epispectra.m2.live import LiveBackend, LiveFill
from epispectra.m2.lookup import run_lookup
from epispectra.m2.transform import AgTransform
from epispectra.pipeline import UsageError, run_pipeline
from tests.fixtures.runs import latest_run_dir, with_patch
from tests.m2.stub_live import LiveService, like_fake_backend

pytestmark = pytest.mark.filterwarnings("ignore::anndata.ImplicitModificationWarning")

KEY = "MADE-UP-KEY-77aa"
T_AVI = AgTransform(version="test", source="avi", input_scale="quantile")
T_CTX = AgTransform(version="test", source="context_max", input_scale="quantile")
IDS = [f"chr1:{1000 + i}:A:G" for i in range(6)]


def live_backend(service: LiveService | None = None) -> tuple[LiveBackend, LiveService]:
    service = service or LiveService()
    return LiveBackend(dna_client.DnaClient(channel=service.channel()), max_workers=2), service


def table_of(
    be: LiveBackend,
    *,
    drop: Sequence[str] = (),
    swap_atac: bool = False,
    rename: tuple[str, str] | None = None,
    strand: tuple[str, str] | None = None,
    drop_track: str | None = None,
    extra_scorer: str | None = None,
) -> TrackTable:
    """A table that differs from the live one as the test says, made with polars."""
    frame = be.track_table().frame.filter(~pl.col("scorer").is_in(list(drop)))
    if swap_atac:
        frame = frame.with_columns(
            track_index=pl.when(pl.col("scorer") == "ATAC")
            .then(1 - pl.col("track_index").cast(pl.Int64))
            .otherwise(pl.col("track_index").cast(pl.Int64))
            .cast(pl.UInt32)
        )
    if rename is not None:
        frame = frame.with_columns(
            track_id=pl.when(pl.col("scorer") == rename[0])
            .then(pl.col("track_id") + rename[1])
            .otherwise(pl.col("track_id"))
        )
    if strand is not None:
        frame = frame.with_columns(
            strand=pl.when(pl.col("scorer") == strand[0])
            .then(pl.lit(strand[1]))
            .otherwise(pl.col("strand"))
        )
    if drop_track is not None:
        frame = frame.filter(pl.col("track_id") != drop_track)
    if extra_scorer is not None:
        extra = pl.DataFrame(
            {
                "scorer": [extra_scorer] * 3,
                "track_index": [0, 1, 2],
                "track_id": [f"{extra_scorer} {i}" for i in range(3)],
                "output_type": ["other"] * 3,
                "biosample": [None] * 3,
                "ontology_curie": [None] * 3,
                "assay": [extra_scorer] * 3,
                "target": [None] * 3,
                "strand": ["."] * 3,
            },
            schema=frame.schema,
        )
        frame = pl.concat([frame, extra])
    return TrackTable(frame)


@pytest.fixture
def open_fills() -> Iterator[list[LiveFill]]:
    fills: list[LiveFill] = []
    yield fills
    for fill in fills:
        fill.close()


@pytest.fixture
def fill(tmp_path: Path, open_fills: list[LiveFill]):
    def make(be: LiveBackend, table: TrackTable, name: str = "cache.sqlite") -> LiveFill:
        made = LiveFill(be, table, tmp_path / name)
        open_fills.append(made)
        return made

    return make


def by_id(results: Sequence[VariantScores]) -> dict[str, VariantScores]:
    assert sorted(r.variant_id for r in results) == sorted({r.variant_id for r in results})
    return {r.variant_id: r for r in results}


# -- conformance ----------------------------------------------------------------------------


def test_the_view_presents_the_main_table_and_the_values_of_the_live_backend(fill):
    be, service = live_backend()
    table = table_of(be)
    before = len(service.requests)  # the metadata, asked for by ``table_of``
    view = fill(be, table)
    assert view.track_table() is table and not view.has_avi and view.name == "live"
    assert len(service.requests) == before  # nothing is asked before the first variant
    got = by_id(list(view.score_variants(IDS)))
    direct = by_id(list(be.score_variants(IDS)))
    assert view.model_version == be.model_version and view.problem is None
    for variant_id in IDS:
        assert got[variant_id].status == "ok" and got[variant_id].avi is None
        for a, b in zip(got[variant_id].blocks, direct[variant_id].blocks, strict=True):
            assert a.scorer == b.scorer
            np.testing.assert_array_equal(a.raw, b.raw)
            np.testing.assert_array_equal(a.quantile, b.quantile)


def test_tracks_that_differ_only_in_order_are_put_in_the_order_of_the_main_table(fill):
    be, _ = live_backend()
    view = fill(be, table_of(be, swap_atac=True))
    got = by_id(list(view.score_variants(IDS[:2])))
    direct = by_id(list(be.score_variants(IDS[:2])))
    for variant_id in IDS[:2]:
        main = {b.scorer: b for b in got[variant_id].blocks}
        live = {b.scorer: b for b in direct[variant_id].blocks}
        np.testing.assert_array_equal(main["ATAC"].raw, live["ATAC"].raw[::-1])
        np.testing.assert_array_equal(main["ATAC"].quantile, live["ATAC"].quantile[::-1])
        np.testing.assert_array_equal(main["DNASE"].raw, live["DNASE"].raw)
    assert view.problem is None


def test_a_scorer_that_the_live_backend_lacks_gives_nan_blocks(fill):
    be, service = live_backend()
    view = fill(be, table_of(be, extra_scorer="AVI_SCORE_FEATURE_IMPORTANCE"))
    (got,) = view.score_variants(IDS[:1])
    blocks = {b.scorer: b for b in got.blocks}
    assert got.status == "ok" and sorted(blocks) == sorted(
        [*be.track_table().frame["scorer"].unique(), "AVI_SCORE_FEATURE_IMPORTANCE"]
    )
    extra = blocks["AVI_SCORE_FEATURE_IMPORTANCE"]
    assert extra.raw.shape == (3,) and np.isnan(extra.raw).all() and np.isnan(extra.quantile).all()
    asked = service.calls("ScoreVariant")[0].variant_scorers
    assert len(asked) == 4  # the extra scorer is not asked for


def test_a_scorer_of_the_live_backend_that_the_main_table_lacks_is_left_out(fill):
    be, _ = live_backend()
    view = fill(be, table_of(be, drop=["DNASE", "RNA_SEQ"]))
    (got,) = view.score_variants(IDS[:1])
    assert sorted(b.scorer for b in got.blocks) == ["ATAC", "SPLICE_JUNCTIONS"]


@pytest.mark.parametrize(
    ("change", "scorer"),
    [
        ({"rename": ("RNA_SEQ", " x")}, "RNA_SEQ"),
        ({"strand": ("ATAC", "+")}, "ATAC"),
        ({"drop_track": "DNASE track 2"}, "DNASE"),
    ],
)
def test_a_shared_scorer_that_disagrees_switches_live_fill_off_without_a_scoring_call(
    fill, change, scorer
):
    be, service = live_backend()
    view = fill(be, table_of(be, **change))
    got = list(view.score_variants(IDS))
    assert [r.status for r in got] == ["not_in_backend"] * len(IDS)
    assert scorer in view.problem and "live fill" in view.problem
    assert not service.calls("ScoreVariant") and not service.calls("ScoreIsmVariant")
    assert [r.status for r in view.score_variants(IDS[:2])] == ["not_in_backend"] * 2
    assert not service.calls("ScoreVariant")


def test_a_main_table_with_no_scorer_in_common_switches_live_fill_off(fill):
    be, service = live_backend()
    table = table_of(
        be, drop=list(be.track_table().frame["scorer"].unique()), extra_scorer="AVI_SCORE"
    )
    view = fill(be, table)
    assert [r.status for r in view.score_variants(IDS[:2])] == ["not_in_backend"] * 2
    assert "no scorer" in view.problem and not service.calls("ScoreVariant")


def test_a_backend_that_cannot_give_its_tracks_switches_live_fill_off_and_says_only_the_class(fill):
    class Broken(LiveService):
        def GetMetadata(self, request):
            raise RuntimeError(f"text with {KEY}")
            yield  # pragma: no cover

    be, _ = live_backend(Broken())
    view = fill(be, table_of(live_backend()[0]))
    assert [r.status for r in view.score_variants(IDS[:2])] == ["not_in_backend"] * 2
    assert "RuntimeError" in view.problem and KEY not in view.problem


def test_a_key_that_is_refused_midway_keeps_the_results_and_switches_live_fill_off(fill):
    service = LiveService(raises={1003: grpc.StatusCode.UNAUTHENTICATED})
    be, _ = live_backend(service)
    view = fill(be, table_of(live_backend()[0]))
    got = list(view.score_variants(IDS))  # does not raise
    assert sorted(r.variant_id for r in got) == sorted(IDS)
    assert "credentials" in view.problem
    ok = {r.variant_id for r in got if r.status == "ok"}
    assert "chr1:1003:A:G" not in ok and all(r.status in ("ok", "not_in_backend") for r in got)


def test_a_failed_variant_is_an_error_and_is_not_cached(fill, tmp_path):
    service = LiveService(raises={1002: grpc.StatusCode.INTERNAL})
    be, _ = live_backend(service)
    table = table_of(be)
    view = fill(be, table)
    got = by_id(list(view.score_variants(IDS)))
    assert got["chr1:1002:A:G"].status == "error" and "INTERNAL" in got["chr1:1002:A:G"].error
    view.close()
    cache = LookupCache(tmp_path / "cache.sqlite", "live", be.model_version, table.hash())
    try:
        assert sorted(cache.get_many(IDS)) == sorted(set(IDS) - {"chr1:1002:A:G"})
    finally:
        cache.close()


# -- the cache of the live results ----------------------------------------------------------


def rows(path: Path) -> list[tuple[str, str, str, int]]:
    db = sqlite3.connect(path)
    try:
        return db.execute(
            "SELECT backend, model_version, scorer_hash, COUNT(*) FROM lookups GROUP BY 1, 2, 3"
        ).fetchall()
    finally:
        db.close()


def test_live_results_are_cached_under_the_live_identity_and_a_rerun_does_not_ask_again(tmp_path):
    be, service = live_backend()
    table = table_of(be)
    path = tmp_path / "cache.sqlite"
    first = LiveFill(be, table, path)
    one = by_id(list(first.score_variants(IDS)))
    first.close()
    assert len(service.calls("ScoreVariant")) == len(IDS)
    assert rows(path) == [("live", be.model_version, table.hash(), len(IDS))]

    be2, _ = live_backend(service)
    second = LiveFill(be2, table, path)
    two = by_id(list(second.score_variants(IDS)))
    second.close()
    assert len(service.calls("ScoreVariant")) == len(IDS)  # nothing new was asked
    for variant_id in IDS:
        for a, b in zip(one[variant_id].blocks, two[variant_id].blocks, strict=True):
            np.testing.assert_array_equal(a.raw, b.raw)
            np.testing.assert_array_equal(a.quantile, b.quantile)


def test_the_cache_of_another_main_table_is_not_used(tmp_path):
    be, service = live_backend()
    path = tmp_path / "cache.sqlite"
    for table in (table_of(be), table_of(be, drop=["DNASE"])):
        view = LiveFill(be, table, path)
        list(view.score_variants(IDS[:2]))
        view.close()
    assert len(service.calls("ScoreVariant")) == 4
    assert len(rows(path)) == 2 and {r[0] for r in rows(path)} == {"live"}


def test_the_main_cache_is_untouched(tmp_path):
    be, _ = live_backend()
    table = table_of(be)
    path = tmp_path / "cache.sqlite"
    main = LookupCache(path, "atlas", "atlas-x-r1", table.hash())
    main.put(VariantScores("chr1:1000:A:G", "not_in_backend"))
    main.close()
    view = LiveFill(be, table, path)
    list(view.score_variants(IDS[:1]))
    view.close()
    assert sorted(r[0] for r in rows(path)) == ["atlas", "live"]


# -- with run_lookup ------------------------------------------------------------------------


def candidates(n: int) -> pl.DataFrame:
    alpha = np.random.default_rng(1).permutation(n) + 1
    return pl.DataFrame(
        {
            "locus_id": ["chr1_1000"] * n,
            "variant_id": [f"chr1:{1000 + i}:A:G" for i in range(n)],
            "alpha_pass1": alpha / alpha.sum(),
        }
    )


@pytest.fixture
def filled(tmp_path: Path):
    """``run_lookup`` with a main ``FakeBackend`` that lacks four variants, and live fill."""
    cands = candidates(30)
    ids = cands.sort("alpha_pass1", descending=True)["variant_id"].to_list()
    missing = set(ids[5:9])
    fb = FakeBackend(missing=missing)
    service = LiveService(tracks=like_fake_backend(6))

    def go(transform: AgTransform, cache_name: str = "cache.sqlite", max_fill: int = 500):
        be, _ = live_backend(service)
        main_cache = LookupCache(
            tmp_path / cache_name, fb.name, fb.model_version, fb.track_table().hash()
        )
        view = LiveFill(be, fb.track_table(), tmp_path / cache_name)
        try:
            result = run_lookup(
                cands,
                fb,
                main_cache,
                transform,
                np.ones(60, dtype=np.bool_),
                live_fill=view,
                live_fill_max=max_fill,
            )
        finally:
            view.close()
            main_cache.close()
        return result, view, be

    return go, ids, missing, service


def test_missing_variants_are_filled_by_the_live_backend_under_its_own_name(filled):
    go, ids, _missing, service = filled
    result, view, be = go(T_AVI)
    assert view.problem is None
    assert result.stats["not_in_backend"] == 4 and result.stats["live_filled"] == 4
    assert result.stats["failed"] == 0 and len(service.calls("ScoreVariant")) == 4
    for variant_id in ids[5:9]:
        row = result.variant.filter(pl.col("variant_id") == variant_id).row(0, named=True)
        assert (row["backend"], row["model_version"], row["status"]) == (
            "live",
            be.model_version,
            "ok",
        )
        # With the AVI score as the source the tracks stay and the score is missing.
        assert row["avi"] is None and row["ag_impact"] is None and row["backend_missing"] is True
        assert row["n_tracks_stored"] > 0
    other = result.variant.filter(pl.col("variant_id") == ids[0]).row(0, named=True)
    assert other["backend"] == "fake" and other["backend_missing"] is False


def test_with_context_max_a_live_result_takes_its_score_from_the_quantiles(filled):
    go, ids, _, service = filled
    result, _, _ = go(T_CTX)
    variant_id = ids[5]
    row = result.variant.filter(pl.col("variant_id") == variant_id).row(0, named=True)
    direct = next(iter(live_backend(service)[0].score_variants([variant_id])))
    best = max(
        float(np.nanmax(np.abs(b.quantile))) for b in direct.blocks if b.quantile is not None
    )
    assert row["backend"] == "live" and row["avi"] == pytest.approx(best, abs=1e-6)
    assert row["ag_impact"] is not None and row["backend_missing"] is False


def test_a_second_run_reads_the_live_results_from_the_cache(filled):
    go, _ids, _, service = filled
    first, _, _ = go(T_AVI)
    asked = len(service.calls("ScoreVariant"))
    second, _, _ = go(T_AVI)
    assert len(service.calls("ScoreVariant")) == asked
    assert second.stats["live_filled"] == 4
    assert second.variant.equals(first.variant) and second.tracks.equals(first.tracks)


def test_live_fill_max_limits_the_variants_that_are_asked_for(filled):
    go, _ids, _, service = filled
    result, _, _ = go(T_AVI, max_fill=2)
    assert result.stats["live_filled"] == 2 and len(service.calls("ScoreVariant")) == 2
    assert result.stats["not_in_backend"] == 4


def test_live_fill_that_is_off_leaves_the_variants_as_the_main_backend_gave_them(filled, tmp_path):
    go, ids, _, service = filled
    service.tracks = {**like_fake_backend(6), "ATAC": like_fake_backend(7)["ATAC"]}
    result, view, _ = go(T_AVI)
    assert "ATAC" in view.problem
    assert result.stats["live_filled"] == 0 and result.stats["failed"] == 0
    assert not service.calls("ScoreVariant")
    row = result.variant.filter(pl.col("variant_id") == ids[5]).row(0, named=True)
    assert (row["backend"], row["status"], row["backend_missing"]) == (
        "fake",
        "not_in_backend",
        True,
    )


# -- the lookup stage -----------------------------------------------------------------------


class MissingSome(FakeBackend):
    """The variants on chr2 (two of the five candidates of the offline run) are not in the backend."""

    def score_variants(self, variant_ids):
        for scores in super().score_variants(variant_ids):
            absent = scores.variant_id.startswith("chr2:")
            yield VariantScores(scores.variant_id, "not_in_backend") if absent else scores


@pytest.fixture
def stage(fake_cfg, monkeypatch):
    main = MissingSome()
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: main)
    service = LiveService(tracks=like_fake_backend(6))
    live = LiveBackend(dna_client.DnaClient(channel=service.channel()), max_workers=2)
    monkeypatch.setattr(lookup, "make_live", lambda cfg: live)
    return fake_cfg, main, live, service


def _variant_table(rd):
    return pl.read_parquet(rd / "m2_variant.parquet")


def _stage_record(rd):
    return json.loads((rd / "stages" / "m2_lookup.json").read_text())


def test_the_stage_fills_in_missing_variants_and_a_rerun_uses_the_cache(stage):
    cfg, _main, live, service = stage
    rd = run_pipeline(with_patch(cfg, prior={"ag_source": "context_max"}))
    table = _variant_table(rd)
    filled = table.filter(pl.col("backend") == "live")
    assert filled.height > 0 and filled["model_version"].unique().to_list() == [live.model_version]
    assert table.filter(pl.col("backend") == "fake").height == table.height - filled.height
    stats = json.loads((rd / "manifest.json").read_text())["backend"]["stats"]
    assert stats["live_filled"] == filled.height and stats["not_in_backend"] == filled.height
    assert stats["lookups"] == table.height  # the main backend only
    asked = len(service.calls("ScoreVariant"))
    assert asked == filled.height
    rd2 = run_pipeline(with_patch(cfg, prior={"ag_source": "context_max"}))
    assert len(service.calls("ScoreVariant")) == asked and _variant_table(rd2).equals(table)
    assert _stage_record(rd)["warnings"] == []


def test_live_fill_max_of_the_config_is_used(stage):
    cfg, _main, _live, _service = stage
    rd = run_pipeline(
        with_patch(cfg, prior={"ag_source": "context_max"}, sequence={"live_fill_max": 1})
    )
    assert _variant_table(rd).filter(pl.col("backend") == "live").height == 1


def test_a_live_backend_that_disagrees_is_a_warning_and_not_an_error(stage):
    cfg, _main, _live, service = stage
    service.tracks = like_fake_backend(5)
    rd = run_pipeline(cfg)
    warnings = _stage_record(rd)["warnings"]
    assert any("live fill" in w and "ATAC" in w for w in warnings)
    assert (
        not service.calls("ScoreVariant")
        and not _variant_table(rd).filter(pl.col("backend") == "live").height
    )


def test_without_a_key_the_missing_variants_stay_missing_with_a_warning(fake_cfg, monkeypatch):
    main = MissingSome()
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: main)
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    assert lookup.make_live(fake_cfg) is None
    rd = run_pipeline(fake_cfg)
    assert any(
        "ALPHAGENOME_API_KEY" in w and "live fill" in w for w in _stage_record(rd)["warnings"]
    )
    assert _variant_table(rd).filter(pl.col("backend") == "live").height == 0


def test_a_run_that_misses_no_variant_warns_of_nothing(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg)
    assert _stage_record(rd)["warnings"] == []


# -- make_live and make_backend --------------------------------------------------------------


@pytest.fixture
def key_and_service(monkeypatch):
    service = LiveService(tracks=like_fake_backend(6))
    calls: list[str] = []

    def create(api_key, *, model_version=None, timeout=None, address=None):
        calls.append(api_key)
        return dna_client.DnaClient(channel=service.channel(), model_version=model_version)

    monkeypatch.setattr(dna_client, "create", create)
    monkeypatch.setenv("ALPHAGENOME_API_KEY", KEY)
    return service, calls


def test_make_live_gives_a_backend_that_opens_nothing(fake_cfg, key_and_service):
    _, calls = key_and_service
    live = lookup.make_live(with_patch(fake_cfg, sequence={"max_workers": 3}))
    assert isinstance(live, LiveBackend) and live.max_workers == 3 and calls == []


def test_make_backend_live_needs_a_key_as_atlas_does(fake_cfg, monkeypatch):
    monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)
    with pytest.raises(UsageError, match=r'sequence\.backend "live"'):
        lookup.make_backend(with_patch(fake_cfg, sequence={"backend": "live"}))


def test_make_backend_live_gives_the_live_backend(fake_cfg, key_and_service):
    _, calls = key_and_service
    be = lookup.make_backend(with_patch(fake_cfg, sequence={"backend": "live", "max_workers": 4}))
    assert isinstance(be, LiveBackend) and be.max_workers == 4 and calls == []


def test_a_run_with_the_live_backend_as_main_backend(fake_cfg, key_and_service):
    service, calls = key_and_service
    cfg = with_patch(fake_cfg, sequence={"backend": "live"}, prior={"ag_source": "context_max"})
    rd = run_pipeline(cfg)
    table = _variant_table(rd)
    assert table["backend"].unique().to_list() == ["live"] and table["backend_missing"].not_().all()
    block = json.loads((rd / "manifest.json").read_text())["backend"]
    assert block["name"] == "live" and block["stats"]["lookups"] == table.height
    # One client for the lookups and one for the tier 2 analysis, which asks ``make_live``.
    assert block["stats"]["live_filled"] == 0 and calls == [KEY, KEY]
    assert len(service.calls("ScoreVariant")) == table.height
    rd2 = run_pipeline(cfg)  # the cache is keyed by the live backend
    assert len(service.calls("ScoreVariant")) == table.height and _variant_table(rd2).equals(table)


def test_the_live_backend_has_no_avi_so_the_avi_source_stops_the_run(fake_cfg, key_and_service):
    service, _ = key_and_service
    with pytest.raises(ValueError, match="no AVI score"):
        run_pipeline(with_patch(fake_cfg, sequence={"backend": "live"}, prior={"ag_source": "avi"}))
    assert not service.calls("ScoreVariant")


def test_the_key_reaches_no_file_log_or_error_of_a_live_run(fake_cfg, key_and_service, caplog):
    service, _ = key_and_service
    service.raises = {}
    cfg = with_patch(fake_cfg, sequence={"backend": "live"}, prior={"ag_source": "context_max"})
    with caplog.at_level(logging.DEBUG):
        rd = run_pipeline(cfg)
    assert KEY not in caplog.text
    for root in (rd, cfg.runtime.cache_dir):
        for path in Path(root).rglob("*"):
            assert path.is_dir() or KEY.encode() not in path.read_bytes(), path
    assert latest_run_dir(cfg) == rd
