# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportUnknownMemberType=false, reportUnknownLambdaType=false
# ruff: noqa: E702, PLW0108
"""The tier 2 analysis of the top card variants, and stage ``m2_live``."""

import gc
import json
import logging
import math
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.config import Config
from epispectra.m2 import lookup
from epispectra.m2.backend import BackendAuthError
from epispectra.m2.fake import FIRST, FakeBackend, FakeLiveBackend
from epispectra.m2.live import LiveBackend, LiveError, RefPrediction
from epispectra.m2.tier2 import (
    STAGE,
    ism_summary,
    motif_compare,
    pick_ism_track,
    ref_concordance,
)
from epispectra.m2.tier2 import inputs as tier2_inputs
from epispectra.m6.cards import select_card_variants
from epispectra.pipeline import (
    STAGE_FUNCS,
    STAGE_INPUTS,
    STAGE_SECTIONS,
    STAGES,
    RunContext,
    run_pipeline,
)
from epispectra.schemas import M2_LIVE
from tests.fixtures.runs import with_patch
from tests.m2.contract import check_backend_contract
from tests.m2.test_atlas_live import LIVE_SNVS

_NO_LIVE = (
    "tier 2 was skipped: no live backend (set ALPHAGENOME_API_KEY and run again with --resume)"
)
_BEFORE = ["m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs"]
_RES = 100  # bp per bin of the predictions made here


# --- helpers of the brief's tests ------------------------------------------------------


def ccre_frame(n: int, width: int, gap: int, chrom: str = "chr1", first: int = 1000) -> pl.DataFrame:
    """``n`` cCREs of ``width`` bp with ``gap`` bp between them; ``ccre_idx`` is 0 to n - 1."""
    starts = [first + i * (width + gap) for i in range(n)]
    return pl.DataFrame(
        {
            "ccre_idx": pl.Series(range(n), dtype=pl.UInt32),
            "ccre_id": [f"C{i}" for i in range(n)],
            "chrom": [chrom] * n,
            "start": starts,
            "end": [s + width for s in starts],
            "ccre_class": ["dELS"] * n,
        }
    )


def pred_from(
    ccre: pl.DataFrame, value: Callable[[int], float], n_tracks: int = 1, resolution: int = _RES
) -> RefPrediction:
    """A prediction of bins of ``resolution`` bp that has ``value(ccre_idx)`` in each cCRE, else 0."""
    end = -(-(int(ccre["end"].to_numpy().max()) + 1000) // resolution) * resolution
    values = np.zeros((end // resolution, n_tracks), dtype=np.float32)
    for idx, start, stop in ccre.select("ccre_idx", "start", "end").iter_rows():
        values[start // resolution : -(-stop // resolution), :] = value(idx)
    tracks = pl.DataFrame(
        {
            "track_id": [f"T{j}" for j in range(n_tracks)],
            "assay": ["DNASE"] * n_tracks,
            "ontology_curie": ["CL:0000236"] * n_tracks,
        },
        schema={"track_id": pl.String, "assay": pl.String, "ontology_curie": pl.String},
    )
    return RefPrediction("chr1", 0, end, resolution, tracks, values)


# --- the brief's tests -----------------------------------------------------------------


def test_ism_summary_on_known_array():
    ism = np.zeros((21, 4), dtype=np.float32); ism[10, 3] = -2.0; ism[9, 1] = 1.2; ism[11, 0] = 1.0; ism[3, 2] = 0.4
    s = ism_summary(ism, ref_seq="A" * 21, var_offset=10)
    assert (s["max_abs"], s["max_pos"], s["max_base"], s["variant_rank"]) == (2.0, 0, "T", 1)
    assert s["footprint"] == (-1, 1) and s["top5"][0] == (0, "T", -2.0)
    weak = np.zeros((21, 4), dtype=np.float32); weak[2, 1] = 3.0; weak[10, 1] = 0.5
    assert ism_summary(weak, "A" * 21, 10)["footprint"] is None and ism_summary(weak, "A" * 21, 10)["variant_rank"] == 2


def test_ref_concordance_cases():
    ccre = ccre_frame(n=40, width=300, gap=2000); obs = {i: i / 39 for i in range(40)}
    same = ref_concordance(pred_from(ccre, lambda i: float(i)), ccre, obs, variant_ccre_idx=20)
    assert same["computed"] and same["spearman"] == pytest.approx(1.0) and same["rank_diff"] == 0 and same["discordant"] is False
    rev = ref_concordance(pred_from(ccre, lambda i: float(-i)), ccre, obs, variant_ccre_idx=20)
    assert rev["spearman"] == pytest.approx(-1.0) and rev["discordant"] is True
    swap = ref_concordance(pred_from(ccre, lambda i: 100.0 if i == 0 else float(i)), ccre, obs, variant_ccre_idx=0)
    assert swap["spearman"] >= 0.5 and swap["rank_diff"] == 39 and swap["discordant"] is True     # the rank difference is above half
    none = ref_concordance(pred_from(ccre, lambda i: float(i), n_tracks=0), ccre, obs, 20)
    assert none == {**none, "computed": False, "reason": "no_matching_track"}
    few = ref_concordance(pred_from(ccre.head(5), lambda i: float(i)), ccre.head(5), obs, 2)
    assert few["reason"] == "too_few_ccre"


def test_stage_takes_top_k_and_survives_failures(fake_cfg, with_fake, monkeypatch):
    live = FakeLiveBackend(fail_ism={"__first__"})                     # the ISM of the first target raises
    monkeypatch.setattr(lookup, "make_live", lambda cfg: live)
    rd = run_pipeline(with_patch(fake_cfg, sequence={"live_top_k": 3}))
    t = pl.read_parquet(rd / "m2_live.parquet")
    cards = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet")).sort("pip", descending=True)
    assert t["variant_id"].to_list() == cards["variant_id"].head(3).to_list()
    assert t["tier2_status"].to_list() == ["failed", "ok", "ok"] and t.columns[: len(M2_LIVE)] == list(M2_LIVE)
    assert json.loads((rd / "stages" / "m2_live.json").read_text())["status"] == "ok"


def test_none_backend_writes_empty_table(offline_cfg):
    rd = run_pipeline(offline_cfg)
    t = pl.read_parquet(rd / "m2_live.parquet")
    assert t.height == 0 and t.columns == list(M2_LIVE)


@pytest.mark.live
def test_live_one_variant():
    be = LiveBackend.from_env(); v = LIVE_SNVS[0]
    check_backend_contract(be, [v])
    tt = be.track_table().frame.filter(pl.col("output_type") == "accessibility").row(0, named=True)
    assert be.ism(v, tt["scorer"], tt["track_index"]).shape == (21, 4)


# --- ism_summary -------------------------------------------------------------------------


def _ism(cells: dict[tuple[int, int], float], rows: int = 21) -> np.ndarray:
    out = np.zeros((rows, 4), dtype=np.float32)
    for (row, base), value in cells.items():
        out[row, base] = value
    return out


def test_ism_summary_ignores_missing_cells_and_needs_one_value():  # B4
    ism = _ism({(10, 1): 1.0, (4, 2): -3.0})
    ism[4, 0] = np.nan
    ism[15, :] = np.nan
    s = ism_summary(ism, "A" * 21, 10)
    assert (s["max_abs"], s["max_pos"], s["max_base"]) == (3.0, -6, "G")
    assert all(math.isfinite(v) for _, _, v in s["top5"]) and len(s["top5"]) == 2
    with pytest.raises(ValueError):
        ism_summary(np.full((21, 4), np.nan, dtype=np.float32), "A" * 21, 10)


def test_variant_rank_counts_only_strictly_larger_positions():  # B5
    ism = _ism({(10, 1): 1.0, (3, 2): 2.0, (5, 0): -2.0, (6, 1): 1.0, (7, 3): 1.0})
    # Positions with more than 1.0: rows 3 and 5. Rows 6 and 7 tie with the variant.
    assert ism_summary(ism, "A" * 21, 10)["variant_rank"] == 3
    top = _ism({(10, 1): 2.0, (3, 2): 2.0})
    assert ism_summary(top, "A" * 21, 10)["variant_rank"] == 1
    # A variant position without a change is below every position that has one.
    flat = _ism({(3, 2): 0.5})
    assert ism_summary(flat, "A" * 21, 10)["variant_rank"] == 2


def test_footprint_is_inclusive_contiguous_and_relative_to_the_variant():  # B6
    ism = _ism({(10, 1): 2.0, (11, 1): 1.0, (12, 2): 0.9, (8, 0): 1.0, (7, 0): 1.5, (15, 3): 2.0})
    # At least half of 2.0 is 1.0: rows 7, 8, 10, 11 and 15; the variant's run is 10 to 11 only,
    # because row 9 is below.
    s = ism_summary(ism, "A" * 21, 10)
    assert s["footprint"] == (0, 1)
    ism[9, 1] = 1.0  # now 7 to 11 is one run
    assert ism_summary(ism, "A" * 21, 10)["footprint"] == (-3, 1)
    # Exactly half is enough, a little less is not.
    edge = _ism({(10, 1): 1.0, (11, 1): 2.0})
    assert ism_summary(edge, "A" * 21, 10)["footprint"] == (0, 1)
    below = _ism({(10, 1): 0.99, (11, 1): 2.0})
    assert ism_summary(below, "A" * 21, 10)["footprint"] is None


def test_top5_order_and_length():  # B7
    ism = _ism({(5, 2): 1.0, (5, 0): -1.0, (4, 3): 1.0, (9, 1): 3.0, (2, 0): 0.5, (1, 1): 0.25, (12, 2): 0.1})
    top = ism_summary(ism, "A" * 21, 10)["top5"]
    assert top == [(-1, "C", 3.0), (-6, "T", 1.0), (-5, "A", -1.0), (-5, "G", 1.0), (-8, "A", 0.5)]
    few = ism_summary(_ism({(10, 1): 1.0, (2, 0): -0.5}), "A" * 21, 10)["top5"]
    assert few == [(0, "C", 1.0), (-8, "A", -0.5)]


def test_ism_summary_of_an_array_without_change_and_bad_shapes():
    s = ism_summary(np.zeros((21, 4), dtype=np.float32), "A" * 21, 10)
    assert (s["max_abs"], s["max_pos"], s["max_base"], s["footprint"], s["top5"]) == (0.0, None, None, None, [])
    assert s["variant_rank"] == 1
    with pytest.raises(ValueError):
        ism_summary(np.zeros((21, 4), dtype=np.float32), "A" * 20, 10)
    with pytest.raises(ValueError):
        ism_summary(np.zeros((21, 4), dtype=np.float32), "A" * 21, 21)


# --- pick_ism_track ----------------------------------------------------------------------


def _tracks(*rows: tuple[str, str, float | None, bool]) -> pl.DataFrame:
    return pl.DataFrame(
        rows,
        schema={"scorer": pl.String, "track_id": pl.String, "quantile_score": pl.Float64, "in_context": pl.Boolean},
        orient="row",
    )


def test_pick_ism_track_takes_the_largest_absolute_quantile_in_context():
    t = _tracks(("ATAC", "a", 0.5, True), ("DNASE", "b", -0.8, True), ("CAGE", "c", 0.99, False), ("ATAC", "d", None, True))
    assert pick_ism_track(t) == ("DNASE", "b")


def test_pick_ism_track_falls_back_to_all_rows_and_breaks_ties_by_name():  # B16
    t = _tracks(("ATAC", "a", 0.5, False), ("DNASE", "b", -0.9, False), ("CAGE", "c", 0.9, False))
    assert pick_ism_track(t) == ("CAGE", "c")  # equal 0.9: the smaller scorer
    assert pick_ism_track(_tracks(("ATAC", "a", None, True))) is None
    assert pick_ism_track(_tracks()) is None


# --- motif_compare -----------------------------------------------------------------------


def _motif_rows(*rows: tuple[str, int]) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "variant_id": ["chr1:100:A:G"] * len(rows),
            "motif_id": [m for m, _ in rows],
            "tf_names": [[m.lower()] for m, _ in rows],
            "change": ["gain"] * len(rows),
            "score_ref": [1.0] * len(rows),
            "score_alt": [5.0] * len(rows),
            "strand": ["+"] * len(rows),
            "offset": [o for _, o in rows],
            "source": ["local_scan"] * len(rows),
        },
        schema={
            "variant_id": pl.String, "motif_id": pl.String, "tf_names": pl.List(pl.String), "change": pl.String,
            "score_ref": pl.Float64, "score_alt": pl.Float64, "strand": pl.String, "offset": pl.Int64, "source": pl.String,
        },
    )


def test_motif_compare_marks_windows_that_touch_the_footprint():
    rows = _motif_rows(("M1", -9), ("M2", -6), ("M3", 0), ("M4", 3), ("M5", 2))
    lengths = {"M1": 4, "M2": 5, "M3": 1, "M4": 5, "M5": 3}
    out = motif_compare(rows, (-1, 1), lengths)
    # M1 covers -9..-6, M2 -6..-2, M3 0..0, M4 3..7, M5 2..4: only M3 overlaps -1..1.
    assert [(r["motif_id"], r["in_footprint"]) for r in out] == [
        ("M1", False), ("M2", False), ("M3", True), ("M4", False), ("M5", False)
    ]
    assert out[2]["tf_names"] == ["m3"] and out[2]["offset"] == 0 and out[2]["length"] == 1
    # The ends of the footprint count.
    assert motif_compare(_motif_rows(("M2", -6)), (-2, 5), lengths)[0]["in_footprint"] is True
    assert motif_compare(_motif_rows(("M4", 3)), (-5, 2), lengths)[0]["in_footprint"] is False
    # Without a footprint no window overlaps; without rows the list is empty.
    assert motif_compare(rows, None, lengths)[0]["in_footprint"] is False
    assert motif_compare(rows.head(0), (-1, 1), lengths) == []


# --- ref_concordance ---------------------------------------------------------------------


def test_ref_concordance_counts_only_ccres_inside_the_interval_with_an_observed_value():  # B8
    ccre = ccre_frame(n=30, width=300, gap=2000)
    obs = {i: i / 29 for i in range(30) if i != 7}
    pred = pred_from(ccre, lambda i: float(i))
    out = ref_concordance(pred, ccre, obs, 3)
    assert out["n_ccre"] == 29  # 7 has no observed value
    cut = RefPrediction("chr1", 12_600, pred.end, pred.resolution, pred.tracks, pred.values[126:])
    out = ref_concordance(cut, ccre, obs, 20)
    # cCRE 5 starts at 12500, before the interval, so 0 to 5 are out; 7 has no value.
    assert out["n_ccre"] == 30 - 6 - 1
    # Another chromosome does not count.
    other = ccre.with_columns(chrom=pl.when(pl.col("ccre_idx") < 10).then(pl.lit("chr2")).otherwise(pl.col("chrom")))
    assert ref_concordance(pred, other, obs, 20)["n_ccre"] == 20  # 10 to 29


def test_ref_concordance_element_mean_is_over_bins_and_tracks():  # B8
    ccre = ccre_frame(n=12, width=300, gap=2000)
    obs = {i: float(i) for i in range(12)}
    # Two tracks that disagree: their mean falls with the index, the first track alone rises.
    pred = pred_from(ccre, lambda i: 0.0, n_tracks=2)
    for idx, start, stop in ccre.select("ccre_idx", "start", "end").iter_rows():
        bins = slice(start // _RES, stop // _RES)
        pred.values[bins, 0] = 1.0 * idx
        pred.values[bins, 1] = 2.0 * (11 - idx)
    assert ref_concordance(pred, ccre, obs, 4)["spearman"] == pytest.approx(-1.0)
    # One of the three bins of cCRE 0 is 32 and the others 0: the element mean is 10.67, which
    # ranks between cCRE 10 and cCRE 11 (the maximum, 32, would rank above all).
    spike = pred_from(ccre, lambda i: float(i))
    spike.values[ccre.row(0, named=True)["start"] // _RES, 0] = 32.0
    spike.values[ccre.row(0, named=True)["start"] // _RES + 1 :][:2, 0] = 0.0
    out = ref_concordance(spike, ccre, obs, 0)
    assert out["rank_diff"] == 10  # predicted rank 11 of 12, observed rank 1


def test_ref_concordance_resolution_and_bin_alignment():
    ccre = ccre_frame(n=12, width=300, gap=2000, first=1001)  # starts are not bin borders
    obs = {i: float(i) for i in range(12)}
    for resolution in (1, 128):
        pred = pred_from(ccre, lambda i: float(i), resolution=resolution)
        assert ref_concordance(pred, ccre, obs, 4)["spearman"] == pytest.approx(1.0)


def test_ref_concordance_undefined_and_variant_outside():  # B8
    ccre = ccre_frame(n=12, width=300, gap=2000)
    obs = {i: float(i) for i in range(12)}
    flat = ref_concordance(pred_from(ccre, lambda i: 1.0), ccre, obs, 3)
    assert flat["computed"] is False and flat["reason"] == "undefined_correlation" and flat["n_ccre"] == 12
    assert flat["spearman"] is None and flat["discordant"] is None
    constant_obs = ref_concordance(pred_from(ccre, lambda i: float(i)), ccre, dict.fromkeys(range(12), 0.5), 3)
    assert constant_obs["reason"] == "undefined_correlation"
    out = ref_concordance(pred_from(ccre, lambda i: float(i)), ccre, obs, None)
    assert out["computed"] and out["rank_diff"] is None and out["discordant"] is False and out["reason"] is None
    # A variant cCRE that is not among those compared also has no rank difference.
    gone = ref_concordance(pred_from(ccre, lambda i: float(i)), ccre, {i: v for i, v in obs.items() if i != 3}, 3)
    assert gone["rank_diff"] is None and gone["n_ccre"] == 11


def test_ref_concordance_ranks_are_averages_and_discordance_has_two_rules():  # B8
    ccre = ccre_frame(n=10, width=300, gap=2000)
    obs = {i: float(i) for i in range(10)}
    # Three cCREs share the value 0: their ranks are all 2 (mean of 1, 2 and 3); cCRE 0 is observed first.
    tied = ref_concordance(pred_from(ccre, lambda i: 0.0 if i < 3 else float(i)), ccre, obs, 0)
    assert tied["rank_diff"] == pytest.approx(1.0) and tied["discordant"] is False
    # A rank difference of exactly half of the cCREs is not discordant, one above half is.
    at_half = ref_concordance(pred_from(ccre, lambda i: {0: 5.5, 5: 0.5}.get(i, float(i))), ccre, obs, 0)
    assert at_half["rank_diff"] == 5 and at_half["spearman"] >= 0.5 and at_half["discordant"] is False
    above = ref_concordance(pred_from(ccre, lambda i: {0: 6.5, 6: 0.5}.get(i, float(i))), ccre, obs, 0)
    assert above["rank_diff"] == 6 and above["spearman"] >= 0.5 and above["discordant"] is True
    # A correlation below 0.5 is discordant whatever the rank of the variant's cCRE.
    worse = ref_concordance(pred_from(ccre, lambda i: float(-i)), ccre, obs, 4)
    assert worse["rank_diff"] == 1 and worse["discordant"] is True


# --- FakeLiveBackend ---------------------------------------------------------------------


def test_fake_live_backend_is_a_backend_with_ism_and_prediction():  # B15
    a, b = FakeLiveBackend(seed=4), FakeLiveBackend(seed=4)
    check_backend_contract(a, ["chr1:5000:A:G", "chr2:7000:C:T"])
    assert a.name == "live" and a.has_avi is False and a.model_version != FakeBackend(seed=4).model_version
    x = a.ism("chr1:5000:A:G", "ATAC", 1)
    assert x.shape == (21, 4) and x.dtype == np.float32 and np.isfinite(x).all()
    assert np.array_equal(x, b.ism("chr1:5000:A:G", "ATAC", 1))
    assert x[10, 0] == 0.0  # the reference base at the variant
    assert not np.array_equal(x, a.ism("chr1:5000:A:G", "ATAC", 2))
    assert not np.array_equal(x, FakeLiveBackend(seed=5).ism("chr1:5000:A:G", "ATAC", 1))
    assert a.ism("chr1:5000:A:G", "ATAC", 1, flank=3).shape == (7, 4)
    with pytest.raises(ValueError):
        a.ism("chr1:5000:A:G", "NOPE", 0)
    with pytest.raises(ValueError):
        a.ism("chr1:5000:A:G", "ATAC", 99)
    with pytest.raises(ValueError):
        a.ism("chr1:5:A:G", "ATAC", 0)
    p = a.predict_reference("chr1", 5000, ["CL:0000236"])
    assert p.end - p.start == 1_048_576 and p.start == 5000 - 1 - 524_288
    assert p.values.shape == ((p.end - p.start) // p.resolution, len(p.tracks))
    assert p.tracks.columns == ["track_id", "assay", "ontology_curie"] and set(p.tracks["ontology_curie"]) == {"CL:0000236"}
    assert np.array_equal(p.values, b.predict_reference("chr1", 5000, ["CL:0000236"]).values)
    assert a.predict_reference("chr1", 5000, ["NOT:A:TERM"]).values.shape[1] == 0
    table = a.track_table().frame
    accessible = table.filter((pl.col("output_type") == "accessibility") & (pl.col("ontology_curie") == "CL:0000236"))
    assert p.tracks["track_id"].to_list() == accessible["track_id"].to_list()


def test_fake_live_backend_failure_switches():  # B15
    live = FakeLiveBackend(fail_ism={FIRST, "chr1:9:A:G"}, fail_ref={FIRST, "chr1:3000"})
    with pytest.raises(LiveError):
        live.ism("chr1:5000:A:G", "ATAC", 0)
    assert live.ism("chr1:5000:A:G", "ATAC", 0).shape == (21, 4)  # only the first one
    with pytest.raises(LiveError):
        live.predict_reference("chr1", 5000, ["CL:0000236"])
    with pytest.raises(LiveError):
        live.predict_reference("chr1", 3000, ["CL:0000236"])
    live.predict_reference("chr1", 4000, ["CL:0000236"])
    assert live.ism_calls == ["chr1:5000:A:G"] * 2 and len(live.ref_calls) == 3
    refused = FakeLiveBackend(refuse_key=True)
    for call in (
        lambda: refused.ism("chr1:5000:A:G", "ATAC", 0),
        lambda: refused.predict_reference("chr1", 5000, []),
        lambda: list(refused.score_variants(["chr1:5000:A:G"])),
    ):
        with pytest.raises(BackendAuthError):
            call()


# --- the stage ---------------------------------------------------------------------------


def _patch_live(monkeypatch: pytest.MonkeyPatch, live: object) -> None:
    monkeypatch.setattr(lookup, "make_live", lambda cfg: live)  # pyright: ignore[reportUnknownLambdaType]


def _run(cfg: Config, monkeypatch: pytest.MonkeyPatch, live: object, top_k: int = 3, **sequence: object) -> Path:
    _patch_live(monkeypatch, live)
    return run_pipeline(with_patch(cfg, sequence={"live_top_k": top_k, **sequence}))


def _table(rd: Path) -> pl.DataFrame:
    return pl.read_parquet(rd / "m2_live.parquet")


def _record(rd: Path) -> dict[str, Any]:
    return json.loads((rd / "stages" / "m2_live.json").read_text(encoding="utf-8"))


def _cards(rd: Path) -> pl.DataFrame:
    return select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet")).sort(
        ["pip", "variant_id"], descending=[True, False]
    )


def test_stage_is_registered_after_m2_motifs_and_follows_the_stage_contract():  # B14
    assert STAGES.index("m2_live") == STAGES.index("m2_motifs") + 1
    assert list(STAGE_FUNCS).index("m2_live") == list(STAGE_FUNCS).index("m2_motifs") + 1
    assert STAGE == "m2_live" and STAGE_SECTIONS["m2_live"] and STAGE_INPUTS["m2_live"] is tier2_inputs


def test_stage_inputs_list_what_it_reads_and_the_identity_files(fake_cfg, with_fake):  # B14
    rd = run_pipeline(fake_cfg, stages=_BEFORE)
    ctx = RunContext(fake_cfg, rd, logging.getLogger("test"))
    files = tier2_inputs(ctx)
    names = {"m5_posterior", "m2_tracks", "m2_backend", "m2_motifs", "m0_variants", "m3_context", "m3_groups", "genome"}
    assert names <= set(files)
    assert {p.name for p in files.values() if p.parent == fake_cfg.reference.bundle} >= {"bundle_manifest.json"}
    assert all(path.is_file() for path in files.values())
    record = _record(run_pipeline(fake_cfg, stages=[*_BEFORE, "m2_live"]))
    assert set(record["input_hashes"]) == set(files) and record["stage"] == "m2_live"


def test_stage_order_is_pip_descending_and_ties_by_variant_id(fake_cfg, with_fake, monkeypatch):  # B1
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend(), top_k=1000)
    t = _table(rd)
    assert t["variant_id"].to_list() == _cards(rd)["variant_id"].to_list() and t.height > 3
    few = _run(fake_cfg, monkeypatch, FakeLiveBackend(), top_k=2)
    assert _table(few)["variant_id"].to_list() == _cards(few)["variant_id"].head(2).to_list()
    assert _record(few)["counts"]["targets"] == 2


def test_stage_fills_the_columns_of_a_good_target(fake_cfg, with_fake, monkeypatch):  # B3, B13
    live = FakeLiveBackend()
    rd = _run(fake_cfg, monkeypatch, live)
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["ok"] * 3 and t["tier2_reason"].null_count() == 3
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    for row in t.iter_rows(named=True):
        mine = tracks.filter(pl.col("variant_id") == row["variant_id"])
        best = pick_ism_track(mine)
        assert (row["ism_scorer"], row["ism_track_id"]) == best
        summary = json.loads(row["ism_summary"])
        assert set(summary) == {"max_abs", "max_pos", "max_base", "variant_rank", "footprint", "top5"}
        assert len(summary["top5"]) <= 5 and summary["max_abs"] > 0
        assert isinstance(json.loads(row["motif_compare"]), list)
        assert row["ag_ref_n_ccre"] is not None and row["ag_ref_n_ccre"] >= 10
        assert row["ag_ref_concordance"] is not None and -1 <= row["ag_ref_concordance"] <= 1
        assert row["ag_ref_discordant"] is not None
        assert row["tier2_reason"] is None
    assert len(live.ism_calls) == 3 and len(live.ref_calls) == 3
    dtypes = dict(zip(t.columns, t.dtypes, strict=True))
    assert dtypes["ag_ref_n_ccre"] == pl.Int64 and dtypes["ag_ref_discordant"] == pl.Boolean
    assert dtypes["ag_ref_concordance"] == pl.Float64 and dtypes["ag_ref_rank_diff"] == pl.Float64


def test_stage_motif_compare_holds_the_motif_rows_of_the_variant(fake_cfg, with_fake, monkeypatch):  # B3
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend(), top_k=1000)
    motifs = pl.read_parquet(rd / "m2_motifs.parquet")
    for row in _table(rd).iter_rows(named=True):
        listed = json.loads(row["motif_compare"])
        mine = motifs.filter(pl.col("variant_id") == row["variant_id"])
        assert [m["motif_id"] for m in listed] == mine["motif_id"].to_list()
        assert all(isinstance(m["in_footprint"], bool) for m in listed)


def test_stage_json_columns_are_sorted_json_without_nan_and_runs_are_identical(fake_cfg, with_fake, monkeypatch):  # B13
    first = _table(_run(fake_cfg, monkeypatch, FakeLiveBackend(seed=2)))
    second = _table(_run(fake_cfg, monkeypatch, FakeLiveBackend(seed=2)))
    assert first.equals(second)
    for text in first["ism_summary"].to_list() + first["motif_compare"].to_list():
        value = json.loads(text, parse_constant=lambda c: pytest.fail(f"{c} in the JSON"))
        assert json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) == text
    assert first["ism_summary"].to_list() != _table(_run(fake_cfg, monkeypatch, FakeLiveBackend(seed=3)))["ism_summary"].to_list()


def test_stage_without_a_live_backend_skips_every_target(fake_cfg, with_fake, monkeypatch):  # B2
    rd = _run(fake_cfg, monkeypatch, None)
    t = _table(rd)
    assert t.height == 3 and t["tier2_status"].to_list() == ["skipped"] * 3
    assert t["tier2_reason"].to_list() == ["no_live_backend"] * 3
    assert t.columns == list(M2_LIVE) and t["ism_summary"].null_count() == 3
    record = _record(rd)
    assert record["status"] == "ok" and record["warnings"] == [_NO_LIVE]
    log = (rd / "logs" / "run.log").read_text(encoding="utf-8")
    assert next(x for x in log.splitlines() if " WARNING " in x and "tier 2" in x).endswith(_NO_LIVE)


def test_stage_with_backend_none_does_not_ask_for_a_live_backend(offline_cfg, monkeypatch):  # B2
    def refuse(cfg: Config) -> None:
        raise AssertionError("make_live was called")

    monkeypatch.setattr(lookup, "make_live", refuse)
    rd = run_pipeline(offline_cfg)
    assert _table(rd).height == 0 and _record(rd)["status"] == "ok" and _record(rd)["warnings"] == []


def test_stage_without_card_variants_writes_an_empty_table(offline_cfg_null, with_fake, monkeypatch):
    live = FakeLiveBackend()
    rd = _run(with_patch(offline_cfg_null, sequence={"backend": "atlas"}), monkeypatch, live)
    t = _table(rd)
    assert t.height == 0 and t.columns == list(M2_LIVE) and _record(rd)["status"] == "ok"
    assert live.ism_calls == [] and live.ref_calls == []


def _rerun(cfg: Config, rd: Path, monkeypatch: pytest.MonkeyPatch, live: object) -> Path:
    """Run ``m2_live`` again on the earlier stages' files of ``rd``."""
    _patch_live(monkeypatch, live)
    return run_pipeline(cfg, stages=["m2_live"], resume=True)


def test_target_without_a_stored_track_is_skipped(fake_cfg, with_fake, monkeypatch):  # B3
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend())
    first = _table(rd)["variant_id"][0]
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    tracks.filter(pl.col("variant_id") != first).write_parquet(rd / "m2_tracks.parquet")
    live = FakeLiveBackend()
    again = _rerun(cfg, rd, monkeypatch, live)
    t = _table(again)
    assert t["tier2_status"].to_list() == ["skipped", "ok", "ok"] and t["tier2_reason"][0] == "no_track"
    assert first not in live.ism_calls and t["ism_scorer"][0] is None and t["ag_ref_concordance"][0] is None


def test_target_whose_track_the_live_backend_lacks_is_skipped(fake_cfg, with_fake, monkeypatch):  # B3
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend())
    second = _table(rd)["variant_id"][1]
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    tracks.with_columns(
        track_id=pl.when(pl.col("variant_id") == second).then(pl.lit("ATAC:99")).otherwise(pl.col("track_id")),
        scorer=pl.when(pl.col("variant_id") == second).then(pl.lit("ATAC")).otherwise(pl.col("scorer")),
    ).write_parquet(rd / "m2_tracks.parquet")
    live = FakeLiveBackend()
    t = _table(_rerun(cfg, rd, monkeypatch, live))
    assert t["tier2_status"].to_list() == ["ok", "skipped", "ok"]
    assert t["tier2_reason"][1] == "track_not_in_live_backend" and second not in live.ism_calls


def test_reference_concordance_that_cannot_be_computed_leaves_the_target_ok(fake_cfg, with_fake, monkeypatch):  # B3
    live = FakeLiveBackend(groups=("t_cell", "hepatocyte"))  # no accessibility track of the run's group
    rd = _run(fake_cfg, monkeypatch, live)
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["ok"] * 3
    assert t["tier2_reason"].to_list() == ["no_matching_track"] * 3
    assert t["ag_ref_concordance"].null_count() == 3 and t["ag_ref_discordant"].null_count() == 3
    assert t["ism_summary"].null_count() == 0
    assert _record(rd)["status"] == "ok"


def test_a_mutagenesis_without_a_value_fails_the_target(fake_cfg, with_fake, monkeypatch):  # B4
    class Empty(FakeLiveBackend):
        def ism(self, variant_id: str, scorer: str, track_index: int, flank: int = 10):
            return np.full((2 * flank + 1, 4), np.nan, dtype=np.float32)

    rd = _run(fake_cfg, monkeypatch, Empty())
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["failed"] * 3 and t["tier2_reason"].to_list() == ["ism_no_value"] * 3
    assert t["ism_summary"].null_count() == 3 and _record(rd)["status"] == "ok"


def test_an_exception_fails_one_target_with_its_class_name_only(fake_cfg, with_fake, monkeypatch):  # B10
    class Broken(FakeLiveBackend):
        def predict_reference(self, chrom, center, ontology_curies, width=1_048_576):
            if len(self.ref_calls) == 1:
                self.ref_calls.append((chrom, center))
                raise ValueError("https://example.invalid/secret-request-detail")
            return super().predict_reference(chrom, center, ontology_curies, width)

    rd = _run(fake_cfg, monkeypatch, Broken())
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["ok", "failed", "ok"] and t["tier2_reason"][1] == "ValueError"
    failed = t.row(1, named=True)
    assert failed["ism_summary"] is None and failed["motif_compare"] is None and failed["ag_ref_concordance"] is None
    record = _record(rd)
    assert record["status"] == "ok" and record["counts"]["failed"] == 1
    assert len(record["warnings"]) == 1 and "1" in record["warnings"][0]
    for path in (rd / "stages" / "m2_live.json", rd / "logs" / "run.log", rd / "m2_live.parquet"):
        assert b"secret-request-detail" not in path.read_bytes()


def test_a_failed_reference_prediction_fails_the_target(fake_cfg, with_fake, monkeypatch):  # B10, B15
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend(fail_ref={FIRST}))
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["failed", "ok", "ok"] and t["tier2_reason"][0] == "LiveError"


def test_a_refused_key_fails_the_rest_without_more_requests(fake_cfg, with_fake, monkeypatch):  # B10
    live = FakeLiveBackend(refuse_key=True)
    rd = _run(fake_cfg, monkeypatch, live)
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["failed"] * 3 and t["tier2_reason"].to_list() == ["BackendAuthError"] * 3
    assert len(live.ism_calls) == 1 and live.ref_calls == []
    record = _record(rd)
    assert record["status"] == "ok" and len(record["warnings"]) == 1 and "3" in record["warnings"][0]


def test_a_refusal_after_some_targets_keeps_the_earlier_results(fake_cfg, with_fake, monkeypatch):  # B10
    class Late(FakeLiveBackend):
        def ism(self, variant_id: str, scorer: str, track_index: int, flank: int = 10):
            if len(self.ism_calls) == 1:
                self.ism_calls.append(variant_id)
                raise BackendAuthError("refused")
            return super().ism(variant_id, scorer, track_index, flank)

    live = Late()
    t = _table(_run(fake_cfg, monkeypatch, live))
    assert t["tier2_status"].to_list() == ["ok", "failed", "failed"]
    assert t["tier2_reason"].to_list() == [None, "BackendAuthError", "BackendAuthError"]
    assert len(live.ism_calls) == 2


def test_only_the_accessibility_terms_of_the_group_are_asked_and_one_prediction_is_held(fake_cfg, with_fake, monkeypatch):  # B9
    class Watching(FakeLiveBackend):
        def __init__(self) -> None:
            super().__init__()
            self.asked: list[tuple[str, ...]] = []
            self.previous: weakref.ref[RefPrediction] | None = None
            self.previous_alive: list[bool] = []

        def predict_reference(self, chrom, center, ontology_curies, width=1_048_576):
            gc.collect()
            if self.previous is not None:
                self.previous_alive.append(self.previous() is not None)
            self.asked.append(tuple(ontology_curies))
            prediction = super().predict_reference(chrom, center, ontology_curies, width)
            self.previous = weakref.ref(prediction)
            return prediction

    live = Watching()
    _run(fake_cfg, monkeypatch, live)
    # The group is b_cell, whose only term is CL:0000236; the table also has t_cell and hepatocyte.
    assert live.asked == [("CL:0000236",)] * 3
    assert live.previous_alive == [False, False]


def test_the_stage_logs_one_line_per_target(fake_cfg, with_fake, monkeypatch):  # B11
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend(fail_ism={FIRST}))
    ids = _table(rd)["variant_id"].to_list()
    lines = [x for x in (rd / "logs" / "run.log").read_text(encoding="utf-8").splitlines() if "m2_live" in x and "/3" in x]
    assert len(lines) == 3
    for i, (line, variant_id, status) in enumerate(zip(lines, ids, ["failed", "ok", "ok"], strict=True), start=1):
        assert f"{i}/3" in line and variant_id in line and status in line


def test_tier_2_has_no_cache(fake_cfg, with_fake, monkeypatch):  # B12
    first, second = FakeLiveBackend(), FakeLiveBackend()
    _run(fake_cfg, monkeypatch, first)
    before = sorted(p.name for p in fake_cfg.runtime.cache_dir.iterdir())
    _run(fake_cfg, monkeypatch, second)
    assert sorted(p.name for p in fake_cfg.runtime.cache_dir.iterdir()) == before
    assert before == ["lookups.sqlite"]
    assert len(first.ism_calls) == len(second.ism_calls) == 3  # asked again, whatever the earlier run did


def test_resume_skips_an_up_to_date_stage_and_reruns_when_an_input_changes(fake_cfg, with_fake, monkeypatch):  # B14
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend())
    live = FakeLiveBackend()
    _rerun(cfg, rd, monkeypatch, live)
    assert live.ism_calls == []
    tracks = pl.read_parquet(rd / "m2_tracks.parquet")
    victim = _table(rd)["variant_id"][0]
    tracks.filter(pl.col("variant_id") != victim).write_parquet(rd / "m2_tracks.parquet")
    _rerun(cfg, rd, monkeypatch, live)
    assert len(live.ism_calls) == 2 and _table(rd)["tier2_status"][0] == "skipped"


def test_the_config_sections_of_the_stage_include_the_number_of_targets():  # B14
    from epispectra.m2.tier2 import SECTIONS

    assert {"sequence", "cards", "reference"} <= set(SECTIONS)


def test_no_network_client_is_made(fake_cfg, with_fake, monkeypatch):  # B17
    import socket

    def refuse(*args: object, **kwargs: object) -> None:
        raise AssertionError("a network connection was opened")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    _run(fake_cfg, monkeypatch, FakeLiveBackend())


def test_stage_against_the_real_client_on_a_made_up_service(fake_cfg, key_and_service):  # B3, B9
    """The whole path through ``LiveBackend`` and the client, with a service that is made up."""
    service, _ = key_and_service
    cfg = with_patch(
        fake_cfg,
        sequence={"backend": "live", "live_top_k": 3},
        prior={"ag_source": "context_max"},
    )
    rd = run_pipeline(cfg)
    t = _table(rd)
    assert t["tier2_status"].to_list() == ["ok"] * 3, t.select("tier2_status", "tier2_reason").rows()
    assert len(service.calls("ScoreIsmVariant")) >= 3 and len(service.calls("PredictInterval")) == 3
    assert all(json.loads(x)["max_abs"] >= 0 for x in t["ism_summary"])


# --- the stale hook (B19, B20) -------------------------------------------------------------


def _resume(cfg: Config, monkeypatch: pytest.MonkeyPatch, live: object) -> tuple[Path, list[str]]:
    from epispectra.pipeline import _stage_tables  # pyright: ignore[reportPrivateUsage]

    calls: list[str] = []
    for name, func in list(STAGE_FUNCS.items()):
        def counted(ctx: RunContext, name: str = name, func: Callable[..., Any] = func):
            calls.append(name)
            return func(ctx)

        monkeypatch.setitem(STAGE_FUNCS, name, counted)
    assert _stage_tables()
    _patch_live(monkeypatch, live)
    return run_pipeline(cfg, resume=True), calls


def _log(rd: Path) -> str:
    return (rd / "logs" / "run.log").read_text(encoding="utf-8")


def test_a_run_without_a_live_backend_is_redone_when_one_is_there_on_resume(fake_cfg, with_fake, monkeypatch):
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, None)
    assert _table(rd)["tier2_status"].to_list() == ["skipped"] * 3
    live = FakeLiveBackend()
    again, calls = _resume(cfg, monkeypatch, live)
    assert again == rd and calls == ["m2_live", "m6"]  # only the stage that depends on the backend, and the cards
    assert _table(rd)["tier2_status"].to_list() == ["ok"] * 3 and _record(rd)["warnings"] == []
    assert "m2_live: run again, a live backend is available now" in _log(rd)
    assert len(live.ism_calls) == 3


def test_a_resumed_run_without_a_backend_keeps_a_result_made_with_one(fake_cfg, with_fake, monkeypatch):
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend())
    before = _table(rd)
    _, calls = _resume(cfg, monkeypatch, None)
    assert calls == [] and _table(rd).equals(before)


def test_a_resumed_run_with_nothing_changed_skips_the_stage(fake_cfg, with_fake, monkeypatch):
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, FakeLiveBackend())
    live = FakeLiveBackend()
    _, calls = _resume(cfg, monkeypatch, live)
    assert calls == [] and live.ism_calls == [] and "m2_live: skipped, up to date" in _log(rd)
    assert "run again" not in _log(rd)


def test_a_backend_that_is_still_missing_keeps_the_skipped_stage(fake_cfg, with_fake, monkeypatch):
    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    _run(fake_cfg, monkeypatch, None)
    _, calls = _resume(cfg, monkeypatch, None)
    assert calls == []


def test_the_hook_sends_no_request_and_survives_a_missing_or_unreadable_table(fake_cfg, with_fake, monkeypatch):
    from epispectra.m2.tier2 import stale

    cfg = with_patch(fake_cfg, sequence={"live_top_k": 3})
    rd = _run(fake_cfg, monkeypatch, None)
    ctx = RunContext(cfg, rd, logging.getLogger("test"))
    live = FakeLiveBackend()
    _patch_live(monkeypatch, live)
    assert stale(ctx) == "a live backend is available now"
    assert live.ism_calls == [] and live.ref_calls == [] and list(live.score_variants([])) == []
    (rd / "m2_live.parquet").write_bytes(b"not a parquet file")
    assert stale(ctx) is None
    (rd / "m2_live.parquet").unlink()
    assert stale(ctx) is None

    def boom(cfg: Config) -> None:
        raise RuntimeError("no")

    (rd / "m2_live.parquet").unlink(missing_ok=True)
    rd2 = _run(fake_cfg, monkeypatch, None)
    monkeypatch.setattr(lookup, "make_live", boom)
    assert stale(RunContext(cfg, rd2, logging.getLogger("test"))) is None


def test_only_m2_live_has_a_stale_hook_and_other_stages_are_unchanged():
    from epispectra.pipeline import STAGE_STALE

    assert set(STAGE_STALE) == {"m2_live"}


def test_no_target_logs_no_warning(fake_cfg, with_fake, monkeypatch):  # B20
    rd = _run(fake_cfg, monkeypatch, None, top_k=0)
    assert _table(rd).height == 0 and _record(rd)["warnings"] == []
    assert not [x for x in _log(rd).splitlines() if " WARNING " in x and "tier 2" in x]
