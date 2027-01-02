# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702
"""The content of the card JSON."""

import json
import math
import re
from pathlib import Path

import polars as pl
import pytest
from scipy.stats import norm

from epispectra.m6.cards import (
    OUTPUT_TYPES,
    RunTables,
    build_card,
    safe_name,
    trait_increasing_allele,
)
from epispectra.m6.notice import AG_MODIFICATION_NOTE, AG_OUTPUT_NOTICE, needs_notice
from epispectra.m6.render import render_card_md
from tests.m6.conftest import change, planted, set_row, top_variant, variant_with_z


@pytest.mark.parametrize("vid, expected", [
    ("chr1:1000:A:G", "chr1_1000_A_G"),
    ("chr2:500:" + "A" * 20 + ":" + "C" * 20, "chr2_500_" + "A" * 20 + "_" + "C" * 20),          # a sum of 40 stays
])
def test_safe_name_plain(vid, expected):
    assert safe_name(vid) == expected


def test_safe_name_long_alleles():                                    # Review Focus 4
    a, b = "chr2:500:" + "A" * 40 + ":C", "chr2:500:" + "A" * 39 + "T:C"
    assert re.fullmatch(r"chr2_500_40_1_[0-9a-f]{8}", safe_name(a)) and safe_name(a) != safe_name(b)
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", safe_name(v)) and len(safe_name(v)) < 80 for v in (a, b))


def test_neg_log10_p_survives_large_z(tables):
    card = build_card(variant_with_z(tables, 40.0), tables)
    assert card["stat"]["neg_log10_p"] == pytest.approx(-(math.log(2) + norm.logsf(40.0)) / math.log(10)) and card["stat"]["neg_log10_p"] > 300


def test_trait_increasing_allele():
    f = trait_increasing_allele
    assert (f("G", "A", True, 0.1), f("G", "A", True, -0.1), f("G", "A", False, 0.1), f("G", "A", None, 0.1), f("G", "A", True, 0.0)) == ("A", "G", "G", None, None)


def test_direction_follows_trait_increasing_allele(tables):
    up = build_card(planted(tables, quantile=0.996, ea_is_alt=True, beta=0.1), tables)       # ALT raises the trait, and the signal
    dn = build_card(planted(tables, quantile=0.996, ea_is_alt=True, beta=-0.1), tables)      # REF raises the trait
    assert up["molecular"]["accessibility"]["direction"] == "increase" and dn["molecular"]["accessibility"]["direction"] == "decrease"
    assert up["molecular"]["accessibility"]["quantile"] == dn["molecular"]["accessibility"]["quantile"] == pytest.approx(0.996)


def test_card_ledger_matches_posterior(tables):
    card = build_card(top_variant(tables), tables); terms = {t["name"]: t["nat"] for t in card["ledger"]["terms"]}
    assert abs(sum(v for k, v in terms.items() if k != "total") - terms["total"]) <= 1e-9
    assert math.exp(terms["total"]) == pytest.approx(card["stat"]["pip"], abs=1e-12)
    nxt = card["ledger"]["next_variant"]
    assert math.log(nxt["posterior_ratio"]) == pytest.approx(nxt["log_bf_diff"] + nxt["prior_diff"], abs=1e-9)   # the identity of spec test 4


def test_card_has_sources_and_schema(tables):
    card = build_card(top_variant(tables), tables)
    assert card["card_schema"] == 1 and card["class_note"] and card["thresholds"] == {"strong": 0.99, "impact": 0.9, "active": 0.5}
    assert {k: card[k]["source"] for k in ("stat", "ledger", "molecular", "context", "genes")} == {
        "stat": ["m0_variants.parquet", "m5_posterior.parquet", "m5_loci.parquet"], "ledger": ["m5_posterior.parquet"],
        "molecular": ["m2_variant.parquet", "m2_tracks.parquet"], "context": ["m3_context.parquet"], "genes": ["m4_links.parquet"]}


# --- rules beyond the brief ------------------------------------------------------


def _own(variant_id: str) -> pl.Expr:
    return pl.col("variant_id") == variant_id


def _motif(variant_id: str, change: str, tf: str = "JUN") -> dict[str, object]:
    return {
        "variant_id": variant_id, "motif_id": "M1", "tf_names": [tf], "change": change, "score_ref": 1.0,
        "score_alt": 9.0, "strand": "+", "offset": -2, "source": "local_scan",
    }


def _with_motifs(t: RunTables, *rows: dict[str, object]) -> None:
    change(t, motifs=pl.DataFrame(list(rows), schema=t.motifs.schema))


def test_motif_change_follows_the_trait_increasing_allele(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    _with_motifs(tables, _motif(variant_id, "gain"), _motif(variant_id, "loss") | {"motif_id": "M2"})
    seen: list[list[str | None]] = []
    for ea_is_alt, beta in ((True, 0.1), (True, -0.1), (None, 0.1)):
        planted(tables, quantile=0.5, ea_is_alt=ea_is_alt, beta=beta)
        motifs = build_card(variant_id, tables)["sequence"]["motifs"]
        assert [m["change"] for m in motifs] == ["gain", "loss"]  # ALT against REF, always
        seen.append([m["direction"] for m in motifs])
    assert seen == [["gain", "loss"], ["loss", "gain"], [None, None]]


@pytest.mark.parametrize("ea_is_alt, beta", [(None, 0.1), (True, 0.0)])
def test_unknown_allele_leaves_every_direction_null(
    tables: RunTables, ea_is_alt: bool | None, beta: float
) -> None:
    card = build_card(planted(tables, quantile=0.996, ea_is_alt=ea_is_alt, beta=beta), tables)
    assert card["stat"]["trait_increasing_allele"] is None
    tracks = [card["molecular"][name] for name in OUTPUT_TYPES]
    assert {track["direction"] for track in tracks if track} == {None}
    assert card["flags"]["list"].count("direction_ambiguous") == 1


def test_sign_of_z_stands_in_for_a_missing_beta_unless_it_is_unknown(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    ref, alt = variant_id.split(":")[2:]
    set_row(tables, "m0", _own(variant_id), ea_is_alt=True, beta=None, z=-7.0)
    assert build_card(variant_id, tables)["stat"]["trait_increasing_allele"] == ref
    set_row(tables, "m0", _own(variant_id), z=7.0)
    assert build_card(variant_id, tables)["stat"]["trait_increasing_allele"] == alt
    change(tables, m0=tables.m0.with_columns(flags=pl.lit(["direction_unknown"])))
    card = build_card(variant_id, tables)
    assert card["stat"]["trait_increasing_allele"] is card["stat"]["effect_allele"] is None
    assert "direction_ambiguous" in card["flags"]["list"]


def test_splicing_has_no_direction(tables: RunTables) -> None:
    card = build_card(planted(tables, quantile=0.5, ea_is_alt=True, beta=0.1), tables)
    assert card["molecular"]["splicing"]["quantile"] is not None
    assert card["molecular"]["splicing"]["direction"] is None
    assert card["molecular"]["histone"]["direction"] in ("increase", "decrease")


def test_uniform_rank_counts_the_whole_window(tables: RunTables, fake_run: Path) -> None:
    window = pl.read_parquet(fake_run / "m1_variants.parquet")
    for variant_id, rank in tables.posterior.select("variant_id", "rank_uniform").iter_rows():
        own = window.filter(_own(variant_id)).row(0, named=True)
        above = window.filter(
            pl.col("locus_id") == own["locus_id"],
            (pl.col("alpha_uniform") > own["alpha_uniform"])
            | ((pl.col("alpha_uniform") == own["alpha_uniform"]) & (pl.col("variant_id") < variant_id)),
        )
        assert rank == above.height + 1


def test_next_variant_of_each_rank(tables: RunTables) -> None:
    locus = tables.posterior.filter(pl.col("locus_id") == tables.loci["locus_id"][0]).sort("rank")
    ids = locus["variant_id"].to_list()
    change(tables, selected=locus.select("variant_id", "pip"))
    compared = [build_card(v, tables)["ledger"]["next_variant"]["variant_id"] for v in ids]
    assert len(ids) >= 3 and compared == [ids[1], *ids[:-1]]
    change(tables, posterior=tables.posterior.filter(_own(ids[0])))
    assert build_card(ids[0], tables)["ledger"]["next_variant"] is None


def test_a_posterior_ratio_beyond_a_float_is_null(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    locus_id = build_card(variant_id, tables)["locus_id"]
    set_row(tables, "posterior", (pl.col("locus_id") == locus_id) & (pl.col("rank") == 2), log_alpha=-2000.0)
    card = build_card(variant_id, tables)
    other = card["ledger"]["next_variant"]
    assert other["posterior_ratio"] is None and other["log_posterior_diff"] > 1999
    assert "The posterior ratio of this variant to that one is 10^868." in render_card_md(card)


def test_judged_by_follows_the_groups_and_the_stored_tracks(tables: RunTables) -> None:
    variant_id = planted(tables, quantile=0.996, ea_is_alt=True, beta=0.1)
    top = pl.col("selected_by").str.split(",").list.contains("top_output")
    set_row(tables, "tracks", _own(variant_id) & top & (pl.col("output_type") == "accessibility"), in_context=True)
    set_row(tables, "m2_variant", _own(variant_id), ag_impact=0.95)

    def judged() -> tuple[str, bool, list[str]]:
        card = build_card(variant_id, tables)
        return card["molecular"]["judged_by"], card["context"]["groups_resolved"], card["molecular"]["strong_outputs"]

    rule, resolved, strong = judged()
    assert (rule, resolved) == ("group_tracks", True) and "accessibility" in strong
    change(tables, backend=tables.backend | {"context_tracks_stored": False})  # B3
    rule, resolved, strong = judged()
    assert (rule, resolved) == ("impact_score", True) and {"accessibility", "expression", "histone"} <= set(strong)
    change(tables, backend=tables.backend | {"context_tracks_stored": True})
    for groups in ({"groups": ["all"], "flags": []}, {"groups": ["b_cell"], "flags": ["context_unresolved"]}):
        change(tables, groups=groups)
        assert judged()[:2] == ("impact_score", False)


def test_tf_hit_needs_the_motif_and_the_track(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    bound = _own(variant_id) & (pl.col("output_type") == "tf_binding")
    set_row(tables, "tracks", bound, target="JUN", biosample="b_cell", quantile_score=0.995)
    assert build_card(variant_id, tables)["sequence"]["tf_hits"] == []
    _with_motifs(tables, _motif(variant_id, "gain"))
    assert build_card(variant_id, tables)["sequence"]["tf_hits"] == [{"tf": "JUN", "biosample": "b_cell"}]


def test_variant_without_a_score_is_judged_on_nothing(tables_no_backend: RunTables) -> None:
    t = tables_no_backend
    card = build_card(top_variant(t), t)
    molecular = card["molecular"]
    assert molecular["avi"] is molecular["ag_impact"] is None and molecular["strong_outputs"] == []
    assert all(molecular[name] is None for name in OUTPUT_TYPES)
    assert "backend_missing" in card["flags"]["list"]
    assert card["sequence"]["tf_hits"] == [] and card["sequence"]["tier2"] is None


def test_tier2_is_parsed_and_its_flag_is_raised(tables: RunTables) -> None:
    variant_id = tables.live.filter(pl.col("tier2_status") == "ok")["variant_id"][0]
    row = tables.live.filter(_own(variant_id)).row(0, named=True)
    tier2 = build_card(variant_id, tables)["sequence"]["tier2"]
    assert tier2["status"] == "ok" and tier2["ism"] == json.loads(row["ism_summary"])
    assert tier2["motif_compare"] == json.loads(row["motif_compare"])
    assert tier2["ref_concordance"] == {
        "spearman": row["ag_ref_concordance"], "rank_diff": row["ag_ref_rank_diff"],
        "n_ccre": row["ag_ref_n_ccre"], "discordant": row["ag_ref_discordant"],
    }
    for discordant in (True, False, None):
        set_row(tables, "live", _own(variant_id), ag_ref_discordant=discordant)
        assert ("ag_ref_discordant" in build_card(variant_id, tables)["flags"]["list"]) == bool(discordant)
    change(tables, live=tables.live.clear())
    assert build_card(variant_id, tables)["sequence"]["tier2"] is None


def test_card_is_json_without_nan(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    set_row(tables, "context", _own(variant_id), q_ctcf=float("nan"))
    set_row(tables, "tracks", _own(variant_id) & (pl.col("output_type") == "histone"), quantile_score=float("nan"))
    card = build_card(variant_id, tables)
    assert card["context"]["q_ctcf"] is None and card["molecular"]["histone"] is None
    assert json.loads(json.dumps(card, allow_nan=False)) == card


def test_only_selected_variants_have_a_card(tables: RunTables) -> None:
    left = tables.posterior.join(tables.selected, on="variant_id", how="anti")["variant_id"][0]
    with pytest.raises(ValueError, match="not among the variants selected"):
        build_card(left, tables)
    assert set(tables.tracks["variant_id"]) <= set(tables.selected["variant_id"])


def test_notice_constant_is_the_file_of_the_design() -> None:
    path = Path(__file__).parents[2] / "design" / "v2" / "measurements" / "ag_output_notice.txt"
    assert path.read_bytes().replace(b"\r\n", b"\n") == (AG_OUTPUT_NOTICE + "\n").encode()


def test_what_needs_the_notice(tables_no_backend: RunTables) -> None:
    t = tables_no_backend
    variant_id = top_variant(t)
    _with_motifs(t, _motif(variant_id, "gain"))
    card = build_card(variant_id, t)
    assert not needs_notice(card) and card["modification_note"] is None  # a motif hit alone is not AlphaGenome output
    concordance = {"spearman": None, "rank_diff": None, "n_ccre": None, "discordant": None}
    tier2 = {"status": "skipped", "reason": "no_track", "ism": None, "motif_compare": None, "ref_concordance": concordance}

    def due(**parts: dict[str, object]) -> bool:
        return needs_notice(card | {name: card[name] | patch for name, patch in parts.items()})

    assert not due(sequence={"tier2": tier2})
    assert due(molecular={"avi": 0.0})
    assert due(molecular={"splicing": {"quantile": 0.0}})
    assert due(sequence={"tf_hits": [{"tf": "JUN", "biosample": "b"}]})
    assert due(sequence={"tier2": tier2 | {"ism": {}}})
    assert due(sequence={"tier2": tier2 | {"ref_concordance": concordance | {"spearman": 0.1}}})


def test_every_card_of_a_backend_run_carries_the_notice(
    tables: RunTables, tables_no_backend: RunTables
) -> None:
    """Also the card of a variant without a score, whose prior uses the locus median."""
    variant_id = top_variant(tables)
    set_row(tables, "m2_variant", _own(variant_id), avi=None, ag_impact=None, backend_missing=True)
    change(tables, tracks=tables.tracks.clear(), live=tables.live.clear(), motifs=tables.motifs.clear())
    card = build_card(variant_id, tables)
    assert card["molecular"]["backend"] == "fake" and card["molecular"]["avi"] is None
    assert (card["notice"], card["modification_note"]) == (AG_OUTPUT_NOTICE, AG_MODIFICATION_NOTE)
    assert render_card_md(card).endswith(f"\n\n{AG_MODIFICATION_NOTE}\n\n{AG_OUTPUT_NOTICE}\n")
    for name in ("none", None):
        assert not needs_notice(card | {"molecular": card["molecular"] | {"backend": name}})
    card = build_card(top_variant(tables_no_backend), tables_no_backend)
    assert card["molecular"]["backend"] == "none" and card["notice"] is card["modification_note"] is None
    assert AG_MODIFICATION_NOTE not in render_card_md(card)


def test_modification_note_speaks_of_every_document() -> None:
    assert AG_MODIFICATION_NOTE == (
        "Values in this document that come from AlphaGenome (scores, quantiles, their summaries, and the prior "
        "terms and posterior probabilities computed from them) were derived from AlphaGenome output by EpiSpectra "
        "and are not the original output."
    )


def test_in_ccre_is_false_outside_an_element_and_null_without_a_row(tables: RunTables) -> None:
    variant_id = top_variant(tables)
    set_row(tables, "context", _own(variant_id), ccre_id="E1")
    assert build_card(variant_id, tables)["context"]["in_ccre"] is True
    set_row(tables, "context", _own(variant_id), ccre_id=None)
    assert build_card(variant_id, tables)["context"]["in_ccre"] is False
    change(tables, context=tables.context.filter(~_own(variant_id)))
    context = build_card(variant_id, tables)["context"]
    assert context["in_ccre"] is context["ccre_id"] is context["ctx_active"] is None
    assert context["groups"] == ["b_cell"]
