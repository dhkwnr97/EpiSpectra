"""Reliability flags of a card."""

from __future__ import annotations

import pytest

from epispectra.config import Thresholds
from epispectra.m6.mechanism import FLAG_TEXT, FLAGS, card_flags
from tests.conftest import tracks_frame

THR = Thresholds()


def test_card_flags_order_and_rules():
    tr = tracks_frame(
        [
            ("accessibility", "hepatocyte", 0.95, False, "top20"),
            ("histone", "hepatocyte", -0.93, False, "top20", "H3K27ac"),
        ]
    )
    f = card_flags(
        ["prior_dominated"],
        ["single_signal_assumed", "coverage_lowered"],
        "predicted_only",
        tr,
        link_fallback=True,
        ag_ref_discordant=None,
        groups_resolved=True,
        thr=THR,
    )
    assert f == [
        "prior_dominated",
        "predicted_not_observed",
        "context_mismatch",
        "direction_conflict",
        "single_signal_assumed",
        "link_fallback",
    ]


def test_flags_not_raised_without_evidence():
    weak = tracks_frame(
        [
            ("accessibility", "b_cell", 0.95, True, "context,top20"),
            ("histone", "b_cell", -0.5, True, "context", "H3K27ac"),
        ]
    )
    assert card_flags([], [], "unexplained", weak, False, False, True, THR) == []
    out_of_group = tracks_frame([("accessibility", "hepatocyte", 0.95, False, "top20")])
    # A run without resolved groups.
    assert card_flags([], [], "unexplained", out_of_group, False, None, False, THR) == []
    # A variant without tracks.
    assert card_flags([], [], "unexplained", tracks_frame([]), False, None, True, THR) == []
    assert card_flags([], [], "unexplained", weak, False, True, True, THR) == ["ag_ref_discordant"]


def test_flag_text_covers_all_flags():
    assert len(FLAGS) == 13 and set(FLAG_TEXT) == set(FLAGS)
    assert tuple(FLAG_TEXT) == FLAGS
    assert all(text.strip() and text.isascii() for text in FLAG_TEXT.values())


def test_flags_of_earlier_stages_are_ordered_and_not_repeated():
    given = list(FLAGS[::-1])
    got = card_flags(
        [*given, "coverage_lowered"],
        given,
        "predicted_only",
        tracks_frame([]),
        True,
        True,
        True,
        THR,
    )
    assert got == list(FLAGS)


def _conflict(*rows: tuple[object, ...]) -> bool:
    got = card_flags([], [], "unexplained", tracks_frame(rows), False, None, False, THR)
    assert got in ([], ["direction_conflict"])
    return bool(got)


ACCESS = ("accessibility", "b_cell", 0.9, True, "context")


def test_direction_conflict_counts_the_threshold_itself():
    h3k27ac = ("histone", "b_cell", -0.9, True, "context", "H3K27ac")
    assert _conflict(ACCESS, h3k27ac)
    assert _conflict(h3k27ac, ACCESS)


@pytest.mark.parametrize(
    "histone",
    [
        ("histone", "b_cell", 0.95, True, "context", "H3K27ac"),  # the same sign
        ("histone", "monocyte", -0.95, True, "context", "H3K27ac"),  # another biosample
        ("histone", "b_cell", -0.95, True, "context", "H3K27me3"),  # another mark
        ("histone", "b_cell", -0.89, True, "context", "H3K27ac"),  # too weak
        ("histone", "b_cell", None, True, "context", "H3K27ac"),
        ("histone", "b_cell", float("nan"), True, "context", "H3K27ac"),
    ],
)
def test_no_direction_conflict(histone: tuple[object, ...]):
    assert not _conflict(ACCESS, histone)


def test_tracks_without_a_biosample_name_are_not_the_same_biosample():
    assert not _conflict(
        ("accessibility", None, 0.95, True, "context"),
        ("histone", None, -0.95, True, "context", "H3K27ac"),
    )


def test_context_mismatch_reads_every_rule_of_selected_by():
    rows: list[tuple[object, ...]] = [
        ("accessibility", "hepatocyte", 0.95, False, "top20,top_output"),
        ("histone", "b_cell", 0.5, True, "context"),  # in the group, but not among the top 20
    ]
    args = (False, None, True, THR)
    assert card_flags([], [], "unexplained", tracks_frame(rows), *args) == ["context_mismatch"]
    rows.append(("expression", "b_cell", 0.9, True, "context,top20"))
    assert card_flags([], [], "unexplained", tracks_frame(rows), *args) == []


def test_flag_sentences_claim_no_more_than_their_rules() -> None:
    assert FLAG_TEXT["predicted_not_observed"] == (
        "An effect is predicted, but the site is not active in the observed data."
    )
    assert FLAG_TEXT["direction_ambiguous"] == (
        "The allele direction is uncertain or could not be determined."
    )
