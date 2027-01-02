"""The mechanism class and the reliability flags of a card.

A class is a hypothesis about how a variant acts, not a verified mechanism. The
functions are pure: ``tracks`` and ``motifs`` are the ``m2_tracks`` (with ``target``)
and ``m2_motifs`` rows of one variant, and no result depends on the order of rows.

A track without a quantile is never strong and raises no flag.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from epispectra.config import Thresholds
from epispectra.m3.context import ENHANCER_CLASSES, PROMOTER_CLASSES

CLASSES: tuple[str, ...] = (
    "coding",
    "splicing",
    "promoter_activity",
    "enhancer_activity",
    "tf_binding",
    "effect_in_active_element",
    "predicted_only",
    "context_only",
    "unexplained",
)
ACTIVITY_OUTPUTS: tuple[str, ...] = ("accessibility", "histone", "expression")
FLAGS: tuple[str, ...] = (
    "prior_dominated",
    "close_competitor",
    "predicted_not_observed",
    "context_mismatch",
    "direction_conflict",
    "ag_ref_discordant",
    "direction_ambiguous",
    "backend_missing",
    "coverage_low",
    "single_signal_assumed",
    "w_sensitive",
    "link_fallback",
    "theta_sensitive",
)
# The meaning of each flag, after the table of reliability flags in the design spec.
FLAG_TEXT: dict[str, str] = {
    "prior_dominated": "Without the prior this variant would not be a leading candidate.",
    "close_competitor": "Another variant of the same locus has a similar posterior.",
    "predicted_not_observed": "An effect is predicted, but the site is not active in the observed data.",
    "context_mismatch": "The cell types with the largest predicted effect are outside the trait's cell-type group.",
    "direction_conflict": "Related outputs disagree in direction.",
    "ag_ref_discordant": "The prediction for the reference allele disagrees with the observed signal.",
    "direction_ambiguous": "The allele direction is uncertain or could not be determined.",
    "backend_missing": "No AlphaGenome score is available.",
    "coverage_low": "The bound on the posterior mass left outside the candidate set is large.",
    "single_signal_assumed": "A second signal at the locus was not tested.",
    "w_sensitive": "The top variant changes when W is changed.",
    "link_fallback": "The gene link is based on distance.",
    "theta_sensitive": "The top variant changes when the prior weights are halved or doubled.",
}

# Flags that only an optional path raises, after those of the table above.
PATH_FLAGS: tuple[str, ...] = ("ld_missing",)  # of finemap.method "susie_rss"
PATH_FLAG_TEXT: dict[str, str] = {
    "ld_missing": "No LD matrix covered this locus, so a single signal was assumed.",
}
ALL_FLAG_TEXT: dict[str, str] = FLAG_TEXT | PATH_FLAG_TEXT

# The biosample of a TF hit whose track names none.
_UNKNOWN_BIOSAMPLE = "unknown"


@dataclass(frozen=True)
class MechanismInputs:
    """What the class of one variant is decided from."""

    in_cds: bool = False
    near_splice: bool = False
    ccre_class: str | None = None
    ctx_active: float = 0.0
    ag_impact: float = 0.0  # 0.0 for a variant without a score
    strong: frozenset[str] = frozenset()  # output types with a strong sequence effect
    tf_hits: tuple[tuple[str, str], ...] = ()  # (TF, biosample)


def conditions(x: MechanismInputs, thr: Thresholds) -> dict[str, bool]:
    """Whether the condition of each class holds, in the order of ``CLASSES``.

    The conditions of the last four classes are exclusive and one of them holds, so
    every variant has a class.
    """
    active = x.ctx_active >= thr.active
    effect = x.ag_impact > 0
    activity = active and not x.strong.isdisjoint(ACTIVITY_OUTPUTS)
    holds = (
        x.in_cds,
        x.near_splice or "splicing" in x.strong,
        activity and x.ccre_class in PROMOTER_CLASSES,
        activity and x.ccre_class in ENHANCER_CLASSES,
        bool(x.tf_hits),
        effect and active,
        effect and not active,
        not effect and active,
        not effect and not active,
    )
    return dict(zip(CLASSES, holds, strict=True))


def classify(x: MechanismInputs, thr: Thresholds) -> str:
    """The first class of ``CLASSES`` whose condition holds."""
    return next(name for name, holds in conditions(x, thr).items() if holds)


def _at_least(threshold: float) -> pl.Expr:
    """Whether the absolute quantile reaches ``threshold``; null without a quantile.

    Compared in Float32, as quantiles are stored, so that a quantile of exactly
    ``threshold`` counts.
    """
    size = pl.col("quantile_score").cast(pl.Float32).fill_nan(None).abs()
    return size >= pl.lit(threshold, dtype=pl.Float32)


def _selected(rule: str) -> pl.Expr:
    """Whether ``rule`` is among the rules that stored the track."""
    return pl.col("selected_by").str.split(",").list.contains(rule)


def _output_types(tracks: pl.DataFrame) -> frozenset[str]:
    return frozenset(tracks["output_type"].to_list())


def strong_outputs(
    tracks: pl.DataFrame, ag_impact: float, groups_resolved: bool, thr: Thresholds
) -> tuple[frozenset[str], frozenset[str]]:
    """The output types with a strong sequence effect, and those judged on all tracks.

    With resolved groups an output type is judged on its tracks in context. One
    without such a track with a quantile is judged on its ``top_output`` track, and
    is in the second set whether or not the effect is strong.

    Without resolved groups ``ag_impact`` of at least ``thr.impact`` stands for a
    strong effect on every one of ``ACTIVITY_OUTPUTS``, and splicing is judged on its
    ``top_output`` track. The second set is then empty.
    """
    scored = tracks.filter(pl.col("quantile_score").fill_nan(None).is_not_null())
    if not groups_resolved:
        top = scored.filter(pl.col("output_type") == "splicing", _selected("top_output"))
        strong = _output_types(top.filter(_at_least(thr.strong)))
        if ag_impact >= thr.impact:
            strong |= frozenset(ACTIVITY_OUTPUTS)
        return strong, frozenset()
    own = scored.filter("in_context")
    others = scored.filter(
        ~pl.col("output_type").is_in(own["output_type"].unique().implode()),
        _selected("top_output"),
    )
    judged = pl.concat([own, others])
    return _output_types(judged.filter(_at_least(thr.strong))), _output_types(others)


def tf_hits(
    tracks: pl.DataFrame, motifs: pl.DataFrame, thr: Thresholds
) -> tuple[tuple[str, str], ...]:
    """The sorted ``(TF, biosample)`` with a motif change and strong predicted binding.

    The TF is the ``target`` of a ``tf_binding`` track, in or out of context, and
    must be one of the ``tf_names`` of a motif that is gained or lost, case ignored.
    """
    changed = motifs.filter(pl.col("change").is_in(["gain", "loss"]))
    names = {name.casefold() for row in changed["tf_names"].to_list() for name in row}
    bound = tracks.filter(
        pl.col("output_type") == "tf_binding",
        pl.col("target").is_not_null(),
        _at_least(thr.strong),
    )
    hits = {
        (target, biosample or _UNKNOWN_BIOSAMPLE)
        for target, biosample in bound.select("target", "biosample").iter_rows()
        if target.casefold() in names
    }
    return tuple(sorted(hits))


def _context_mismatch(tracks: pl.DataFrame) -> bool:
    """Whether none of the stored top 20 tracks is in context."""
    top = tracks.filter(_selected("top20"))
    return not top.is_empty() and not top["in_context"].any()


def _direction_conflict(tracks: pl.DataFrame, thr: Thresholds) -> bool:
    """Whether accessibility and H3K27ac of one biosample move in opposite directions."""
    large = tracks.filter(_at_least(thr.impact))
    access = large.filter(pl.col("output_type") == "accessibility")
    h3k27ac = large.filter(pl.col("output_type") == "histone", pl.col("target") == "H3K27ac")
    # A join matches no null biosample.
    pairs = access.select("biosample", "quantile_score").join(
        h3k27ac.select("biosample", other="quantile_score"), on="biosample"
    )
    return not pairs.filter(pl.col("quantile_score") * pl.col("other") < 0).is_empty()


def card_flags(
    variant_flags: Sequence[str],
    locus_flags: Sequence[str],
    cls: str,
    tracks: pl.DataFrame,
    link_fallback: bool,
    ag_ref_discordant: bool | None,
    groups_resolved: bool,
    thr: Thresholds,
) -> list[str]:
    """The flags of a card, in the order of ``FLAGS`` and then ``PATH_FLAGS``.

    Of ``variant_flags`` and ``locus_flags`` only the names in those two are taken.
    ``ag_ref_discordant`` is None for a variant that was not compared.
    """
    raised = {*variant_flags, *locus_flags}
    found = {
        "predicted_not_observed": cls == "predicted_only",
        "context_mismatch": groups_resolved and _context_mismatch(tracks),
        "direction_conflict": _direction_conflict(tracks, thr),
        "ag_ref_discordant": bool(ag_ref_discordant),
        "link_fallback": link_fallback,
    }
    raised.update(name for name, holds in found.items() if holds)
    return [name for name in (*FLAGS, *PATH_FLAGS) if name in raised]
