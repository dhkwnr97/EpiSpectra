"""The variants that get a mechanism card."""

import polars as pl

_TOP = 3
_COLUMNS = ("locus_id", "variant_id", "pip", "rank", "card_reason")


def select_card_variants(
    posterior: pl.DataFrame, min_pip: float = 0.1, max_cards: int = 500
) -> pl.DataFrame:
    """The rows of ``posterior`` that get a card.

    Of each locus the variants in the 95% credible set with a ``pip`` of at least
    ``min_pip`` ("cs95_pip"); of a locus without one, the three with the largest ``pip``
    ("top3"). More than ``max_cards`` are cut to those with the largest ``pip``. Of equal
    ``pip`` the smaller ``variant_id`` goes first. The rows are ordered by ``locus_id``,
    then ``pip`` from the largest, then ``variant_id``.

    ``posterior`` needs ``locus_id``, ``variant_id``, ``pip``, ``rank`` and ``in_cs95``.
    A ``min_pip`` outside [0, 1] or a negative ``max_cards`` is a ``ValueError``.
    """
    if not 0 <= min_pip <= 1:
        raise ValueError(f"min_pip must be between 0 and 1, not {min_pip}")
    if max_cards < 0:
        raise ValueError(f"max_cards must be 0 or more, not {max_cards}")
    strong = pl.col("in_cs95") & (pl.col("pip") >= min_pip)
    # The place of a variant in its locus, by pip and then variant_id.
    place = pl.int_range(pl.len()).over("locus_id")
    return (
        posterior.sort(["locus_id", "pip", "variant_id"], descending=[False, True, False])
        .with_columns(strong=strong, any_strong=strong.any().over("locus_id"), place=place)
        .filter(pl.when("any_strong").then("strong").otherwise(pl.col("place") < _TOP))
        .with_columns(
            card_reason=pl.when("any_strong").then(pl.lit("cs95_pip")).otherwise(pl.lit("top3"))
        )
        .sort(["pip", "variant_id"], descending=[True, False])
        .head(max_cards)
        .sort(["locus_id", "pip", "variant_id"], descending=[False, True, False])
        .select(_COLUMNS)
    )
