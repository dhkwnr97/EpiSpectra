"""The notice that goes with every document that holds AlphaGenome output.

``AG_OUTPUT_NOTICE`` is the notice sentence of the AlphaGenome Output Terms of Use, use
restriction 3a, word for word (it has no final full stop). ``AG_MODIFICATION_NOTE`` answers
the request of the same terms for notice of modifications.

Source: https://storage.googleapis.com/alphagenome/terms/20260909/AlphaGenome-Output-Terms-of-Use.pdf
Effective: October 9, 2026. Read on 2027-01-02.
"""

from collections.abc import Mapping
from typing import Any

AG_OUTPUT_NOTICE = (
    "By using this information, you agree to AlphaGenome Output Terms of Use found at "
    "http://deepmind.google.com/science/alphagenome/output-terms"
)
AG_MODIFICATION_NOTE = (
    "Values in this document that come from AlphaGenome (scores, quantiles, their summaries, "
    "and the prior terms and posterior probabilities computed from them) were derived from "
    "AlphaGenome output by EpiSpectra and are not the original output."
)


def has_backend(name: str | None) -> bool:
    """Whether the backend name of a run stands for a sequence backend."""
    return name is not None and name != "none"


def needs_notice(card: Mapping[str, Any]) -> bool:
    """Whether the card holds a value that comes from AlphaGenome.

    Every card of a run with a sequence backend does: the prior terms of a variant without
    a score, and through them its PIP, use the scores of other variants of the locus. So
    does a card with a track quantile, the score behind the impact score, a TF hit, or a
    mutagenesis or reference-concordance result. A motif change alone is not such a value:
    it comes from a scan of the sequence.
    """
    molecular, sequence = card["molecular"], card["sequence"]
    if has_backend(molecular["backend"]):
        return True
    if molecular["avi"] is not None or sequence["tf_hits"]:
        return True
    if any(
        isinstance(track, Mapping) and track["quantile"] is not None for track in molecular.values()
    ):
        return True
    tier2 = sequence["tier2"]
    if tier2 is None:
        return False
    concordance = tier2["ref_concordance"]
    return tier2["ism"] is not None or any(
        concordance[name] is not None for name in ("spearman", "rank_diff", "discordant")
    )
