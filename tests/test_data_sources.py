"""Source / AccessTier enums and tier lookup."""

from __future__ import annotations

from epispectra.data.sources import SOURCE_TIERS, AccessTier, Source, tier_for


def test_every_source_has_a_tier() -> None:
    """The SOURCE_TIERS table must be total over the Source enum.

    A missing entry would let `tier_for` raise KeyError on a real source —
    silent failure we want to prevent at import time.
    """
    for source in Source:
        assert source in SOURCE_TIERS, f"Source {source!r} missing tier mapping"


def test_rosmap_is_t3() -> None:
    """ROSMAP is the only T3 source in M1; misclassifying it would be a leak."""
    assert tier_for(Source.ROSMAP) == AccessTier.T3


def test_clinvar_is_t1() -> None:
    assert tier_for(Source.CLINVAR) == AccessTier.T1


def test_alphagenome_is_t2() -> None:
    """AlphaGenome needs an API key (free registration) → T2."""
    assert tier_for(Source.ALPHAGENOME) == AccessTier.T2
