"""Coordinate conversion with a local UCSC chain file, through pyliftover."""

from pathlib import Path
from typing import cast

from pyliftover import LiftOver


class Lifter:
    """Convert 1-based positions between the two assemblies of a chain file."""

    def __init__(self, chain: Path) -> None:
        self._liftover = LiftOver(str(chain))

    def lift(self, chrom: str, pos1: int) -> tuple[str, int, str] | None:
        """``(chrom, pos1, strand)``, or None without exactly one target."""
        # pyliftover takes and returns 0-based positions.
        hits = cast(
            "list[tuple[str, int, str, int]] | None",
            self._liftover.convert_coordinate(chrom, pos1 - 1),
        )
        if hits is None or len(hits) != 1:
            return None
        target, position, strand, _score = hits[0]
        return target, position + 1, strand
