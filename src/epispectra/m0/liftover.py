"""Coordinate conversion with a local UCSC chain file, through pyliftover."""

from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray
from pyliftover import LiftOver


@dataclass(frozen=True)
class _Blocks:
    """The chain blocks of one source chromosome and how many cover each stretch.

    Between ``edges[i]`` and ``edges[i + 1]`` there are ``count[i]`` blocks; where that
    is one, ``only[i]`` is its index.
    """

    edges: NDArray[np.int64]
    count: NDArray[np.int64]
    only: NDArray[np.int64]
    start: NDArray[np.int64]
    target_start: NDArray[np.int64]
    target: NDArray[np.int32]  # index into Lifter.targets
    target_size: NDArray[np.int64]
    minus: NDArray[np.bool_]


class Lifter:
    """Convert 1-based positions between the two assemblies of a chain file."""

    def __init__(self, chain: Path) -> None:
        self._liftover = LiftOver(str(chain))
        chains = self._liftover.chain_file.chains
        self.targets: tuple[str, ...] = tuple(dict.fromkeys(c.target_name for c in chains))
        self._blocks: dict[str, _Blocks | None] = {}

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

    def lift_many(
        self, chrom: str, pos1: NDArray[np.int64]
    ) -> tuple[NDArray[np.int32], NDArray[np.int64], NDArray[np.bool_]]:
        """``lift`` for many positions of one chromosome.

        Returns the target of each position as an index into ``targets`` (-1 without
        exactly one target), its 1-based position there, and whether it is on the
        minus strand. The last two mean nothing where the target is -1.
        """
        target = np.full(len(pos1), -1, dtype=np.int32)
        position = np.zeros(len(pos1), dtype=np.int64)
        minus = np.zeros(len(pos1), dtype=np.bool_)
        if chrom not in self._blocks:
            self._blocks[chrom] = self._blocks_of(chrom)
        blocks = self._blocks[chrom]
        if blocks is None:
            return target, position, minus
        pos0 = pos1 - 1
        stretch = np.searchsorted(blocks.edges, pos0, side="right") - 1
        found = (stretch >= 0) & (blocks.count[stretch] == 1)
        block = blocks.only[stretch[found]]
        lifted = blocks.target_start[block] + (pos0[found] - blocks.start[block])
        target[found] = blocks.target[block]
        minus[found] = blocks.minus[block]
        position[found] = np.where(minus[found], blocks.target_size[block] - 1 - lifted, lifted) + 1
        return target, position, minus

    def _blocks_of(self, chrom: str) -> _Blocks | None:
        """The blocks that pyliftover holds for ``chrom``, as arrays."""
        index = {name: i for i, name in enumerate(self.targets)}
        rows = np.array(
            [
                (start, end, target_start, index[c.target_name], c.target_size,
                 c.target_strand == "-")
                for c in self._liftover.chain_file.chains
                if c.source_name == chrom
                for start, end, target_start in c.blocks
                if end > start  # pyliftover ignores empty blocks
            ],
            dtype=np.int64,
        )  # fmt: skip
        if not rows.size:
            return None
        start, end, target_start, target, target_size, minus = rows.T
        edges = np.unique(np.concatenate([start, end]))
        opened, closed = np.searchsorted(edges, start), np.searchsorted(edges, end)
        count = np.zeros(len(edges), dtype=np.int64)
        total = np.zeros(len(edges), dtype=np.int64)  # of the indices of the open blocks
        number = np.arange(len(start))
        np.add.at(count, opened, 1)
        np.add.at(count, closed, -1)
        np.add.at(total, opened, number)
        np.add.at(total, closed, -number)
        return _Blocks(
            edges=edges,
            count=np.cumsum(count),
            only=np.cumsum(total),
            start=start,
            target_start=target_start,
            target=target.astype(np.int32),
            target_size=target_size,
            minus=minus.astype(np.bool_),
        )
