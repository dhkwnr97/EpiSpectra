"""A synthetic reference genome and UCSC chain files."""

from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

_LINE = 60
_BASES = np.frombuffer(b"ACGT", dtype=np.uint8)
_DEFAULT_LENGTHS = dict.fromkeys(("chr1", "chr2", "chr8", "chr22"), 4_000_000)
_CHROM_SIZE = 250_000_000  # nominal size in chain headers, larger than any block


def make_genome(dir: Path, lengths: Mapping[str, int] | None = None, seed: int = 0) -> Path:
    """Write ``genome.fa`` with uniform random bases into ``dir`` and return its path."""
    rng = np.random.default_rng(seed)
    dir.mkdir(parents=True, exist_ok=True)
    path = dir / "genome.fa"
    with path.open("wb") as handle:
        for name, length in (_DEFAULT_LENGTHS if lengths is None else lengths).items():
            sequence = _BASES[rng.integers(0, 4, size=length)].tobytes()
            handle.write(f">{name}\n".encode("ascii"))
            handle.writelines(sequence[i : i + _LINE] + b"\n" for i in range(0, length, _LINE))
    return path


def make_chain(dir: Path, blocks: Sequence[tuple[str, int, int, str, int, str]]) -> Path:
    """Write a chain file with one gapless chain per block and return its path.

    A block is ``(source chrom, source start0, length, target chrom, target start0,
    strand)``. The target start is on the forward strand also for ``"-"`` blocks.
    """
    chains: list[str] = []
    for number, (chrom, start, length, target, target_start, strand) in enumerate(blocks, 1):
        # The chain format counts minus-strand target coordinates from the other end.
        first = target_start if strand == "+" else _CHROM_SIZE - target_start - length
        chains.append(
            f"chain 1000 {chrom} {_CHROM_SIZE} + {start} {start + length} "
            f"{target} {_CHROM_SIZE} {strand} {first} {first + length} {number}\n{length}\n\n"
        )
    path = dir / "blocks.over.chain"
    path.write_text("".join(chains), encoding="ascii", newline="\n")
    return path
