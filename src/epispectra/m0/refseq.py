"""Reference sequence access through pyfaidx."""

from pathlib import Path

from pyfaidx import Fasta


class RefGenome:
    """An indexed FASTA file; the ``.fai`` index is written next to it when missing."""

    def __init__(self, fasta: Path) -> None:
        self._fasta = Fasta(str(fasta), as_raw=True, sequence_always_upper=True)

    def fetch(self, chrom: str, start0: int, end0: int) -> str:
        """Upper-case bases of ``[start0, end0)``, cut at the end of the chromosome."""
        if not 0 <= start0 <= end0:
            raise ValueError(f"invalid interval {chrom}:{start0}-{end0}")
        return str(self._fasta[chrom][start0:end0])

    def lengths(self) -> dict[str, int]:
        """Length of every sequence in the file, in file order."""
        return {name: len(self._fasta[name]) for name in self._fasta.keys()}  # noqa: SIM118
