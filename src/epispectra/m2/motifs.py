"""Position weight matrices: the JASPAR format, log-odds and score thresholds.

A matrix has one row per position and the columns A, C, G, T.
"""

import math
import re
from fractions import Fraction
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

_BASES = "ACGT"
_HEADER = re.compile(r">(\S+)\s+(\S+)")
_ROW = re.compile(r"([ACGT])\s*\[([^\]]*)\]")


def parse_jaspar(path: Path) -> list[tuple[str, list[str], NDArray[np.float64]]]:
    """The ``(motif_id, tf_names, counts)`` of a file in the JASPAR format.

    Each matrix is a header ``>ID<tab>NAME`` and the four lines ``A [ ... ]`` to
    ``T [ ... ]``; ``NAME::NAME`` is a complex of several factors. A ``ValueError``
    names the file and the line of the problem.
    """

    def fail(number: int, problem: str) -> ValueError:
        return ValueError(f"{path.name}: line {number}: {problem}")

    text = path.read_text(encoding="utf-8-sig")
    lines = [(n, line.strip()) for n, line in enumerate(text.split("\n"), start=1) if line.strip()]
    motifs: list[tuple[str, list[str], NDArray[np.float64]]] = []
    seen: set[str] = set()
    for first in range(0, len(lines), 5):
        number, line = lines[first]
        header = _HEADER.fullmatch(line)
        if header is None:
            raise fail(number, "expected a header '>ID NAME'")
        motif_id, name = header.groups()
        if motif_id in seen:
            raise fail(number, f"{motif_id} is listed twice")
        seen.add(motif_id)
        body = lines[first + 1 : first + 5]
        if len(body) != len(_BASES):
            raise fail(number, f"{motif_id} does not have the four lines A, C, G, T")
        columns: list[list[float]] = []
        for base, (row_number, row) in zip(_BASES, body, strict=True):
            match = _ROW.fullmatch(row)
            if match is None or match[1] != base:
                raise fail(row_number, f"expected '{base} [ counts ]'")
            try:
                values = [float(value) for value in match[2].split()]
            except ValueError as error:
                raise fail(row_number, "a count is not a number") from error
            if not values or not all(math.isfinite(v) and v >= 0 for v in values):
                raise fail(row_number, "the counts must be one or more numbers of 0 or more")
            columns.append(values)
        if len({len(column) for column in columns}) != 1:
            raise fail(number, f"the lines of {motif_id} differ in length")
        motifs.append((motif_id, name.split("::"), np.array(columns, dtype=np.float64).T))
    if not motifs:
        raise ValueError(f"{path.name}: holds no matrix")
    return motifs


def pfm_to_logodds(counts: NDArray[np.float64], pseudocount: float = 0.8) -> NDArray[np.float32]:
    """Log2 odds of each base against a uniform background, from counts ``(L, 4)``."""
    total = counts.sum(axis=1, keepdims=True)
    probability = (counts + pseudocount / 4) / (total + pseudocount)
    return np.log2(probability / 0.25).astype(np.float32)


def _carry(limbs: NDArray[np.int64]) -> None:
    """Bring every limb but the highest back below 2**32; limb 0 is the lowest."""
    for k in range(limbs.shape[0] - 1):
        limbs[k + 1] += limbs[k] >> 32
        limbs[k] &= 0xFFFFFFFF


def pwm_threshold(
    logodds: NDArray[np.float32], p: float = 1e-4, step: float = 0.01
) -> float | None:
    """The score that a random word reaches with a probability of at most ``p``.

    The score of each position is rounded to a whole number of ``step``, and the
    score of a word is the sum over its positions. All ``4**L`` words are equally
    likely. The result is the smallest score *that some word has* whose upper-tail
    probability ``P(score >= s)`` is at most ``p``. A score between two attained
    scores has the same tail as the next one above it, so it selects the same words
    and is not returned. None if already the highest score is more probable than ``p``.

    The words are counted exactly. A scan that is to hit words with this probability
    has to compare sums of the same rounded scores.
    """
    if logodds.ndim != 2 or logodds.shape[1] != 4 or logodds.shape[0] == 0:
        raise ValueError(f"a matrix has the shape (L, 4), not {logodds.shape}")
    if not np.isfinite(logodds).all():
        raise ValueError("a score of the matrix is not finite")
    if not (0 < p <= 1 and step > 0):
        raise ValueError("p must be in (0, 1] and step above 0")
    scores = np.rint(logodds.astype(np.float64) / step).astype(np.int64)
    lowest = scores.min(axis=1)
    length = len(scores)
    # A count of up to 4**L is held as limbs of 32 bits, one row per limb.
    n_limbs = 2 * length // 32 + 1
    # counts[:, i] is the number of words whose score is the sum of the lowest scores + i.
    counts = np.zeros((n_limbs, 1), dtype=np.int64)
    counts[0, 0] = 1
    for row in scores - lowest[:, None]:
        width = counts.shape[1]
        grown = np.zeros((n_limbs, width + int(row.max())), dtype=np.int64)
        for offset in row.tolist():
            grown[:, offset : offset + width] += counts
        _carry(grown)
        counts = grown
    # From the highest score down.
    counts = counts[:, ::-1]
    tail = np.cumsum(counts, axis=1)
    _carry(tail)
    limit = math.floor(Fraction(p) * 4**length)
    above = np.zeros(tail.shape[1], dtype=np.bool_)
    equal = np.ones(tail.shape[1], dtype=np.bool_)
    for k in range(n_limbs - 1, -1, -1):
        limb = (limit >> (32 * k)) & 0xFFFFFFFF
        above |= equal & (tail[k] > limb)
        equal &= tail[k] == limb
    within = np.flatnonzero(~above & counts.any(axis=0))
    if within.size == 0:
        return None
    score = tail.shape[1] - 1 - int(within[-1]) + int(lowest.sum())
    return score * step
