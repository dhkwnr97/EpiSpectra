"""Position weight matrices, and the local motif scan: stage ``m2_motifs``.

A matrix has one row per position and the columns A, C, G, T. The score of a word is
the sum over its positions of the log-odds rounded to whole ``SCORE_STEP``, which is
the score that the thresholds of ``pwm_threshold`` are counted on.

The scan compares the two alleles of each card variant on the sequence of the reference
genome and needs no network. A hit is a match of sequence only; it does not say that
the factor binds there.
"""

import math
import re
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from fractions import Fraction
from functools import cached_property
from pathlib import Path

import numpy as np
import polars as pl
from numpy.lib.stride_tricks import sliding_window_view
from numpy.typing import NDArray

from epispectra.bundle.manifest import BundleError, identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash
from epispectra.m0.refseq import RefGenome
from epispectra.m6.cards import select_card_variants
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M2_MOTIFS, M5_POSTERIOR

STAGE = "m2_motifs"
SECTIONS = ("cards", "reference")
OUTPUT = "m2_motifs.parquet"
SCORE_STEP = 0.01
_SOURCE = "local_scan"
_OTHER = 4  # the code of a letter that is not A, C, G or T
_CODES = np.full(256, _OTHER, dtype=np.uint8)
_CODES[np.frombuffer(b"ACGTacgt", dtype=np.uint8)] = (0, 1, 2, 3) * 2
# The four bases one-hot, and a row of zeros for any other letter.
_ONE_HOT = np.eye(5, 4, dtype=np.float32)
_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "variant_id": pl.String,
    "motif_id": pl.String,
    "tf_names": pl.List(pl.String),
    "change": pl.String,
    "score_ref": pl.Float64,
    "score_alt": pl.Float64,
    "strand": pl.String,
    "offset": pl.Int64,
    "source": pl.String,
}
_SCAN_COLUMNS = ("motif_id", "tf_names", "change", "score_ref", "score_alt", "strand", "offset")
_Floats = NDArray[np.float32]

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
    logodds: NDArray[np.float32], p: float = 1e-4, step: float = SCORE_STEP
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


@dataclass(frozen=True)
class _SameLength:
    """The matrices of one length, ready to be multiplied with one-hot windows."""

    length: int
    motifs: NDArray[np.int64]  # their places in the ``MotifSet``
    # ``(4 * length, 2 * len(motifs))``: rounded scores, forward then reverse complement.
    weights: _Floats


@dataclass(frozen=True)
class MotifSet:
    """The matrices that are scanned.

    Matrix ``i`` is ``logodds[offsets[i] : offsets[i] + lengths[i]]`` and a word matches
    it if its score reaches ``thresholds[i]``. Scores are whole numbers of ``SCORE_STEP``,
    as are the thresholds of a built bundle; one between two steps takes the upper one.
    """

    ids: list[str]
    tf_names: list[list[str]]
    lengths: NDArray[np.int64]
    offsets: NDArray[np.int64]
    thresholds: NDArray[np.float32]
    logodds: NDArray[np.float32]

    @cached_property
    def _by_length(self) -> list[_SameLength]:
        # Whole numbers of steps: their sums are exact in float32, in any order.
        steps = np.rint(self.logodds.astype(np.float64) / SCORE_STEP).astype(np.float32)
        groups: list[_SameLength] = []
        for length in np.unique(self.lengths).tolist():
            chosen = np.flatnonzero(self.lengths == length)
            forward = steps[self.offsets[chosen, None] + np.arange(length)]
            # Reversing positions and bases (ACGT to TGCA) scores the other strand.
            both = np.concatenate([forward, forward[:, ::-1, ::-1]])
            groups.append(_SameLength(length, chosen, both.reshape(len(both), -1).T))
        return groups

    @cached_property
    def _threshold_steps(self) -> _Floats:
        # Rounded up, but not for the error of a whole step held in float32.
        steps = self.thresholds.astype(np.float64) / SCORE_STEP
        return np.ceil(steps - 1e-3).astype(np.float32)


def load_motifs(bundle: Bundle) -> MotifSet:
    """The matrices of the bundle, without those marked ``excluded``."""
    table = bundle.motifs()
    name = "motifs/pwms.npz"
    try:
        with np.load(bundle.root / name, allow_pickle=False) as archive:
            logodds: _Floats = np.asarray(archive["logodds"], dtype=np.float32)
    except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as error:
        raise BundleError(f"{name}: cannot read ({type(error).__name__})") from error
    used = table.filter(~pl.col("excluded"))
    lengths = used["length"].to_numpy().astype(np.int64)
    offsets = used["offset"].to_numpy().astype(np.int64)
    if (
        logodds.ndim != 2
        or logodds.shape[1] != 4
        or not np.all((offsets >= 0) & (lengths > 0) & (offsets + lengths <= len(logodds)))
    ):
        raise BundleError(f"{name}: does not hold the matrices that motifs/motifs.parquet lists")
    if used["threshold"].null_count():
        raise BundleError("motifs/motifs.parquet: a matrix that is not excluded has no threshold")
    return MotifSet(
        ids=used["motif_id"].to_list(),
        tf_names=used["tf_names"].to_list(),
        lengths=lengths,
        offsets=offsets,
        thresholds=used["threshold"].to_numpy().astype(np.float32),
        logodds=logodds,
    )


def _best_windows(
    sequence: str, var_start: int, allele_len: int, motifs: MotifSet
) -> tuple[_Floats, NDArray[np.bool_], NDArray[np.int64]]:
    """The best window of each matrix among those that share a base with the allele.

    Returns the score in steps, whether the window is on the ``-`` strand and where it
    starts relative to ``var_start``. The score is minus infinity if the matrix has no
    such window of A, C, G and T. Of equal scores ``+`` wins over ``-``, then the
    smaller start.
    """
    codes = _CODES[np.frombuffer(sequence.encode("ascii", "replace"), dtype=np.uint8)]
    count = len(motifs.ids)
    score = np.full(count, -np.inf, dtype=np.float32)
    reverse = np.zeros(count, dtype=np.bool_)
    offset = np.zeros(count, dtype=np.int64)
    for group in motifs._by_length:  # pyright: ignore[reportPrivateUsage]
        first = max(0, var_start - group.length + 1)
        stop = min(var_start + allele_len, len(codes) - group.length + 1)  # behind the last
        if stop <= first:
            continue
        windows = sliding_window_view(codes[first : stop + group.length - 1], group.length)
        scores = _ONE_HOT[windows].reshape(len(windows), -1) @ group.weights
        scores[(windows == _OTHER).any(axis=1)] = -np.inf
        # Per matrix: all windows of "+", then all of "-", so that argmax breaks the ties.
        n = len(group.motifs)
        table = np.concatenate([scores[:, :n], scores[:, n:]])
        best = table.argmax(axis=0)
        score[group.motifs] = table[best, np.arange(n)]
        reverse[group.motifs] = best >= len(windows)
        offset[group.motifs] = first + best % len(windows) - var_start
    return score, reverse, offset


def _changes(
    ref_seq: str, alt_seq: str, var_start: int, ref_len: int, alt_len: int, motifs: MotifSet
) -> list[tuple[str, list[str], str, float, float, str, int]]:
    """The rows of ``scan_variant``, ordered by ``motif_id``."""
    ref_score, ref_reverse, ref_offset = _best_windows(ref_seq, var_start, ref_len, motifs)
    alt_score, alt_reverse, alt_offset = _best_windows(alt_seq, var_start, alt_len, motifs)
    threshold = motifs._threshold_steps  # pyright: ignore[reportPrivateUsage]
    # An allele without a single window to score cannot be compared.
    comparable = np.isfinite(ref_score) & np.isfinite(alt_score)
    gain = comparable & (alt_score >= threshold) & (ref_score < threshold)
    loss = comparable & (ref_score >= threshold) & (alt_score < threshold)
    rows: list[tuple[str, list[str], str, float, float, str, int]] = []
    for i in sorted(np.flatnonzero(gain | loss).tolist(), key=motifs.ids.__getitem__):
        # Strand and offset are those of the allele that passes.
        reverse, offset = (alt_reverse, alt_offset) if gain[i] else (ref_reverse, ref_offset)
        rows.append(
            (
                motifs.ids[i],
                motifs.tf_names[i],
                "gain" if gain[i] else "loss",
                float(ref_score[i]) * SCORE_STEP,
                float(alt_score[i]) * SCORE_STEP,
                "-" if reverse[i] else "+",
                int(offset[i]),
            )
        )
    return rows


def scan_variant(
    ref_seq: str, alt_seq: str, var_start: int, ref_len: int, alt_len: int, motifs: MotifSet
) -> pl.DataFrame:
    """The matrices that one allele of a variant matches and the other does not.

    ``ref_seq`` and ``alt_seq`` are the two alleles between the same flanks, and the
    allele starts at index ``var_start`` of each. Every window that shares a base with
    the allele is scored on both strands, and ``score_ref`` and ``score_alt`` are the
    largest score of each allele; windows with another letter than A, C, G or T are
    skipped. A matrix is a "gain" if only ``score_alt`` reaches its threshold and a
    "loss" if only ``score_ref`` does.

    ``strand`` and ``offset`` are those of the best window of the allele that reaches
    it: of equal scores ``+`` wins over ``-``, then the smaller offset. ``offset`` is
    the start of the window minus the start of the variant, on the forward strand of
    that allele's sequence for both strands.
    """
    rows = _changes(ref_seq, alt_seq, var_start, ref_len, alt_len, motifs)
    schema = {name: _SCHEMA[name] for name in _SCAN_COLUMNS}
    return pl.DataFrame(rows, schema=schema, orient="row")


def _scan(
    variants: pl.DataFrame, genome: RefGenome, motifs: MotifSet
) -> tuple[pl.DataFrame, list[str]]:
    """``motif_changes``, and the IDs of the variants that the genome does not hold."""
    flank = max(int(motifs.lengths.max(initial=1)) - 1, 0)
    lengths = genome.lengths()
    rows: list[tuple[object, ...]] = []
    left_out: list[str] = []
    columns = variants.select("variant_id", "chrom", "pos", "ref", "alt")
    for variant_id, chrom, pos, ref, alt in columns.iter_rows():
        start, end = pos - 1, pos - 1 + len(ref)
        if chrom not in lengths or genome.fetch(chrom, start, end) != ref.upper():
            left_out.append(variant_id)
            continue
        # ``fetch`` cuts at the end of the contig, so a flank there is shorter.
        left = genome.fetch(chrom, max(0, start - flank), start)
        right = genome.fetch(chrom, end, end + flank)
        found = _changes(
            left + ref + right, left + alt + right, len(left), len(ref), len(alt), motifs
        )
        rows.extend((variant_id, *row, _SOURCE) for row in found)
    table = pl.DataFrame(rows, schema=_SCHEMA, orient="row").select(M2_MOTIFS)
    return table, left_out


def motif_changes(variants: pl.DataFrame, genome: RefGenome, motifs: MotifSet) -> pl.DataFrame:
    """The ``M2_MOTIFS`` table of ``variants``, in their order and then by ``motif_id``.

    ``variants`` needs ``variant_id``, ``chrom``, ``pos``, ``ref`` and ``alt``. Near the
    end of a contig the flank is shorter. A variant whose contig the genome lacks, or
    whose ``ref`` is not what the genome has at ``pos``, has no rows.
    """
    return _scan(variants, genome, motifs)[0]


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    return {
        "m5_posterior": ctx.path("m5_posterior.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "genome": ctx.cfg.reference.genome,
        **identity_files(ctx.cfg.reference.bundle),
    }


def run(ctx: RunContext) -> StageRecord:
    """Write ``m2_motifs.parquet`` and return the record, which the caller writes."""
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    cards = select_card_variants(
        ctx.read("m5_posterior.parquet", M5_POSTERIOR),
        ctx.cfg.cards.min_pip,
        ctx.cfg.cards.max_cards,
    ).sort("locus_id", "variant_id")
    alleles = ctx.read("m0_variants.parquet", ("variant_id", "chrom", "pos", "ref", "alt"))
    variants = cards.select("variant_id").join(
        alleles, on="variant_id", how="left", maintain_order="left"
    )
    missing = variants["pos"].null_count()
    if missing:
        raise ValueError(f"m0_variants.parquet lacks {missing} card variants")
    motifs = load_motifs(Bundle(ctx.cfg.reference.bundle))
    table, left_out = _scan(variants, RefGenome(ctx.cfg.reference.genome), motifs)
    warnings: list[str] = []
    if left_out:
        warnings.append(
            f"not scanned, the reference genome does not have the REF allele: {len(left_out)}"
        )
        ctx.log.warning(warnings[-1])
    ctx.write(OUTPUT, table, M2_MOTIFS)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[OUTPUT],
        rows={OUTPUT: table.height},
        warnings=warnings,
        started=started,
        counts={"card_variants": variants.height, "not_scanned": len(left_out)},
    )
