"""The tier 2 analysis of the top card variants: stage ``m2_live``.

For the few variants with the largest ``pip`` that get a card, the live backend is asked
for what the lookups cannot tell: an in silico mutagenesis of the bases around the
variant (which bases the model's score of one track depends on, and whether the variant
lies in that footprint), and a prediction of the reference sequence that is compared with
the observed accessibility of the cCREs around it. The comparison with the motifs that
``m2_motifs`` found on the sequence is made here too.

The analysis of a variant never fails the stage: a variant whose analysis raises is a row
with ``tier2_status`` ``failed`` and the name of the exception class as its reason, and a
variant that cannot be analysed for a lack of input is ``skipped``. Only the class name is
kept, because the text of an exception can quote the request.

``ism_summary`` and ``motif_compare`` are JSON text, with sorted keys and no NaN, so that
two runs give the same bytes. In ``tier2_reason`` of an ``ok`` row stands the reason why
the reference concordance could not be computed, if it could not.
"""

import json
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy import stats

from epispectra.bundle.manifest import identity_files
from epispectra.bundle.reader import Bundle
from epispectra.config import config_hash
from epispectra.m0.refseq import RefGenome
from epispectra.m2 import lookup
from epispectra.m2.backend import BackendAuthError, TrackTable
from epispectra.m2.live import LiveBackend, RefPrediction
from epispectra.m3.context import group_mark_means
from epispectra.m6.cards import select_card_variants
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M2_LIVE, M5_POSTERIOR, validate_columns

STAGE = "m2_live"
SECTIONS = ("cards", "sequence", "reference")
OUTPUT = "m2_live.parquet"
FLANK = 10  # bp on each side of the variant that the mutagenesis covers (21 bp in all)
MIN_CCRE = 10  # cCREs that a reference concordance needs
DISCORDANT_RHO = 0.5
_BASES = "ACGT"
_TOP = 5
_SCHEMA: dict[str, pl.DataType | type[pl.DataType]] = {
    "variant_id": pl.String,
    "tier2_status": pl.String,
    "tier2_reason": pl.String,
    "ism_scorer": pl.String,
    "ism_track_id": pl.String,
    "ism_summary": pl.String,
    "motif_compare": pl.String,
    "ag_ref_concordance": pl.Float64,
    "ag_ref_rank_diff": pl.Float64,
    "ag_ref_n_ccre": pl.Int64,
    "ag_ref_discordant": pl.Boolean,
}
_MOTIF_COLUMNS = ("motif_id", "tf_names", "change", "score_ref", "score_alt", "strand", "offset")
_REFERENCE_WIDTH = 1_048_576  # bp of a reference prediction: the longest interval the client offers
_TRACK_COLUMNS = ("variant_id", "scorer", "track_id", "quantile_score", "in_context")
_Floats = NDArray[np.float32]


def pick_ism_track(tracks: pl.DataFrame) -> tuple[str, str] | None:
    """The ``(scorer, track_id)`` with the largest absolute quantile among the tracks of a variant.

    Tracks in the run's group (``in_context``) are preferred; if none of them has a
    quantile, all the rows count. Of equal values the smaller scorer, then track ID. None
    without a row that has a quantile.
    """
    known = tracks.filter(pl.col("quantile_score").is_finite())
    pool = known.filter(pl.col("in_context"))
    if pool.is_empty():
        pool = known
    if pool.is_empty():
        return None
    best = pool.sort(
        pl.col("quantile_score").abs(), "scorer", "track_id", descending=[True, False, False]
    ).row(0, named=True)
    return best["scorer"], best["track_id"]


def ism_summary(ism: _Floats, ref_seq: str, var_offset: int) -> dict[str, Any]:
    """What a mutagenesis says about the bases around the variant.

    ``ism`` is ``(positions, 4)``, columns A, C, G, T; ``ref_seq`` is the reference of the
    same positions and ``var_offset`` the row of the variant. Cells that are not finite are
    ignored; a ``ValueError`` if no cell is finite. The result has

    - ``max_abs``: the largest absolute change, at ``max_pos`` (bp from the variant) to
      ``max_base`` (of equal values the first position, then base A, C, G, T); both None
      if no cell is above 0,
    - ``variant_rank``: 1 plus the number of positions whose largest absolute change is
      strictly above that of the variant's position,
    - ``footprint``: ``(start, end)`` in bp from the variant, both inclusive, of the run
      of positions around the variant whose largest change is at least half of
      ``max_abs``; None if the variant's own position is below that,
    - ``top5``: up to five ``(position, base, value)`` of the largest absolute changes,
      by size, then position, then base; cells of 0 are not listed.
    """
    if ism.ndim != 2 or ism.shape[1] != 4:
        raise ValueError(f"ism has the shape {ism.shape}, not (positions, 4)")
    if len(ref_seq) != ism.shape[0]:
        raise ValueError(f"ref_seq has {len(ref_seq)} bases for {ism.shape[0]} positions")
    if not 0 <= var_offset < ism.shape[0]:
        raise ValueError(f"var_offset {var_offset} is not a position of the ism")
    finite = np.isfinite(ism)
    if not finite.any():
        raise ValueError("the mutagenesis has no finite value")
    size = np.where(finite, np.abs(ism), np.float32(0.0))
    by_position = size.max(axis=1)
    max_abs = by_position.max()
    at_variant = by_position[var_offset]
    summary: dict[str, Any] = {
        "max_abs": float(max_abs),
        "max_pos": None,
        "max_base": None,
        "variant_rank": 1 + int((by_position > at_variant).sum()),
        "footprint": None,
        "top5": [],
    }
    if max_abs <= 0:
        return summary
    first = int(np.argmax(size))  # the first of equal values in row-major order
    summary["max_pos"] = first // 4 - var_offset
    summary["max_base"] = _BASES[first % 4]
    half = max_abs / np.float32(2.0)
    if at_variant >= half:
        start = end = var_offset
        while start > 0 and by_position[start - 1] >= half:
            start -= 1
        while end < len(by_position) - 1 and by_position[end + 1] >= half:
            end += 1
        summary["footprint"] = (start - var_offset, end - var_offset)
    flat = size.ravel()
    nonzero = np.flatnonzero(flat > 0)
    order = nonzero[np.argsort(-flat[nonzero], kind="stable")][:_TOP]
    summary["top5"] = [
        (int(i) // 4 - var_offset, _BASES[int(i) % 4], float(ism[int(i) // 4, int(i) % 4]))
        for i in order
    ]
    return summary


def motif_compare(
    motifs: pl.DataFrame, footprint: tuple[int, int] | None, lengths: Mapping[str, int]
) -> list[dict[str, Any]]:
    """The motif rows of one variant, each with ``length`` and ``in_footprint``.

    ``motifs`` has the columns of ``M2_MOTIFS``. A motif's window covers the bases
    ``offset`` to ``offset + length - 1`` from the variant, and is ``in_footprint`` if it
    shares a base with the footprint (both ends inclusive); without a footprint it is
    not. ``lengths`` is the length of each matrix by ``motif_id``.
    """
    rows: list[dict[str, Any]] = []
    for row in motifs.select(
        "motif_id", "tf_names", "change", "score_ref", "score_alt", "strand", "offset"
    ).iter_rows(named=True):
        length = int(lengths[row["motif_id"]])
        inside = False
        if footprint is not None:
            inside = row["offset"] <= footprint[1] and row["offset"] + length - 1 >= footprint[0]
        rows.append({**row, "length": length, "in_footprint": inside})
    return rows


def _no_concordance(reason: str, n_ccre: int | None = None) -> dict[str, Any]:
    return {
        "computed": False,
        "reason": reason,
        "spearman": None,
        "n_ccre": n_ccre,
        "rank_diff": None,
        "discordant": None,
    }


def ref_concordance(
    pred: RefPrediction,
    ccre: pl.DataFrame,
    observed_q: Mapping[int, float],
    variant_ccre_idx: int | None,
    min_ccre: int = MIN_CCRE,
) -> dict[str, Any]:
    """How the predicted reference accessibility ranks the cCREs compared with the observed one.

    Only cCREs of ``pred.chrom`` that lie wholly inside the predicted interval and have a
    finite value in ``observed_q`` (by ``ccre_idx``) count. A cCRE's prediction is the mean
    over the bins that it overlaps and over the tracks. The result has ``computed``,
    ``reason`` (None when computed; ``no_matching_track``, ``too_few_ccre`` or
    ``undefined_correlation``), ``spearman``, ``n_ccre``, ``rank_diff`` (the absolute
    difference of the average ranks of the variant's cCRE; None if it is not one that
    counts) and ``discordant`` (``spearman`` below 0.5, or ``rank_diff`` above half of
    ``n_ccre``).
    """
    values = pred.values
    if values.ndim != 2 or values.shape[1] == 0 or pred.tracks.height == 0:
        return _no_concordance("no_matching_track")
    inside = ccre.filter(
        (pl.col("chrom") == pred.chrom)
        & (pl.col("start") >= pred.start)
        & (pl.col("end") <= pred.end)
        & (pl.col("end") > pl.col("start"))
    )
    idx = [i for i in inside["ccre_idx"].to_list() if np.isfinite(observed_q.get(i, np.nan))]
    counted = inside.filter(pl.col("ccre_idx").is_in(idx)).sort("ccre_idx")
    idx = counted["ccre_idx"].to_list()
    if len(idx) < min_ccre:
        return _no_concordance("too_few_ccre", len(idx))
    # Prefix sums of the mean over the tracks give the mean of any run of bins.
    sums = np.concatenate([[0.0], np.cumsum(values.mean(axis=1, dtype=np.float64))])
    bins = values.shape[0]
    first = np.clip((counted["start"].to_numpy() - pred.start) // pred.resolution, 0, bins - 1)
    last = np.clip(-(-(counted["end"].to_numpy() - pred.start) // pred.resolution), 1, bins)
    last = np.maximum(last, first + 1)
    predicted = (sums[last] - sums[first]) / (last - first)
    observed = np.array([observed_q[i] for i in idx], dtype=np.float64)
    finite = np.isfinite(predicted)
    if not finite.all():
        idx = [i for i, ok in zip(idx, finite, strict=True) if ok]
        predicted, observed = predicted[finite], observed[finite]
        if len(idx) < min_ccre:
            return _no_concordance("too_few_ccre", len(idx))
    if np.ptp(predicted) == 0 or np.ptp(observed) == 0:
        return _no_concordance("undefined_correlation", len(idx))
    correlation: Any = stats.spearmanr(predicted, observed)
    rho = float(correlation.statistic)
    if not np.isfinite(rho):
        return _no_concordance("undefined_correlation", len(idx))
    rank_diff = None
    if variant_ccre_idx is not None and variant_ccre_idx in idx:
        at = idx.index(variant_ccre_idx)
        rank_diff = float(abs(stats.rankdata(predicted)[at] - stats.rankdata(observed)[at]))
    discordant = rho < DISCORDANT_RHO or (rank_diff is not None and rank_diff > len(idx) / 2)
    return {
        "computed": True,
        "reason": None,
        "spearman": rho,
        "n_ccre": len(idx),
        "rank_diff": rank_diff,
        "discordant": bool(discordant),
    }


def _json(value: object) -> str:
    """Compact JSON with sorted keys; NaN and infinities are an error."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


class _Shared:
    """What the analysis of every target reads, prepared once."""

    def __init__(self, ctx: RunContext, ids: list[str]) -> None:
        cfg = ctx.cfg
        self.bundle = Bundle(cfg.reference.bundle)
        self.genome = RefGenome(cfg.reference.genome)
        chosen = pl.col("variant_id").is_in(ids)
        tracks = pl.scan_parquet(ctx.path("m2_tracks.parquet"), glob=False)
        validate_columns(tracks.head(0).collect(), _TRACK_COLUMNS, "m2_tracks.parquet")
        self.tracks = tracks.filter(chosen).select(_TRACK_COLUMNS).collect()
        self.alleles = ctx.read("m0_variants.parquet", ("variant_id", "chrom", "pos", "ref", "alt"))
        self.alleles = self.alleles.filter(chosen)
        self.motifs = ctx.read("m2_motifs.parquet", ("variant_id", *_MOTIF_COLUMNS)).filter(chosen)
        located = ctx.read("m3_context.parquet", ("variant_id", "ccre_id")).filter(chosen)
        self.groups: list[str] = list(ctx.read_json("m3_groups.json")["groups"])
        self.lengths = dict(self.bundle.motifs().select("motif_id", "length").iter_rows())
        ccre = self.bundle.ccre()
        self.variant_ccre = dict(
            located.join(ccre.select("ccre_id", "ccre_idx"), on="ccre_id", how="left")
            .select("variant_id", "ccre_idx")
            .iter_rows()
        )
        self.ccre = ccre.select("ccre_idx", "chrom", "start", "end")
        signal = group_mark_means(self.bundle, ccre["ccre_idx"], self.groups, ("access",))
        self.observed = (
            pl.concat([ccre.select("ccre_idx"), signal], how="horizontal")
            .drop_nulls("q_access")
            .select("ccre_idx", "q_access")
        )
        self.curies: list[str] | None = None

    def accessibility_terms(self, table: TrackTable) -> list[str]:
        """The ontology terms of the run's groups that the live backend has an accessibility track for."""
        if self.curies is None:
            access = TrackTable(table.frame.filter(pl.col("output_type") == "accessibility"))
            mask = lookup.track_in_context(access, self.bundle, self.groups)
            self.curies = sorted(
                set(access.frame.filter(pl.Series(mask))["ontology_curie"].drop_nulls())
            )
        return self.curies

    def window(self, chrom: str, center: int, width: int) -> tuple[pl.DataFrame, dict[int, float]]:
        """The cCREs near ``center`` and the observed accessibility of those that have one."""
        near = self.ccre.filter(
            (pl.col("chrom") == chrom)
            & (pl.col("end") > center - width)
            & (pl.col("start") < center + width)
        )
        seen = near.select("ccre_idx").join(self.observed, on="ccre_idx")
        return near, dict(zip(seen["ccre_idx"].to_list(), seen["q_access"].to_list(), strict=True))


def _concordance(
    live: LiveBackend, shared: _Shared, table: TrackTable, chrom: str, pos: int, idx: int | None
) -> dict[str, Any]:
    """The reference concordance of one variant; its prediction is gone when this returns."""
    curies = shared.accessibility_terms(table)
    prediction = live.predict_reference(chrom, pos, curies, _REFERENCE_WIDTH)
    near, observed = shared.window(chrom, pos, _REFERENCE_WIDTH)
    return ref_concordance(prediction, near, observed, idx)


def _analyse(
    live: LiveBackend, shared: _Shared, table: TrackTable, variant_id: str
) -> dict[str, Any]:
    """The row of one target; raises for a failure of the analysis."""
    row: dict[str, Any] = dict.fromkeys(_SCHEMA)
    row["variant_id"] = variant_id
    pick = pick_ism_track(shared.tracks.filter(pl.col("variant_id") == variant_id))
    if pick is None:
        return row | {"tier2_status": "skipped", "tier2_reason": "no_track"}
    scorer, track_id = pick
    row["ism_scorer"], row["ism_track_id"] = scorer, track_id
    found = table.frame.filter((pl.col("scorer") == scorer) & (pl.col("track_id") == track_id))
    if found.is_empty():
        return row | {"tier2_status": "skipped", "tier2_reason": "track_not_in_live_backend"}
    index = int(found.sort("track_index")["track_index"][0])
    alleles = shared.alleles.row(by_predicate=pl.col("variant_id") == variant_id, named=True)
    chrom, pos = alleles["chrom"], alleles["pos"]
    ism = live.ism(variant_id, scorer, index, FLANK)
    if not np.isfinite(ism).any():
        return row | {"tier2_status": "failed", "tier2_reason": "ism_no_value"}
    ref_seq = shared.genome.fetch(chrom, pos - 1 - FLANK, pos + FLANK)
    summary = ism_summary(ism, ref_seq, FLANK)
    mine = shared.motifs.filter(pl.col("variant_id") == variant_id)
    compared = motif_compare(mine, summary["footprint"], shared.lengths)
    concordance = _concordance(live, shared, table, chrom, pos, shared.variant_ccre.get(variant_id))
    return row | {
        "tier2_status": "ok",
        "tier2_reason": concordance["reason"],
        "ism_summary": _json(summary),
        "motif_compare": _json(compared),
        "ag_ref_concordance": concordance["spearman"],
        "ag_ref_rank_diff": concordance["rank_diff"],
        "ag_ref_n_ccre": concordance["n_ccre"],
        "ag_ref_discordant": concordance["discordant"],
    }


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads; without a backend it reads none."""
    if ctx.cfg.sequence.backend == "none":
        return {}
    return {
        "m5_posterior": ctx.path("m5_posterior.parquet"),
        "m2_tracks": ctx.path("m2_tracks.parquet"),
        "m2_backend": ctx.path("m2_backend.json"),
        "m2_motifs": ctx.path("m2_motifs.parquet"),
        "m0_variants": ctx.path("m0_variants.parquet"),
        "m3_context": ctx.path("m3_context.parquet"),
        "m3_groups": ctx.path("m3_groups.json"),
        "genome": ctx.cfg.reference.genome,
        **identity_files(ctx.cfg.reference.bundle),
    }


def _targets(ctx: RunContext) -> list[str]:
    """The card variants with the largest ``pip``, at most ``sequence.live_top_k``."""
    cards = select_card_variants(
        ctx.read("m5_posterior.parquet", M5_POSTERIOR),
        ctx.cfg.cards.min_pip,
        ctx.cfg.cards.max_cards,
    )
    top = cards.sort(["pip", "variant_id"], descending=[True, False])
    return top.head(ctx.cfg.sequence.live_top_k)["variant_id"].to_list()


def _rows(ctx: RunContext, ids: list[str]) -> tuple[list[dict[str, Any]], list[str]]:
    """The rows of the targets and the warnings of the stage."""
    skeleton: dict[str, Any] = dict.fromkeys(_SCHEMA)
    if not ids:
        return [], []
    live = lookup.make_live(ctx.cfg)
    if live is None:
        warning = (
            "tier 2 was skipped: no live backend (set ALPHAGENOME_API_KEY and run again "
            "with --resume)"
        )
        ctx.log.warning(warning)
        skipped = {"tier2_status": "skipped", "tier2_reason": "no_live_backend"}
        return [skeleton | {"variant_id": v} | skipped for v in ids], [warning]
    shared = _Shared(ctx, ids)
    rows: list[dict[str, Any]] = []
    table: TrackTable | None = None
    refused = False
    for number, variant_id in enumerate(ids, start=1):
        if refused:
            row = skeleton | {"variant_id": variant_id, "tier2_status": "failed"}
            row["tier2_reason"] = BackendAuthError.__name__
        else:
            try:
                table = table or live.track_table()
                row = _analyse(live, shared, table, variant_id)
            except Exception as error:  # the class only: its text may quote the request
                refused = isinstance(error, BackendAuthError)
                row = skeleton | {"variant_id": variant_id, "tier2_status": "failed"}
                row["tier2_reason"] = type(error).__name__
        ctx.log.info(
            "%s: target %d/%d %s %s", STAGE, number, len(ids), variant_id, row["tier2_status"]
        )
        rows.append(row)
    failed = sum(row["tier2_status"] == "failed" for row in rows)
    warnings: list[str] = []
    if failed:
        warnings.append(f"tier 2 failed for {failed} of {len(ids)} targets")
        if refused:
            warnings[-1] += "; the API key was refused, the rest was not tried"
        ctx.log.warning(warnings[-1])
    return rows, warnings


def stale(ctx: RunContext) -> str | None:
    """A reason to run the stage again although it is up to date, for a resumed run.

    That is so if the table of the earlier run has a target that was skipped for want of a
    live backend and one is available now. It sends no request. The other direction is
    not handled on purpose: a run without a key keeps a result that a key produced. None
    in every other case, also when the table cannot be read.
    """
    try:
        table = pl.read_parquet(ctx.path(OUTPUT), columns=["tier2_reason"], glob=False)
        waiting = int((table["tier2_reason"] == "no_live_backend").sum()) > 0
        return "a live backend is available now" if waiting and lookup.make_live(ctx.cfg) else None
    except Exception:  # an unreadable table or any failure of the check: keep the stage
        return None


def run(ctx: RunContext) -> StageRecord:
    """Write ``m2_live.parquet`` and return the record, which the caller writes."""
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    ids = [] if ctx.cfg.sequence.backend == "none" else _targets(ctx)
    rows, warnings = _rows(ctx, ids)
    table = pl.DataFrame(rows, schema=_SCHEMA)
    ctx.write(OUTPUT, table, M2_LIVE)
    status = table["tier2_status"]
    counts = {"targets": table.height} | {
        name: int((status == name).sum()) for name in ("ok", "failed", "skipped")
    }
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[OUTPUT],
        rows={OUTPUT: table.height},
        warnings=warnings,
        started=started,
        counts=counts,
    )
