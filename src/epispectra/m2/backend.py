"""The interface between the pipeline and a source of sequence-model scores.

The rest of the code knows a backend only through ``SequenceBackend``. Scores are
kept as the model gives them; no transform is applied to them here.
"""

import hashlib
import json
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Literal, Protocol

import numpy as np
import polars as pl
from numpy.typing import ArrayLike, NDArray

# A scorer that is not named here has the output type "other".
SCORER_OUTPUT_TYPE: dict[str, str] = {
    "ATAC": "accessibility",
    "DNASE": "accessibility",
    "CHIP_HISTONE": "histone",
    "CHIP_TF": "tf_binding",
    "RNA_SEQ": "expression",
    "CAGE": "expression",
    "PROCAP": "expression",
    "SPLICE_SITES": "splicing",
    "SPLICE_SITE_USAGE": "splicing",
    "SPLICE_JUNCTIONS": "splicing",
}

_TRACK_COLUMNS = (
    "scorer",
    "track_index",
    "track_id",
    "output_type",
    "biosample",
    "ontology_curie",
    "assay",
    "target",
    "strand",
)


@dataclass(frozen=True)
class TrackTable:
    """The tracks of a backend, one row each.

    ``frame`` has the columns scorer, track_index, track_id, output_type, biosample,
    ontology_curie, assay, target and strand. ``track_index`` is the position of the
    track in the arrays of its scorer's ``ScorerBlock``.
    """

    frame: pl.DataFrame

    def hash(self) -> str:
        """A SHA-256 of the tracks that does not depend on the order of rows or columns."""
        rows = self.frame.select(_TRACK_COLUMNS).sort("scorer", "track_index").rows()
        text = json.dumps([_TRACK_COLUMNS, rows], ensure_ascii=False, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ScorerBlock:
    """The scores of one scorer for one variant, one value per track."""

    scorer: str
    raw: NDArray[np.float32]
    quantile: NDArray[np.float32] | None


@dataclass(frozen=True)
class VariantScores:
    """What a backend says about one variant; only ``ok`` carries scores."""

    variant_id: str
    status: Literal["ok", "not_in_backend", "error"]
    blocks: tuple[ScorerBlock, ...] = ()
    avi: float | None = None
    error: str | None = None


class BackendAuthError(Exception):
    """The backend refused the credentials; no variant can be scored."""


class SequenceBackend(Protocol):
    """A source of scores for variants.

    ``score_variants`` yields exactly one result for each input, in any order. The
    failure of one variant is its ``status``, not an exception; only a failure to
    authenticate raises, as ``BackendAuthError``.

    A scorer with several rows per variant (one per gene or junction) is reduced to
    one value per track with ``reduce_rows``.
    """

    name: str
    model_version: str
    has_avi: bool

    def track_table(self) -> TrackTable: ...

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]: ...


def reduce_rows(
    raw: ArrayLike, quantile: ArrayLike | None
) -> tuple[NDArray[np.float32], NDArray[np.float32] | None]:
    """Reduce ``(rows, tracks)`` scores to one value per track.

    Each track takes its raw and quantile value from the row with the largest
    absolute quantile, or the largest absolute raw score where the track has no
    quantile; of equal rows the first. A track without any value is NaN.
    """
    raws = np.asarray(raw, dtype=np.float32)
    quantiles = None if quantile is None else np.asarray(quantile, dtype=np.float32)
    if raws.ndim != 2 or (quantiles is not None and quantiles.shape != raws.shape):
        other = None if quantiles is None else quantiles.shape
        raise ValueError(f"raw has shape {raws.shape} and quantile {other}, not (rows, tracks)")
    n_rows, n_tracks = raws.shape
    if n_rows == 0:
        missing = np.full(n_tracks, np.nan, dtype=np.float32)
        return missing, None if quantiles is None else missing.copy()

    size = np.abs(raws)
    if quantiles is not None:
        size = np.where(np.isnan(quantiles).all(axis=0), size, np.abs(quantiles))
    # A missing value ranks below every real one.
    chosen = np.argmax(np.where(np.isnan(size), -1.0, size), axis=0)
    tracks = np.arange(n_tracks)
    return raws[chosen, tracks], None if quantiles is None else quantiles[chosen, tracks]
