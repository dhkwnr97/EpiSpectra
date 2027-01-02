"""A stand-in for ``AtlasClient`` with hand-made AnnData; it opens no connection.

It has the two methods that the adapter calls, ``scorer_metadata`` and
``query_variant``, and returns what client 2.1.0 builds from a response: ``.X`` raw
scores, ``.layers["quantiles"]``, ``.var`` track metadata and ``.obs`` rows. The
values are made up from the variant ID.
"""

import hashlib
import threading
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import anndata
import numpy as np
import pandas as pd
from alphagenome.atlas import atlas
from alphagenome.data import genome

_GENE_LEVEL = ("RNA_SEQ", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
_CURIES = ("CL:0000236", "CL:0000084", "CL:0000182")  # the groups of the mini bundle
_BIOSAMPLES = ("B cell", "T cell", "hepatocyte")


def make_anndata(
    x: Sequence[Sequence[float]] | np.ndarray,
    quantiles: Sequence[Sequence[float]] | np.ndarray | None,
    var: pd.DataFrame | None = None,
) -> anndata.AnnData:
    """An AnnData of ``(rows, tracks)`` scores, with or without the quantile layer."""
    values = np.asarray(x, dtype=np.float32)
    layers = None if quantiles is None else {"quantiles": np.asarray(quantiles, dtype=np.float32)}
    if var is None:
        var = pd.DataFrame(index=pd.Index([str(i) for i in range(values.shape[1])]))
    return anndata.AnnData(X=values, var=var, layers=layers)


def track_metadata(scorer: str, n_tracks: int) -> pd.DataFrame:
    """Track metadata with the column names of the client."""
    rows: list[dict[str, Any]] = []
    for i in range(n_tracks):
        row: dict[str, Any] = {
            "name": f"{scorer} track {i}",
            "strand": ".",
            "Assay title": f"{scorer} assay",
            "ontology_curie": _CURIES[i % 3],
            "biosample_name": _BIOSAMPLES[i % 3],
        }
        if scorer.startswith("CHIP_TF"):
            row["transcription_factor"] = f"TF{i}"
        if scorer.startswith("CHIP_HISTONE"):
            row["histone_mark"] = "H3K27ac"
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index([str(i) for i in range(n_tracks)]))


class StubAtlasClient:
    """``scorers`` maps each scorer name of the service to its number of tracks.

    ``raises`` variants raise their exception. ``omit`` maps a variant to the scorers
    that the response leaves out, and ``no_rows`` lists gene-level scorers that answer
    with no gene. ``calls`` and ``requested`` record what was asked.
    """

    def __init__(
        self,
        scorers: Mapping[str, int],
        raises: Mapping[str, BaseException] | None = None,
        omit: Mapping[str, Collection[str]] | None = None,
        no_rows: Collection[str] = (),
        metadata_raises: BaseException | None = None,
    ) -> None:
        self.raises = dict(raises or {})
        self.omit = dict(omit or {})
        self.no_rows = frozenset(no_rows)
        self.metadata_raises = metadata_raises
        self.metadata = {
            name: atlas.ScorerMetadata(
                name=name, is_signed=True, track_metadata=track_metadata(name, n)
            )
            for name, n in scorers.items()
        }
        self.calls: list[str] = []
        self.requested: set[tuple[str, ...]] = set()
        self.metadata_calls = 0
        self._lock = threading.Lock()

    def scorer_metadata(self) -> Mapping[str, atlas.ScorerMetadata]:
        self.metadata_calls += 1
        if self.metadata_raises is not None:
            raise self.metadata_raises
        return self.metadata

    def query_variant(
        self, variant: genome.Variant, *, requested_scorers: Sequence[str]
    ) -> Mapping[str, anndata.AnnData]:
        variant_id = (
            f"{variant.chromosome}:{variant.position}:"
            f"{variant.reference_bases}:{variant.alternate_bases}"
        )
        with self._lock:
            self.calls.append(variant_id)
            self.requested.add(tuple(requested_scorers))
        if variant_id in self.raises:
            raise self.raises[variant_id]
        digest = hashlib.sha256(variant_id.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        response: dict[str, anndata.AnnData] = {}
        for name in requested_scorers:
            if name in self.omit.get(variant_id, ()):
                continue
            var = self.metadata[name].track_metadata.copy()
            rows = 0 if name in self.no_rows else 3 if name in _GENE_LEVEL else 1
            quantiles = rng.uniform(-1, 1, (rows, len(var)))
            response[name] = make_anndata(quantiles * 2, quantiles, var)
        return response
