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
import grpc
import numpy as np
import pandas as pd
from alphagenome.atlas import atlas
from alphagenome.data import genome

_GENE_LEVEL = ("RNA_SEQ", "SPLICE_SITES", "SPLICE_SITE_USAGE", "SPLICE_JUNCTIONS")
_CURIES = ("CL:0000236", "CL:0000084", "CL:0000182")  # the groups of the mini bundle
_BIOSAMPLES = ("B cell", "T cell", "hepatocyte")

# The scorers that the service lists, with their numbers of tracks (probe of 2027-01-01).
_SIGNED = {
    "ATAC": 167,
    "DNASE": 305,
    "CHIP_HISTONE": 1116,
    "CHIP_TF": 1617,
    "RNA_SEQ": 371,
    "CAGE": 546,
    "PROCAP": 12,
    "SPLICE_SITES": 2,
    "SPLICE_SITE_USAGE": 367,
    "SPLICE_JUNCTIONS": 367,
}
_ACTIVE = ("ATAC", "DNASE", "CHIP_HISTONE", "CHIP_TF", "CAGE", "PROCAP", "RNA_SEQ")
_AVI = {"AVI_SCORE": 1, "AVI_SCORE_FEATURE_IMPORTANCE": 18, "AVI_SCORE_MODEL_FEATURES": 18}
SERVICE_SCORERS = (
    _SIGNED
    | {f"{name}_ACTIVE": _SIGNED[name] for name in _ACTIVE}
    | {"CONTACT_MAPS": 28, "POLYADENYLATION": 371}
    | _AVI
)
_UNSIGNED = ("AVI_SCORE", "AVI_SCORE_FEATURE_IMPORTANCE", *(f"{n}_ACTIVE" for n in _ACTIVE))
# These have no column but ``name`` and ``strand``.
_BARE = ("SPLICE_SITES", *_AVI)
# Which scorer has which of the further columns is a guess: the probe settles the set
# of columns, and that it differs between scorers.
_FURTHER: dict[str, tuple[str, ...]] = {
    "ATAC": ("biosample_life_stage", "nonzero_mean"),
    "DNASE": ("biosample_life_stage", "endedness", "nonzero_mean"),
    "CHIP_HISTONE": ("histone_mark", "endedness", "genetically_modified"),
    "CHIP_TF": ("transcription_factor", "genetically_modified"),
    "RNA_SEQ": ("gtex_tissue", "endedness", "nonzero_mean"),
    "SPLICE_SITE_USAGE": ("gtex_tissue",),
    "SPLICE_JUNCTIONS": ("gtex_tissue",),
}
_STRANDED = ("RNA_SEQ", "CAGE", "PROCAP", "SPLICE_SITES")  # the same name on both strands


class StubStatus(grpc.RpcError):
    """The error of a call that the client converts, with its status code."""

    def __init__(self, code: grpc.StatusCode = grpc.StatusCode.NOT_FOUND) -> None:
        super().__init__()
        self._code = code

    def code(self) -> grpc.StatusCode:
        return self._code

    def details(self) -> str:
        return "text of the service"


def make_anndata(
    x: Sequence[Sequence[float]] | np.ndarray,
    quantiles: Sequence[Sequence[float]] | np.ndarray | None,
    var: pd.DataFrame | None = None,
    obs: pd.DataFrame | None = None,
) -> anndata.AnnData:
    """An AnnData of ``(rows, tracks)`` scores, with or without the quantile layer."""
    values = np.asarray(x, dtype=np.float32)
    layers = None if quantiles is None else {"quantiles": np.asarray(quantiles, dtype=np.float32)}
    if var is None:
        var = pd.DataFrame(index=pd.Index([str(i) for i in range(values.shape[1])]))
    if obs is not None:
        obs = obs.set_axis(pd.Index([str(i) for i in range(len(obs))]))
    return anndata.AnnData(X=values, var=var, obs=obs, layers=layers)


def track_metadata(scorer: str, n_tracks: int) -> pd.DataFrame:
    """Track metadata with the columns that the scorer has in the service."""
    base = scorer.removesuffix("_ACTIVE")
    further = _FURTHER.get(base, ())
    rows: list[dict[str, Any]] = []
    for i in range(n_tracks):
        stranded = base in _STRANDED
        row: dict[str, Any] = {
            "name": f"{scorer} track {i // 2 if stranded else i}",
            "strand": "+-"[i % 2] if stranded else ".",
        }
        if scorer not in _BARE:
            row |= {
                "Assay title": f"{scorer} assay",
                "ontology_curie": _CURIES[i % 3],
                "biosample_name": _BIOSAMPLES[i % 3],
                "biosample_type": "primary_cell",
                "data_source": "encode",
            }
        if "transcription_factor" in further:
            row["transcription_factor"] = f"TF{i}"
        if "histone_mark" in further:
            row["histone_mark"] = "H3K27ac"
        if "biosample_life_stage" in further:
            row["biosample_life_stage"] = "adult"
        if "endedness" in further:
            row["endedness"] = "paired"
        if "nonzero_mean" in further:
            row["nonzero_mean"] = 0.5
        if "genetically_modified" in further:
            row["genetically_modified"] = False
        if "gtex_tissue" in further and i % 2:  # only the GTEx tracks have it
            row["gtex_tissue"] = "Liver"
        rows.append(row)
    return pd.DataFrame(rows, index=pd.Index([str(i) for i in range(n_tracks)]))


class StubAtlasClient:
    """``scorers`` maps each scorer name to its number of tracks; by default the service's.

    ``raises`` variants raise their exception; a ``ValueError`` of it is raised as the
    client raises what it converts from NOT_FOUND, from a gRPC error. A variant of
    ``conversion_errors`` raises its exception as it is, as the client's own conversion
    of a response does. ``omit`` maps a variant to the scorers
    that the response leaves out, and ``no_rows`` lists gene-level scorers that answer
    with no gene. ``calls`` and ``requested`` record what was asked.
    """

    def __init__(
        self,
        scorers: Mapping[str, int] | None = None,
        raises: Mapping[str, BaseException] | None = None,
        omit: Mapping[str, Collection[str]] | None = None,
        no_rows: Collection[str] = (),
        conversion_errors: Mapping[str, BaseException] | None = None,
        metadata_raises: BaseException | None = None,
    ) -> None:
        self.raises = dict(raises or {})
        self.omit = dict(omit or {})
        self.no_rows = frozenset(no_rows)
        self.conversion_errors = dict(conversion_errors or {})
        self.metadata_raises = metadata_raises
        self.metadata = {
            name: atlas.ScorerMetadata(
                name=name,
                is_signed=name not in _UNSIGNED,
                track_metadata=track_metadata(name, n),
            )
            for name, n in (SERVICE_SCORERS if scorers is None else scorers).items()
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
        if variant_id in self.conversion_errors:
            raise self.conversion_errors[variant_id]
        if variant_id in self.raises:
            error = self.raises[variant_id]
            if isinstance(error, ValueError) and error.__cause__ is None:
                raise error from StubStatus()
            raise error
        digest = hashlib.sha256(variant_id.encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest, "big"))
        response: dict[str, anndata.AnnData] = {}
        for name in requested_scorers:
            if name in self.omit.get(variant_id, ()):
                continue
            var = self.metadata[name].track_metadata.copy()
            rows = 0 if name in self.no_rows else 3 if name in _GENE_LEVEL else 1
            quantiles = rng.uniform(-1, 1, (rows, len(var)))
            if not self.metadata[name].is_signed:
                quantiles = np.abs(quantiles)
            # The AVI score is a quantile itself; the other raw scores are not.
            scale = 1 if name in _AVI else 2
            response[name] = make_anndata(quantiles * scale, quantiles, var)
        return response
