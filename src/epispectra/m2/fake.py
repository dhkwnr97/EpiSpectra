"""A backend with made-up, reproducible scores, for tests and for runs without the service."""

import hashlib
from collections.abc import Collection, Iterator, Mapping, Sequence

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.m2.atlas import parse_variant_id
from epispectra.m2.backend import (
    SCORER_OUTPUT_TYPE,
    BackendAuthError,
    ScorerBlock,
    TrackTable,
    VariantScores,
)
from epispectra.m2.live import LiveError, RefPrediction

# The ontology terms of the groups of the synthetic bundle; another group gets a made-up one.
_ONTOLOGY = {"b_cell": "CL:0000236", "t_cell": "CL:0000084", "hepatocyte": "CL:0000182"}
_HISTONE_TARGETS = ("H3K27ac", "H3K4me1", "H3K4me3", "H3K27me3")


class FakeBackend:
    """A ``SequenceBackend`` whose scores come from ``sha256(seed, variant_id)``.

    There is one scorer per name in ``SCORER_OUTPUT_TYPE``, each with
    ``tracks_per_scorer`` tracks that go through ``groups`` in turn. Quantiles are
    between -1 and 1 and have the sign of the raw score.

    ``missing`` variants are ``not_in_backend``. A variant in ``fail`` is an
    ``error`` that many times. After ``fail_after`` processed variants every
    variant is an ``error``, as when the network is gone.
    """

    name = "fake"

    def __init__(
        self,
        seed: int = 0,
        tracks_per_scorer: int = 6,
        groups: Sequence[str] = ("b_cell", "t_cell", "hepatocyte"),
        missing: Collection[str] = (),
        fail: Mapping[str, int] | None = None,
        fail_after: int | None = None,
        has_avi: bool = True,
    ) -> None:
        self.seed = seed
        self.model_version = f"fake-1-seed{seed}"
        self.has_avi = has_avi
        self.calls = 0
        self._missing = frozenset(missing)
        self._fail = dict(fail or {})
        self._fail_after = fail_after
        self._planted_avi: dict[str, float] = {}
        self._planted: dict[str, dict[tuple[str, str], float]] = {}
        self._table = _track_table(tracks_per_scorer, groups)
        # The track that plant() sets: the first one of each scorer and biosample.
        self._first: dict[tuple[str, str], int] = {}
        for scorer, index, biosample in self._table.frame.select(
            "scorer", "track_index", "biosample"
        ).iter_rows():
            self._first.setdefault((scorer, biosample), index)
        self._n_tracks = tracks_per_scorer

    def track_table(self) -> TrackTable:
        return self._table

    def plant(
        self,
        variant_id: str,
        *,
        avi: float | None = None,
        quantiles: Mapping[tuple[str, str], float] | None = None,
    ) -> None:
        """Fix some scores of a variant; the others stay as they were.

        A ``(scorer, biosample)`` key sets the first track of that pair, its
        quantile and its raw score both to the value.
        """
        if avi is not None:
            if not self.has_avi:
                raise ValueError("this backend has no avi")
            self._planted_avi[variant_id] = avi
        for key, value in (quantiles or {}).items():
            if key not in self._first:
                raise ValueError(f"no track for {key}")
            self._planted.setdefault(variant_id, {})[key] = value

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        for variant_id in variant_ids:
            network_lost = self._fail_after is not None and self.calls >= self._fail_after
            self.calls += 1
            if network_lost:
                yield _error(variant_id, "connection lost")
            elif self._fail.get(variant_id, 0) > 0:
                self._fail[variant_id] -= 1
                yield _error(variant_id, "request failed")
            elif variant_id in self._missing:
                yield VariantScores(variant_id, "not_in_backend")
            else:
                yield self._scores(variant_id)

    def _scores(self, variant_id: str) -> VariantScores:
        digest = hashlib.sha256(f"{self.seed}\0{variant_id}".encode()).digest()
        rng = np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))
        avi = float(rng.random())
        planted = self._planted.get(variant_id, {})
        blocks: list[ScorerBlock] = []
        for scorer in SCORER_OUTPUT_TYPE:
            quantile = rng.uniform(-1.0, 1.0, self._n_tracks).astype(np.float32)
            raw = (quantile * rng.uniform(0.5, 2.0, self._n_tracks)).astype(np.float32)
            for (name, biosample), value in planted.items():
                if name == scorer:
                    index = self._first[(name, biosample)]
                    quantile[index] = raw[index] = value
            blocks.append(ScorerBlock(scorer, raw, quantile))
        if not self.has_avi:
            return VariantScores(variant_id, "ok", tuple(blocks))
        return VariantScores(
            variant_id, "ok", tuple(blocks), avi=self._planted_avi.get(variant_id, avi)
        )


FIRST = "__first__"  # in ``fail_ism`` and ``fail_ref``: the first request fails


class FakeLiveBackend(FakeBackend):
    """A ``LiveBackend`` with made-up values, as ``FakeBackend`` is an Atlas.

    It scores like ``FakeBackend`` (a function of the seed and the variant ID), has no
    AVI, and adds ``ism`` and ``predict_reference``, whose values are functions of the
    seed and of what is asked. Nothing is sent anywhere.

    Failure switches: ``fail_ism`` holds variant IDs whose mutagenesis raises
    ``LiveError``, and ``FIRST`` for the first mutagenesis request made; ``fail_ref``
    holds ``"chrom:center"`` of reference predictions that raise, and ``FIRST``;
    ``refuse_key`` makes every request raise ``BackendAuthError``.

    ``resolution`` is the bp per bin of a reference prediction. ``ism_calls`` and
    ``ref_calls`` list the requests made, refused and failed ones included.
    """

    name = "live"

    def __init__(
        self,
        seed: int = 0,
        *,
        fail_ism: Collection[str] = (),
        fail_ref: Collection[str] = (),
        refuse_key: bool = False,
        resolution: int = 128,
        **kwargs: object,
    ) -> None:
        kwargs.setdefault("has_avi", False)
        super().__init__(seed=seed, **kwargs)  # pyright: ignore[reportArgumentType]
        if resolution < 1:
            raise ValueError("resolution must be at least 1")
        self.model_version = f"fake-live-1-seed{seed}"
        self.fail_ism = frozenset(fail_ism)
        self.fail_ref = frozenset(fail_ref)
        self.refuse_key = refuse_key
        self.resolution = resolution
        self.ism_calls: list[str] = []
        self.ref_calls: list[tuple[str, int]] = []

    def score_variants(self, variant_ids: Sequence[str]) -> Iterator[VariantScores]:
        if self.refuse_key:
            raise BackendAuthError("the key was refused")
        return super().score_variants(variant_ids)

    def ism(
        self, variant_id: str, scorer: str, track_index: int, flank: int = 10
    ) -> NDArray[np.float32]:
        """Made-up ``(2 * flank + 1, 4)`` values; the reference base of the variant has 0."""
        first = not self.ism_calls
        self.ism_calls.append(variant_id)
        if self.refuse_key:
            raise BackendAuthError("the key was refused")
        if variant_id in self.fail_ism or (first and FIRST in self.fail_ism):
            raise LiveError("the mutagenesis request failed")
        _, pos, ref, _ = parse_variant_id(variant_id)
        sizes = self._table.frame.filter(pl.col("scorer") == scorer).height
        if not 0 <= track_index < sizes:
            raise ValueError(f"scorer {scorer!r} has {sizes} tracks, not a track {track_index}")
        if flank < 0 or pos - 1 - flank < 0:
            raise ValueError(f"{variant_id}: the window does not fit the chromosome")
        rng = _rng(self.seed, "ism", variant_id, scorer, str(track_index))
        values = rng.normal(0.0, 0.5, (2 * flank + 1, 4)).astype(np.float32)
        base = "ACGT".find(ref[0])
        if base >= 0:
            values[flank, base] = 0.0
        return values

    def predict_reference(
        self,
        chrom: str,
        center: int,
        ontology_curies: Sequence[str],
        width: int = 1_048_576,
    ) -> RefPrediction:
        """Made-up accessibility of the ``width`` bp around ``center``, of the tracks asked."""
        first = not self.ref_calls
        self.ref_calls.append((chrom, center))
        if self.refuse_key:
            raise BackendAuthError("the key was refused")
        if f"{chrom}:{center}" in self.fail_ref or (first and FIRST in self.fail_ref):
            raise LiveError("the prediction request failed")
        if width < self.resolution or width % self.resolution:
            raise ValueError(f"width {width} is not a multiple of the resolution")
        frame = self._table.frame.filter(
            (pl.col("output_type") == "accessibility")
            & pl.col("ontology_curie").is_in(list(ontology_curies))
        )
        tracks = frame.select("track_id", "assay", "ontology_curie")
        rng = _rng(self.seed, "ref", chrom, str(center))
        values = rng.random((width // self.resolution, frame.height), dtype=np.float32)
        # The interval is centred as ``Interval.resize`` does it.
        start = center - 1 - width // 2
        return RefPrediction(chrom, start, start + width, self.resolution, tracks, values)


def _rng(seed: int, *parts: str) -> np.random.Generator:
    digest = hashlib.sha256("\0".join((str(seed), *parts)).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(digest, "big")))


def _error(variant_id: str, message: str) -> VariantScores:
    return VariantScores(variant_id, "error", error=message)


def _track_table(tracks_per_scorer: int, groups: Sequence[str]) -> TrackTable:
    rows: list[dict[str, object]] = []
    for scorer, output_type in SCORER_OUTPUT_TYPE.items():
        for index in range(tracks_per_scorer):
            group = groups[index % len(groups)]
            target = None
            if output_type == "histone":
                target = _HISTONE_TARGETS[index % len(_HISTONE_TARGETS)]
            elif output_type == "tf_binding":
                target = f"TF{index}"
            rows.append(
                {
                    "scorer": scorer,
                    "track_index": index,
                    "track_id": f"{scorer}:{index}",
                    "output_type": output_type,
                    "biosample": group,
                    "ontology_curie": _ONTOLOGY.get(group, f"FAKE:{group}"),
                    "assay": scorer,
                    "target": target,
                    "strand": ".",
                }
            )
    schema = {name: pl.String for name in rows[0]} | {"track_index": pl.UInt32}
    return TrackTable(pl.DataFrame(rows, schema=schema))
