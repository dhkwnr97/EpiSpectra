"""What every ``SequenceBackend`` has to do; the tests of each backend call this."""

from collections import Counter
from collections.abc import Sequence

import numpy as np

from epispectra.m2.backend import SequenceBackend, VariantScores

_TRACK_COLUMNS = {
    "scorer",
    "track_index",
    "track_id",
    "output_type",
    "biosample",
    "ontology_curie",
    "assay",
    "target",
    "strand",
}


def check_backend_contract(backend: SequenceBackend, variant_ids: Sequence[str]) -> None:
    """Fail with an ``AssertionError`` if ``backend`` breaks the interface.

    Every variant is scored twice, and both runs have to give the same values.
    """
    table = backend.track_table().frame
    assert set(table.columns) >= _TRACK_COLUMNS, "track table columns"
    sizes: dict[str, int] = {}
    for scorer, part in table.group_by("scorer"):
        index = sorted(part["track_index"].to_list())
        assert index == list(range(part.height)), f"{scorer[0]}: track_index is not 0..n-1"
        sizes[str(scorer[0])] = part.height

    first = _by_id(list(backend.score_variants(variant_ids)), variant_ids)
    second = _by_id(list(backend.score_variants(variant_ids)), variant_ids)
    for variant_id, scores in first.items():
        assert scores.status in ("ok", "not_in_backend", "error"), variant_id
        if scores.status != "ok":
            assert scores.blocks == () and scores.avi is None, variant_id
        else:
            names = sorted(block.scorer for block in scores.blocks)
            assert names == sorted(sizes), f"{variant_id}: one block per scorer"
        for block in scores.blocks:
            assert block.raw.dtype == np.float32, block.scorer
            assert block.raw.shape == (sizes[block.scorer],), block.scorer
            if block.quantile is not None:
                assert block.quantile.dtype == np.float32, block.scorer
                assert block.quantile.shape == block.raw.shape, block.scorer
        if not backend.has_avi:
            assert scores.avi is None, variant_id
        _assert_same(scores, second[variant_id])


def _by_id(results: list[VariantScores], variant_ids: Sequence[str]) -> dict[str, VariantScores]:
    """The results by variant; there has to be exactly one for each input."""
    assert Counter(r.variant_id for r in results) == Counter(variant_ids), "one result per input"
    return {r.variant_id: r for r in results}


def _assert_same(a: VariantScores, b: VariantScores) -> None:
    assert (a.status, len(a.blocks)) == (b.status, len(b.blocks)), a.variant_id
    assert np.array_equal(
        np.array(np.nan if a.avi is None else a.avi),
        np.array(np.nan if b.avi is None else b.avi),
        equal_nan=True,
    ), a.variant_id
    for x, y in zip(a.blocks, b.blocks, strict=True):
        assert x.scorer == y.scorer, a.variant_id
        assert np.array_equal(x.raw, y.raw, equal_nan=True), a.variant_id
        assert (x.quantile is None) == (y.quantile is None), a.variant_id
        if x.quantile is not None and y.quantile is not None:
            assert np.array_equal(x.quantile, y.quantile, equal_nan=True), a.variant_id
