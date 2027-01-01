"""The on-disk cache of lookups: one SQLite file, kept between runs.

A row is one variant of one ``(backend, model_version, scorer_hash)``. ``meta`` is
JSON with ``avi`` and the block layout ``[scorer, n_tracks, has_quantile]``;
``payload`` is the zstd-compressed little-endian float32 values of the blocks in
that order, the raw scores of a block before its quantiles. Only scores are
written: no error text, no key and no request header.
"""

import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np
import zstandard
from numpy.typing import NDArray

from epispectra.m2.backend import ScorerBlock, VariantScores

_COMMIT_EVERY = 200
_IDS_PER_QUERY = 500
_KEY = "backend = ? AND model_version = ? AND scorer_hash = ?"
_CREATE = """
CREATE TABLE IF NOT EXISTS lookups (
    backend TEXT NOT NULL,
    model_version TEXT NOT NULL,
    scorer_hash TEXT NOT NULL,
    variant_id TEXT NOT NULL,
    status TEXT NOT NULL,
    meta TEXT NOT NULL,
    payload BLOB NOT NULL,
    PRIMARY KEY (backend, model_version, scorer_hash, variant_id)
)
"""
_FLOAT = np.dtype("<f4")


class LookupCache:
    """The cached lookups of one backend, model version and scorer set.

    ``put`` commits every 200 stored variants and ``close`` commits the rest.
    ``error`` results are not stored, so that they are asked for again.
    """

    def __init__(self, path: Path, backend: str, model_version: str, scorer_hash: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._key = (backend, model_version, scorer_hash)
        self._db = sqlite3.connect(path)
        self._db.execute(_CREATE)
        self._pending = 0
        self._hits = 0
        self._misses = 0

    def get_many(self, variant_ids: Sequence[str]) -> dict[str, VariantScores]:
        """The cached results among ``variant_ids``, in their order."""
        wanted = list(dict.fromkeys(variant_ids))
        found: dict[str, VariantScores] = {}
        for start in range(0, len(wanted), _IDS_PER_QUERY):
            chunk = wanted[start : start + _IDS_PER_QUERY]
            marks = ",".join("?" * len(chunk))
            rows = self._db.execute(
                "SELECT variant_id, status, meta, payload FROM lookups "
                f"WHERE {_KEY} AND variant_id IN ({marks})",
                (*self._key, *chunk),
            )
            for row in rows:
                found[row[0]] = _decode(*row)
        self._hits += len(found)
        self._misses += len(wanted) - len(found)
        return {variant_id: found[variant_id] for variant_id in wanted if variant_id in found}

    def put(self, scores: VariantScores) -> None:
        if scores.status == "error":
            return
        meta, payload = _encode(scores)
        self._db.execute(
            "INSERT OR REPLACE INTO lookups VALUES (?, ?, ?, ?, ?, ?, ?)",
            (*self._key, scores.variant_id, scores.status, meta, payload),
        )
        self._pending += 1
        if self._pending >= _COMMIT_EVERY:
            self._commit()

    def stats(self) -> dict[str, int]:
        """``hits`` and ``misses`` of this object's reads; ``rows`` stored under its key."""
        (rows,) = self._db.execute(
            f"SELECT COUNT(*) FROM lookups WHERE {_KEY}", self._key
        ).fetchone()
        return {"hits": self._hits, "misses": self._misses, "rows": rows}

    def close(self) -> None:
        """Commit and release the file; calling it again does nothing."""
        if self._pending:
            self._commit()
        self._db.close()

    def _commit(self) -> None:
        self._db.commit()
        self._pending = 0


def _encode(scores: VariantScores) -> tuple[str, bytes]:
    layout: list[tuple[str, int, bool]] = []
    parts: list[bytes] = []
    for block in scores.blocks:
        raw = np.asarray(block.raw, dtype=_FLOAT)
        quantile = None if block.quantile is None else np.asarray(block.quantile, dtype=_FLOAT)
        if raw.ndim != 1 or (quantile is not None and quantile.shape != raw.shape):
            raise ValueError(
                f"{scores.variant_id}: scorer {block.scorer!r} does not have one raw and "
                "one quantile value per track"
            )
        layout.append((block.scorer, raw.size, quantile is not None))
        parts.append(raw.tobytes())
        if quantile is not None:
            parts.append(quantile.tobytes())
    # avi is kept in the JSON: SQLite would turn a NaN in a REAL column into NULL.
    avi = None if scores.avi is None else float(scores.avi)
    meta = json.dumps({"avi": avi, "blocks": layout})
    return meta, zstandard.ZstdCompressor().compress(b"".join(parts))


def _decode(
    variant_id: str, status: Literal["ok", "not_in_backend"], meta: str, payload: bytes
) -> VariantScores:
    info: dict[str, Any] = json.loads(meta)
    values = np.frombuffer(zstandard.ZstdDecompressor().decompress(payload), dtype=_FLOAT)
    offset = 0

    def take(count: int) -> NDArray[np.float32]:
        nonlocal offset
        part = values[offset : offset + count].astype(np.float32)  # a writable copy
        offset += count
        return part

    blocks = tuple(
        ScorerBlock(scorer, take(count), take(count) if has_quantile else None)
        for scorer, count, has_quantile in info["blocks"]
    )
    return VariantScores(variant_id, status, blocks, avi=info["avi"])
