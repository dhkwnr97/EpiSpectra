"""The on-disk cache of lookups: one SQLite file, kept between runs.

A row is one variant of one ``(backend, model_version, scorer_hash)``. ``meta`` is
JSON with ``avi`` and the block layout ``[scorer, n_tracks, has_quantile]``;
``payload`` is the zstd-compressed little-endian float32 values of the blocks in
that order, the raw scores of a block before its quantiles. Only scores are
written: no error text, no key and no request header.

Runs share the file. Results are collected in memory and written in one short
transaction per batch, so no lock is held while a run waits for its backend.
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
# How long to wait for another run's batch before giving up.
_BUSY_TIMEOUT_S = 60.0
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
# status, meta, payload
_Row = tuple[Literal["ok", "not_in_backend"], str, bytes]


class LookupCache:
    """The cached lookups of one backend, model version and scorer set.

    Every 200th stored result writes the batch to the file and ``close`` writes the
    rest; ``get_many`` and ``stats`` include the results that are not yet written.
    ``error`` results are not stored, so that they are asked for again.
    """

    def __init__(self, path: Path, backend: str, model_version: str, scorer_hash: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._key = (backend, model_version, scorer_hash)
        self._db = sqlite3.connect(path, timeout=_BUSY_TIMEOUT_S)
        try:
            self._db.execute(_CREATE)
        except BaseException:
            self._db.close()
            raise
        self._unwritten: dict[str, _Row] = {}
        self._puts = 0  # since the last write
        self._closed = False
        self._hits = 0
        self._misses = 0

    def get_many(self, variant_ids: Sequence[str]) -> dict[str, VariantScores]:
        """The cached results among ``variant_ids``, in their order."""
        wanted = list(dict.fromkeys(variant_ids))
        rows = {v: self._unwritten[v] for v in wanted if v in self._unwritten}
        on_disk = self._select(
            "variant_id, status, meta, payload", [v for v in wanted if v not in rows]
        )
        rows |= {
            variant_id: (status, meta, payload) for variant_id, status, meta, payload in on_disk
        }
        self._hits += len(rows)
        self._misses += len(wanted) - len(rows)
        return {v: _decode(v, *rows[v]) for v in wanted if v in rows}

    def put(self, scores: VariantScores) -> None:
        """Store a result.

        A ``sqlite3.OperationalError`` says that the file stayed busy; the results
        are kept, and the next ``put`` or ``close`` writes them.
        """
        if self._closed:
            raise sqlite3.ProgrammingError("the cache is closed")
        if scores.status == "error":
            return
        self._unwritten[scores.variant_id] = (scores.status, *_encode(scores))
        self._puts += 1
        if self._puts >= _COMMIT_EVERY:
            self._write()

    def stats(self) -> dict[str, int]:
        """``hits`` and ``misses`` of this object's reads; ``rows`` stored under its key."""
        (rows,) = self._db.execute(
            f"SELECT COUNT(*) FROM lookups WHERE {_KEY}", self._key
        ).fetchall()[0]
        replaced = len(self._select("variant_id", list(self._unwritten)))
        rows += len(self._unwritten) - replaced
        return {"hits": self._hits, "misses": self._misses, "rows": rows}

    def close(self) -> None:
        """Write what is left and release the file; calling it again does nothing.

        The file is released even if the write fails, and then those results are lost.
        """
        try:
            self._write()
        finally:
            self._closed = True
            self._unwritten.clear()
            self._db.close()

    def _select(self, columns: str, variant_ids: list[str]) -> list[tuple[Any, ...]]:
        """The written rows of ``variant_ids`` under this key."""
        found: list[tuple[Any, ...]] = []
        for start in range(0, len(variant_ids), _IDS_PER_QUERY):
            chunk = variant_ids[start : start + _IDS_PER_QUERY]
            marks = ",".join("?" * len(chunk))
            # fetchall() ends the statement, and with it the read lock.
            found += self._db.execute(
                f"SELECT {columns} FROM lookups WHERE {_KEY} AND variant_id IN ({marks})",
                (*self._key, *chunk),
            ).fetchall()
        return found

    def _write(self) -> None:
        if not self._unwritten:
            return
        # One transaction: it commits, or rolls back and leaves the batch here.
        with self._db:
            self._db.executemany(
                "INSERT OR REPLACE INTO lookups VALUES (?, ?, ?, ?, ?, ?, ?)",
                [(*self._key, variant_id, *row) for variant_id, row in self._unwritten.items()],
            )
        self._unwritten.clear()
        self._puts = 0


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
