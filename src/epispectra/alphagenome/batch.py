r"""Resumable batched AlphaGenome pre-compute.

For ~10 k variants x 3 tissues x 4 modalities = 30 k API calls. We make each
call cache-aware (`read_or_compute`) so re-running after a crash skips already-
cached entries. Optional parallelism: AlphaGenome API rate limits are the
binding constraint, so we cap `n_workers` low and let users tune.

This module never downloads raw data — it consumes the variant universe parquet
produced by `scripts/build_variant_universe.py` and writes Zarr stores.
"""

from __future__ import annotations

import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass

import polars as pl

from epispectra.alphagenome.cache import read_or_compute
from epispectra.alphagenome.client import AlphaGenomeClient
from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class BatchProgress:
    r"""Outcome of a single (variant, tissue) cache attempt."""

    variant_id: str
    tissue: str
    status: str          # "cached", "computed", "failed"
    modalities: tuple[str, ...]
    elapsed_s: float
    error: str | None = None


def precompute_batch(
    variants: pl.DataFrame | Iterable[str],
    tissues: tuple[str, ...],
    client: AlphaGenomeClient,
    modalities: tuple[str, ...] = ("rna", "atac", "h3k27ac", "contact"),
    n_workers: int = 2,
    skip_existing: bool = True,
    sleep_between_s: float = 0.0,
) -> list[BatchProgress]:
    r"""Cache-aware bulk AlphaGenome pre-compute.

    Parameters
    ----------
    variants:
        Polars DataFrame with a `variant_id` column, OR a plain iterable of
        canonical `variant_id` strings.
    tissues:
        Tuple of EpiSpectra tissue labels (must each be in the client's
        tissue_ontology config).
    client:
        Initialized `AlphaGenomeClient`.
    modalities:
        Per-call modalities. Default = the four blueprint-canonical ones.
    n_workers:
        ThreadPool size. Keep this small (default `2`) — AlphaGenome API rate
        limits dominate; threads mostly hide gRPC tail latency.
    skip_existing:
        If True, do NOT call `read_or_compute` when all four Zarr stores
        already exist. The cache check itself is cheap, so this only saves
        the per-call overhead of the function.
    sleep_between_s:
        Optional throttle between calls (per worker). Useful if you hit
        sustained rate limits.

    Returns
    -------
    list[BatchProgress]
        One row per (variant, tissue) attempted. `status` ∈
        `{"cached", "computed", "failed"}`. The caller is responsible for
        persisting this report (e.g. to `intfiles/phase_1_ag_batch_log.tsv`).

    Notes
    -----
    Errors are caught per-task and surface in `BatchProgress.error` rather
    than aborting the whole batch — a 30 k-call batch should be resumable
    after any individual variant fails.
    """
    if isinstance(variants, pl.DataFrame):
        if "variant_id" not in variants.columns:
            raise KeyError("variants DataFrame must have a `variant_id` column")
        variant_ids = variants["variant_id"].to_list()
    else:
        variant_ids = list(variants)

    pairs: list[tuple[str, str]] = [
        (vid, tis) for vid in variant_ids for tis in tissues
    ]
    _LOG.info(
        "AlphaGenome batch: %d variants x %d tissues = %d calls, n_workers=%d",
        len(variant_ids), len(tissues), len(pairs), n_workers,
    )

    out: list[BatchProgress] = []

    def _one(vid: str, tissue: str) -> BatchProgress:
        t0 = time.time()
        try:
            from epispectra.alphagenome.cache import cache_exists  # noqa: PLC0415

            already = all(
                cache_exists(vid, tissue, client.model_version, m)
                for m in modalities
            )
            if skip_existing and already:
                return BatchProgress(
                    variant_id=vid, tissue=tissue, status="cached",
                    modalities=modalities, elapsed_s=time.time() - t0,
                )
            read_or_compute(client, vid, tissue, modalities=modalities)
            if sleep_between_s > 0:
                time.sleep(sleep_between_s)
            return BatchProgress(
                variant_id=vid, tissue=tissue, status="computed",
                modalities=modalities, elapsed_s=time.time() - t0,
            )
        except Exception as exc:
            _LOG.error("AG batch failure %s @ %s: %s", vid, tissue, exc)
            return BatchProgress(
                variant_id=vid, tissue=tissue, status="failed",
                modalities=modalities, elapsed_s=time.time() - t0,
                error=str(exc),
            )

    if n_workers <= 1:
        for vid, tis in pairs:
            out.append(_one(vid, tis))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_one, vid, tis) for vid, tis in pairs]
            for fut in as_completed(futures):
                out.append(fut.result())

    n_cached = sum(1 for p in out if p.status == "cached")
    n_computed = sum(1 for p in out if p.status == "computed")
    n_failed = sum(1 for p in out if p.status == "failed")
    _LOG.info(
        "AlphaGenome batch done: cached=%d, computed=%d, failed=%d",
        n_cached, n_computed, n_failed,
    )
    return out
