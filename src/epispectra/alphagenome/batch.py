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
from pathlib import Path

import polars as pl
from tqdm.auto import tqdm

from epispectra.alphagenome.cache import read_or_compute
from epispectra.alphagenome.client import AlphaGenomeClient
from epispectra.alphagenome.modalities import (
    CANONICAL_AG_MODALITIES,
    validate_modalities,
)
from epispectra.alphagenome.scores_cache import (
    build_schema_from_cache,
    read_or_compute_scores,
    scores_exist,
    write_schema_manifest,
)
from epispectra.util.logging import get_logger
from epispectra.util.paths import AG_SCORES_CACHE_ROOT

_LOG = get_logger(__name__)


@dataclass(frozen=True)
class PrecomputeTask:
    variant_id: str
    tissue: str


@dataclass(frozen=True)
class BatchProgress:
    r"""Outcome of a single (variant, tissue) cache attempt."""

    variant_id: str
    tissue: str
    status: str  # "cached", "computed", "failed"
    modalities: tuple[str, ...]
    elapsed_s: float
    error: str | None = None


def precompute_batch(
    variants: pl.DataFrame | Iterable[str],
    tissues: tuple[str, ...],
    client: AlphaGenomeClient,
    modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    n_workers: int = 2,
    skip_existing: bool = True,
    sleep_between_s: float = 0.0,
    progress: bool = True,
    root: Path | None = None,
    out_zarr: Path | None = None,
    cache_root: Path | None = None,
    cache_schema: str = "effect_only",
    store_ref_alt: bool = False,
    save_ref_alt: bool = False,
    case_a: bool = False,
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
    modalities = validate_modalities(modalities)
    if isinstance(variants, pl.DataFrame):
        if "variant_id" not in variants.columns:
            raise KeyError("variants DataFrame must have a `variant_id` column")
        raw_variant_ids = variants["variant_id"].to_list()
    else:
        raw_variant_ids = list(variants)

    n_input_variant_ids = len(raw_variant_ids)
    variant_ids = list(dict.fromkeys(str(v) for v in raw_variant_ids))
    n_duplicate_variant_ids = n_input_variant_ids - len(variant_ids)

    if n_duplicate_variant_ids > 0:
        _LOG.warning(
            "Dropped %d duplicate variant_id rows before AlphaGenome precompute "
            "(%d input rows -> %d unique variants).",
            n_duplicate_variant_ids,
            n_input_variant_ids,
            len(variant_ids),
        )

    client.validate_tissues(tissues, modalities)
    resolved_root = root or out_zarr or cache_root

    if cache_schema in {"ref_alt_delta", "case_a_ref_alt_delta"}:
        resolved_schema = "case_a_ref_alt_delta"
    elif cache_schema in {"delta_only", "effect_only"}:
        resolved_schema = "effect_only"
    else:
        raise ValueError(
            "cache_schema must be one of "
            "{'ref_alt_delta', 'case_a_ref_alt_delta', 'delta_only', 'effect_only'}, "
            f"got {cache_schema!r}"
        )

    if case_a and resolved_schema != "case_a_ref_alt_delta":
        raise ValueError("case_a=True requires cache_schema='ref_alt_delta'.")

    if resolved_schema == "effect_only" and (store_ref_alt or save_ref_alt):
        raise ValueError(
            "delta_only/effect_only cache cannot store REF/ALT. "
            "Set store_ref_alt=False and save_ref_alt=False."
        )

    if resolved_schema == "case_a_ref_alt_delta" and not (store_ref_alt or save_ref_alt or case_a):
        raise ValueError(
            "ref_alt_delta cache requires store_ref_alt=True, save_ref_alt=True, or case_a=True."
        )

    pairs: list[tuple[str, str]] = [(vid, tis) for vid in variant_ids for tis in tissues]
    _LOG.info(
        "AlphaGenome batch: %d variants x %d tissues = %d calls, n_workers=%d",
        len(variant_ids),
        len(tissues),
        len(pairs),
        n_workers,
    )

    out: list[BatchProgress] = []

    def _one(vid: str, tissue: str) -> BatchProgress:
        t0 = time.time()
        try:
            from epispectra.alphagenome.cache import ALPHAGENOME_CACHE_ROOT, cache_exists

            cache_root_path = resolved_root or ALPHAGENOME_CACHE_ROOT

            already = all(
                cache_exists(
                    vid,
                    tissue,
                    client.model_version,
                    m,
                    root=cache_root_path,
                    cache_schema=resolved_schema,
                )
                for m in modalities
            )
            if skip_existing and already:
                return BatchProgress(
                    variant_id=vid,
                    tissue=tissue,
                    status="cached",
                    modalities=modalities,
                    elapsed_s=time.time() - t0,
                )
            read_or_compute(
                client,
                vid,
                tissue,
                modalities=modalities,
                root=cache_root_path,
                cache_schema=resolved_schema,
            )
            if sleep_between_s > 0:
                time.sleep(sleep_between_s)
            return BatchProgress(
                variant_id=vid,
                tissue=tissue,
                status="computed",
                modalities=modalities,
                elapsed_s=time.time() - t0,
            )
        except Exception as exc:
            _LOG.error("AG batch failure %s @ %s: %s", vid, tissue, exc)
            return BatchProgress(
                variant_id=vid,
                tissue=tissue,
                status="failed",
                modalities=modalities,
                elapsed_s=time.time() - t0,
                error=str(exc),
            )

    if n_workers <= 1:
        iterator = pairs
        if progress:
            iterator = tqdm(
                pairs,
                total=len(pairs),
                desc="AlphaGenome precompute",
                unit="variant*tissue",
                dynamic_ncols=True,
                mininterval=1.0,
                smoothing=0.05,
            )
        for vid, tis in iterator:
            out.append(_one(vid, tis))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_one, vid, tis) for vid, tis in pairs]
            iterator = as_completed(futures)
            if progress:
                iterator = tqdm(
                    iterator,
                    total=len(futures),
                    desc="AlphaGenome precompute",
                    unit="variant*tissue",
                    dynamic_ncols=True,
                    mininterval=1.0,
                    smoothing=0.05,
                )
            for fut in iterator:
                out.append(fut.result())

    n_cached = sum(1 for p in out if p.status == "cached")
    n_computed = sum(1 for p in out if p.status == "computed")
    n_failed = sum(1 for p in out if p.status == "failed")
    _LOG.info(
        "AlphaGenome batch done: cached=%d, computed=%d, failed=%d",
        n_cached,
        n_computed,
        n_failed,
    )
    return out


def precompute_scores_batch(
    variants: pl.DataFrame | Iterable[str],
    tissues: tuple[str, ...],
    client: AlphaGenomeClient,
    modalities: tuple[str, ...] = CANONICAL_AG_MODALITIES,
    n_workers: int = 2,
    skip_existing: bool = True,
    sleep_between_s: float = 0.0,
    progress: bool = True,
    root: Path = AG_SCORES_CACHE_ROOT,
) -> list[BatchProgress]:
    r"""Cache-aware bulk AlphaGenome **variant scoring** (v0.3.3 "Tier S").

    Mirrors :func:`precompute_batch` but calls ``score_variant`` (via
    :func:`scores_cache.read_or_compute_scores`) and writes the small per-pair
    Tier S score parquet rather than the ref/alt/delta Zarr. After all pairs are
    processed, the per-tissue schema manifest is (re)built from the cache so the
    feature assembler has a fixed column list.

    This is a *separate* cache from :func:`precompute_batch`: the latter (still
    required for AGW and the graph lens) caches the full δ_m arrays; this caches
    the position-collapsed scorer scalars consumed directly by L5.
    """
    modalities = validate_modalities(modalities)
    if isinstance(variants, pl.DataFrame):
        if "variant_id" not in variants.columns:
            raise KeyError("variants DataFrame must have a `variant_id` column")
        raw_variant_ids = variants["variant_id"].to_list()
    else:
        raw_variant_ids = list(variants)

    variant_ids = list(dict.fromkeys(str(v) for v in raw_variant_ids))
    client.validate_tissues(tissues, modalities)

    pairs: list[tuple[str, str]] = [(vid, tis) for vid in variant_ids for tis in tissues]
    _LOG.info(
        "AlphaGenome Tier S scoring batch: %d variants x %d tissues = %d calls, n_workers=%d",
        len(variant_ids),
        len(tissues),
        len(pairs),
        n_workers,
    )

    out: list[BatchProgress] = []

    def _one(vid: str, tissue: str) -> BatchProgress:
        t0 = time.time()
        try:
            if skip_existing and scores_exist(vid, tissue, client.model_version, root):
                return BatchProgress(
                    variant_id=vid,
                    tissue=tissue,
                    status="cached",
                    modalities=modalities,
                    elapsed_s=time.time() - t0,
                )
            read_or_compute_scores(client, vid, tissue, modalities=modalities, root=root)
            if sleep_between_s > 0:
                time.sleep(sleep_between_s)
            return BatchProgress(
                variant_id=vid,
                tissue=tissue,
                status="computed",
                modalities=modalities,
                elapsed_s=time.time() - t0,
            )
        except Exception as exc:
            _LOG.error("AG Tier S scoring failure %s @ %s: %s", vid, tissue, exc)
            return BatchProgress(
                variant_id=vid,
                tissue=tissue,
                status="failed",
                modalities=modalities,
                elapsed_s=time.time() - t0,
                error=str(exc),
            )

    if n_workers <= 1:
        iterator = pairs
        if progress:
            iterator = tqdm(pairs, total=len(pairs), desc="AlphaGenome Tier S", unit="variant*tissue")
        for vid, tis in iterator:
            out.append(_one(vid, tis))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as ex:
            futures = [ex.submit(_one, vid, tis) for vid, tis in pairs]
            completed = as_completed(futures)
            if progress:
                completed = tqdm(
                    completed,
                    total=len(futures),
                    desc="AlphaGenome Tier S",
                    unit="variant*tissue",
                )
            for fut in completed:
                out.append(fut.result())

    # Rebuild the per-tissue schema manifest from whatever is now cached.
    for tissue in tissues:
        columns = build_schema_from_cache(tissue, client.model_version, root)
        if columns:
            write_schema_manifest(columns, tissue, client.model_version, root)
        else:
            _LOG.warning(
                "Tier S schema for tissue=%s is empty after scoring batch (no cached scores).",
                tissue,
            )

    n_cached = sum(1 for p in out if p.status == "cached")
    n_computed = sum(1 for p in out if p.status == "computed")
    n_failed = sum(1 for p in out if p.status == "failed")
    _LOG.info(
        "AlphaGenome Tier S batch done: cached=%d, computed=%d, failed=%d",
        n_cached,
        n_computed,
        n_failed,
    )
    return out
