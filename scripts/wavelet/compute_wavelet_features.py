r"""Per-variant GPW + per-(variant, tissue) AGW producer (v0.3.2).

Computes the two Lens-1 wavelet feature parquets that ``assemble.py`` consumes:

* ``processed/wavelet/gpw.parquet`` — **one row per variant** (37 columns).
  Locus-once DWT decomposition + variant-many readout per v3_02 §2.2 and per
  연구자 C 의 2번째 글 ("GPW transform domain = locus, prediction row =
  variant"). 16 locus-broadcast cols (E_j×6 + H + jstar per signal ρ ∈ {β,π})
  + 12 variant-anchored cols (l_j×6 per signal) + 6 metadata + 3 provenance.
  Depth clamped at ``pywt.dwt_max_level(512, 8) = 6`` to avoid PyWavelets'
  boundary-effect warning at j > safe_max (v3_02 §2.2 nominally said j=1..9,
  but j=7,8,9 were boundary-degenerate — see ``docs/known_caveats.md
  §depth_clamp``).

* ``processed/wavelet/agw.parquet`` — one row per **(variant, tissue)** with
  17 * 4 = 68 cols + ID columns. Sourced from the AlphaGenome Zarr cache;
  supports both ``effect_only`` (delta only) and ``case_a_ref_alt_delta``
  (ref + alt + delta group) cache schemas. Missing modalities NaN-fill their
  17-column block. Depth clamped at ``pywt.dwt_max_level(1024, 8) = 7``.

Inputs
------
* ``--finemap-fits``   : path to ``processed/finemap/fits.parquet``
* ``--ag-cache-root``  : path to ``interim/zarr/alphagenome_cache``
* ``--model-version``  : AlphaGenome model version pin (cache-key segment)
* ``--variant-tissue`` : (optional) explicit parquet of (variant_id, tissue) pairs
                         to compute AGW for. If omitted, the script walks the
                         cache root and emits AGW for every cached pair.

CLI
---

uv run python scripts/wavelet/compute_wavelet_features.py \
  --finemap-fits   epispectra_data/processed/finemap/fits.parquet \
  --ag-cache-root  epispectra_data/interim/zarr/alphagenome_cache \
  --model-version  alphagenome-0.6.1 \
  --gpw-out        epispectra_data/processed/wavelet/gpw.parquet \
  --agw-out        epispectra_data/processed/wavelet/agw.parquet \
  --threads        8 \
  --max-memory-gb  13
"""

from __future__ import annotations

import os

# Must be set before importing numpy/scipy/sklearn/pandas or project modules
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_DYNAMIC": "FALSE",
    "OMP_DYNAMIC": "FALSE",
}

for key, value in _THREAD_ENV.items():
    os.environ.setdefault(key, value)

import re
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import typer
import zarr
from tqdm import tqdm

from epispectra.finemap.io import load_finemap_locus_posteriors
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import (
    AGW_FEATURES_PARQUET,
    ALPHAGENOME_CACHE_ROOT,
    FINEMAP_FITS_PARQUET,
    GPW_FEATURES_PARQUET,
)
from epispectra.wavelet.agw import (
    AGW_FEATURE_KEYS_PER_MODALITY,
    AGW_MODALITIES,
    agw_nan_block,
    compute_agw_features,
)
from epispectra.wavelet.gpw import (
    GPW_LOCUS_FEATURE_KEYS,
    GPW_REQUESTED_LEVEL,
    GPW_SAFE_MAX_LEVEL,
    GPW_VARIANT_FEATURE_KEYS,
    compute_gpw_locus_decomposition,
    gpw_locus_nan_block,
    gpw_variant_nan_block,
)

_LOG = get_logger("compute_wavelet_features")
app = typer.Typer(no_args_is_help=True)


# variant_id format: chr{N}_{pos}_{ref}_{alt} (1-based pos)
_VARIANT_RE = re.compile(r"^(?:chr)?([0-9XYM]+)_(\d+)_([A-Z]+)_([A-Z]+)$")


def _parse_variant_position(variant_id: str) -> int:
    """Extract base-pair position (1-based) from canonical ``chrN_pos_ref_alt``.

    Raises ``ValueError`` if the variant_id does not match the canonical regex
    — the producer must skip those variants and log them to ``failed_runs.md``
    rather than silently produce malformed GPW features.
    """
    m = _VARIANT_RE.match(variant_id)
    if m is None:
        raise ValueError(f"variant_id {variant_id!r} does not match chrN_pos_ref_alt")
    return int(m.group(2))


# ----------------------------------------------------------------------------
# GPW: locus-once DWT + per-variant readout → one row per variant (v0.3.2)
# ----------------------------------------------------------------------------
#
# Pattern (per v3_02 §2.2 and 연구자 C 의 2번째 글):
#   1. Resample β̂ and π onto length-512 grid (once per locus).
#   2. db4 DWT at safe depth (=6) on each signal (once per locus).
#   3. Compute locus-level (E_j, H, jstar) once per signal.
#   4. For each variant in the locus: O(1) k_v lookup + readout l_j.
#   5. Emit one row per variant with locus-broadcast + variant-readout cols.


def _provenance_block() -> dict[str, object]:
    """Provenance columns stamped on every GPW row for audit-trail integrity."""
    return {
        "gpw__safe_max_level": int(GPW_SAFE_MAX_LEVEL),
        "gpw__requested_level": int(GPW_REQUESTED_LEVEL),
    }


def _gpw_below_gate_rows(
    locus_id: str,
    variant_ids: list[str],
    positions: list[float],
    anchor_id: str,
    anchor_pos: float,
    nan_reason: str,
) -> list[dict[str, object]]:
    """Emit one row per variant in a below-gate locus, NaN-filling all features."""
    locus_nan = gpw_locus_nan_block()
    variant_nan = gpw_variant_nan_block()
    rows: list[dict[str, object]] = []
    for v_id, pos in zip(variant_ids, positions):
        rows.append(
            {
                "variant_id": v_id,
                "locus_id": locus_id,
                "gpw__n_variants": len(variant_ids),
                "gpw__anchor_variant": anchor_id,
                "gpw__dist_to_anchor_bp": int(abs(pos - anchor_pos))
                if pos >= 0 and anchor_pos >= 0
                else -1,
                "gpw__grid_index": -1,
                **locus_nan,
                **variant_nan,
                **_provenance_block(),
                "gpw__nan_reason": nan_reason,
            }
        )
    return rows


def _gpw_parquet_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        "variant_id": pl.Utf8(),
        "locus_id": pl.Utf8(),
        "gpw__n_variants": pl.Int64(),
        "gpw__anchor_variant": pl.Utf8(),
        "gpw__dist_to_anchor_bp": pl.Int64(),
        "gpw__grid_index": pl.Int64(),
    }
    for key in GPW_LOCUS_FEATURE_KEYS:
        schema[key] = pl.Float64()
    for key in GPW_VARIANT_FEATURE_KEYS:
        schema[key] = pl.Float64()
    schema["gpw__safe_max_level"] = pl.Int64()
    schema["gpw__requested_level"] = pl.Int64()
    schema["gpw__nan_reason"] = pl.Utf8()
    return schema


def _gpw_rows_for_locus(
    locus_id: str,
    variant_ids: list[str],
    pip: list[float],
    posterior_beta: list[float],
) -> list[dict[str, object]]:
    """Emit one row PER VARIANT in this locus (v0.3.2 design).

    Performs the locus-once DWT decomposition, then iterates variants for
    O(1) readout per variant. Returns ``[]`` if the locus has no variants
    (defensive); below-gate (P < 30) loci emit NaN-filled rows so the
    downstream parquet schema stays stable.
    """
    if not variant_ids:
        return []

    # Parse positions once.
    try:
        positions = [float(_parse_variant_position(v)) for v in variant_ids]
    except ValueError as exc:
        _LOG.warning("Locus %s skipped: %s", locus_id, exc)
        return _gpw_below_gate_rows(
            locus_id=locus_id,
            variant_ids=variant_ids,
            positions=[-1.0] * len(variant_ids),
            anchor_id="",
            anchor_pos=-1.0,
            nan_reason="variant_id_parse_failed",
        )

    # Anchor metadata (highest-PIP variant; provenance only — does NOT affect l_j).
    anchor_idx = int(np.argmax(pip)) if pip else 0
    anchor_id = variant_ids[anchor_idx]
    anchor_pos = positions[anchor_idx]

    # Locus-once DWT decomposition.
    decomp = compute_gpw_locus_decomposition(
        posterior_beta=posterior_beta,
        posterior_pip=pip,
        positions=positions,
    )
    if decomp is None:
        # Below the P < 30 gate: NaN-fill every variant in this locus.
        return _gpw_below_gate_rows(
            locus_id=locus_id,
            variant_ids=variant_ids,
            positions=positions,
            anchor_id=anchor_id,
            anchor_pos=anchor_pos,
            nan_reason="below_min_variants",
        )

    locus_features = decomp.locus_features
    rows: list[dict[str, object]] = []
    for v_id, pos in zip(variant_ids, positions):
        k_v = decomp.grid_index(pos)
        variant_features = decomp.variant_readout(k_v)
        rows.append(
            {
                "variant_id": v_id,
                "locus_id": locus_id,
                "gpw__n_variants": len(variant_ids),
                "gpw__anchor_variant": anchor_id,
                "gpw__dist_to_anchor_bp": int(abs(pos - anchor_pos)),
                "gpw__grid_index": int(k_v),
                **locus_features,
                **variant_features,
                **_provenance_block(),
                "gpw__nan_reason": "",
            }
        )
    return rows


def _build_gpw_parquet(finemap_fits: Path, out_parquet: Path) -> int:
    """Compute per-variant GPW from the finemap fits parquet and write to disk."""
    if not finemap_fits.exists():
        _LOG.warning("finemap fits %s missing -- writing empty GPW parquet", finemap_fits)
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame([], schema=_gpw_parquet_schema()).write_parquet(
            out_parquet, compression="zstd"
        )
        return 0

    locus_posteriors = load_finemap_locus_posteriors(finemap_fits)
    rows: list[dict[str, object]] = []
    for locus_id, bucket in tqdm(
        locus_posteriors.items(), desc="GPW (locus DWT + variant readout)", unit="locus"
    ):
        rows.extend(
            _gpw_rows_for_locus(
                locus_id=locus_id,
                variant_ids=list(bucket["variant_ids"]),
                pip=list(bucket["pip"]),
                posterior_beta=list(bucket["posterior_beta"]),
            )
        )

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_gpw_parquet_schema()).write_parquet(
        out_parquet, compression="zstd"
    )
    _LOG.info(
        "Wrote %d GPW variant rows to %s (depth=%d, requested=%d)",
        len(rows),
        out_parquet,
        GPW_SAFE_MAX_LEVEL,
        GPW_REQUESTED_LEVEL,
    )
    return len(rows)


# ----------------------------------------------------------------------------
# AGW: per-(variant, tissue, modality) DWT of AlphaGenome δ_m tracks
# ----------------------------------------------------------------------------


def _load_modality_tracks_from_cache(
    cache_root: Path,
    model_version: str,
    variant_id: str,
    tissue: str,
    modality: str,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Read one modality's REF + ALT tracks (or reconstruct from delta).

    Returns ``None`` when the modality is absent from cache for this
    (variant, tissue) — AGW will NaN-fill that 21-column block.

    Schema detection:
    * ``case_a_ref_alt_delta`` — Zarr group with ``ref``, ``alt``, ``delta``
      arrays. We return (ref, alt); AGW recomputes δ internally per v3_02 §2.3.
    * ``effect_only`` (legacy) — single Zarr array holding δ_m directly.
      We synthesize ``ref = 0`` and ``alt = δ`` so that the AGW logFC formula
      ``log2(alt+1) - log2(ref+1) = log2(δ+1)`` does NOT match the cached
      ``δ = log2(alt+1) - log2(ref+1)``. We bypass the formula entirely by
      computing AGW from the cached delta directly via the underlying internal
      helpers — see ``_agw_from_delta``.
    """
    path = (
        Path(cache_root)
        / model_version
        / variant_id
        / tissue
        / f"{modality}.zarr"
    )
    if not path.exists():
        return None

    try:
        # Try group first.
        # Prefer cached delta when present. The precompute step already applies
        # the modality-specific contract:
        #   rna_seq/atac/chip_histone: log2(ALT + 1) - log2(REF + 1)
        #   contact_maps: ALT - REF
        # Recomputing from REF/ALT here can create log2-domain NaNs when raw
        # AlphaGenome tracks contain values <= -1 or when cached values are
        # already transformed. AGW should operate on delta_m directly.
        try:
            group = zarr.open_group(str(path), mode="r")
            if "delta" in group:
                delta = np.asarray(group["delta"][...], dtype=np.float64)
                return None, delta  # caller routes to delta-direct AGW
            if "ref" in group and "alt" in group:
                ref = np.asarray(group["ref"][...], dtype=np.float64)
                alt = np.asarray(group["alt"][...], dtype=np.float64)
                return ref, alt
        except (KeyError, ValueError, AttributeError):
            pass

        # Fall back to single-array (effect_only schema): return (None, delta-as-arr)
        arr = zarr.open_array(str(path), mode="r")
        delta = np.asarray(arr[...], dtype=np.float64)
        # Synthesize "ref=0, alt=delta" — AGW's _allelic_effect will recompute
        # log2(delta+1) - log2(0+1) = log2(delta+1), which is NOT the cached
        # δ = log2(alt+1) - log2(ref+1). The legacy effect_only cache does not
        # preserve enough info to satisfy v3_02 §2.3's allelic-effect formula
        # exactly — so we mark this path and let the caller route to the
        # delta-direct AGW helper.
        return None, delta  # type: ignore[return-value]
    except (FileNotFoundError, KeyError, ValueError):
        return None


def _agw_from_delta_track(delta_track: np.ndarray, modality: str) -> dict[str, float]:
    """Compute AGW directly from a pre-computed δ_m track (legacy cache path).

    Bypasses ``compute_agw_features``' (ref, alt) → δ formula by directly
    invoking the internal feature builder. This preserves v3_02 §2.3 semantics
    for the legacy ``effect_only`` cache, where REF and ALT were already
    discarded after δ was computed at precompute time.
    """
    from epispectra.wavelet.agw import _wavelet_features_one_track

    delta = np.asarray(delta_track, dtype=np.float64).reshape(-1)
    return _wavelet_features_one_track(delta, modality)


def _agw_row_for_variant_tissue(
    variant_id: str,
    tissue: str,
    cache_root: Path,
    model_version: str,
) -> dict[str, object]:
    """One row of the AGW parquet for a single (variant, tissue) pair."""
    features: dict[str, float] = {}
    n_modalities_present = 0

    for modality in AGW_MODALITIES:
        # Try canonical cache names first, then legacy short-name aliases.
        # Current precompute cache uses:
        #   rna_seq.zarr, atac.zarr, chip_histone.zarr, contact_maps.zarr
        # Older/short cache layouts may use:
        #   rna.zarr, atac.zarr, h3k27ac.zarr, contact.zarr
        cache_candidates = {
            "rna_seq": ["rna_seq", "rna"],
            "atac": ["atac"],
            "chip_histone": ["chip_histone", "h3k27ac"],
            "contact_maps": ["contact_maps", "contact"],
        }[modality]

        tracks = None
        for cache_modality in cache_candidates:
            tracks = _load_modality_tracks_from_cache(
                cache_root=cache_root,
                model_version=model_version,
                variant_id=variant_id,
                tissue=tissue,
                modality=cache_modality,
            )
            if tracks is not None:
                break

        if tracks is None:
            # Modality not cached — NaN-fill this 21-column block.
            features.update(
                {k: float("nan") for k in AGW_FEATURE_KEYS_PER_MODALITY[modality]}
            )
            continue

        ref_or_none, alt_or_delta = tracks
        if ref_or_none is None:
            # Legacy effect_only cache path: alt_or_delta is the raw δ_m.
            features.update(_agw_from_delta_track(alt_or_delta, modality))
        else:
            # case_a path: ref + alt → AGW computes δ_m internally.
            modality_features = compute_agw_features(
                tracks={modality: (ref_or_none, alt_or_delta)},
                available_modalities=(modality,),
            )
            features.update(modality_features)
        n_modalities_present += 1

    if n_modalities_present == 0:
        # Nothing cached at all — caller should skip this (variant, tissue).
        features = agw_nan_block()

    return {
        "variant_id": variant_id,
        "tissue": tissue,
        "n_modalities_present": n_modalities_present,
        **features,
    }


def _agw_parquet_schema() -> dict[str, pl.DataType]:
    schema: dict[str, pl.DataType] = {
        "variant_id": pl.Utf8(),
        "tissue": pl.Utf8(),
        "n_modalities_present": pl.Int64(),
    }
    for modality in AGW_MODALITIES:
        for key in AGW_FEATURE_KEYS_PER_MODALITY[modality]:
            schema[key] = pl.Float64()
    return schema


def _enumerate_variant_tissue_pairs(
    cache_root: Path,
    model_version: str,
    variant_tissue_parquet: Path | None,
) -> list[tuple[str, str]]:
    """Either read explicit (variant, tissue) pairs or walk the cache tree."""
    if variant_tissue_parquet is not None and variant_tissue_parquet.exists():
        df = pl.read_parquet(variant_tissue_parquet)
        pairs = [(str(r["variant_id"]), str(r["tissue"])) for r in df.iter_rows(named=True)]
        _LOG.info("Loaded %d explicit (variant, tissue) pairs", len(pairs))
        return pairs

    base = Path(cache_root) / model_version
    if not base.exists():
        _LOG.warning("AG cache root %s missing -- no AGW pairs to compute", base)
        return []

    pairs: list[tuple[str, str]] = []
    for variant_dir in base.iterdir():
        if not variant_dir.is_dir():
            continue
        variant_id = variant_dir.name
        for tissue_dir in variant_dir.iterdir():
            if not tissue_dir.is_dir():
                continue
            tissue = tissue_dir.name
            pairs.append((variant_id, tissue))
    _LOG.info("Walked %s; found %d (variant, tissue) pairs", base, len(pairs))
    return pairs


def _build_agw_parquet(
    cache_root: Path,
    model_version: str,
    out_parquet: Path,
    variant_tissue_parquet: Path | None,
    threads: int,
    max_memory_gb: float,
) -> int:
    """Compute AGW per (variant, tissue) and write to parquet."""
    pairs = _enumerate_variant_tissue_pairs(
        cache_root, model_version, variant_tissue_parquet
    )
    if not pairs:
        _LOG.warning("No (variant, tissue) pairs found; writing empty AGW parquet")
        out_parquet.parent.mkdir(parents=True, exist_ok=True)
        pl.DataFrame([], schema=_agw_parquet_schema()).write_parquet(
            out_parquet, compression="zstd"
        )
        return 0

    rows: list[dict[str, object]] = []

    with ProcessPoolExecutor(max_workers=threads) as executor:
        futures: dict = {}
        iterator = iter(pairs)
        backlog_empty = False

        with tqdm(total=len(pairs), desc="AGW per (variant, tissue)", unit="pair") as pbar:
            while futures or not backlog_empty:
                current_mem_gb = psutil.virtual_memory().used / (1024**3)
                if current_mem_gb < max_memory_gb and not backlog_empty:
                    try:
                        variant_id, tissue = next(iterator)
                        fut = executor.submit(
                            _agw_row_for_variant_tissue,
                            variant_id,
                            tissue,
                            cache_root,
                            model_version,
                        )
                        futures[fut] = (variant_id, tissue)
                    except StopIteration:
                        backlog_empty = True
                elif not backlog_empty:
                    time.sleep(0.5)

                ready = [f for f in futures if f.done()]
                if not ready:
                    time.sleep(0.05)
                    continue

                for fut in ready:
                    pair = futures.pop(fut)
                    try:
                        rows.append(fut.result())
                    except Exception as exc:
                        _LOG.error("AGW failed for %s: %s", pair, exc)
                    pbar.update(1)

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema=_agw_parquet_schema()).write_parquet(
        out_parquet, compression="zstd"
    )
    _LOG.info("Wrote %d AGW rows to %s", len(rows), out_parquet)
    return len(rows)


# ----------------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------------


@app.command()
def run(
    finemap_fits: Path = typer.Option(FINEMAP_FITS_PARQUET, "--finemap-fits"),
    ag_cache_root: Path = typer.Option(ALPHAGENOME_CACHE_ROOT, "--ag-cache-root"),
    model_version: str = typer.Option("alphagenome-0.6.1", "--model-version"),
    gpw_out: Path = typer.Option(GPW_FEATURES_PARQUET, "--gpw-out"),
    agw_out: Path = typer.Option(AGW_FEATURES_PARQUET, "--agw-out"),
    variant_tissue_parquet: Path | None = typer.Option(
        None,
        "--variant-tissue",
        help=(
            "Optional parquet with columns variant_id + tissue. When omitted, "
            "the script walks the AG cache root and emits AGW for every "
            "(variant, tissue) pair found there."
        ),
    ),
    threads: int = typer.Option(4, "--threads"),
    max_memory_gb: float = typer.Option(13.0, "--max-memory-gb"),
    skip_gpw: bool = typer.Option(False, "--skip-gpw"),
    skip_agw: bool = typer.Option(False, "--skip-agw"),
) -> None:
    """Compute GPW (per-locus) + AGW (per (variant, tissue)) feature parquets."""
    n_gpw_rows = 0
    n_agw_rows = 0

    if not skip_gpw:
        n_gpw_rows = _build_gpw_parquet(finemap_fits, gpw_out)
    else:
        _LOG.info("Skipping GPW per --skip-gpw")

    if not skip_agw:
        n_agw_rows = _build_agw_parquet(
            cache_root=ag_cache_root,
            model_version=model_version,
            out_parquet=agw_out,
            variant_tissue_parquet=variant_tissue_parquet,
            threads=threads,
            max_memory_gb=max_memory_gb,
        )
    else:
        _LOG.info("Skipping AGW per --skip-agw")

    append_run_log(
        {
            "phase": "M2",
            "step": "compute_wavelet_features",
            "n_gpw_rows": n_gpw_rows,
            "n_agw_rows": n_agw_rows,
            "finemap_fits": str(finemap_fits),
            "ag_cache_root": str(ag_cache_root),
            "model_version": model_version,
            "gpw_out": str(gpw_out),
            "agw_out": str(agw_out),
        }
    )


if __name__ == "__main__":
    app()
