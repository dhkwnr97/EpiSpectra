"""Assemble the L5 input feature vector.

Per `docs/v2_05 §2.5`:

    Feature vector = [ AlphaGenome (~5000)  |  fSuSiE (5)  |  DFT (8)  |  heat (5) ]
    Total ≈ 5018 dims.

This module emits a single-row Polars DataFrame per (variant, tissue), with
columns named consistently so the L5 LightGBM model receives a stable schema.

Column naming conventions (used by `features/standardize.py` for modality
detection):

| Prefix             | Lens                | Standardized in M3? |
|--------------------|---------------------|---------------------|
| `ag_<modality>__`  | AlphaGenome (L2)    | yes — train fold only (P5) |
| `dft_<modality>__` | Fourier (L3)        | no                  |
| `graph__`          | Heat kernel (L4)    | no                  |
| `fsusie__`         | Wavelet (L1)        | no                  |
"""

from __future__ import annotations

import numpy as np
import polars as pl

from epispectra.fsusie.schema import FSusieResult


def _ag_columns(modality: str, values: np.ndarray) -> dict[str, float]:
    """Flatten an AlphaGenome modality array into per-bin columns.

    Naming: `ag_<modality>__bin_<i>` for `i = 0, 1, …`.
    """
    flat = np.asarray(values, dtype=np.float32).reshape(-1)
    return {
        f"ag_{modality}__bin_{i}": float(flat[i])
        for i in range(flat.size)
    }


def _dft_columns(modality: str, dft_features: dict[str, float]) -> dict[str, float]:
    """DFT features renamed to include the modality (e.g. `dft_atac__F_1`)."""
    out: dict[str, float] = {}
    for k, v in dft_features.items():
        # Only export F_1..F_8 + k_star + f_bar; drop any extras.
        if k.startswith("F_") or k in ("k_star", "f_bar"):
            out[f"dft_{modality}__{k}"] = float(v)
    return out


def _graph_columns(graph_features: dict[str, float]) -> dict[str, float]:
    return {f"graph__{k}": float(v) for k, v in graph_features.items()}


def _fsusie_columns(fsusie_result: FSusieResult, variant_id: str) -> dict[str, float]:
    """Pull the fSuSiE features that pertain to `variant_id` out of the locus fit."""
    # Locate the variant's PIP in the result (defaults to 0 if not in the CS).
    try:
        idx = fsusie_result.variant_ids.index(variant_id)
        pip = float(fsusie_result.pip[idx])
        cs_id = int(fsusie_result.cs_id[idx])
    except ValueError:
        pip = 0.0
        cs_id = -1

    cols: dict[str, float] = {
        "fsusie__pip": pip,
        "fsusie__cs_id": float(cs_id),
        "fsusie__cs_size": float(fsusie_result.cs_size),
        "fsusie__kappa": float(fsusie_result.kappa),
    }
    # 5 per-scale scalar effects, zero-padded if the result has fewer.
    theta = list(fsusie_result.theta_hat) + [0.0] * max(0, 5 - len(fsusie_result.theta_hat))
    for i in range(5):
        cols[f"fsusie__theta_hat_{i+1}"] = float(theta[i])
    return cols


def assemble_feature_vector(
    variant_id: str,
    tissue: str,
    ag_per_modality: dict[str, np.ndarray],
    dft_per_modality: dict[str, dict[str, float]],
    graph_features: dict[str, float],
    fsusie_result: FSusieResult | None,
) -> pl.DataFrame:
    """Single-row feature DataFrame for one (variant, tissue).

    Parameters
    ----------
    variant_id:
        Canonical `chrN_pos_ref_alt`.
    tissue:
        Tissue label.
    ag_per_modality:
        `{modality: logFC array}` from `alphagenome.cache.read_or_compute`.
    dft_per_modality:
        `{modality: {F_1: ..., F_2: ..., …}}` from
        `spectral.features.compute_all_dft_features` applied per modality.
    graph_features:
        Dict from `graph.features.compute_graph_features`.
    fsusie_result:
        `FSusieResult` for the locus, or `None` if the locus has no fSuSiE fit
        (falls back to all-zero fSuSiE features).

    Returns
    -------
    pl.DataFrame
        Single-row with columns:
        `variant_id`, `tissue`, `ag_*`, `dft_*`, `graph_*`, `fsusie_*`.
    """
    row: dict[str, object] = {"variant_id": variant_id, "tissue": tissue}

    for modality, values in ag_per_modality.items():
        row.update(_ag_columns(modality, values))

    for modality, features in dft_per_modality.items():
        row.update(_dft_columns(modality, features))

    row.update(_graph_columns(graph_features))

    if fsusie_result is not None:
        row.update(_fsusie_columns(fsusie_result, variant_id))
    else:
        # All-zero fSuSiE block for variants without a fit
        row.update({
            "fsusie__pip": 0.0,
            "fsusie__cs_id": -1.0,
            "fsusie__cs_size": 0.0,
            "fsusie__kappa": 0.0,
            **{f"fsusie__theta_hat_{i+1}": 0.0 for i in range(5)},
        })

    return pl.DataFrame([row])
