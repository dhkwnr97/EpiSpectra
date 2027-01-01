r"""L2b — AlphaGenome Variant-Effect Wavelet (AGW) feature extractor.

Per ``docs/v3_02 §2.3``: AGW applies the db4 DWT directly to AlphaGenome's
modality-specific allelic-effect track over a ±500 kb window at 1 kb
resolution. The allelic-effect track is computed as

    δ_m(s) = log₂(a_m(s) + 1) - log₂(r_m(s) + 1)   for m ∈ {rna_seq, atac, chip_histone}
    δ_m(s) = a_m(s) - r_m(s)                       for m = contact_maps

where ``r_m`` and ``a_m`` are the REF- and ALT-allele AlphaGenome prediction
tracks (length N=1000 bins). The asymmetric treatment of ``contact_maps`` is
enforced because AlphaGenome contact predictions are already-normalized
contact frequencies that can be negative; the log₂-fold-change is undefined.

Output columns per modality m (17 total in v0.3.2; see `§depth_clamp` caveat):

* ``agw__<m>__E_<j>``   — per-scale energy E_j^{agw,m} (j ∈ 1..9)
* ``agw__<m>__H``       — scale entropy H^{agw,m}
* ``agw__<m>__jstar``   — dominant scale j*^{agw,m}
* ``agw__<m>__l_<j>``   — variant-anchored detail coefficient (j ∈ 1..9)
* ``agw__<m>__L2``      — total perturbation magnitude ‖δ_m‖²

For modalities outside the tissue's available set ``M_t``, the full
17-column block is NaN-filled (the v3 docs explicitly state LightGBM's
``use_missing=True`` handles this without imputation).

Reference: ``docs/v3_01 §2.3`` (biological meaning), ``docs/v3_02 §2.3``
(formulas), Context7 ``/holgern/pywavelets`` (DWT API).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pywt
from pywt._extensions._pywt import Wavelet

FloatArray = npt.NDArray[np.float64]

# Power-of-two buffer length; AlphaGenome native track is 1000 bins.
_BUFFER_LEN: Final[int] = 1024
# Variant-centered bin (0-based, on the native length-N track).
_NATIVE_LEN: Final[int] = 1000
_VARIANT_BIN: Final[int] = _NATIVE_LEN // 2
_WAVELET: Final[str] = "db4"
_FILTER_LEN: Final[int] = Wavelet(_WAVELET).dec_len  # = 8

# DWT depth — clamped at PyWavelets' safe max bound (v0.3.2 deviation from
# the v3_02 §2.3 "j=1..9" mathematical reading).  The blueprint used the
# Shannon-bound depth log_2(N) = log_2(1024) = 10 (rounded to 9), but db4's
# filter support requires safe_max_level = floor(log2(N/(filter_len-1))) =
# floor(log2(1024/7)) = 7 to avoid boundary contamination.  See
# ``docs/known_caveats.md §depth_clamp``.
SAFE_MAX_LEVEL: Final[int] = pywt.dwt_max_level(_BUFFER_LEN, _FILTER_LEN)  # = 7
REQUESTED_LEVEL: Final[int] = 9  # v3_02 §2.3 nominal — stamped for audit
_DEPTH: Final[int] = SAFE_MAX_LEVEL

# Canonical AlphaGenome modality set per docs/v3_02 §2.3.
# Note: `chip_histone` corresponds to the H3K27ac track in the cache; the
# legacy cache key is "h3k27ac" — both spellings appear in the codebase and
# AGW accepts either via the alias map below.
AGW_MODALITIES: Final[tuple[str, ...]] = (
    "rna_seq",
    "atac",
    "chip_histone",
    "contact_maps",
)
_CACHE_KEY_ALIAS: Final[dict[str, str]] = {
    "rna": "rna_seq",
    "atac": "atac",
    "h3k27ac": "chip_histone",
    "contact": "contact_maps",
}
_LOGFC_MODALITIES: Final[frozenset[str]] = frozenset(
    {"rna_seq", "atac", "chip_histone"}
)


def _modality_keys(modality: str) -> tuple[str, ...]:
    return (
        *tuple(f"agw__{modality}__E_{j}" for j in range(1, _DEPTH + 1)),
        f"agw__{modality}__H",
        f"agw__{modality}__jstar",
        *tuple(f"agw__{modality}__l_{j}" for j in range(1, _DEPTH + 1)),
        f"agw__{modality}__L2",
    )


AGW_FEATURE_KEYS_PER_MODALITY: dict[str, tuple[str, ...]] = {
    m: _modality_keys(m) for m in AGW_MODALITIES
}
# v0.3.2: schema has 17 cols/modality (7 E + 1 H + 1 jstar + 7 l + 1 L2)
# after depth clamp.  v3_02 §2.3 nominally specified 21 cols (j=1..9), but
# the j=8,9 columns were boundary-contaminated per pywt.dwt_max_level.
assert all(len(v) == 2 * _DEPTH + 3 for v in AGW_FEATURE_KEYS_PER_MODALITY.values()), (
    f"AGW schema drift: expected {2 * _DEPTH + 3} cols/modality at depth={_DEPTH}"
)


def _agw_nan_block_one(modality: str) -> dict[str, float]:
    return {k: float("nan") for k in AGW_FEATURE_KEYS_PER_MODALITY[modality]}


def agw_nan_block(modalities: tuple[str, ...] = AGW_MODALITIES) -> dict[str, float]:
    """Return the full NaN-filled AGW column block across all requested modalities.

    Used by ``assemble.py`` when AGW was not computed for a (variant, tissue)
    pair, or by per-modality skip paths when ``M_t`` excludes a modality.
    """
    out: dict[str, float] = {}
    for m in modalities:
        out.update(_agw_nan_block_one(m))
    return out


def _allelic_effect(ref: FloatArray, alt: FloatArray, modality: str) -> FloatArray:
    """Compute δ_m per the v3_02 §2.3 contract.

    Note that ``ref + 1`` and ``alt + 1`` are clipped at 0 first to defend
    against any negative inputs in the non-contact modalities (which would
    otherwise yield NaN through log₂). AlphaGenome's RNA/ATAC/H3K27ac tracks
    are non-negative by construction, so the clip is a safety net, not a
    silent biological correction.
    """
    if modality in _LOGFC_MODALITIES:
        r = np.maximum(ref, 0.0) + 1.0
        a = np.maximum(alt, 0.0) + 1.0
        return np.log2(a) - np.log2(r)
    # contact_maps — already-normalized; signed difference.
    return alt - ref


def _wavelet_features_one_track(delta: FloatArray, modality: str) -> dict[str, float]:
    """Compute the 17 features (v0.3.2) for one modality's δ_m track."""
    # Zero-pad to a power of two; pad at the tail so the variant-centered
    # region stays at the canonical _VARIANT_BIN index (v3_02 §2.3 explicit:
    # "the padding is at the tail of the signal and is excluded from feature
    # computation because no coefficient at the dominant variant-centered
    # scales is affected").
    buf = np.zeros(_BUFFER_LEN, dtype=np.float64)
    n = min(delta.size, _BUFFER_LEN)
    buf[:n] = delta[:n]

    coeffs = pywt.wavedec(buf, _WAVELET, level=_DEPTH, mode="periodization")
    cD: list[FloatArray] = list(reversed(coeffs[1:]))
    assert len(cD) == _DEPTH

    energies = np.asarray([float(np.sum(c * c)) for c in cD], dtype=np.float64)
    total = float(energies.sum())

    out: dict[str, float] = {}
    for j in range(1, _DEPTH + 1):
        out[f"agw__{modality}__E_{j}"] = float(energies[j - 1])

    if total > 0.0 and np.isfinite(total):
        probs = energies / total
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(probs > 0.0, np.log2(probs), 0.0)
        entropy = float(-np.sum(probs * log_p))
        j_star = int(np.argmax(energies)) + 1
    else:
        entropy = 0.0
        j_star = 0

    out[f"agw__{modality}__H"] = entropy
    out[f"agw__{modality}__jstar"] = float(j_star)

    # Variant-anchored coefficient at each scale: variant sits at index
    # _VARIANT_BIN on the native length-N track. Dyadic-decimation map at
    # scale j: ⌊_VARIANT_BIN / 2^j⌋. Clamp to scale-length.
    for j in range(1, _DEPTH + 1):
        idx = _VARIANT_BIN // (2**j)
        scale_len = cD[j - 1].size
        if scale_len == 0:
            anchored = 0.0
        else:
            idx = max(0, min(idx, scale_len - 1))
            anchored = float(abs(cD[j - 1][idx]))
        out[f"agw__{modality}__l_{j}"] = anchored

    out[f"agw__{modality}__L2"] = float(np.sum(delta * delta))
    return out


def _canonicalize_modality(name: str) -> str:
    """Return the canonical v3_02 §2.3 modality string for either the new
    AlphaGenome key (``rna_seq``, ``chip_histone``, ``contact_maps``) or the
    cache-legacy short alias (``rna``, ``h3k27ac``, ``contact``).
    """
    return _CACHE_KEY_ALIAS.get(name, name)


def compute_agw_features(
    tracks: dict[str, tuple[npt.ArrayLike, npt.ArrayLike]],
    available_modalities: tuple[str, ...] | None = None,
) -> dict[str, float]:
    r"""Compute the AGW feature block for one (variant, tissue) pair.

    Parameters
    ----------
    tracks:
        Mapping ``{modality: (ref_track, alt_track)}``. Each track must be a
        1-D array-like; length is expected to be 1000 (the native AlphaGenome
        bin count) but the function tolerates shorter inputs by zero-padding
        and longer inputs by truncation. Modalities may use either the
        AlphaGenome-key form (``rna_seq``, ``chip_histone``, ``contact_maps``)
        or the legacy cache key (``rna``, ``h3k27ac``, ``contact``).
    available_modalities:
        Optional ``M_t`` set (per v3_02 §2.3). Modalities listed here but
        absent from ``tracks`` get NaN-filled; modalities absent from this
        list AND from ``tracks`` get NaN-filled. Defaults to ``AGW_MODALITIES``
        (the full 4-modality set).

    Returns
    -------
    dict[str, float]
        17 × |modalities| keys (v0.3.2). Missing modalities → NaN block.
    """
    target = AGW_MODALITIES if available_modalities is None else tuple(
        _canonicalize_modality(m) for m in available_modalities
    )
    canonical_tracks: dict[str, tuple[FloatArray, FloatArray]] = {}
    for raw_name, (ref, alt) in tracks.items():
        name = _canonicalize_modality(raw_name)
        ref_arr = np.asarray(ref, dtype=np.float64).reshape(-1)
        alt_arr = np.asarray(alt, dtype=np.float64).reshape(-1)
        if ref_arr.size != alt_arr.size:
            raise ValueError(
                f"AGW: ref/alt length mismatch for {name}: "
                f"ref={ref_arr.size}, alt={alt_arr.size}"
            )
        canonical_tracks[name] = (ref_arr, alt_arr)

    out: dict[str, float] = {}
    for modality in AGW_MODALITIES:
        if modality not in target:
            out.update(_agw_nan_block_one(modality))
            continue
        pair = canonical_tracks.get(modality)
        if pair is None:
            out.update(_agw_nan_block_one(modality))
            continue
        ref_arr, alt_arr = pair
        delta = _allelic_effect(ref_arr, alt_arr, modality)
        out.update(_wavelet_features_one_track(delta, modality))
    return out
