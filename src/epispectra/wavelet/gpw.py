r"""L1b — GWAS-Posterior Wavelet (GPW) feature extractor (v0.3.2).

Per ``docs/v3_02 §2.2`` (verbatim):

    Position-uniform resampling. Because the DWT requires a uniformly spaced
    signal, the irregular SuSiE posterior is resampled onto a fixed-length
    grid u_1, …, u_{N'_gpw} spanning [s_1, s_P] with N'_gpw = 512 (a fixed
    power of two, chosen so that GPW features have consistent dimensionality
    across loci of differing variant count). Linear interpolation is used.

v0.3.2 design (locus-once decomposition + variant-many readout)
---------------------------------------------------------------

The wavelet *transform* lives at the **locus** level — one db4 DWT per
posterior signal (β̂, π) per locus.  The wavelet *features* split into:

* **Locus-level features** (broadcast to every variant in the locus):
  per-scale energy ``E_j``, scale entropy ``H``, dominant scale ``jstar``.
* **Variant-level features** (one value per candidate variant):
  the variant-anchored detail coefficient ``l_j(v)`` at scale j, where
  the anchor is computed per-variant via ``k_v = argmin_k |u_k - s_v|``.
  See ``docs/v3_02 §2.2`` for the dyadic-decimation lookup ``cD_j[⌊k_v / 2^j⌋]``.

The producer (``scripts/wavelet/compute_wavelet_features.py``) calls
``compute_gpw_locus_decomposition`` ONCE per locus, then loops over the locus's
variants calling ``gpw_variant_row`` for O(1) lookups.  This is the
mathematically-correct realisation of v3_02 §2.2 (DWT domain = locus,
prediction row = variant) per 연구자 C 의 2번째 글의 명제.

Output column conventions
-------------------------

For each posterior signal ρ ∈ {β̂ (``beta``), π (``pi``)} and scale
j ∈ {1, …, safe_max_level}:

* ``gpw__<ρ>_E_<j>``     — per-scale energy E_j = Σ_k |cD_j[k]|²  (locus-level)
* ``gpw__<ρ>_H``         — scale entropy H  (locus-level)
* ``gpw__<ρ>_jstar``     — dominant scale  (locus-level)
* ``gpw__<ρ>_l_<j>``     — variant-anchored detail coefficient  (variant-level)

DWT depth (blueprint deviation, v0.3.2)
---------------------------------------

The v3_02 §2.2 mathematical reading specifies j = 1, …, 9.  This was a
math-blueprint reading that did NOT account for db4's filter support.
PyWavelets' canonical safety bound is

    safe_max_level = pywt.dwt_max_level(N, filter_len)
                   = floor(log2(N / (filter_len - 1)))
                   = 6   for N=512, db4 filter_len=8

Beyond j=6 the wavelet's support equals or exceeds the signal length and
the coefficients degenerate to "global-mean of half the signal".  v0.3.2
clamps depth at ``safe_max_level``.  연구자 C 의 QC empirically confirms
this: no locus had ``jstar`` ∈ {7,8,9} on the first real run — those
scales were vacuous in the data, only in the blueprint.

Reference: ``docs/v3_01 §2.2`` (biological meaning), ``docs/v3_02 §2.2``
(formulas), ``docs/known_caveats.md §depth_clamp`` (deviation note),
Context7 ``/holgern/pywavelets`` (DWT API).
"""

from __future__ import annotations

from typing import Final

import numpy as np
import numpy.typing as npt
import pywt
from pywt._extensions._pywt import Wavelet

FloatArray = npt.NDArray[np.float64]

# Mother wavelet — Daubechies db4, the v3 canonical choice.
_WAVELET: Final[str] = "db4"
_FILTER_LEN: Final[int] = Wavelet(_WAVELET).dec_len  # = 8

# Resampled grid length — fixed power-of-two per v3_02 §2.2.
_N_GRID: Final[int] = 512

# DWT depth — clamped at the PyWavelets safe max (v0.3.2 deviation from
# the v3_02 §2.2 "j=1..9" mathematical reading; see module docstring).
SAFE_MAX_LEVEL: Final[int] = pywt.dwt_max_level(_N_GRID, _FILTER_LEN)  # = 6
REQUESTED_LEVEL: Final[int] = 9  # v3_02 §2.2 nominal — stamped for audit
# Public GPW-prefixed aliases used by producers and smoke tests.
# Keep the generic names for internal consistency; expose prefixed names to
# avoid ambiguity when GPW and AGW constants are imported together.
GPW_SAFE_MAX_LEVEL: Final[int] = SAFE_MAX_LEVEL
GPW_REQUESTED_LEVEL: Final[int] = REQUESTED_LEVEL
_DEPTH: Final[int] = SAFE_MAX_LEVEL

# Below this variant count GPW returns NaN (v3_02 §2.2 "Minimum-variant gate").
_MIN_VARIANTS_DEFAULT: Final[int] = 30

# The two posterior signals decomposed in parallel.
_SIGNAL_NAMES: Final[tuple[str, str]] = ("beta", "pi")


# ---------------------------------------------------------------------------
# Schema key generation
# ---------------------------------------------------------------------------


def _gpw_locus_keys_for_signal(signal: str) -> tuple[str, ...]:
    """Locus-level keys for one signal: 6 energies + entropy + jstar = 8."""
    return (
        *(f"gpw__{signal}_E_{j}" for j in range(1, _DEPTH + 1)),
        f"gpw__{signal}_H",
        f"gpw__{signal}_jstar",
    )


def _gpw_variant_keys_for_signal(signal: str) -> tuple[str, ...]:
    """Variant-level keys for one signal: 6 anchored coefficients."""
    return tuple(f"gpw__{signal}_l_{j}" for j in range(1, _DEPTH + 1))


GPW_LOCUS_FEATURE_KEYS: tuple[str, ...] = tuple(
    k for s in _SIGNAL_NAMES for k in _gpw_locus_keys_for_signal(s)
)
"""Locus-level feature columns (broadcast to every variant in the locus).

Length = 2 signals × (depth E + 1 H + 1 jstar) = 2 × (6 + 1 + 1) = 16.
"""

GPW_VARIANT_FEATURE_KEYS: tuple[str, ...] = tuple(
    k for s in _SIGNAL_NAMES for k in _gpw_variant_keys_for_signal(s)
)
"""Variant-level feature columns (one value per (variant, locus)).

Length = 2 signals × depth = 2 × 6 = 12.
"""

# Backward-compatibility alias — the union of locus + variant feature keys.
# Used by ``features.assemble._gpw_columns`` to validate the full schema.
GPW_FEATURE_KEYS: tuple[str, ...] = (
    *GPW_LOCUS_FEATURE_KEYS,
    *GPW_VARIANT_FEATURE_KEYS,
)
"""Combined locus + variant feature columns. Length = 16 + 12 = 28."""


def gpw_locus_nan_block() -> dict[str, float]:
    """All-NaN locus-level features (P < min_variants gate, or no posterior)."""
    return {key: float("nan") for key in GPW_LOCUS_FEATURE_KEYS}


def gpw_variant_nan_block() -> dict[str, float]:
    """All-NaN variant-level features (variant outside any fine-mapped locus)."""
    return {key: float("nan") for key in GPW_VARIANT_FEATURE_KEYS}


def gpw_nan_block() -> dict[str, float]:
    """All-NaN combined block (legacy alias used by ``features.assemble``)."""
    return {**gpw_locus_nan_block(), **gpw_variant_nan_block()}


# ---------------------------------------------------------------------------
# Core decomposition + readout
# ---------------------------------------------------------------------------


def _resample_to_grid(rho: FloatArray, positions: FloatArray) -> FloatArray:
    """Position-uniform linear resample of ``rho`` onto ``_N_GRID`` points.

    Per v3_02 §2.2: span [positions[0], positions[-1]]; linear interpolation.
    """
    if positions.size < 2:
        raise ValueError("Need at least 2 positions for resampling")
    grid = np.linspace(positions[0], positions[-1], _N_GRID)
    return np.interp(grid, positions, rho).astype(np.float64, copy=False)


def _grid_axis(positions: FloatArray) -> FloatArray:
    """Return the same uniform grid used by ``_resample_to_grid``."""
    return np.linspace(positions[0], positions[-1], _N_GRID)


def _wavedec_detail_levels(signal: FloatArray) -> list[FloatArray]:
    """Run db4 DWT at safe depth, return detail coefficients in scale order
    j = 1 (finest) … J (coarsest).  pywt returns coarse-to-fine, so we reverse.
    """
    coeffs = pywt.wavedec(signal, _WAVELET, level=_DEPTH, mode="periodization")
    cD: list[FloatArray] = list(reversed(coeffs[1:]))  # drop cA (approximation)
    assert len(cD) == _DEPTH, f"expected {_DEPTH} detail levels, got {len(cD)}"
    return cD


def _locus_features_from_cD(cD: list[FloatArray], signal: str) -> dict[str, float]:
    """Compute the locus-level (E_j, H, jstar) for one signal from its cD list."""
    energies = np.asarray([float(np.sum(c * c)) for c in cD], dtype=np.float64)
    total = float(energies.sum())

    out: dict[str, float] = {}
    for j in range(1, _DEPTH + 1):
        out[f"gpw__{signal}_E_{j}"] = float(energies[j - 1])

    if total > 0.0 and np.isfinite(total):
        probs = energies / total
        with np.errstate(divide="ignore", invalid="ignore"):
            log_p = np.where(probs > 0.0, np.log2(probs), 0.0)
        entropy = float(-np.sum(probs * log_p))
        j_star = int(np.argmax(energies)) + 1  # 1-based
    else:
        entropy = 0.0
        j_star = 0  # signal entirely zero — no dominant scale defined

    out[f"gpw__{signal}_H"] = entropy
    out[f"gpw__{signal}_jstar"] = float(j_star)
    return out


def _variant_l_j_from_cD(
    cD: list[FloatArray], k_v: int, signal: str
) -> dict[str, float]:
    """Compute the per-variant anchored coefficient l_j for one signal.

    Per v3_02 §2.2: ``l_j(v) = |cD_j[⌊k_v / 2^j⌋]|``.  Clamp to scale length.
    """
    out: dict[str, float] = {}
    for j in range(1, _DEPTH + 1):
        idx = k_v // (2**j)
        scale_len = cD[j - 1].size
        if scale_len == 0:
            anchored = 0.0
        else:
            idx = max(0, min(idx, scale_len - 1))
            anchored = float(abs(cD[j - 1][idx]))
        out[f"gpw__{signal}_l_{j}"] = anchored
    return out


# ---------------------------------------------------------------------------
# Public producer API (locus-once / variant-many)
# ---------------------------------------------------------------------------


class GpwLocusDecomposition:
    """Reusable container for one locus's DWT result.

    Holds the per-signal detail-coefficient lists and the resampled grid so
    that ``variant_readout(k_v)`` can do O(1) lookups for every variant in
    the locus without recomputing the DWT.

    Construct via ``compute_gpw_locus_decomposition``.  The producer pattern is:

        decomp = compute_gpw_locus_decomposition(beta, pip, positions)
        if decomp is None:                # below-gate locus
            ...
        else:
            locus_row = decomp.locus_features         # broadcast to all variants
            for v_id, pos in zip(variant_ids, positions):
                k_v = decomp.grid_index(pos)
                variant_row = decomp.variant_readout(k_v)
                emit {**locus_row, **variant_row, ...}
    """

    __slots__ = ("_cD_beta", "_cD_pi", "_grid", "locus_features")

    def __init__(
        self,
        grid: FloatArray,
        cD_beta: list[FloatArray],
        cD_pi: list[FloatArray],
    ) -> None:
        self._grid = grid
        self._cD_beta = cD_beta
        self._cD_pi = cD_pi
        self.locus_features: dict[str, float] = {
            **_locus_features_from_cD(cD_beta, "beta"),
            **_locus_features_from_cD(cD_pi, "pi"),
        }

    def grid_index(self, variant_pos: float) -> int:
        """Return ``k_v = argmin_k |u_k - s_v|`` for the variant position."""
        return int(np.argmin(np.abs(self._grid - float(variant_pos))))

    def variant_readout(self, k_v: int) -> dict[str, float]:
        """Return the 12 variant-level ``gpw__<ρ>_l_<j>`` values for this k_v."""
        return {
            **_variant_l_j_from_cD(self._cD_beta, k_v, "beta"),
            **_variant_l_j_from_cD(self._cD_pi, k_v, "pi"),
        }


def compute_gpw_locus_decomposition(
    posterior_beta: npt.ArrayLike,
    posterior_pip: npt.ArrayLike,
    positions: npt.ArrayLike,
    min_variants: int = _MIN_VARIANTS_DEFAULT,
) -> GpwLocusDecomposition | None:
    """One DWT per signal per locus; reusable for per-variant readout.

    Returns ``None`` when the locus is below the minimum-variant gate
    (v3_02 §2.2): caller should NaN-fill all 28 GPW features for every
    variant in that locus.

    Parameters
    ----------
    posterior_beta, posterior_pip:
        Length-P SuSiE-RSS posterior signals.  Must be the same length as
        ``positions``.
    positions:
        Length-P genomic positions (sorted ascending; out-of-order is
        auto-sorted here as a safety net).
    min_variants:
        Per ``docs/v3_02 §2.2``: P < this threshold → return None.

    Returns
    -------
    GpwLocusDecomposition | None
    """
    beta = np.asarray(posterior_beta, dtype=np.float64).reshape(-1)
    pip = np.asarray(posterior_pip, dtype=np.float64).reshape(-1)
    pos = np.asarray(positions, dtype=np.float64).reshape(-1)

    if beta.size != pip.size or beta.size != pos.size:
        raise ValueError(
            f"length mismatch: beta={beta.size}, pip={pip.size}, positions={pos.size}"
        )
    if beta.size < min_variants:
        return None
    if not np.all(np.diff(pos) >= 0):
        order = np.argsort(pos)
        beta = beta[order]
        pip = pip[order]
        pos = pos[order]

    beta_grid = _resample_to_grid(beta, pos)
    pi_grid = _resample_to_grid(pip, pos)
    grid = _grid_axis(pos)

    return GpwLocusDecomposition(
        grid=grid,
        cD_beta=_wavedec_detail_levels(beta_grid),
        cD_pi=_wavedec_detail_levels(pi_grid),
    )


# ---------------------------------------------------------------------------
# Backward-compatible thin wrapper (used by unit tests + single-variant CLI)
# ---------------------------------------------------------------------------


def compute_gpw_features(
    posterior_beta: npt.ArrayLike,
    posterior_pip: npt.ArrayLike,
    positions: npt.ArrayLike,
    variant_pos: float,
    min_variants: int = _MIN_VARIANTS_DEFAULT,
) -> dict[str, float]:
    r"""Compute all 28 GPW features for ONE candidate variant in one locus.

    Thin wrapper around ``compute_gpw_locus_decomposition`` for the
    "give-me-features-for-this-one-variant" use case (unit tests, single-
    variant CLI smokes).  Production pipelines should use the decomposition
    API directly to amortise the per-locus DWT over many variants.

    Returns ``GPW_FEATURE_KEYS`` (28 keys: 16 locus + 12 variant).  Below-gate
    (P < min_variants): NaN-fills all 28.
    """
    decomp = compute_gpw_locus_decomposition(
        posterior_beta=posterior_beta,
        posterior_pip=posterior_pip,
        positions=positions,
        min_variants=min_variants,
    )
    if decomp is None:
        return gpw_nan_block()

    k_v = decomp.grid_index(variant_pos)
    out: dict[str, float] = {
        **decomp.locus_features,
        **decomp.variant_readout(k_v),
    }
    # Defensive: confirm schema exactly.
    if set(out.keys()) != set(GPW_FEATURE_KEYS):
        missing = set(GPW_FEATURE_KEYS) - set(out.keys())
        extra = set(out.keys()) - set(GPW_FEATURE_KEYS)
        raise RuntimeError(
            f"GPW schema drift — missing={sorted(missing)} extra={sorted(extra)}"
        )
    return out
