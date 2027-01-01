"""Lens 1 wavelet — dual-source DWT features (v0.3.2).

Per `docs/v3_01 §2`, the wavelet lens of EpiSpectra is **logically dual**:
two independent input signals share the same db4 DWT operator.

* L1b GPW (GWAS-Posterior Wavelet) — `gpw.py`. db4 DWT applied to the
  position-resampled SuSiE-RSS posterior β̂ and π over the fine-mapped locus.
  v0.3.2: locus-once decomposition + variant-many readout. 28 feature cols
  per variant (16 locus-broadcast + 12 variant-anchored).
* L2b AGW (AlphaGenome Variant-Effect Wavelet) — `agw.py`. db4 DWT applied
  to the modality-specific allelic-effect track δ_m over ±500 kb at 1 kb.
  v0.3.2: 17 cols per modality after depth clamp.

Both arms emit features that L5 LightGBM consumes via the prefix convention
documented in `docs/v3_01 §2.5`: column names start with ``gpw__*`` or
``agw__<modality>__*``, never ``fsusie__*`` (fSuSiE is removed from v3).

DWT depth clamp (blueprint deviation, see `docs/known_caveats.md §depth_clamp`):
GPW uses depth=6 (safe for N=512); AGW uses depth=7 (safe for N=1024).
Both `SAFE_MAX_LEVEL` and `REQUESTED_LEVEL` are exposed for run-log audit.
"""

from epispectra.research.wavelet.agw import (
    AGW_FEATURE_KEYS_PER_MODALITY,
    AGW_MODALITIES,
    agw_nan_block,
    compute_agw_features,
)
from epispectra.research.wavelet.agw import REQUESTED_LEVEL as AGW_REQUESTED_LEVEL
from epispectra.research.wavelet.agw import SAFE_MAX_LEVEL as AGW_SAFE_MAX_LEVEL
from epispectra.research.wavelet.gpw import (
    GPW_FEATURE_KEYS,
    GPW_LOCUS_FEATURE_KEYS,
    GPW_VARIANT_FEATURE_KEYS,
    GpwLocusDecomposition,
    compute_gpw_features,
    compute_gpw_locus_decomposition,
    gpw_locus_nan_block,
    gpw_nan_block,
    gpw_variant_nan_block,
)
from epispectra.research.wavelet.gpw import REQUESTED_LEVEL as GPW_REQUESTED_LEVEL
from epispectra.research.wavelet.gpw import SAFE_MAX_LEVEL as GPW_SAFE_MAX_LEVEL

__all__ = [
    # AGW
    "AGW_FEATURE_KEYS_PER_MODALITY",
    "AGW_MODALITIES",
    "AGW_REQUESTED_LEVEL",
    "AGW_SAFE_MAX_LEVEL",
    # GPW
    "GPW_FEATURE_KEYS",
    "GPW_LOCUS_FEATURE_KEYS",
    "GPW_REQUESTED_LEVEL",
    "GPW_SAFE_MAX_LEVEL",
    "GPW_VARIANT_FEATURE_KEYS",
    "GpwLocusDecomposition",
    "agw_nan_block",
    "compute_agw_features",
    "compute_gpw_features",
    "compute_gpw_locus_decomposition",
    "gpw_locus_nan_block",
    "gpw_nan_block",
    "gpw_variant_nan_block",
]
