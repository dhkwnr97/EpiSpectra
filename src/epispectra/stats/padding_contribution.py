r"""Padding-contribution check for P3(ii) (`docs/v2.1_04 §1 P3`).

For variants whose DFT window was clip-and-padded to N=1000 bins, we need to
verify that the pad value itself isn't injecting spectral structure that the
F_1 statistic would then misread as biology.  The check:

    1. Construct a synthetic signal where the IN-bounds bins are replaced by
       the same scalar that was used for padding (`pad_value`), then run the
       full DFT pipeline (Hann window + mean subtract + DFT).
    2. Compare ``F_1`` from the all-constant synthetic to ``F_1`` from the
       real padded signal.
    3. Acceptance gate: synthetic / real <= 0.05.  Larger ratios mean the
       pad value's geometry is doing real spectral work, not just filling
       biologically inaccessible bins.

The padding-contribution check is the v2.1 addition to P3 — the F_1
permutation test (P3(i)) tests across variants, while P3(ii) tests per
variant for pad-value induced artifacts.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from epispectra.spectral.features import compute_all_dft_features

FloatArray = npt.NDArray[np.floating]


def padding_contribution_check(
    real_signal: FloatArray,
    pad_left_bins: int,
    pad_right_bins: int,
    pad_value: float,
    boundary_bins_override: int | None = None,
) -> dict[str, float]:
    """Return ``{"f1_real", "f1_synthetic", "ratio"}`` for one variant.

    Parameters
    ----------
    real_signal:
        The padded length-``N`` signal that was fed into the DFT.
    pad_left_bins, pad_right_bins:
        Counts of bins that were synthetic in ``real_signal``.  Used only for
        sanity-checking the synthetic signal length matches.
    pad_value:
        The scalar that filled the synthetic bins.
    boundary_bins_override:
        Forwarded to ``compute_all_dft_features`` so the same mask is applied
        to both real and synthetic runs.

    Returns
    -------
    dict[str, float]
        ``ratio`` is ``f1_synthetic / max(f1_real, eps)``.  Spec gate is 0.05.
    """
    n_total = int(real_signal.size)
    if pad_left_bins < 0 or pad_right_bins < 0:
        raise ValueError("pad_left_bins / pad_right_bins must be non-negative")
    if pad_left_bins + pad_right_bins > n_total:
        raise ValueError(
            f"pad bins ({pad_left_bins}+{pad_right_bins}) exceed signal length {n_total}"
        )

    synthetic = np.full(n_total, float(pad_value), dtype=real_signal.dtype)
    f_real = compute_all_dft_features(
        real_signal,
        boundary_bins_override=boundary_bins_override,
    )
    f_syn = compute_all_dft_features(
        synthetic,
        boundary_bins_override=boundary_bins_override,
    )
    f1_real = float(f_real["F_1"])
    f1_syn = float(f_syn["F_1"])
    eps = np.finfo(np.float64).eps
    ratio = float(f1_syn / max(abs(f1_real), eps))
    return {
        "f1_real": float(f1_real),
        "f1_synthetic": float(f1_syn),
        "ratio": ratio,
    }
