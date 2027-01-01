"""Synthetic locus batches with a known annotation enrichment and no LD."""

from collections.abc import Mapping

import numpy as np

from epispectra.core.abf import log_abf
from epispectra.core.eb import LocusBatch


def simulate_batch(
    n_loci: int,
    n_variants: int,
    theta_true: Mapping[str, float],
    p_annot: float = 0.3,
    v: float = 4e-4,
    w: float = 0.04,
    seed: int = 0,
) -> LocusBatch:
    """Simulate ``n_loci`` loci of ``n_variants`` variants with one causal variant each.

    Annotations are Bernoulli(``p_annot``) and the batch names are the keys of
    ``theta_true``, in their order. The causal variant is drawn from
    ``softmax(a @ theta_true)``; its z-score is N(0, 1 + w / v), every other one N(0, 1).
    """
    rng = np.random.default_rng(seed)
    names = tuple(theta_true)
    theta = np.array([theta_true[name] for name in names], dtype=np.float64)
    a = (rng.random((n_loci, n_variants, len(names))) < p_annot).astype(np.float64)
    # Gumbel-max: the argmax of score + Gumbel noise is a draw from softmax(score).
    score = np.einsum("ljm,m->lj", a, theta)
    causal = np.argmax(score + rng.gumbel(size=(n_loci, n_variants)), axis=1)
    z = rng.standard_normal((n_loci, n_variants))
    z[np.arange(n_loci), causal] *= np.sqrt(1.0 + w / v)
    n_rows = n_loci * n_variants
    return LocusBatch(
        log_bf=log_abf(z.reshape(n_rows), np.full(n_rows, v), w),
        a=a.reshape(n_rows, len(names)),
        offsets=np.arange(n_loci + 1, dtype=np.int64) * n_variants,
        names=names,
    )
