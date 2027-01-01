"""Compare rules by which ``context.groups: auto`` could select a cell-type group.

Run with ``uv run python scripts/v2/sim_context_selection.py``. It prints one Markdown
table: for each design, the share of simulated data sets (seeds 0, 1, ...) in which a
rule selects some group. The share under a null design is the family-wise error rate.

Designs. A locus has V variants, the first C of them in cCREs; each of those is active
in each of G independent groups with probability 0.2. There is one causal variant. With
probability q it is drawn from the variants active in the first group, and otherwise
from all V; q = 0 is the global null.

- "equal": V = 30, C = 20, the causal variant has posterior 0.9 and the others share
  0.1 equally. A locus without an active causal variant then has its numerator exactly
  proportional to its denominator.
- "random": the same with random (Dirichlet(1, ..., 1)) shares.
- "sparse": V = 200, C = 10 (about 1% of a locus is active in a group), the causal
  posterior uniform on [0.3, 0.95] and random shares of the rest. Closest to real loci.

Rules. Per locus l and group g, a_lg is the posterior on active variants and f_lg the
fraction of active variants; E_g = mean(a) / mean(f). All rules resample loci 2000 times
with the same resamples for every group, and select a group whose lower bound is above 1:

- marginal: the 2.5% percentile of the replicates of E_g, each group on its own;
- sign-flipped: exp(ln E_g - c s_g), with s_g the standard deviation of ln E*_g and c the
  97.5% quantile over replicates of max_g (ln E_g - ln E*_g) / s_g;
- bootstrap-t: the rule of ``epispectra.m3.context``, whose own functions are called.
"""

from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from numpy.typing import NDArray

from epispectra.m3.context import (
    _simultaneous_low,  # pyright: ignore[reportPrivateUsage]
    _studentized,  # pyright: ignore[reportPrivateUsage]
)

N_BOOT = 2000
BOOT_SEED = 20270101
ZERO = 1e-12
RULES = ("marginal", "sign-flipped", "bootstrap-t")
# kind, loci, groups, q, data sets
DESIGNS: tuple[tuple[str, int, int, float, int], ...] = (
    *(
        (kind, n_loci, n_groups, 0.0, n_sets)
        for kind in ("equal", "random")
        for n_loci, n_groups, n_sets in (
            (40, 3, 1000),
            (10, 3, 1000),
            (40, 20, 500),
            (150, 20, 500),
        )
    ),
    *(
        ("sparse", n_loci, n_groups, 0.0, 500)
        for n_loci, n_groups in ((40, 20), (150, 30), (300, 30))
    ),
    *(
        (kind, n_loci, n_groups, q, n_sets)
        for kind in ("equal", "random")
        for n_loci, n_groups, q, n_sets in (
            (40, 3, 0.2, 500),
            (150, 20, 0.2, 300),
            (40, 3, 1.0, 300),
        )
    ),
    ("sparse", 150, 30, 0.2, 500),
)
Array = NDArray[np.float64]


def simulate(seed: int, kind: str, n_loci: int, n_groups: int, q: float) -> tuple[Array, Array]:
    """``a`` and ``f`` of shape (loci, groups)."""
    rng = np.random.default_rng(seed)
    n_variants, n_ccre = (200, 10) if kind == "sparse" else (30, 20)
    on = np.zeros((n_loci, n_variants, n_groups))
    on[:, :n_ccre] = rng.random((n_loci, n_ccre, n_groups)) < 0.2
    alpha = np.empty((n_loci, n_variants))
    for locus in range(n_loci):
        active = np.flatnonzero(on[locus, :, 0])
        planted = active.size > 0 and rng.random() < q
        causal = rng.choice(active) if planted else rng.integers(n_variants)
        mass = rng.uniform(0.3, 0.95) if kind == "sparse" else 0.9
        others = n_variants - 1
        rest = np.full(others, 1 / others) if kind == "equal" else rng.dirichlet(np.ones(others))
        alpha[locus, np.arange(n_variants) != causal] = (1 - mass) * rest
        alpha[locus, causal] = mass
    return np.einsum("lv,lvg->lg", alpha, on), on.mean(axis=1)


def selects(a: Array, f: Array) -> tuple[bool, bool, bool]:
    """Whether each of ``RULES`` selects some group of one data set."""
    n_loci, n_groups = a.shape
    draws = np.random.default_rng(BOOT_SEED).integers(0, n_loci, size=(N_BOOT, n_loci))
    marginal = False
    # Of the groups eligible for the sign-flipped rule: ln E, s and the deviations.
    flipped: list[tuple[float, float, Array]] = []
    studentized: list[tuple[float, float, Array] | None] = []
    for g in range(n_groups):
        studentized.append(_studentized(a[:, g], f[:, g], draws))
        den = f[:, g][draws].sum(axis=1)
        if not np.any(den > 0):
            continue
        ratios = a[:, g][draws].sum(axis=1)[den > 0] / den[den > 0]
        marginal |= bool(np.quantile(ratios, 0.025) > 1)
        if ratios.size < N_BOOT or not np.all(ratios > 0):
            continue
        logs = np.log(ratios)
        spread = float(logs.std(ddof=1))
        if np.ptp(logs) > ZERO and spread > ZERO:
            point = float(np.log(a[:, g].sum() / f[:, g].sum()))
            flipped.append((point, spread, (point - logs) / spread))

    sign_flipped = False
    if flipped:
        c = np.quantile(np.max([deviation for *_, deviation in flipped], axis=0), 0.975)
        sign_flipped = any(point - c * spread > 0 for point, spread, _ in flipped)
    bootstrap_t = any(low is not None and low > 1 for low in _simultaneous_low(studentized))
    return marginal, sign_flipped, bootstrap_t


def one_set(design: tuple[str, int, int, float], seed: int) -> tuple[bool, bool, bool]:
    return selects(*simulate(seed, *design))


def main() -> None:
    print("| design | sets | " + " | ".join(RULES) + " |")
    print("|---" * (len(RULES) + 2) + "|")
    with ProcessPoolExecutor() as pool:
        for *design, n_sets in DESIGNS:
            kind, n_loci, n_groups, q = design
            run = partial(one_set, (kind, n_loci, n_groups, q))
            selected = np.array(list(pool.map(run, range(n_sets), chunksize=5)))
            rates = " | ".join(f"{rate:.3f}" for rate in selected.mean(axis=0))
            name = f"{kind}, q={q}, L={n_loci}, G={n_groups}"
            print(f"| {name} | {n_sets} | {rates} |", flush=True)


if __name__ == "__main__":
    main()
