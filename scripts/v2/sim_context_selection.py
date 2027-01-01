"""Compare rules by which ``context.groups: auto`` could select a cell-type group.

Run with ``uv run python scripts/v2/sim_context_selection.py``. It needs numpy only,
takes a few minutes and prints one Markdown table: for each design, the share of
simulated data sets in which a rule selects some group.

Model. A locus has 30 variants, 20 of them in cCREs. Each of those is active in each
of G independent groups with probability 0.2. One causal variant has posterior 0.9 and
the other 29 share 0.1, either equally or in random (Dirichlet(1, ..., 1)) shares. With
equal shares a locus whose causal variant is not active has a_lg exactly proportional to
f_lg, so a replicate of such loci only has a standard error of zero; real posteriors do
not do that. With probability q the causal variant is drawn from those
active in the first group, and otherwise from all 30. q = 0 is the global null.

Per locus l and group g, a_lg is the posterior on active variants and f_lg the fraction
of active variants; the enrichment is E_g = mean(a) / mean(f). All rules resample loci
B times, with the same resamples for every group, and select a group when its lower
bound is above 1:

- marginal: the 2.5% percentile of the replicates of E_g, each group on its own;
- sign-flipped: exp(ln E_g - c s_g), where s_g is the standard deviation of ln E*_g and
  c the 97.5% quantile over replicates of max_g (ln E_g - ln E*_g) / s_g;
- bootstrap-t: exp(ln E_g - c se_g), where se_g is the delta-method standard error of
  ln E_g and c the 97.5% quantile of max_g (ln E*_g - ln E_g) / se*_g. This is the rule
  of ``epispectra.m3.context``.

The last two leave out a group with a replicate of zero or without spread, and
bootstrap-t also one with a zero standard error.
"""

import numpy as np
from numpy.typing import NDArray

N_BOOT = 2000
BOOT_SEED = 20270101
ZERO = 1e-12
RULES = ("marginal", "sign-flipped", "bootstrap-t")
# label, loci, groups, q, data sets
DESIGNS = (
    ("null", 40, 3, 0.0, 1000),
    ("null", 10, 3, 0.0, 1000),
    ("null", 40, 20, 0.0, 500),
    ("null", 150, 20, 0.0, 300),
    ("weak signal", 40, 3, 0.2, 500),
    ("weak signal", 150, 20, 0.2, 300),
    ("strong signal", 40, 3, 1.0, 300),
)
SHARES = ("equal", "random")
Array = NDArray[np.float64]


def simulate(seed: int, n_loci: int, n_groups: int, q: float, shares: str) -> tuple[Array, Array]:
    """``a`` and ``f`` of shape (loci, groups)."""
    rng = np.random.default_rng(seed)
    on = np.zeros((n_loci, 30, n_groups))
    on[:, :20] = rng.random((n_loci, 20, n_groups)) < 0.2
    alpha = np.empty((n_loci, 30))
    for locus in range(n_loci):
        active = np.flatnonzero(on[locus, :, 0])
        planted = active.size > 0 and rng.random() < q
        causal = rng.choice(active) if planted else rng.integers(30)
        rest = rng.dirichlet(np.ones(29)) if shares == "random" else np.full(29, 1 / 29)
        alpha[locus, np.arange(30) != causal] = 0.1 * rest
        alpha[locus, causal] = 0.9
    return np.einsum("lv,lvg->lg", alpha, on), on.mean(axis=1)


def delta_se(a: Array, f: Array) -> Array:
    """Standard error of ln(mean(a) / mean(f)) over the last axis."""
    u = a / a.mean(axis=-1, keepdims=True) - f / f.mean(axis=-1, keepdims=True)
    return u.std(axis=-1, ddof=1) / np.sqrt(a.shape[-1])


Bound = tuple[float, float, Array]  # ln E, its scale, the deviations of the replicates


def selects(a: Array, f: Array) -> dict[str, bool]:
    """Whether each rule selects some group of one data set."""
    n_loci, n_groups = a.shape
    draws = np.random.default_rng(BOOT_SEED).integers(0, n_loci, size=(N_BOOT, n_loci))
    marginal = False
    flipped: list[Bound] = []  # of the eligible groups
    studentized: list[Bound] = []
    for g in range(n_groups):
        a_drawn, f_drawn = a[:, g][draws], f[:, g][draws]  # (replicates, loci)
        den = f_drawn.sum(axis=1)
        if not np.any(den > 0):
            continue
        ratios = a_drawn.sum(axis=1)[den > 0] / den[den > 0]
        marginal |= bool(np.quantile(ratios, 0.025) > 1)
        if ratios.size < N_BOOT or not np.all(ratios > 0):
            continue
        logs = np.log(ratios)
        if np.ptp(logs) <= ZERO:
            continue
        point = float(np.log(a[:, g].sum() / f[:, g].sum()))
        spread = float(logs.std(ddof=1))
        flipped.append((point, spread, (point - logs) / spread))
        se = float(delta_se(a[:, g], f[:, g]))
        se_drawn = delta_se(a_drawn, f_drawn)
        if se > ZERO and np.all(se_drawn > ZERO):
            studentized.append((point, se, (logs - point) / se_drawn))

    def above_one(groups: list[Bound]) -> bool:
        if not groups:
            return False
        c = np.quantile(np.max([deviation for *_, deviation in groups], axis=0), 0.975)
        return any(point - c * scale > 0 for point, scale, _ in groups)

    chosen = (marginal, above_one(flipped), above_one(studentized))
    return {rule: selected for rule, selected in zip(RULES, chosen, strict=True)}


def main() -> None:
    print("| design | " + " | ".join(RULES) + " |")
    print("|---" * (len(RULES) + 1) + "|")
    for shares in SHARES:
        for label, n_loci, n_groups, q, n_sets in DESIGNS:
            counts = {rule: 0 for rule in RULES}
            for seed in range(n_sets):
                a, f = simulate(seed, n_loci, n_groups, q, shares)
                for rule, selected in selects(a, f).items():
                    counts[rule] += selected
            rates = " | ".join(f"{counts[rule] / n_sets:.3f}" for rule in RULES)
            name = f"{shares} shares, {label}, q={q}, L={n_loci}, G={n_groups}, {n_sets} sets"
            print(f"| {name} | {rates} |", flush=True)


if __name__ == "__main__":
    main()
