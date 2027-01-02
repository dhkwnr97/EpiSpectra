"""Validation V2: calibration of the PIPs on simulated loci.

The z-scores are simulated on the linkage disequilibrium of real genotype windows and are
analysed with the functions of the pipeline: ``approx_variance``, ``log_abf``,
``prior_score`` and ``log_posterior``, over every variant of the window. The annotations
are random numbers, not AlphaGenome values.
"""

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, overload

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from epispectra.config import PriorConfig
from epispectra.core.abf import approx_variance, default_w, log_abf
from epispectra.core.eb import LocusBatch, bootstrap_theta, fit_theta, start_offsets
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import ANNOTATIONS, LOCAL, Theta
from epispectra.validate.metrics import PIP_BINS, calibration_table, cluster_bootstrap
from epispectra.validate.report import InputLoader, ItemResult, is_holdout

Condition = Literal["S1", "S2", "S3"]
CONDITIONS: tuple[Condition, ...] = ("S1", "S2", "S3")  # the position is part of the seed
REPS = 5  # simulated loci per window and condition: 400 windows give 2,000 loci
SEED = 20270101
PLANNED_LOCI = 2000
N_GRID: tuple[int, ...] = (50_000, 100_000, 200_000, 500_000, 1_000_000)
MIN_TOP = 200
TOP_PIP = PIP_BINS[-2]  # 0.9
A6_MARGIN = -0.05
A6_MAX_DROPPED = 0.05
EB_N_BOOT = 200  # refits of the local weights on the S2 loci, as in mode "eb"
_SIGNIFICANT_Z = float(norm.isf(5e-8 / 2))  # |z| of p = 5e-8


@dataclass(frozen=True)
class Window:
    """The genotypes of one window of a reference panel, standardised."""

    id: str
    x: NDArray[np.float64]  # (reference samples, m); every column has mean 0 and variance 1
    maf: NDArray[np.float64]


def _read_window(path: Path, data: "np.lib.npyio.NpzFile") -> Window:
    g = data["g"]
    maf = np.asarray(data["maf"], dtype=np.float64)
    if g.ndim != 2 or not np.isin(g, (0, 1, 2)).all():
        raise ValueError(f"{path.name}: g must be a samples x variants table of 0, 1 or 2")
    if maf.shape != (g.shape[1],) or not np.all((maf > 0) & (maf <= 0.5)):
        raise ValueError(f"{path.name}: maf must give a value in (0, 0.5] for every variant")
    x = g.astype(np.float64)
    x -= x.mean(axis=0)
    scale = np.sqrt((x * x).mean(axis=0))  # 1/n
    if not np.all(scale > 0):
        raise ValueError(f"{path.name}: a variant is monomorphic")
    x /= scale
    return Window(id=path.stem, x=x, maf=maf)


class LazyWindows(Sequence[Window]):
    """The windows of ``.npz`` files, read anew at every access and not kept.

    One window of a real panel is some tens of MB, all of them several GB. A caller that
    keeps none holds one at a time.
    """

    def __init__(self, paths: Sequence[Path], held_out: int = 0, unrecognised: int = 0) -> None:
        self._paths = tuple(paths)
        self.held_out = held_out  # windows of the directory left out: chr8 or chr22
        self.unrecognised = unrecognised  # and those whose chromosome name is not listed

    def __len__(self) -> int:
        return len(self._paths)

    @overload
    def __getitem__(self, index: int) -> Window: ...
    @overload
    def __getitem__(self, index: slice) -> "LazyWindows": ...
    def __getitem__(self, index: int | slice) -> "Window | LazyWindows":
        if isinstance(index, slice):
            return LazyWindows(self._paths[index])
        path = self._paths[index]
        with np.load(path, allow_pickle=False) as data:
            return _read_window(path, data)

    def __iter__(self) -> Iterator[Window]:
        # Not the inherited one, which holds the last window while it reads the next.
        for i in range(len(self)):
            yield self[i]


def read_windows(npz_dir: Path, loader: InputLoader) -> LazyWindows:
    """The windows of ``npz_dir`` that ``loader`` allows, in the order of their file names.

    Only the ``chrom`` entry of a file is read before the loader has allowed it, and the
    genotypes only when the window is asked for.
    """
    allowed: list[Path] = []
    held_out = unrecognised = 0
    for path in sorted(npz_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "chrom" not in data.files:
                raise ValueError(f"{path.name}: the entry chrom is missing")
            chrom = str(data["chrom"])
            if loader.allows(chrom):
                allowed.append(path)
            elif is_holdout(chrom):
                held_out += 1
            else:
                unrecognised += 1
    if not allowed:
        raise ValueError(f"no window to simulate on in {npz_dir.name}")
    return LazyWindows(allowed, held_out, unrecognised)


def load_windows(npz_dir: Path) -> Sequence[Window]:
    """The windows of ``npz_dir``, without those of chr8 and chr22."""
    return read_windows(npz_dir, InputLoader())


def synthetic_annotations(m: int, rng: np.random.Generator) -> NDArray[np.float64]:
    """Random annotations of ``m`` variants, in the order of ``ANNOTATIONS``."""
    ctx = np.where(rng.random(m) < 0.2, rng.uniform(0.5, 1.0, m), 0.0)
    linked = (rng.random(m) < 0.1).astype(np.float64)
    coding = (rng.random(m) < 0.01).astype(np.float64)
    impact = np.where(rng.random(m) < 0.05, rng.uniform(0.0, 1.0, m), 0.0)
    columns = {
        "ctx_active": ctx,
        "e2g_linked": linked,
        "coding_splice": coding,
        "ag_impact": impact,
        "ag_x_ctx": impact * ctx,
    }
    return np.column_stack([columns[name] for name in ANNOTATIONS])


def simulate_z(
    x: NDArray[np.float64], b: NDArray[np.float64], n_gwas: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """z-scores with mean ``sqrt(N) R b`` and covariance ``R = x.T x / n_ref``.

    ``b`` holds the standardised effects. ``R`` is never formed: both terms go through the
    samples of ``x``.
    """
    n_ref = x.shape[0]
    noise = rng.standard_normal(n_ref)
    z: NDArray[np.float64] = np.sqrt(n_gwas) * (x.T @ (x @ b)) / n_ref + x.T @ noise / np.sqrt(
        n_ref
    )
    return z


def _simulate_locus(
    cond: Condition,
    window: Window,
    n_gwas: int,
    theta: Theta,
    w: float,
    rng: np.random.Generator,
    bg_h2: float,
    n_causal_probs: tuple[float, ...],
) -> tuple[dict[str, NDArray[np.generic]], NDArray[np.float64], NDArray[np.float64]]:
    """The rows of one locus, its log Bayes factors and its local annotations."""
    m = window.maf.size
    annotations = synthetic_annotations(m, rng)
    s = prior_score(annotations, theta.vector())
    flat = np.zeros(m)
    prior = np.exp(log_posterior(flat, s)[0])  # no data: the prior itself
    prior /= prior.sum()
    # S3 has 1, 2, ... causal variants with the probabilities n_causal_probs.
    k = int(rng.choice(len(n_causal_probs), p=n_causal_probs)) + 1 if cond == "S3" else 1
    causal = rng.choice(m, size=k, replace=False, p=None if cond == "S2" else prior)
    b = np.zeros(m)
    beta = rng.normal(0.0, np.sqrt(w), k)  # per allele, with the W of the analysis
    b[causal] = beta * np.sqrt(2 * window.maf[causal] * (1 - window.maf[causal]))
    if cond == "S3":
        b += rng.normal(0.0, np.sqrt(bg_h2 / m), m)
    z = simulate_z(window.x, b, n_gwas, rng)
    log_bf = log_abf(z, approx_variance(n_gwas, window.maf, "quantitative"), w)
    is_causal = np.zeros(m, dtype=np.bool_)
    is_causal[causal] = True
    columns: dict[str, NDArray[np.generic]] = {
        "variant": np.arange(m),
        "causal": is_causal,
        "z": z,
        "pip_uniform": np.exp(log_posterior(log_bf, flat)[0]),
        "pip_prior": np.exp(log_posterior(log_bf, s)[0]),
    }
    return columns, log_bf, annotations[:, [ANNOTATIONS.index(name) for name in LOCAL]]


def run_condition(
    cond: Condition,
    windows: Sequence[Window],
    reps: int,
    n_gwas: int,
    theta: Theta,
    w: float,
    seed: int,
    bg_h2: float = 1e-4,
    n_causal_probs: tuple[float, ...] = (0.5, 0.3, 0.2),
) -> pl.DataFrame:
    """Simulate ``reps`` loci per window and analyse each; one row per locus and variant.

    S1 draws one causal variant with the prior probabilities, S2 one uniformly, S3 one to
    ``len(n_causal_probs)`` with the prior probabilities, without replacement, and adds a
    polygenic background of total variance ``bg_h2`` per window. The generator of a locus
    follows from ``(seed, condition, window index, replicate)`` alone.
    """
    return _simulate(cond, windows, reps, n_gwas, theta, w, seed, bg_h2, n_causal_probs, None)


def _simulate(
    cond: Condition,
    windows: Sequence[Window],
    reps: int,
    n_gwas: int,
    theta: Theta,
    w: float,
    seed: int,
    bg_h2: float,
    n_causal_probs: tuple[float, ...],
    local: list[tuple[NDArray[np.float64], NDArray[np.float64]]] | None,
) -> pl.DataFrame:
    """``run_condition``; ``local`` collects ``(log_bf, annotations)`` of every locus."""
    index = CONDITIONS.index(cond)

    def window_table(i: int, window: Window) -> pl.DataFrame:
        # A function of its own, so that nothing keeps the window when the next is read.
        loci: list[dict[str, NDArray[np.generic]]] = []
        for rep in range(reps):
            rng = np.random.default_rng(np.random.SeedSequence([seed, index, i, rep]))
            columns, log_bf, annotations = _simulate_locus(
                cond, window, n_gwas, theta, w, rng, bg_h2, n_causal_probs
            )
            loci.append(columns)
            if local is not None:
                local.append((log_bf, annotations))
        merged = {name: np.concatenate([locus[name] for locus in loci]) for name in loci[0]}
        table = pl.DataFrame({"rep": np.repeat(np.arange(reps), window.maf.size), **merged})
        return table.select(
            pl.lit(cond).alias("condition"), pl.lit(window.id).alias("window"), pl.all()
        )

    return pl.concat([window_table(i, windows[i]) for i in range(len(windows))])


def simulated_loci(
    cond: Condition,
    windows: Sequence[Window],
    reps: int,
    n_gwas: int,
    theta: Theta,
    w: float,
    seed: int,
) -> tuple[pl.DataFrame, LocusBatch]:
    """The table of ``run_condition`` and, of the same loci, the batch of the local weights."""
    local: list[tuple[NDArray[np.float64], NDArray[np.float64]]] = []
    table = _simulate(cond, windows, reps, n_gwas, theta, w, seed, 1e-4, (0.5, 0.3, 0.2), local)
    batch = LocusBatch(
        log_bf=np.concatenate([log_bf for log_bf, _ in local]),
        a=np.concatenate([a for _, a in local]),
        offsets=start_offsets(np.array([log_bf.size for log_bf, _ in local], dtype=np.int64)),
        names=LOCAL,
    )
    return table, batch


def local_weights(batch: LocusBatch, theta: Theta) -> pl.DataFrame:
    """The local prior weights estimated from the loci, with their bootstrap intervals.

    The functions, starting points, ridge penalty and number of refits are those of the
    local step of mode "eb" (``m5/estimate.py``).
    """
    starts = (dict.fromkeys(LOCAL, 0.0), {name: theta.values[name] for name in LOCAL})
    ridge = PriorConfig().ridge_lambda
    fit = fit_theta(batch, LOCAL, {}, starts, ridge)
    refits = bootstrap_theta(batch, LOCAL, {}, starts, ridge, EB_N_BOOT, SEED)
    low, high = np.quantile(refits, (0.025, 0.975), axis=0)
    estimate = [fit.theta[name] for name in LOCAL]
    return pl.DataFrame(
        {
            "annotation": list(LOCAL),
            "estimate": estimate,
            "ci_low": low,
            "ci_high": high,
            "interval_contains_zero": (low <= 0) & (high >= 0),
            "n_loci": [batch.n_loci] * len(LOCAL),
            "n_boot": [EB_N_BOOT] * len(LOCAL),
            "converged": [fit.converged] * len(LOCAL),
            "multiple_optima": [fit.multiple_optima] * len(LOCAL),
        }
    )


def _search_n(
    windows: Sequence[Window],
    theta: Theta,
    w: float,
    seed: int,
    grid: tuple[int, ...],
    min_top: int,
) -> tuple[int, dict[int, int], pl.DataFrame]:
    """The chosen N, the number of confident variants of every N tried, and S1 at that N."""
    counts: dict[int, int] = {}
    for n_gwas in sorted(grid):
        s1 = run_condition("S1", windows, REPS, n_gwas, theta, w, seed)
        counts[n_gwas] = int((s1["pip_prior"] >= TOP_PIP).sum())
        if counts[n_gwas] > min_top:
            return n_gwas, counts, s1
    raise ValueError(
        f"no N of the grid gives more than {min_top} variants with PIP >= {TOP_PIP} in S1 "
        f"(counts: {', '.join(f'N {n}: {c}' for n, c in counts.items())})"
    )


def choose_n(
    windows: Sequence[Window],
    theta: Theta,
    w: float,
    seed: int,
    grid: tuple[int, ...] = N_GRID,
    min_top: int = MIN_TOP,
) -> int:
    """The smallest N of ``grid`` at which S1 has more than ``min_top`` variants with PIP >= 0.9.

    The PIP is that of the analysis with the prior; ``REPS`` loci per window.
    """
    return _search_n(windows, theta, w, seed, grid, min_top)[0]


def _with_locus(res: pl.DataFrame) -> pl.DataFrame:
    return res.with_columns(locus=pl.concat_str("window", "rep", separator=":"))


def _fraction_causal(df: pl.DataFrame, pip: str) -> float:
    top = df["causal"].filter(df[pip] >= TOP_PIP)
    return int(top.sum()) / top.len() if top.len() else float("nan")


def a6_verdict(s3: pl.DataFrame) -> dict[str, object]:
    """A6: the fraction of causal variants at PIP >= 0.9, prior minus uniform, in S3.

    The interval resamples loci. The criterion holds if its lower end is above -0.05;
    if more than 5% of the replicates have no confident variant in one of the two
    analyses, it is not evaluable.
    """
    data = _with_locus(s3)
    confident = (pl.col("pip_prior") >= TOP_PIP) | (pl.col("pip_uniform") >= TOP_PIP)
    # Only confident rows matter to the statistic. One row of every locus is kept as well,
    # so that the loci without any stay in the resampling.
    slim = data.filter(confident | pl.col("locus").is_first_distinct()).select(
        "locus", "causal", "pip_prior", "pip_uniform"
    )
    result = cluster_bootstrap(
        slim,
        lambda d: _fraction_causal(d, "pip_prior") - _fraction_causal(d, "pip_uniform"),
        "locus",
        seed=SEED,
    )
    point, low, high = result
    entry: dict[str, object] = {
        "criterion": f"S3, fraction causal at PIP >= {TOP_PIP}, prior - uniform: "
        f"lower end of the 95% interval above {A6_MARGIN}",
        "verdict": "pass" if low > A6_MARGIN else "fail",
        "difference": point,
        "ci_low": low,
        "ci_high": high,
        "fraction_prior": _fraction_causal(slim, "pip_prior"),
        "fraction_uniform": _fraction_causal(slim, "pip_uniform"),
        "n_top_prior": int((slim["pip_prior"] >= TOP_PIP).sum()),
        "n_top_uniform": int((slim["pip_uniform"] >= TOP_PIP).sum()),
        "n_loci": slim["locus"].n_unique(),
        "replicates": result.n_boot,
        "replicates_dropped": result.n_dropped,
    }
    if np.isnan(point) or result.n_dropped > A6_MAX_DROPPED * result.n_boot:
        entry["verdict"] = "not evaluable"
        entry["reason"] = (
            f"{result.n_dropped} of {result.n_boot} replicates have no variant at PIP >= "
            f"{TOP_PIP} in one of the two analyses; more than 5% may not be dropped"
            if result.n_dropped
            else "no variant at this PIP in one of the two analyses"
        )
    return entry


def _calibration_tables(res: pl.DataFrame) -> pl.DataFrame:
    """Calibration over all loci and over the significant ones, prior and uniform."""
    significant = res.filter((pl.col("z").abs().max().over("window", "rep")) >= _SIGNIFICANT_Z)
    tables: list[pl.DataFrame] = []
    for loci, data in (("all", res), ("significant", significant)):
        n_loci = data.select("window", "rep").n_unique()
        for method in ("prior", "uniform"):
            table = calibration_table(data[f"pip_{method}"].to_numpy(), data["causal"].to_numpy())
            tables.append(
                table.select(
                    pl.lit(loci).alias("loci"),
                    pl.lit(method).alias("method"),
                    pl.lit(n_loci, dtype=pl.Int64).alias("n_loci"),
                    pl.all(),
                )
            )
    return pl.concat(tables)


def _a5_verdict(table: pl.DataFrame) -> dict[str, object]:
    judged = table.filter((pl.col("loci") == "all") & (pl.col("method") == "prior"))
    outside = judged.filter(~pl.col("within"))["bin"].to_list()
    empty = judged.filter(pl.col("n") == 0)["bin"].to_list()
    entry: dict[str, object] = {
        "criterion": "S1, analysis with the prior, all loci: the fraction causal of every PIP "
        "bin lies in the 99.8% binomial interval of its mean PIP",
        "verdict": "fail" if outside else "pass",
        "bins_outside": ", ".join(outside) or "none",
    }
    if empty:
        entry["empty_bins"] = ", ".join(empty)
    return entry


def run_v2(windows_dir: Path, theta: Theta) -> ItemResult:
    """The three conditions at the chosen N, their tables and A5 and A6.

    V2 estimates from its windows (N, the weights of S2), and chr8 and chr22 never enter an
    estimate: it has a closed loader of its own, whatever ``--holdout`` says.
    """
    windows = read_windows(windows_dir, InputLoader())
    w = default_w("quantitative")
    n_gwas, counts, s1 = _search_n(windows, theta, w, SEED, N_GRID, MIN_TOP)
    n_loci = REPS * len(windows)
    shapes = [windows[i].x.shape for i in range(len(windows))]
    sizes = [m for _, m in shapes]
    samples = sorted({n for n, _ in shapes})
    settings = {
        "windows": len(windows),
        "windows left out on chr8 or chr22": windows.held_out,
        "windows left out for an unrecognised chromosome": windows.unrecognised,
        "loci per condition": f"{n_loci} ({REPS} per window)"
        + ("" if n_loci == PLANNED_LOCI else f"; the plan asks for {PLANNED_LOCI}"),
        "variants per window (min, median, max)": f"{min(sizes)}, "
        f"{int(np.median(sizes))}, {max(sizes)}",
        "reference samples": ", ".join(str(n) for n in samples),
        "chosen N": n_gwas,
        "W": w,
        "prior weights": f"{theta.version}: "
        + ", ".join(f"{name} {theta.values[name]:.4f}" for name in ANNOTATIONS),
        "seed": SEED,
    }
    result = ItemResult()
    result.sections["v2_settings"] = pl.DataFrame(
        {"setting": list(settings), "value": [str(v) for v in settings.values()]}
    )
    result.sections["v2_n_search"] = pl.DataFrame(
        {
            "n_gwas": list(counts),
            "n_confident": list(counts.values()),
            "chosen": [n == n_gwas for n in counts],
        }
    )
    for cond in CONDITIONS:
        weights = None
        if cond == "S1":
            res = s1
        elif cond == "S2":
            res, batch = simulated_loci(cond, windows, REPS, n_gwas, theta, w, SEED)
            weights = local_weights(batch, theta)  # the prior is wrong here: back to 0?
        else:
            res = run_condition(cond, windows, REPS, n_gwas, theta, w, SEED)
        table = _calibration_tables(res)
        result.sections[f"v2_{cond}_calibration"] = table
        if weights is not None:
            result.sections["v2_S2_eb_local"] = weights
        if cond == "S1":
            result.acceptance["A5"] = _a5_verdict(table)
        if cond == "S3":
            result.acceptance["A6"] = a6_verdict(res)
    return result
