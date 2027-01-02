"""Validation V2: calibration of the PIPs on simulated loci.

The z-scores are simulated on the linkage disequilibrium of real genotype windows and are
analysed with the functions of the pipeline: ``approx_variance``, ``log_abf``,
``prior_score`` and ``log_posterior``, over every variant of the window. The annotations
are random numbers, not AlphaGenome values.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.stats import norm

from epispectra.core.abf import approx_variance, default_w, log_abf
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import ANNOTATIONS, Theta
from epispectra.validate.metrics import PIP_BINS, calibration_table, cluster_bootstrap
from epispectra.validate.report import InputLoader, ItemResult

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


def read_windows(npz_dir: Path, loader: InputLoader) -> list[Window]:
    """The windows of ``npz_dir`` that ``loader`` allows, in the order of their file names.

    Only the ``chrom`` entry of a file is read before the loader has allowed it.
    """
    windows: list[Window] = []
    for path in sorted(npz_dir.glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            if "chrom" not in data.files:
                raise ValueError(f"{path.name}: the entry chrom is missing")
            if loader.allows(str(data["chrom"])):
                windows.append(_read_window(path, data))
    if not windows:
        raise ValueError(f"no window to simulate on in {npz_dir.name}")
    return windows


def load_windows(npz_dir: Path) -> list[Window]:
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
) -> dict[str, NDArray[np.generic]]:
    m = window.maf.size
    s = prior_score(synthetic_annotations(m, rng), theta.vector())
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
    return {
        "variant": np.arange(m),
        "causal": is_causal,
        "z": z,
        "pip_uniform": np.exp(log_posterior(log_bf, flat)[0]),
        "pip_prior": np.exp(log_posterior(log_bf, s)[0]),
    }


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
    index = CONDITIONS.index(cond)
    tables: list[pl.DataFrame] = []
    for i, window in enumerate(windows):
        loci = [
            _simulate_locus(
                cond,
                window,
                n_gwas,
                theta,
                w,
                np.random.default_rng(np.random.SeedSequence([seed, index, i, rep])),
                bg_h2,
                n_causal_probs,
            )
            for rep in range(reps)
        ]
        columns = {name: np.concatenate([locus[name] for locus in loci]) for name in loci[0]}
        table = pl.DataFrame({"rep": np.repeat(np.arange(reps), window.maf.size), **columns})
        tables.append(
            table.select(
                pl.lit(cond).alias("condition"), pl.lit(window.id).alias("window"), pl.all()
            )
        )
    return pl.concat(tables)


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


def run_v2(windows_dir: Path, loader: InputLoader, theta: Theta) -> ItemResult:
    """The three conditions at the chosen N, their calibration tables and A5 and A6."""
    windows = read_windows(windows_dir, loader)
    w = default_w("quantitative")
    n_gwas, counts, s1 = _search_n(windows, theta, w, SEED, N_GRID, MIN_TOP)
    n_loci = REPS * len(windows)
    sizes = [window.maf.size for window in windows]
    samples = sorted({window.x.shape[0] for window in windows})
    settings = {
        "windows": len(windows),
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
        res = s1 if cond == "S1" else run_condition(cond, windows, REPS, n_gwas, theta, w, SEED)
        table = _calibration_tables(res)
        result.sections[f"v2_{cond}_calibration"] = table
        if cond == "S1":
            result.acceptance["A5"] = _a5_verdict(table)
        if cond == "S3":
            result.acceptance["A6"] = a6_verdict(res)
    return result
