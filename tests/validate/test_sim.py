"""The simulation of validation V2."""
# The tests of the plan are kept as it writes them.
# ruff: noqa: E702
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false

import math
from functools import partial
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from epispectra.core.abf import approx_variance, log_abf
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import ANNOTATIONS, prespecified_theta
from epispectra.validate import sim
from epispectra.validate.metrics import calibration_table
from epispectra.validate.sim import (
    choose_n,
    load_windows,
    run_condition,
    simulate_z,
    synthetic_annotations,
)
from tests.fixtures.genotypes import (
    standardized_genotypes,
    synthetic_genotypes,
    synthetic_windows,
)


def test_synthetic_genotypes_have_disequilibrium_and_standard_columns():
    x = standardized_genotypes(n=500, m=200, seed=4)
    assert np.allclose(x.mean(0), 0.0, atol=1e-12) and np.allclose((x**2).mean(0), 1.0)
    neighbours = np.abs((x[:, 1:] * x[:, :-1]).mean(0))
    far = np.abs((x[:, 100:] * x[:, :-100]).mean(0))
    assert neighbours.mean() > 0.2 > 3 * far.mean()


def test_noise_covariance_and_mean():
    x = standardized_genotypes(n=400, m=30, seed=0); r = x.T @ x / 400
    b = np.zeros(30); b[7] = 0.02
    z0 = np.stack([simulate_z(x, np.zeros(30), 100_000, np.random.default_rng(i)) for i in range(4000)])
    z1 = np.stack([simulate_z(x, b, 100_000, np.random.default_rng(i)) for i in range(4000)])
    assert np.abs(np.cov(z0.T) - r).max() < 0.12 and np.allclose(z1.mean(0), math.sqrt(100_000) * r @ b, atol=0.08)


def test_s1_is_calibrated_and_shuffled_labels_are_not():
    res = run_condition("S1", synthetic_windows(40, n=500, m=60, seed=1), reps=25, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=1)
    assert res["pip_prior"].sum() == pytest.approx(1000, abs=1e-6) and res["causal"].sum() == 1000
    assert calibration_table(res["pip_prior"].to_numpy(), res["causal"].to_numpy(), level=0.9999)["within"].all()
    shuffled = np.random.default_rng(0).permutation(res["causal"].to_numpy())
    assert not calibration_table(res["pip_prior"].to_numpy(), shuffled, level=0.9999)["within"].all()


def test_s2_uniform_analysis_is_calibrated():
    res = run_condition("S2", synthetic_windows(40, n=500, m=60, seed=2), reps=25, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=2)
    assert calibration_table(res["pip_uniform"].to_numpy(), res["causal"].to_numpy(), level=0.9999)["within"].all()


def test_s3_has_one_to_three_causals_per_locus():
    res = run_condition("S3", synthetic_windows(10, n=300, m=40, seed=3), reps=20, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=3)
    k = res.group_by("window", "rep").agg(pl.col("causal").sum())["causal"]
    assert set(k.unique()) <= {1, 2, 3} and k.n_unique() >= 2


def test_rows_columns_and_the_production_posterior():
    windows = synthetic_windows(2, n=300, m=30, seed=5)
    theta = prespecified_theta()
    res = run_condition("S1", windows, reps=3, n_gwas=50_000, theta=theta, w=0.0225, seed=9)
    assert res.columns == ["condition", "window", "rep", "variant", "causal", "z", "pip_uniform", "pip_prior"]
    assert res.height == 2 * 3 * 30 and res["condition"].unique().to_list() == ["S1"]
    locus = res.filter((pl.col("window") == windows[1].id) & (pl.col("rep") == 2))
    assert locus["variant"].to_list() == list(range(30))
    # The generator of one locus follows from the seed and the three indices alone.
    rng = np.random.default_rng(np.random.SeedSequence([9, 0, 1, 2]))
    s = prior_score(synthetic_annotations(30, rng), theta.vector())
    bf = log_abf(locus["z"].to_numpy(), approx_variance(50_000, windows[1].maf, "quantitative"), 0.0225)
    assert np.allclose(locus["pip_prior"].to_numpy(), np.exp(log_posterior(bf, s)[0]), rtol=0, atol=1e-12)
    assert np.allclose(locus["pip_uniform"].to_numpy(), np.exp(log_posterior(bf, np.zeros(30))[0]), rtol=0, atol=1e-12)


def test_a_locus_does_not_depend_on_the_other_windows_or_replicates():
    windows = synthetic_windows(3, n=200, m=20, seed=6)
    theta = prespecified_theta()
    full = run_condition("S3", windows, reps=3, n_gwas=100_000, theta=theta, w=0.0225, seed=1)
    part = run_condition("S3", windows[:2], reps=2, n_gwas=100_000, theta=theta, w=0.0225, seed=1)
    assert part.equals(full.filter(pl.col("window").is_in([w.id for w in windows[:2]]) & (pl.col("rep") < 2)))
    other = run_condition("S1", windows, reps=3, n_gwas=100_000, theta=theta, w=0.0225, seed=1)
    assert not np.allclose(other["z"].to_numpy(), full["z"].to_numpy())


def test_s3_adds_a_background_to_every_variant():
    windows = synthetic_windows(5, n=300, m=30, seed=7)
    run = partial(run_condition, "S3", windows, reps=4, n_gwas=100_000, theta=prespecified_theta(), w=0.0225, seed=2)
    none = run(bg_h2=0.0)
    some = run(bg_h2=0.01)
    assert none["causal"].equals(some["causal"]) and not np.allclose(none["z"].to_numpy(), some["z"].to_numpy())
    one = run(n_causal_probs=(1.0,))
    assert one.group_by("window", "rep").agg(pl.col("causal").sum())["causal"].unique().to_list() == [1]


def test_causals_follow_the_prior_in_s1_and_not_in_s2():
    windows = synthetic_windows(4, n=200, m=200, seed=8)
    theta = prespecified_theta()
    shares = {}
    for cond in ("S1", "S2"):
        res = run_condition(cond, windows, reps=100, n_gwas=100_000, theta=theta, w=0.0225, seed=4)
        coding = []
        for i in range(4):
            for rep in range(100):
                rng = np.random.default_rng(np.random.SeedSequence([4, sim.CONDITIONS.index(cond), i, rep]))
                coding.append(synthetic_annotations(200, rng)[:, ANNOTATIONS.index("coding_splice")])
        shares[cond] = float(np.concatenate(coding)[res["causal"].to_numpy()].mean())
    assert shares["S2"] < 0.05 < shares["S1"]  # coding variants have ten times the prior odds


def test_synthetic_annotations():
    a = synthetic_annotations(200_000, np.random.default_rng(0))
    column = dict(zip(ANNOTATIONS, a.T, strict=True))
    ctx, ag = column["ctx_active"], column["ag_impact"]
    assert a.shape == (200_000, 5)
    assert (ctx > 0).mean() == pytest.approx(0.2, abs=0.005) and ctx[ctx > 0].min() >= 0.5 and ctx.max() < 1
    assert set(np.unique(column["e2g_linked"])) == {0.0, 1.0} and column["e2g_linked"].mean() == pytest.approx(0.1, abs=0.005)
    assert set(np.unique(column["coding_splice"])) == {0.0, 1.0} and column["coding_splice"].mean() == pytest.approx(0.01, abs=0.002)
    assert (ag > 0).mean() == pytest.approx(0.05, abs=0.003) and ag[ag > 0].mean() == pytest.approx(0.5, abs=0.01)
    assert np.array_equal(column["ag_x_ctx"], ag * ctx)


def _write_npz(path: Path, g: np.ndarray, chrom: str | None = "chr1") -> None:
    frequency = g.mean(axis=0) / 2
    arrays = {"g": g, "maf": np.minimum(frequency, 1 - frequency)}
    if chrom is not None:
        arrays["chrom"] = np.array(chrom)
    np.savez(path, **arrays)  # pyright: ignore[reportArgumentType]


def test_load_windows_standardizes_in_name_order_and_drops_the_holdout(tmp_path):
    g = synthetic_genotypes(50, 8, seed=1)
    for name, chrom in (("b", "chr2"), ("a", "chr1"), ("c", "chr8"), ("d", "22")):
        _write_npz(tmp_path / f"{name}.npz", g, chrom)
    windows = load_windows(tmp_path)
    assert [w.id for w in windows] == ["a", "b"]
    x = windows[0].x
    assert x.dtype == np.float64 and np.allclose(x.mean(0), 0) and np.allclose((x**2).mean(0), 1)
    assert windows[0].maf.shape == (8,)


@pytest.mark.parametrize(
    ("change", "message"),
    [("monomorphic", "monomorphic"), ("missing", "0, 1 or 2"), ("no_chrom", "chrom"), ("maf", "maf")],
)
def test_load_windows_refuses_a_broken_file(tmp_path, change, message):
    g = synthetic_genotypes(50, 8, seed=1)
    maf = np.full(8, 0.2)
    if change == "monomorphic":
        g[:, 3] = 1
    if change == "missing":
        g[0, 0] = -1
    if change == "maf":
        maf = maf[:5]
    arrays = {"g": g, "maf": maf} | ({} if change == "no_chrom" else {"chrom": np.array("chr1")})
    np.savez(tmp_path / "w.npz", **arrays)  # pyright: ignore[reportArgumentType]
    with pytest.raises(ValueError, match=message):
        load_windows(tmp_path)


def test_load_windows_needs_files(tmp_path):
    with pytest.raises(ValueError, match="no window"):
        load_windows(tmp_path)


def test_choose_n_takes_the_smallest_n_with_enough_confident_variants():
    windows = synthetic_windows(20, n=300, m=40, seed=11)
    theta = prespecified_theta()
    grid = (1_000, 100_000, 1_000_000)
    counts = [
        int((run_condition("S1", windows, reps=sim.REPS, n_gwas=n, theta=theta, w=0.0225, seed=3)["pip_prior"] >= 0.9).sum())
        for n in grid
    ]
    assert counts[0] < counts[1] < counts[2]
    assert choose_n(windows, theta, 0.0225, 3, grid=grid, min_top=counts[1] - 1) == 100_000
    assert choose_n(windows, theta, 0.0225, 3, grid=grid, min_top=counts[1]) == 1_000_000  # "more than"
    with pytest.raises(ValueError, match="PIP"):
        choose_n(windows, theta, 0.0225, 3, grid=grid, min_top=counts[2])


def _s3_like(rows: list[tuple[str, int, bool, float, float]]) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=["window", "rep", "causal", "pip_uniform", "pip_prior"], orient="row")


def test_a6_verdicts():
    good = [("w", rep, True, 0.95, 0.95) for rep in range(100)]
    assert sim.a6_verdict(_s3_like(good))["verdict"] == "pass"
    worse = [("w", rep, rep % 2 == 0, 0.5, 0.95) for rep in range(100)] + [("v", rep, True, 0.95, 0.5) for rep in range(100)]
    result = sim.a6_verdict(_s3_like(worse))
    assert result["verdict"] == "fail" and result["difference"] == pytest.approx(-0.5)
    assert (result["n_top_prior"], result["n_top_uniform"], result["n_loci"]) == (100, 100, 200)
    # Only one locus has a confident variant under the uniform prior: many replicates miss it.
    rare = [("w", rep, True, 0.95 if rep == 0 else 0.1, 0.95) for rep in range(100)]
    result = sim.a6_verdict(_s3_like(rare))
    assert result["verdict"] == "not evaluable" and "5%" in str(result["reason"])
    empty = sim.a6_verdict(_s3_like([("w", rep, True, 0.1, 0.95) for rep in range(10)]))
    assert empty["verdict"] == "not evaluable"


def test_a6_keeps_loci_without_a_confident_variant_in_the_bootstrap():
    rng = np.random.default_rng(0)
    rows = []
    for rep in range(200):
        for _ in range(3):
            top = rng.random() < 0.3
            rows.append(("w", rep, bool(rng.random() < 0.8), 0.95 if top and rng.random() < 0.7 else 0.1, 0.95 if top else 0.1))
    frame = _s3_like(rows)

    def stat(d: pl.DataFrame) -> float:
        return float(d.filter(pl.col("pip_prior") >= 0.9)["causal"].mean()) - float(d.filter(pl.col("pip_uniform") >= 0.9)["causal"].mean())  # type: ignore[arg-type]

    from epispectra.validate.metrics import cluster_bootstrap

    expected = cluster_bootstrap(frame.with_columns(locus=pl.col("rep")), stat, "locus")
    result = sim.a6_verdict(frame)
    assert (result["difference"], result["ci_low"], result["ci_high"]) == pytest.approx(tuple(expected), abs=1e-12)
