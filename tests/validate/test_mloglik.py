"""V6: marginal likelihoods of the prior against a uniform one (acceptance A7)."""
# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702

import numpy as np
import polars as pl
import pytest

from epispectra.core.abf import log_abf
from epispectra.core.candidates import select_candidates
from epispectra.core.eb import LocusBatch, concat_batches, log_marginals, start_offsets
from epispectra.core.posterior import log_posterior, prior_score
from epispectra.core.theta import ANNOTATIONS, LOCAL, PRESPECIFIED, Theta, uniform_theta
from epispectra.m2.fake import FakeBackend
from epispectra.pipeline import run_pipeline
from epispectra.validate.mloglik import batches_from_run, per_locus_differences, v6_table
from epispectra.validate.report import InputLoader
from tests.fixtures.runs import with_patch
from tests.fixtures.simulate import simulate_batch

# The run fixtures of the integration tests.
from tests.integration.conftest import fake_cfg_60_loci, genome_path, with_fake

__all__ = ["fake_cfg_60_loci", "genome_path", "with_fake"]

_ROWS = [
    "fixed_vs_uniform",
    "local_vs_uniform_window",
    "lookup_given_local_candidates",
    "fixed_vs_uniform_candidates",
    "fixed_no_interaction_vs_uniform",
]
_FIXED = Theta(dict(PRESPECIFIED), source={}, version="t")


def test_v6_signs_and_zero():
    batch, _ = concat_batches([simulate_batch(300, 50, {"ctx_active": 1.0}, seed=0)]); chroms = ["chr1"] * 300
    informative = Theta({**dict.fromkeys(ANNOTATIONS, 0.0), "ctx_active": 1.0}, source={}, version="t")
    t = v6_table(batch, batch, chroms, informative, n_boot=200)
    row = t.filter(pl.col("comparison") == "fixed_vs_uniform").row(0, named=True)
    assert row["mean_diff"] > 0 and row["ci_low"] > 0 and row["n_loci"] == 300
    zero = v6_table(batch, batch, chroms, uniform_theta(), n_boot=50).filter(pl.col("comparison") == "fixed_vs_uniform").row(0, named=True)
    assert (zero["mean_diff"], zero["ci_low"], zero["ci_high"]) == (0.0, 0.0, 0.0)


def _locus_study(
    truth: np.ndarray, n_loci: int, n: int, seed: int
) -> tuple[LocusBatch, LocusBatch, LocusBatch]:
    """Candidate batch, local window batch and window batch with every lookup known.

    One causal variant per locus, drawn with ``truth``; 150 other variants are in LD
    with it (controller-v6-sim-ld.py). Candidates as pass 1 selects them: the local
    part of the fixed prior, coverage 0.999, cap 1000.
    """
    v, w = 4e-4, 0.04
    rng = np.random.default_rng(seed)
    local = _FIXED.vector().copy()
    local[3:] = 0.0
    full, windows, cands, log_bfs, chosen = [], [], [], [], []
    while len(log_bfs) < n_loci:
        a = np.zeros((n, 5))
        a[:, 0] = rng.random(n) < 0.15
        a[:, 1] = rng.random(n) < 0.10
        a[:, 2] = rng.random(n) < 0.01
        impact = np.where(rng.random(n) < 0.2, rng.random(n), 0.0)
        a[:, 3], a[:, 4] = impact, impact * a[:, 0]
        causal = int(np.argmax(a @ truth + rng.gumbel(size=n)))
        zc = rng.standard_normal() * np.sqrt(1.0 + w / v)
        r = rng.normal(0.0, 0.05, n)
        block = rng.choice(n, size=150, replace=False)
        r[block] = rng.beta(6.0, 1.5, 150) * rng.choice([-1.0, 1.0], 150)
        r = np.clip(r, -0.999, 0.999)
        r[causal] = 1.0
        z = r * zc + np.sqrt(1.0 - r * r) * rng.standard_normal(n)
        if np.abs(z).max() < 5.45:  # a locus has a genome-wide significant variant
            continue
        log_bf = log_abf(z, np.full(n, v), w)
        alpha = np.exp(log_posterior(log_bf, prior_score(a, local))[0])
        keep = select_candidates(alpha, 0.999, 1000)
        full.append(a)
        windows.append(a[:, : len(LOCAL)])
        cands.append(a[keep])
        log_bfs.append(log_bf)
        chosen.append(keep)
    sizes = np.full(n_loci, n, dtype=np.int64)
    kept = np.array([int(k.sum()) for k in chosen], dtype=np.int64)
    log_bf = np.concatenate(log_bfs)
    mask = np.concatenate(chosen)
    return (
        LocusBatch(log_bf[mask], np.concatenate(cands), start_offsets(kept), ANNOTATIONS),
        LocusBatch(log_bf, np.concatenate(windows), start_offsets(sizes), LOCAL),
        LocusBatch(log_bf, np.concatenate(full), start_offsets(sizes), ANNOTATIONS),
    )


@pytest.fixture(scope="module")
def study() -> tuple[LocusBatch, LocusBatch, LocusBatch]:
    return _locus_study(_FIXED.vector(), n_loci=300, n=2000, seed=1)


def test_fixed_vs_uniform_is_the_sum_of_its_parts(study):
    cand, window, _ = study
    assert (np.diff(cand.offsets) < np.diff(window.offsets)).all()  # strict subsets
    d = per_locus_differences(cand, window, _FIXED)
    assert list(d) == _ROWS
    local = _FIXED.vector(LOCAL)
    part1 = log_marginals(local, window) - log_marginals(np.zeros(3), window)
    without = np.concatenate([local, np.zeros(2)])
    part2 = log_marginals(_FIXED.vector(), cand) - log_marginals(without, cand)
    assert np.array_equal(d["local_vs_uniform_window"], part1)
    assert np.array_equal(d["lookup_given_local_candidates"], part2)
    assert np.array_equal(d["fixed_vs_uniform"], part1 + part2)
    assert not np.allclose(d["fixed_vs_uniform"], d["fixed_vs_uniform_candidates"])


def test_two_step_is_close_to_the_whole_window_value_and_the_candidate_one_is_not():
    """1500 loci of 2000 variants, 150 of them in LD with the causal one, truth = fixed, seed 1.

    The size and the truth are those of case A of controller-v6-sim-ld.py, where the
    tolerance of 0.02 per locus holds. Here the two-step value is 0.017 below the
    whole-window one (standard error 0.006) and the candidate one 0.104 below.
    """
    cand, window, full = _locus_study(_FIXED.vector(), n_loci=1500, n=2000, seed=1)
    whole = float(
        (log_marginals(_FIXED.vector(), full) - log_marginals(np.zeros(5), full)).mean()
    )
    t = {r["comparison"]: r["mean_diff"] for r in v6_table(cand, window, ["chr1"] * 1500, _FIXED, n_boot=10).iter_rows(named=True)}
    assert abs(t["fixed_vs_uniform"] - whole) < 0.02
    assert t["fixed_vs_uniform_candidates"] - whole < -0.05


def test_rows_of_the_table(study):
    cand, window, _ = study
    table = v6_table(cand, window, ["chr1"] * 300, _FIXED, n_boot=100)
    assert table.columns == ["comparison", "mean_diff", "ci_low", "ci_high", "n_loci"]
    assert table["comparison"].to_list() == _ROWS and table["n_loci"].to_list() == [300] * 5
    d = per_locus_differences(cand, window, _FIXED)
    for row in table.iter_rows(named=True):
        assert row["mean_diff"] == pytest.approx(d[row["comparison"]].mean(), abs=1e-12)
        assert row["ci_low"] <= row["mean_diff"] <= row["ci_high"]
    assert table.equals(v6_table(cand, window, ["chr1"] * 300, _FIXED, n_boot=100))


def test_no_interaction_row_sets_the_weight_of_ag_x_ctx_to_zero(study):
    cand, window, _ = study
    without = Theta({**PRESPECIFIED, "ag_x_ctx": 0.0}, source={}, version="t")
    d, e = (per_locus_differences(cand, window, theta) for theta in (_FIXED, without))
    assert np.array_equal(d["fixed_no_interaction_vs_uniform"], e["fixed_vs_uniform"])
    assert not np.array_equal(d["fixed_no_interaction_vs_uniform"], d["fixed_vs_uniform"])


def test_eb_row_uses_the_holdout_loci_only(study):
    cand, window, _ = study
    chroms = ["chr8" if i < 40 else "chr22" if i < 60 else "chr2" for i in range(300)]
    eb = Theta({**PRESPECIFIED, "ctx_active": 0.2}, source={}, version="eb")
    table = v6_table(cand, window, chroms, _FIXED, eb, n_boot=100)
    assert table["comparison"].to_list() == [*_ROWS, "eb_vs_uniform_holdout"]
    row = table.row(5, named=True)
    assert row["n_loci"] == 60
    assert row["mean_diff"] == pytest.approx(
        per_locus_differences(cand, window, eb)["fixed_vs_uniform"][:60].mean(), abs=1e-12
    )
    none = v6_table(cand, window, ["chr2"] * 300, _FIXED, eb, n_boot=10).row(5, named=True)
    assert (none["n_loci"], none["mean_diff"], none["ci_low"]) == (0, None, None)


def test_v6_table_refuses_batches_of_different_loci(study):
    cand, window, _ = study
    other = simulate_batch(299, 20, {"ctx_active": 1.0}, seed=0)
    with pytest.raises(ValueError, match="300 and 299 loci"):
        v6_table(cand, other, ["chr1"] * 300, _FIXED)
    with pytest.raises(ValueError, match="chromosomes"):
        v6_table(cand, window, ["chr1"] * 299, _FIXED)


@pytest.fixture
def run_dir(fake_cfg_60_loci, with_fake: FakeBackend):
    """A run with 60 loci: 18 on chr1 and chr2, 12 on chr8 and chr22; some without a score."""
    variants = pl.read_csv(fake_cfg_60_loci.input.sumstats, separator="\t")
    with_fake._missing = frozenset(  # pyright: ignore[reportPrivateUsage]
        f"chr{c}:{p}:{o}:{e}"
        for c, p, o, e in variants.select(
            "chromosome", "base_pair_location", "other_allele", "effect_allele"
        ).rows()[::7]
    )
    return run_pipeline(with_patch(fake_cfg_60_loci, sequence={"max_candidates_per_locus": 3}))


def _opened(tmp_path) -> InputLoader:
    loader = InputLoader()
    loader.open_holdout(tmp_path / "log.tsv", "v6", "ab" * 32, None)
    return loader


def test_batches_from_run_are_the_batches_of_the_run(run_dir, tmp_path):
    cand, window, chroms = batches_from_run(run_dir, _opened(tmp_path))
    assert cand.names == ANNOTATIONS and window.names == LOCAL
    loci = pl.read_parquet(run_dir / "m1_loci.parquet")
    variants = pl.read_parquet(run_dir / "m1_variants.parquet")
    ids = variants["locus_id"].unique(maintain_order=True).to_list()
    assert cand.n_loci == window.n_loci == loci.height == len(ids) == 60
    # the same loci in the same order
    chrom_of = dict(loci.select("locus_id", "chrom").iter_rows())
    assert chroms == [chrom_of[locus_id] for locus_id in ids]
    sizes = dict(variants.group_by("locus_id").len().iter_rows())
    assert np.diff(window.offsets).tolist() == [sizes[locus_id] for locus_id in ids]
    assert np.array_equal(cand.offsets, start_offsets(variants["is_candidate"].to_numpy())[window.offsets])
    assert (np.diff(cand.offsets) < np.diff(window.offsets)).all()
    # the annotation values of the run, also those that stand in for a missing score
    posterior = variants.filter("is_candidate").join(
        pl.read_parquet(run_dir / "m5_posterior.parquet"),
        on=["locus_id", "variant_id"],
        how="left",
        maintain_order="left",
    )
    assert "backend_missing" in posterior["flags"].explode().to_list()
    assert np.array_equal(cand.a, posterior.select(ANNOTATIONS).to_numpy())
    assert np.array_equal(cand.log_bf, posterior["log_bf"].to_numpy())


def test_batches_from_run_without_the_holdout(run_dir):
    cand, window, chroms = batches_from_run(run_dir)
    assert cand.n_loci == window.n_loci == len(chroms) == 36
    assert set(chroms) == {"chr1", "chr2"}


def test_batches_from_a_run_without_a_backend(fake_cfg_60_loci):
    rd = run_pipeline(with_patch(fake_cfg_60_loci, sequence={"backend": "none"}))
    cand, _, _ = batches_from_run(rd)
    assert cand.n_loci == 36 and cand.a[:, 3:].max() == 0
    d = per_locus_differences(cand, batches_from_run(rd)[1], _FIXED)
    assert (d["lookup_given_local_candidates"] == 0).all()
