"""Whole runs on synthetic data with ``finemap.method: susie_rss``.

R is not needed: ``standin_susie_rss`` takes the place of the bridge, and the tests write
the LD files, as identity matrices, from the tables of a dry run.
"""

import dataclasses
import json
import logging
from pathlib import Path
from typing import NoReturn

import numpy as np
import polars as pl
import pytest
from polars.testing import assert_frame_equal
from scipy.special import logsumexp

from epispectra.config import Config, Thresholds
from epispectra.core.theta import uniform_theta
from epispectra.m0.refseq import RefGenome
from epispectra.m1.susie_path import AlignedLocus
from epispectra.m2 import lookup
from epispectra.m2.fake import FakeBackend, FakeLiveBackend
from epispectra.m5.integrate import IntegrateOutputs, assemble_annotations, integrate
from epispectra.m6.cards import build_card, load_run_tables, select_card_variants
from epispectra.m6.mechanism import FLAGS
from epispectra.m6.render import render_card_md
from epispectra.pipeline import RunContext, UsageError, dry_run_report, run_pipeline
from epispectra.schemas import M5_EFFECTS, M5_LOCI, M5_LOCI_SUSIE, M5_POSTERIOR
from epispectra.susie import bridge
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.runs import with_patch
from tests.fixtures.sumstats import SynthLocus
from tests.fixtures.susie_standin import standin_susie_rss
from tests.integration.conftest import genome_path, make_offline_cfg

__all__ = ["genome_path"]

# chr1_800000 has a second strong variant 20 kb from its lead.
_TWO = "chr1_800000"
_ONE = "chr1_3000000"
_OTHER = "chr2_2000000"
_LOCI = (
    SynthLocus("chr1", 800_000, 8.0),
    SynthLocus("chr1", 820_000, -7.0, n_variants=1),
    SynthLocus("chr1", 3_000_000, -7.5),
    SynthLocus("chr2", 2_000_000, 9.0),
)


def _no_r(*args: object) -> NoReturn:
    raise AssertionError("susieR must not be called")


@pytest.fixture
def standin(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bridge, "susie_rss", standin_susie_rss)


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: FakeBackend())  # pyright: ignore[reportUnknownLambdaType]
    monkeypatch.setattr(lookup, "make_live", lambda cfg: FakeLiveBackend())  # pyright: ignore[reportUnknownLambdaType]


@pytest.fixture
def abf_cfg(tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle) -> Config:
    cfg = make_offline_cfg(tmp_path, genome, genome_path, mini, _LOCI)
    return with_patch(cfg, sequence={"backend": "atlas"})


@pytest.fixture
def cfg(tmp_path: Path, abf_cfg: Config) -> Config:
    return with_patch(abf_cfg, finemap={"method": "susie_rss", "ld_dir": tmp_path / "ld"})


def _write_ld(
    cfg: Config,
    run_dir: Path,
    drop: dict[str, list[str]] | None = None,
    rho: float = 0.0,
    shuffle: bool = False,
) -> None:
    """A matrix over the window variants of every locus of ``run_dir``: the correlation of
    two variants is ``rho`` to the power of their distance in the window, so the identity by
    default. With ``shuffle`` the file holds the variants in another order."""
    ld_dir = cfg.finemap.ld_dir
    assert ld_dir is not None
    ld_dir.mkdir(exist_ok=True)
    window = pl.read_parquet(run_dir / "m1_variants.parquet")
    for (locus_id,), rows in window.group_by("locus_id"):
        left_out = (drop or {}).get(str(locus_id), [])
        ids = np.array([v for v in rows["variant_id"].to_list() if v not in left_out])
        at = np.arange(ids.size)
        r = rho ** np.abs(at[:, None] - at[None, :])
        order = np.random.default_rng(0).permutation(ids.size) if shuffle else at
        np.savez(ld_dir / f"{locus_id}.npz", variant_id=ids[order],
                 r=r[np.ix_(order, order)].astype(np.float32))


def _with_ld(cfg: Config, **drop: list[str]) -> None:
    _write_ld(cfg, run_pipeline(cfg, dry_run=True), drop)


def _table(run_dir: Path, name: str) -> pl.DataFrame:
    return pl.read_parquet(run_dir / f"{name}.parquet")


def _locus(run_dir: Path, name: str, locus_id: str) -> pl.DataFrame:
    return _table(run_dir, name).filter(pl.col("locus_id") == locus_id)


def _causal(run_dir: Path, locus_id: str, *positions: int) -> pl.DataFrame:
    chrom = locus_id.split("_", maxsplit=1)[0]
    wanted = [f"{chrom}:{p}:" for p in positions]
    rows = _locus(run_dir, "m5_posterior", locus_id)
    found = rows.filter(pl.any_horizontal(pl.col("variant_id").str.starts_with(w) for w in wanted))
    assert found.height == len(positions)
    return found


def _card(run_dir: Path, variant_id: str) -> tuple[dict[str, object], str]:
    path = run_dir / "cards" / _TWO / variant_id.replace(":", "_")
    return (json.loads(path.with_suffix(".json").read_text(encoding="utf-8")),
            path.with_suffix(".md").read_text(encoding="utf-8"))


def _identity(posterior: pl.DataFrame) -> float:
    error = posterior["log_bf"] + posterior["prior_score"] - posterior["log_z_locus"]
    return float((error - posterior["log_alpha"]).abs().max())  # pyright: ignore[reportArgumentType]


# ---- U14 b: a whole run ----


def test_a_whole_run(cfg: Config, standin: None, backend: None):
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)

    posterior, loci = _table(run_dir, "m5_posterior"), _table(run_dir, "m5_loci")
    effects = _table(run_dir, "m5_effects")
    assert posterior.columns == [*M5_POSTERIOR, "effect"]
    assert loci.columns == [*M5_LOCI, *M5_LOCI_SUSIE]
    assert effects.columns == list(M5_EFFECTS)
    assert _identity(posterior) <= 1e-9
    assert (effects["log_alpha"] - effects["alpha"].log()).abs().max() <= 1e-9  # pyright: ignore[reportOperatorIssue]

    two = loci.row(by_predicate=pl.col("locus_id") == _TWO, named=True)
    causal = _causal(run_dir, _TWO, 800_000, 820_000)
    assert two["n_effects"] == 2 and two["cs95_size"] == 2
    assert (causal["pip"] > 0.9).all() and causal["in_cs95"].all()
    assert sorted(causal["effect"].to_list()) == sorted(set(causal["effect"].to_list()))
    assert sorted(causal["rank"].to_list()) == [1, 2]
    for row in loci.iter_rows(named=True):
        assert "single_signal_assumed" not in row["flags"] and "ld_missing" not in row["flags"]
        assert row["w_stable"] is None and row["theta_stable"] is None
        assert "w_sensitive" not in row["flags"] and "theta_sensitive" not in row["flags"]
        assert row["excluded_mass_bound"] == row["alpha_outside_max"]
        assert row["alpha_max_abs_diff"] <= 1e-12 and row["ld_z_lambda"] == 0.0
        assert (row["n_no_ld"], row["n_no_direction"]) == (0, 0)
    # The uniform columns stay the single-signal values of m1_bf.
    bf = _table(run_dir, "m1_bf").select("variant_id", single="alpha_uniform")
    joined = posterior.join(bf, on="variant_id", how="left")
    assert (joined["alpha_uniform"] == joined["single"]).all()
    # Two independent signals are not competitors of each other.
    assert not any("close_competitor" in flags for flags in causal["flags"].to_list())

    # The effect rows: kept effects only, candidates and set members.
    mine = effects.filter(pl.col("locus_id") == _TWO)
    assert mine["effect"].n_unique() == 2
    assert mine.filter("in_cs").height == 2 and (mine["cs_purity"] == 1.0).all()
    assert set(causal["variant_id"]) <= set(mine["variant_id"])

    card, text = _card(run_dir, causal["variant_id"][0])
    own = causal.row(0, named=True)
    assert card["ledger"]["effect"] == own["effect"]  # pyright: ignore[reportIndexIssue]
    assert "single_signal_assumed" not in card["flags"]["list"]  # pyright: ignore[reportIndexIssue]
    assert f"effect {own['effect']}" in text and "natural log of the PIP" not in text
    report = (run_dir / "reports" / f"{_TWO}.md").read_text(encoding="utf-8")
    assert "SuSiE" in report and "natural log of the PIP" not in report
    summary = (run_dir / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "ld_missing" in summary and "SuSiE" in summary
    assert (run_dir / "stages" / "m6.json").is_file()


def test_fit_2_adds_the_lookup_scores(cfg: Config, standin: None, backend: None):
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    posterior = _table(run_dir, "m5_posterior")
    assert (posterior["contrib_ag_impact"] > 0).any()
    # A variant that is not a candidate has lookup terms of 0 in fit 2 only; the effect
    # rows of a candidate agree with its posterior row.
    effects = _table(run_dir, "m5_effects")
    joined = posterior.join(effects, on=["locus_id", "effect", "variant_id"], how="inner", suffix="_e")
    assert joined.height == posterior.height
    assert np.allclose(joined["log_alpha"], joined["log_alpha_e"], atol=1e-12)
    assert np.allclose(joined["log_bf"], joined["lbf"], atol=1e-12)
    assert np.allclose(joined["log_z_locus"], joined["log_z"], atol=1e-12)


# ---- U14 c: a locus without an LD file ----


def test_a_locus_without_an_ld_file(cfg: Config, abf_cfg: Config, standin: None, backend: None):
    _with_ld(cfg)
    assert cfg.finemap.ld_dir is not None
    (cfg.finemap.ld_dir / f"{_OTHER}.npz").unlink()
    run_dir = run_pipeline(cfg)
    abf = run_pipeline(abf_cfg)

    for name in ("m1_variants", "m5_posterior"):
        mine = _locus(run_dir, name, _OTHER)
        assert mine.select(_table(abf, name).columns).equals(_locus(abf, name, _OTHER))
    assert _locus(run_dir, "m5_posterior", _OTHER)["effect"].null_count() == mine.height
    locus = _locus(run_dir, "m5_loci", _OTHER).row(0, named=True)
    other = _locus(abf, "m5_loci", _OTHER).row(0, named=True)
    assert set(locus["flags"]) == {*other["flags"], "ld_missing"}
    assert "single_signal_assumed" in locus["flags"]
    assert all(locus[name] is None for name in M5_LOCI_SUSIE)
    assert {k: locus[k] for k in M5_LOCI if k != "flags"} == {k: other[k] for k in M5_LOCI if k != "flags"}
    assert _OTHER not in _table(run_dir, "m5_effects")["locus_id"].to_list()
    report = (run_dir / "reports" / f"{_OTHER}.md").read_text(encoding="utf-8")
    assert "ld_missing: No LD matrix covered this locus, so a single signal was assumed." in report
    assert "| Uniform PIP |" in report and "(single signal)" not in report
    cards = list((run_dir / "cards" / _OTHER).glob("*.json"))
    assert cards
    for path in cards:
        stat = json.loads(path.read_text(encoding="utf-8"))["stat"]
        _assert_uniform_values_shown(stat, path.with_suffix(".md").read_text(encoding="utf-8"))
    record = json.loads((run_dir / "stages" / "m1_pass1.json").read_text(encoding="utf-8"))
    assert any(_OTHER in warning for warning in record["warnings"])


def test_variants_that_the_ld_file_lacks(cfg: Config, standin: None, backend: None):
    first = run_pipeline(cfg, dry_run=True)
    window = _locus(first, "m1_variants", _ONE)
    dropped = window.sort("alpha_uniform")["variant_id"].head(5).to_list()
    _write_ld(cfg, first, {_ONE: dropped})
    run_dir = run_pipeline(cfg)
    locus = _locus(run_dir, "m5_loci", _ONE).row(0, named=True)
    assert (locus["n_no_ld"], locus["n_no_direction"]) == (5, 0)
    mine = _locus(run_dir, "m1_variants", _ONE)
    assert not mine.filter("is_candidate")["variant_id"].is_in(dropped).any()


def test_a_locus_where_no_effect_is_found(
    cfg: Config, standin: None, backend: None, genome: RefGenome
):
    weak = with_patch(cfg, loci={"restrict_to": ["chr1:1700001-1900000"]})
    _with_ld(weak)
    run_dir = run_pipeline(weak)
    locus = _table(run_dir, "m5_loci").row(0, named=True)
    assert locus["n_effects"] == 0 and locus["cs95_size"] == 0
    # U21: with no effect there is no share outside the candidates to report.
    assert locus["alpha_outside_max"] is None and locus["excluded_mass_bound"] is None
    assert "coverage_low" not in locus["flags"] and locus["n_candidates"] > 0
    report = (run_dir / "reports" / f"{locus['locus_id']}.md").read_text(encoding="utf-8")
    assert "mass outside the candidates: No data." in report
    posterior = _table(run_dir, "m5_posterior")
    assert (posterior["pip"] == 0).all() and posterior["effect"].null_count() == posterior.height
    assert _identity(posterior) <= 1e-9
    assert _table(run_dir, "m5_effects").height == 0
    assert list((run_dir / "cards").rglob("*.md"))
    record = json.loads((run_dir / "stages" / "m5.json").read_text(encoding="utf-8"))
    assert any("no effect" in warning for warning in record["warnings"])


# ---- U14 e: configuration errors ----


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"prior": {"mode": "eb"}}, "eb"),
        ({"finemap": {"ld_dir": None}}, "ld_dir"),
        ({"finemap": {"ld_dir": "nowhere"}}, "no such directory"),
    ],
)
def test_configuration_errors(cfg: Config, patch: dict[str, dict[str, object]], message: str):
    (cfg.finemap.ld_dir or Path()).mkdir(exist_ok=True)
    with pytest.raises(UsageError, match=message):
        run_pipeline(with_patch(cfg, **patch))
    assert not cfg.runtime.out_dir.exists()


def test_without_a_sample_size(cfg: Config):
    table = pl.read_csv(cfg.input.sumstats, separator="\t")
    table.drop("n").write_csv(cfg.input.sumstats, separator="\t")
    with pytest.raises(UsageError, match="sample size"):
        run_pipeline(with_patch(cfg, input={"n_total": None}), dry_run=True)


def test_the_sample_size_of_a_locus_is_the_median_else_n_total(
    cfg: Config, backend: None, monkeypatch: pytest.MonkeyPatch
):
    seen: list[int] = []

    def fit(z: np.ndarray, r: np.ndarray, n: int, weights: np.ndarray, effects: int, **more: bool):
        seen.append(n)
        return standin_susie_rss(z, r, n, weights, effects, **more)

    monkeypatch.setattr(bridge, "susie_rss", fit)
    table = pl.read_csv(cfg.input.sumstats, separator="\t")
    table.with_columns(n=pl.lit(54_321)).write_csv(cfg.input.sumstats, separator="\t")
    _with_ld(cfg)
    run_pipeline(cfg)
    assert set(seen) == {54_321}


# ---- U14 f: the dry run ----


def test_a_dry_run_needs_no_ld_files_and_no_r(cfg: Config, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bridge, "susie_rss", _no_r)
    assert cfg.finemap.ld_dir is not None and not cfg.finemap.ld_dir.exists()
    run_dir = run_pipeline(cfg, dry_run=True)
    report = dry_run_report(RunContext(cfg, run_dir, logging.getLogger("test")))
    loci = _table(run_dir, "m1_loci")
    assert report["n_candidates"] > 0 and report["n_loci"] == loci.height == 3
    assert report["ld_files"] == [
        {
            "locus_id": row["locus_id"],
            "chrom": row["chrom"],
            "start": row["start"],
            "end": row["end"],
            "path": (cfg.finemap.ld_dir / f"{row['locus_id']}.npz").as_posix(),
            "exists": False,
        }
        for row in loci.iter_rows(named=True)
    ]


def test_resume_after_a_dry_run_fits_again(cfg: Config, standin: None, backend: None):
    first = run_pipeline(cfg, dry_run=True)
    _write_ld(cfg, first)
    # The LD files are there at the second dry run, so that the inputs of pass 1 are the
    # same for it and for the run that follows.
    second = run_pipeline(cfg, dry_run=True)
    run_dir = run_pipeline(cfg, resume=True)
    assert run_dir == second
    assert _table(run_dir, "m5_loci")["n_effects"].to_list() and _table(run_dir, "m5_effects").height
    record = json.loads((run_dir / "stages" / "m1_pass1.json").read_text(encoding="utf-8"))
    assert record["counts"] == {}


def test_m5_refuses_the_candidates_of_a_dry_run(cfg: Config, standin: None):
    offline = with_patch(cfg, sequence={"backend": "none"})
    _with_ld(offline)
    run_pipeline(offline, dry_run=True)
    with pytest.raises(RuntimeError, match="dry run"):
        run_pipeline(offline, ["m5"], resume=True)


def test_resume_sees_a_changed_ld_file(cfg: Config, monkeypatch: pytest.MonkeyPatch, backend: None):
    calls: list[int] = []

    def fit(z: np.ndarray, r: np.ndarray, n: int, weights: np.ndarray, effects: int, **more: bool):
        calls.append(z.size)
        return standin_susie_rss(z, r, n, weights, effects, **more)

    monkeypatch.setattr(bridge, "susie_rss", fit)
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    assert len(calls) == 6  # two fits of three loci
    run_pipeline(cfg, resume=True)
    assert len(calls) == 6
    window = _locus(run_dir, "m1_variants", _ONE)
    _write_ld(cfg, run_dir, {_ONE: window.sort("alpha_uniform")["variant_id"].head(1).to_list()})
    run_pipeline(cfg, resume=True)
    assert len(calls) == 12
    assert _locus(run_dir, "m5_loci", _ONE)["n_no_ld"].to_list() == [1]


# ---- U14 h: the core path keeps its columns ----


def test_an_abf_run_has_the_columns_and_files_it_had(abf_cfg: Config, backend: None):
    run_dir = run_pipeline(abf_cfg)
    assert _table(run_dir, "m5_posterior").columns == list(M5_POSTERIOR)
    assert _table(run_dir, "m5_loci").columns == list(M5_LOCI)
    assert _table(run_dir, "m1_variants").columns == [
        "locus_id", "variant_id", "log_bf", "alpha_pass1", "alpha_uniform", "is_candidate",
    ]
    assert len(M5_POSTERIOR) == 23 and len(M5_LOCI) == 16 and len(FLAGS) == 13
    assert not (run_dir / "m5_effects.parquet").exists()
    assert "ld_missing" not in (run_dir / "reports" / "summary.md").read_text(encoding="utf-8")
    card = json.loads(next((run_dir / "cards").rglob("*.json")).read_text(encoding="utf-8"))
    assert "effect" not in card["ledger"]
    record = json.loads((run_dir / "stages" / "m1_pass1.json").read_text(encoding="utf-8"))
    assert record["counts"] == {} and not any(k.startswith("ld/") for k in record["input_hashes"])


def test_the_report_tables_have_one_line_per_row(cfg: Config, abf_cfg: Config, standin: None, backend: None):
    _with_ld(cfg)
    for run_dir in (run_pipeline(cfg), run_pipeline(abf_cfg)):
        lines = (run_dir / "reports" / f"{_ONE}.md").read_text(encoding="utf-8").splitlines()
        header = next(i for i, line in enumerate(lines) if line.startswith("| Rank |"))
        columns = lines[header].count("|")
        # U24: on a SuSiE locus the column names what it is.
        several = (run_dir / "m5_effects.parquet").exists()
        assert ("| Uniform PIP (single signal) |" if several else "| Uniform PIP |") in lines[header]
        table = lines[header : header + 2 + _locus(run_dir, "m5_posterior", _ONE).height]
        assert [line.count("|") for line in table] == [columns] * len(table)


# ---- U18: "without the prior" inside an effect ----

_LINE = (
    "The uniform-prior values are single-signal values and are not shown for a locus fitted "
    "with several signals."
)


def _assert_uniform_values_shown(stat: dict[str, object], markdown: str) -> None:
    for name in ("pip_uniform", "rank_uniform", "in_cs95_uniform", "cs95_size_uniform"):
        assert stat[name] is not None, name
    assert "not computed" not in markdown and _LINE not in markdown
    assert "the uniform ones among all variants of its window." in markdown


def test_a_second_signal_is_not_prior_dominated(cfg: Config, standin: None, backend: None):
    flat = with_patch(cfg, prior={"mode": "uniform"})  # every prior term is 0
    _with_ld(flat)
    run_dir = run_pipeline(flat)
    causal = _causal(run_dir, _TWO, 800_000, 820_000)
    # One of the two has next to no uniform single-signal posterior.
    assert causal["alpha_uniform"].min() < 0.05 and causal["alpha"].min() >= 0.5  # pyright: ignore[reportOperatorIssue]
    assert not any("prior_dominated" in flags for flags in causal["flags"].to_list())
    assert _locus(run_dir, "m5_loci", _TWO)["prior_changed_top"].to_list() == [False]


def _integrate_with_a_prior_led_variant(
    cfg: Config, monkeypatch: pytest.MonkeyPatch, lbf_of_two: tuple[float, float], kept: bool,
    weight: float,
) -> tuple[IntegrateOutputs, list[str]]:
    """``integrate`` on one locus where only the second variant has a prior term and the
    first effect has the log Bayes factors ``lbf_of_two`` at the first two variants."""
    offline = with_patch(cfg, sequence={"backend": "none"})
    run_dir = run_pipeline(offline, dry_run=True)
    variants = _locus(run_dir, "m1_variants", _ONE).with_columns(is_candidate=pl.lit(True))
    ids = variants["variant_id"].to_list()
    size = len(ids)
    local = pl.DataFrame({"variant_id": ids}).with_columns(
        ctx_active=pl.lit(0.0),
        e2g_linked=pl.lit(0.0),
        coding_splice=(pl.int_range(pl.len()) == 1).cast(pl.Float64),
    )
    theta = uniform_theta()
    theta = dataclasses.replace(theta, values=theta.values | {"coding_splice": weight})

    def fit(z: np.ndarray, r: np.ndarray, n: int, weights: np.ndarray, effects: int, **more: bool):
        lbf = np.zeros((effects, size))
        lbf[0, 0], lbf[0, 1] = lbf_of_two
        log_alpha = lbf + np.log(weights)
        alpha = np.exp(log_alpha - np.asarray(logsumexp(log_alpha, axis=1, keepdims=True)))
        prior_var = np.eye(effects)[0] if kept else np.zeros(effects)
        return bridge.SusieFit(lbf, alpha, prior_var, True, None)

    monkeypatch.setattr(bridge, "susie_rss", fit)
    aligned = AlignedLocus(
        rows=np.arange(size), z=np.zeros(size), r=np.eye(size, dtype=np.float32), n=1000,
        n_no_ld=0, n_no_direction=0,
    )
    made = integrate(
        variants,
        _locus(run_dir, "m1_loci", _ONE),
        _table(run_dir, "m0_variants"),
        assemble_annotations(variants, local, None),
        theta,
        "fixed",
        0.04,
        local=local,
        susie=lambda locus_id, rows: aligned,
    )
    return made, ids


def test_a_variant_that_leads_its_effect_only_through_the_prior(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
):
    # Variant 1 leads only with its 5 nats of prior.
    made, ids = _integrate_with_a_prior_led_variant(cfg, monkeypatch, (10.0, 6.0), True, 5.0)
    top = made.posterior.filter(pl.col("rank") == 1).row(0, named=True)
    assert top["variant_id"] == ids[1] and top["alpha"] >= 0.5
    assert "prior_dominated" in top["flags"]
    assert made.posterior.filter(pl.col("flags").list.contains("prior_dominated")).height == 1
    assert made.loci["prior_changed_top"].to_list() == [True]


def test_a_locus_without_a_kept_effect_is_never_prior_dominated(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
):
    # As susieR leaves an effect without a signal: no Bayes factors, so alpha is the prior.
    made, ids = _integrate_with_a_prior_led_variant(cfg, monkeypatch, (0.0, 0.0), False, 10.0)
    top = made.posterior.filter(pl.col("rank") == 1).row(0, named=True)
    assert top["variant_id"] == ids[1] and top["alpha"] >= 0.5 and top["pip"] == 0
    assert not made.posterior.filter(pl.col("flags").list.contains("prior_dominated")).height
    assert made.loci["prior_changed_top"].to_list() == [False]


def test_the_card_of_a_susie_locus_shows_no_uniform_pip_and_rank(
    cfg: Config, abf_cfg: Config, standin: None, backend: None
):
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    card, text = _card(run_dir, _causal(run_dir, _TWO, 820_000)["variant_id"][0])
    stat = card["stat"]
    for name in ("pip_uniform", "rank_uniform", "in_cs95_uniform", "cs95_size_uniform"):
        assert stat[name] is None, name  # pyright: ignore[reportIndexIssue]
    section = text.split("## 1. Statistical evidence")[1].split("## 2.")[0].splitlines()
    table = [line for line in section if line.startswith("| ") and "---" not in line][1:]
    assert len(table) == 4 and all(line.endswith("| not computed |") for line in table)
    # No other sentence speaks of uniform values.
    assert [line for line in section if "uniform" in line and not line.startswith("|")] == [_LINE]

    abf = run_pipeline(abf_cfg)
    for path in (abf / "cards").rglob("*.json"):
        stat = json.loads(path.read_text(encoding="utf-8"))["stat"]
        _assert_uniform_values_shown(stat, path.with_suffix(".md").read_text(encoding="utf-8"))


# ---- U19: a file with mixed strands ----

_STRANDS = (
    "The sign of palindromic variants can be wrong in a file with mixed strands; see ld_z_lambda."
)


def _stage_warnings(run_dir: Path) -> list[str]:
    records = (run_dir / "stages").glob("m[15]*.json")
    return [w for p in records for w in json.loads(p.read_text(encoding="utf-8"))["warnings"]]


def test_other_strand_matches_give_one_warning(cfg: Config, standin: None, backend: None):
    table = pl.read_csv(cfg.input.sumstats, separator="\t")
    # Write three rows that are not palindromic on the other strand.
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    pairs = list(zip(table["effect_allele"], table["other_allele"], strict=True))
    turned = [i for i, (a, b) in enumerate(pairs) if complement.get(a) not in (None, b)][:3]
    assert len(turned) == 3
    for column in ("effect_allele", "other_allele"):
        values = table[column].to_list()
        for i in turned:
            values[i] = complement[values[i]]
        table = table.with_columns(pl.Series(column, values))
    table.write_csv(cfg.input.sumstats, separator="\t")
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    found = [w for w in _stage_warnings(run_dir) if _STRANDS in w]
    assert len(found) == 1 and found[0].startswith("3 variants of the run ")


def test_without_other_strand_matches_there_is_no_warning(
    cfg: Config, standin: None, backend: None
):
    _with_ld(cfg)
    assert not any(_STRANDS in w for w in _stage_warnings(run_pipeline(cfg)))


# ---- U20: the mismatch of LD and z is computed in fit 2 only ----


def test_only_fit_2_asks_for_the_mismatch(
    cfg: Config, backend: None, monkeypatch: pytest.MonkeyPatch
):
    asked: list[bool] = []

    def fit(z: np.ndarray, r: np.ndarray, n: int, weights: np.ndarray, effects: int, **more: bool):
        asked.append(more.get("mismatch", False))
        return standin_susie_rss(z, r, n, weights, effects, **more)

    monkeypatch.setattr(bridge, "susie_rss", fit)
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    assert asked == [False] * 3 + [True] * 3
    assert _table(run_dir, "m5_loci")["ld_z_lambda"].to_list() == [0.0] * 3


# ---- U28: the comparison inside an effect ----


def test_the_card_compares_with_the_other_variants_of_its_effect(
    cfg: Config, standin: None, backend: None
):
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    effects = _locus(run_dir, "m5_effects", _TWO)
    posterior = _locus(run_dir, "m5_posterior", _TWO)
    causal = _causal(run_dir, _TWO, 800_000, 820_000)
    for own in causal.iter_rows(named=True):
        card, text = _card(run_dir, own["variant_id"])
        of_effect = effects.filter(pl.col("effect") == own["effect"]).sort(
            ["alpha", "variant_id"], descending=[True, False]
        )
        others = of_effect.filter(pl.col("variant_id") != own["variant_id"])
        # The other causal variant has its own main effect, yet is a row of this one.
        assert others.height >= 1
        ledger = card["ledger"]
        listed = ledger["effect_variants"]  # pyright: ignore[reportIndexIssue]
        assert [v["variant_id"] for v in listed] == others["variant_id"].to_list()  # pyright: ignore
        assert [v["alpha"] for v in listed] == others["alpha"].to_list()  # pyright: ignore
        compared = ledger["next_variant"]  # pyright: ignore[reportIndexIssue]
        other = others.row(0, named=True)
        assert compared["variant_id"] == other["variant_id"]  # pyright: ignore
        mine = of_effect.filter(pl.col("variant_id") == own["variant_id"]).row(0, named=True)
        assert compared["log_bf_diff"] == pytest.approx(mine["lbf"] - other["lbf"])  # pyright: ignore
        assert compared["log_posterior_diff"] == pytest.approx(  # pyright: ignore
            mine["log_alpha"] - other["log_alpha"]
        )
        scores = dict(posterior.select("variant_id", "prior_score").iter_rows())
        if other["variant_id"] in scores and posterior.filter(
            pl.col("variant_id") == other["variant_id"]
        )["effect"].item() == own["effect"]:
            assert compared["prior_diff"] == pytest.approx(  # pyright: ignore
                own["prior_score"] - scores[other["variant_id"]]
            )
        assert "only candidate" not in text
        assert all(f"| {v} |" in text for v in others["variant_id"].to_list())
        assert "m5_effects.parquet" in ledger["source"]  # pyright: ignore


def test_an_effect_with_one_row_says_so(cfg: Config, standin: None, backend: None):
    _with_ld(cfg)
    run_dir = run_pipeline(cfg)
    tables = load_run_tables(run_dir, Thresholds())
    own = _causal(run_dir, _TWO, 800_000).row(0, named=True)
    alone = dataclasses.replace(
        tables, effects=tables.effects.filter(pl.col("variant_id") == own["variant_id"])
    )
    alone = dataclasses.replace(alone, selected=select_card_variants(alone.posterior))
    card = build_card(own["variant_id"], alone)
    assert card["ledger"]["next_variant"] is None and card["ledger"]["effect_variants"] == []
    assert "This variant is the only candidate of the effect." in render_card_md(card)


# ---- U29: no path of an LD file in the run ----


def _run_texts(run_dir: Path) -> str:
    files = [
        *run_dir.glob("stages/*.json"),
        *run_dir.glob("manifest.json"),
        *run_dir.glob("logs/run.log"),
        *run_dir.glob("reports/*.md"),
    ]
    return "\n".join(path.read_text(encoding="utf-8") for path in files)


def test_a_missing_ld_file_leaves_no_path(cfg: Config, standin: None, backend: None):
    assert cfg.finemap.ld_dir is not None and cfg.finemap.ld_dir.is_absolute()
    _with_ld(cfg)
    (cfg.finemap.ld_dir / f"{_OTHER}.npz").unlink()
    text = _run_texts(run_pipeline(cfg))
    assert f"there is no LD file {_OTHER}.npz" in text
    assert str(cfg.finemap.ld_dir) not in text


@pytest.mark.parametrize("content", ["text", "npy", "cannot_be_hashed"])
def test_a_bad_ld_file_leaves_no_path(
    cfg: Config, backend: None, standin: None, monkeypatch: pytest.MonkeyPatch, content: str
):
    assert cfg.finemap.ld_dir is not None
    first = run_pipeline(cfg, dry_run=True)
    _write_ld(cfg, first)
    bad = cfg.finemap.ld_dir / f"{_OTHER}.npz"
    if content == "text":
        bad.write_text("not an archive", encoding="utf-8")
    elif content == "npy":
        with bad.open("wb") as handle:
            np.save(handle, np.eye(2))
    else:
        opened = Path.open

        def refuse(path: Path, *args: object, **kwargs: object) -> object:
            if path == bad:
                raise PermissionError(13, "Permission denied", str(path))
            return opened(path, *args, **kwargs)  # pyright: ignore

        monkeypatch.setattr(Path, "open", refuse)
    with pytest.raises(ValueError, match=rf"LD file {_OTHER}\.npz") as raised:
        run_pipeline(cfg, resume=True)
    assert str(cfg.finemap.ld_dir) not in str(raised.value)
    text = _run_texts(first)
    assert f"LD file {_OTHER}.npz" in text and str(cfg.finemap.ld_dir) not in text


# ---- U32: correlated variants, in another order in the file ----


def test_the_order_of_the_ld_file_does_not_matter(cfg: Config, standin: None, backend: None):
    first = run_pipeline(cfg, dry_run=True)
    names = ("m1_variants", "m1_loci", "m5_posterior", "m5_loci", "m5_effects")
    _write_ld(cfg, first, rho=0.5)
    in_order = {name: _table(run_pipeline(cfg), name) for name in names}
    _write_ld(cfg, first, rho=0.5, shuffle=True)
    assert cfg.finemap.ld_dir is not None
    with np.load(cfg.finemap.ld_dir / f"{_TWO}.npz") as data:
        ids, r = data["variant_id"].tolist(), data["r"]
    window = _locus(first, "m1_variants", _TWO)["variant_id"].to_list()
    assert ids != window and sorted(ids) == sorted(window)
    assert (np.abs(r - np.eye(len(ids))) > 0.4).any()
    run_dir = run_pipeline(cfg)
    for name in names:
        assert_frame_equal(_table(run_dir, name), in_order[name], rel_tol=1e-9, abs_tol=1e-12)
    assert in_order["m5_effects"].height > 0


# ---- edges ----


def test_a_run_without_a_locus(cfg: Config, monkeypatch: pytest.MonkeyPatch, backend: None):
    monkeypatch.setattr(bridge, "susie_rss", _no_r)
    assert cfg.finemap.ld_dir is not None
    cfg.finemap.ld_dir.mkdir()
    none = with_patch(cfg, loci={"p_threshold": 1e-300})
    run_dir = run_pipeline(none)
    assert _table(run_dir, "m5_posterior").columns == [*M5_POSTERIOR, "effect"]
    assert _table(run_dir, "m5_loci").columns == [*M5_LOCI, *M5_LOCI_SUSIE]
    assert _table(run_dir, "m5_effects").height == 0
    assert (run_dir / "reports" / "summary.md").is_file()


def test_uniform_mode(cfg: Config, standin: None, backend: None):
    flat = with_patch(cfg, prior={"mode": "uniform"})
    _with_ld(flat)
    run_dir = run_pipeline(flat)
    posterior = _table(run_dir, "m5_posterior")
    assert (posterior["prior_score"] == 0).all() and _identity(posterior) <= 1e-9
    assert (_causal(run_dir, _TWO, 800_000, 820_000)["pip"] > 0.9).all()


def test_scope_all_takes_the_covered_variants_only(cfg: Config, standin: None):
    every = with_patch(cfg, sequence={"backend": "none", "scope": "all"})
    first = run_pipeline(every, dry_run=True)
    window = _locus(first, "m1_variants", _ONE)
    dropped = window.sort("alpha_uniform")["variant_id"].head(3).to_list()
    _write_ld(every, first, {_ONE: dropped})
    run_dir = run_pipeline(every)
    locus = _locus(run_dir, "m5_loci", _ONE).row(0, named=True)
    assert locus["n_candidates"] == locus["n_variants"] - 3
    assert locus["alpha_outside_max"] == 0.0
