# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportOperatorIssue=false
"""Complete runs with the fake backend: the second pass, scope all and mode eb."""

import json
import math
import re

import numpy as np
import polars as pl
import pytest

from epispectra.core.theta import ANNOTATIONS, BOUNDS, LOCAL, LOOKUP, PRESPECIFIED
from epispectra.m1.finemap import mass_outside
from epispectra.m2.fake import FakeBackend
from epispectra.m5.estimate import EB_LOOKUP_NOTICE
from epispectra.pipeline import run_pipeline
from tests.fixtures.runs import latest_run_dir, with_patch


def test_full_run_with_fake_backend(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg)
    post = pl.read_parquet(rd / "m5_posterior.parquet")
    assert post["ag_impact"].max() > 0 and np.allclose(post["ag_x_ctx"], post["ag_impact"] * post["ctx_active"], atol=1e-12)
    assert np.allclose(post["contrib_ag_impact"], math.log(4) * post["ag_impact"].to_numpy(), atol=1e-12)
    resid = post["log_bf"] + sum(post[f"contrib_{n}"] for n in ANNOTATIONS) - post["log_z_locus"] - post["log_alpha"]
    assert resid.abs().max() <= 1e-9
    assert json.loads((rd / "manifest.json").read_text())["backend"]["stats"]["lookups"] == post.height


def test_scope_all_and_candidates_agree_within_bound(fake_cfg, with_fake):   # spec test 8
    a = pl.read_parquet(run_pipeline(with_patch(fake_cfg, sequence={"scope": "all"})) / "m5_posterior.parquet")
    c = pl.read_parquet(run_pipeline(fake_cfg) / "m5_posterior.parquet")
    j = c.join(a, on="variant_id", suffix="_all").join(pl.read_parquet(latest_run_dir(fake_cfg) / "m5_loci.parquet"), on="locus_id")
    b = j["excluded_mass_bound"]
    assert ((j["alpha"] - j["alpha_all"]) <= b / (1 - b) + 1e-12).all() and (j["alpha"] >= j["alpha_all"] - 1e-12).all()


def test_eb_mode_run_records_outcome(fake_cfg_60_loci, with_fake):
    rd = run_pipeline(with_patch(fake_cfg_60_loci, prior={"mode": "eb"}))
    t = json.loads((rd / "m5_theta.json").read_text())
    assert t["mode"] == "eb" and t["used"] in ("eb", "fixed") and t["theta"]["ag_impact"] == pytest.approx(math.log(4))


# --- further rules ---------------------------------------------------------------


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _tables(rd):
    return [pl.read_parquet(rd / f"m5_{name}.parquet") for name in ("posterior", "loci")]


def _warnings(rd):
    return _json(rd / "manifest.json")["stages"]["m5"]["warnings"]


def _eb(cfg, **prior):
    return with_patch(cfg, prior={"mode": "eb", **prior})


def test_eb_run_uses_and_records_the_estimate(fake_cfg_60_loci, with_fake):
    rd = run_pipeline(_eb(fake_cfg_60_loci))
    posterior, loci = _tables(rd)
    t = _json(rd / "m5_theta.json")
    assert (t["used"], t["reason"], t["n_loci_est"], t["n_loci_holdout"]) == ("eb", None, 36, 24)
    assert t["theta"] == PRESPECIFIED | t["fit"]["theta"] and t["fit"]["converged"] is True
    assert t["lookup"] is None and "window" in t["holdout_basis"]
    assert set(t["intervals"]) == set(LOCAL) and set(t["holdout"]) == {"uniform", "fixed", "eb"}
    assert t["holdout_test"]["n_loci"] == 24 and t["holdout_test"]["alpha"] == 0.05
    assert t["constraints"] == {name: list(BOUNDS[name]) for name in ANNOTATIONS}
    assert t["multiple_optima"] is False and t["bundle_version"] == "2.0.0-mini"
    assert t["source"] == {"local": "eb", "lookup": "prespecified"}
    assert t["sensitivity"] == {
        "n_loci": 60,
        "theta": {"factors": [0.5, 2.0], "n_top_changed": (~loci["theta_stable"]).sum()},
        "w": {"factors": [0.25, 4.0], "n_top_changed": (~loci["w_stable"]).sum()},
    }
    # The ledger has the estimated weights.
    for name in ANNOTATIONS:
        expected = t["theta"][name] * posterior[name].to_numpy()
        assert np.allclose(posterior[f"contrib_{name}"], expected, atol=1e-12)
    assert _warnings(rd) == []


@pytest.mark.parametrize("used", ["eb", "fixed"])
def test_eb_run_recomputes_the_bound_of_each_locus(fake_cfg_60_loci, with_fake, monkeypatch, used):
    # The limit is moved, so that the same loci give both outcomes.
    monkeypatch.setattr("epispectra.m5.estimate._MAX_BOUND_OVER", 1.0 if used == "eb" else 0.1)
    # A cap below the four variants of a signal leaves some of the mass out.
    cfg = with_patch(_eb(fake_cfg_60_loci), sequence={"max_candidates_per_locus": 3})
    rd = run_pipeline(cfg)
    _, loci = _tables(rd)
    t = _json(rd / "m5_theta.json")
    estimate = PRESPECIFIED | t["fit"]["theta"]
    assert t["used"] == used and (t["theta"] == estimate) == (used == "eb")
    window = (
        pl.read_parquet(rd / "m1_variants.parquet")
        .join(pl.read_parquet(rd / "m3_context.parquet").select("variant_id", "ctx_active"), on="variant_id")
        .join(pl.read_parquet(rd / "m4_variant.parquet").select("variant_id", "e2g_linked", "coding_splice"), on="variant_id")
    )
    assert window.height == pl.read_parquet(rd / "m1_variants.parquet").height

    def bounds(theta):
        r = math.exp(theta["ag_impact"] + theta["ag_x_ctx"])
        found = {}
        for (locus_id,), part in window.group_by("locus_id"):
            score = part["log_bf"] + sum(theta[name] * part[name] for name in LOCAL)
            mass = (score - score.max()).exp()
            out = mass.filter(~part["is_candidate"]).sum() / mass.sum()
            found[locus_id] = out * r / (out * r + 1 - out)
        return [found[locus_id] for locus_id in loci["locus_id"]]

    assert loci["excluded_mass_bound"].to_list() == pytest.approx(bounds(t["theta"]), rel=1e-6, abs=1e-12)
    assert t["frac_bound_over"] == np.mean(np.array(bounds(estimate)) > 0.05) > 0.1
    before = pl.read_parquet(rd / "m1_loci.parquet")["excluded_mass_bound"]
    assert (used == "fixed") == loci["excluded_mass_bound"].equals(before)
    low = pl.Series(["coverage_low" in flags for flags in loci["flags"]])
    assert low.equals(loci["excluded_mass_bound"] > 0.05, check_names=False)


def test_a_rejected_estimate_leaves_the_fixed_run(fake_cfg_60_loci, with_fake, monkeypatch):
    monkeypatch.setattr("epispectra.m5.estimate._MAX_BOUND_OVER", -1.0)
    rd, fixed = run_pipeline(_eb(fake_cfg_60_loci)), run_pipeline(fake_cfg_60_loci)
    t = _json(rd / "m5_theta.json")
    assert (t["used"], t["reason"]) == ("fixed", "coverage_bound") and t["fit"] is not None
    assert t["theta"] == _json(fixed / "m5_theta.json")["theta"] != PRESPECIFIED | t["fit"]["theta"]
    for a, b in zip(_tables(rd), _tables(fixed), strict=True):
        assert a.equals(b)
    assert len(_warnings(rd)) == 1 and "coverage_bound" in _warnings(rd)[0]
    assert _warnings(rd)[0] in (rd / "logs" / "run.log").read_text(encoding="utf-8")


def test_the_notice_is_there_when_lookup_weights_are_estimated(fake_cfg_60_loci, with_fake):
    records = []
    for include in (True, False):
        rd = run_pipeline(_eb(fake_cfg_60_loci, eb_include_lookup=include))
        texts = [(rd / name).read_text(encoding="utf-8") for name in ("logs/run.log", "manifest.json")]
        assert [EB_LOOKUP_NOTICE in text for text in texts] == [include, include]
        t = _json(rd / "m5_theta.json")
        records.append(t)
        assert (t["lookup"] is not None) == include
        # The notice is about the estimate, and is there also when the check rejects it.
        used = include and t["lookup"]["used"] == "eb"
        assert t["source"]["lookup"] == ("eb" if used else "prespecified")
        weights = t["lookup"]["fit"]["theta"] if used else PRESPECIFIED
        assert {k: t["theta"][k] for k in LOOKUP} == {k: weights[k] for k in LOOKUP}
    assert records[0]["fit"] == records[1]["fit"] and records[0]["holdout"] == records[1]["holdout"]


def _assert_no_second_step(rd, source):
    t = _json(rd / "m5_theta.json")
    assert t["used"] == "eb" and t["lookup"] is None
    assert t["eb_include_lookup"] is True  # as configured
    assert t["source"] == {"local": "eb", "lookup": source}
    (warning,) = _warnings(rd)
    assert "eb_include_lookup has no effect" in warning
    assert EB_LOOKUP_NOTICE not in (rd / "manifest.json").read_text(encoding="utf-8")
    return t


def test_eb_run_without_a_backend(fake_cfg_60_loci, with_fake):
    cfg = _eb(fake_cfg_60_loci, eb_include_lookup=True)
    t = _assert_no_second_step(run_pipeline(with_patch(cfg, sequence={"backend": "none"})), "uniform")
    assert (t["theta"]["ag_impact"], t["theta"]["ag_x_ctx"]) == (0.0, 0.0)
    # The local estimate is the one of a run with a backend.
    other = _json(run_pipeline(_eb(fake_cfg_60_loci)) / "m5_theta.json")
    assert all(t[key] == other[key] for key in ("fit", "holdout", "intervals", "n_loci_est"))


def test_eb_run_without_a_single_lookup_score(fake_cfg_60_loci, monkeypatch):
    class Everything:
        def __contains__(self, _):
            return True

    backend = FakeBackend()
    backend._missing = Everything()  # pyright: ignore[reportPrivateUsage, reportAttributeAccessIssue]
    monkeypatch.setattr("epispectra.m2.lookup.make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    rd = run_pipeline(_eb(fake_cfg_60_loci, eb_include_lookup=True))
    _assert_no_second_step(rd, "prespecified")
    assert _tables(rd)[0]["ag_impact"].max() == 0


def test_eb_run_without_a_held_out_locus(fake_cfg_60_loci, with_fake):
    regions = [f"{c}:{201_101 + 200_000 * i - 20_000}-{201_101 + 200_000 * i + 20_000}" for c in ("chr1", "chr2") for i in range(18)]
    rd = run_pipeline(with_patch(_eb(fake_cfg_60_loci), loci={"restrict_to": regions}))
    t = _json(rd / "m5_theta.json")
    assert (t["used"], t["holdout"], t["n_loci_holdout"], t["n_loci_est"]) == ("eb", None, 0, 36)
    (warning,) = _warnings(rd)
    assert "fewer than two held-out loci" in warning and t["holdout_test"] is None


def test_eb_run_without_a_locus(offline_cfg_null):
    rd = run_pipeline(_eb(offline_cfg_null))
    t = _json(rd / "m5_theta.json")
    assert (t["used"], t["reason"], t["n_loci_est"]) == ("fixed", "too_few_loci", 0)
    assert _tables(rd)[0].height == 0


def test_threads_and_reruns_do_not_change_an_eb_run(fake_cfg_60_loci, with_fake):
    runs = [run_pipeline(with_patch(_eb(fake_cfg_60_loci), runtime={"threads": n})) for n in (1, 10)]
    assert _json(runs[0] / "m5_theta.json") == _json(runs[1] / "m5_theta.json")
    for a, b in zip(*(_tables(rd) for rd in runs), strict=True):
        assert a.equals(b)


def test_scopes_agree_within_the_bound_when_the_bound_is_not_zero(fake_cfg_60_loci, with_fake):
    """Spec test 8 with loci whose candidates leave mass out."""
    cfg = with_patch(fake_cfg_60_loci, sequence={"max_candidates_per_locus": 2})
    everything = _tables(run_pipeline(with_patch(fake_cfg_60_loci, sequence={"scope": "all"})))[0]
    posterior, loci = _tables(run_pipeline(cfg))
    j = posterior.join(everything, on="variant_id", suffix="_all").join(loci, on="locus_id")
    gain, b = j["alpha"] - j["alpha_all"], j["excluded_mass_bound"]
    assert j.height == 120 and gain.max() > 0.01 and gain.min() >= -1e-12
    assert (gain <= b / (1 - b) + 1e-12).all()


@pytest.mark.parametrize("cap", [1, 1000])
def test_locus_report_gives_the_share_that_m5_used(fake_cfg_60_loci, with_fake, cap):
    """The printed share is 1 minus the first-pass mass behind ``excluded_mass_bound``."""
    rd = run_pipeline(with_patch(fake_cfg_60_loci, sequence={"max_candidates_per_locus": cap}))
    variants = pl.read_parquet(rd / "m1_variants.parquet")
    theta = json.loads((rd / "m5_theta.json").read_text(encoding="utf-8"))["theta"]
    factor = math.exp(theta["ag_impact"] + theta["ag_x_ctx"])
    shares = []
    for row in pl.read_parquet(rd / "m5_loci.parquet").iter_rows(named=True):
        locus = variants.filter(locus_id=row["locus_id"])
        outside = mass_outside(locus["alpha_pass1"].to_numpy(), locus["is_candidate"].to_numpy())
        bound = row["excluded_mass_bound"]
        assert outside == pytest.approx(bound / (bound + (1 - bound) * factor), rel=1e-9, abs=1e-12)
        text = (rd / "reports" / f"{row['locus_id']}.md").read_text(encoding="utf-8")
        assert f"candidates: {row['coverage']:.3f}\n" in text
        found = re.search(r"- Share of the first-pass posterior .*: (\d\.\d{3})$", text, re.M)
        assert found is not None
        assert 0 <= (1 - outside) - float(found[1]) < 0.001 + 1e-9
        shares.append(float(found[1]))
        assert "Posterior share of the candidates after" not in text
    assert min(shares) >= 0.998 if cap > 1 else min(shares) < 0.9


def test_summary_of_an_auto_run_names_the_loci_of_its_table(fake_cfg_60_loci, with_fake):
    rd = run_pipeline(with_patch(fake_cfg_60_loci, context={"groups": "auto"}))
    text = (rd / "reports" / "summary.md").read_text(encoding="utf-8")
    assert "The table covers the loci outside chr8 and chr22: 36 of the 60 loci of the run." in text
    assert set(pl.read_parquet(rd / "m3_enrichment.parquet")["n_loci"]) == {36}
