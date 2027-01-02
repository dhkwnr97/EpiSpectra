# ruff: noqa: E702
"""The optional ``susie_rss`` path. The test bodies of the task brief are kept verbatim.

R is not needed: the tests that fit use the stand-in of ``tests/fixtures/susie_standin.py``
in place of the bridge, and ``test_susie_r.py`` holds the tests that run susieR.
"""

import dataclasses
from pathlib import Path

import numpy as np
import pytest

from epispectra.core.abf import log_abf
from epispectra.core.candidates import select_candidates
from epispectra.core.posterior import log_posterior
from epispectra.m1.susie_path import (
    ALPHA_TOLERANCE,
    AlignedLocus,
    LdCoverageError,
    align_to_ld,
    effect_credible_sets,
    effect_ledger,
    fit_locus,
    load_ld,
    pip_from_alpha,
)
from epispectra.susie import bridge
from epispectra.susie.bridge import SusieFit
from tests.conftest import frame
from tests.fixtures.susie_standin import (
    formula_gap,
    standin_susie_rss,
    two_signal_locus,
    uneven_prior_locus,
)


def test_effect_ledger_identity():
    rng = np.random.default_rng(0); lbf, s = rng.normal(size=(3, 50)) * 5, rng.normal(size=50)
    la, lz = effect_ledger(lbf, s)
    assert np.abs(np.exp(la).sum(1) - 1).max() <= 1e-9 and np.abs(la - (lbf + s - lz[:, None])).max() <= 1e-9
    assert np.allclose(effect_ledger(lbf, s + 3.0)[0], la, atol=1e-9)


def test_single_effect_matches_abf_path():
    z, v, w = np.array([6.0, 5.5, 1.0]), np.full(3, 4e-4), 0.04; s = np.array([0.0, 1.0, 0.0])
    la, _ = effect_ledger(log_abf(z, v, w)[None, :], s)
    assert np.allclose(la[0], log_posterior(log_abf(z, v, w), s)[0], atol=1e-12)


def test_pip_from_alpha():
    a = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert pip_from_alpha(a, np.array([True, True])).tolist() == pytest.approx([0.92, 0.82])
    assert pip_from_alpha(a, np.array([True, False])).tolist() == pytest.approx([0.9, 0.1])


def test_pip_from_alpha_without_a_kept_effect_and_with_certainty():
    a = np.array([[1.0, 0.0], [0.5, 0.5]])
    assert pip_from_alpha(a, np.array([False, False])).tolist() == [0.0, 0.0]
    assert pip_from_alpha(a, np.array([True, True])).tolist() == [1.0, 0.5]


def test_credible_set_purity():
    r = np.array([[1, 0.9, 0.1], [0.9, 1, 0.1], [0.1, 0.1, 1]])
    cs = effect_credible_sets(np.array([[0.5, 0.46, 0.04], [0.5, 0.05, 0.45]]), r)
    assert (cs[0]["members"], cs[0]["purity"], cs[0]["kept"]) == ([0, 1], pytest.approx(0.9), True)
    assert (cs[1]["members"], cs[1]["purity"], cs[1]["kept"]) == ([0, 2], pytest.approx(0.1), False)


def test_align_flips_sign_and_counts_drops():
    v = frame(variant_id=["a", "b", "c", "d"], z=[5.0, 4.0, 3.0, 2.0], ea_is_alt=[True, False, None, True])
    out, sub, n = align_to_ld(v, ["b", "a", "c"], np.eye(3, dtype=np.float32), lead_variant="a", max_drop_frac=1.0)
    assert out["variant_id"].to_list() == ["b", "a"] and out["z_alt"].to_list() == [-4.0, 5.0] and sub.shape == (2, 2)
    assert n == {"no_ld": 1, "no_direction": 1}
    with pytest.raises(LdCoverageError):
        align_to_ld(v, ["b", "c"], np.eye(2, dtype=np.float32), lead_variant="a")


def test_align_takes_the_submatrix_and_limits_the_dropped_share():
    ids = [f"v{i}" for i in range(10)]
    v = frame(variant_id=ids, z=list(np.arange(10.0)), ea_is_alt=[True] * 10)
    r = np.eye(10, dtype=np.float32)
    r[0, 1] = r[1, 0] = 0.5
    order = ["v1", "extra", "v0", *ids[2:9]]  # v9 is not covered; "extra" is not a window variant
    full = np.eye(10, dtype=np.float32)
    full[0, 2] = full[2, 0] = 0.5
    out, sub, n = align_to_ld(v, order, full, lead_variant="v0")
    assert n == {"no_ld": 1, "no_direction": 0} and out["variant_id"].to_list()[:2] == ["v1", "v0"]
    assert sub.shape == (9, 9) and sub[0, 1] == sub[1, 0] == 0.5
    with pytest.raises(LdCoverageError, match="2 of 10"):  # more than 10%
        align_to_ld(v, ids[:8], np.eye(8, dtype=np.float32), lead_variant="v0")


def _ld(path: Path, **arrays: object) -> None:
    np.savez(path, **arrays)  # pyright: ignore[reportArgumentType]


def test_load_ld(tmp_path: Path):
    _ld(tmp_path / "chr1_5.npz", variant_id=np.array(["a", "b"]), r=np.eye(2, dtype=np.float32))
    ids, r = load_ld(tmp_path, "chr1_5")
    assert ids == ["a", "b"] and r.dtype == np.float32 and r.shape == (2, 2)
    with pytest.raises(LdCoverageError, match=r"chr2_9\.npz"):
        load_ld(tmp_path, "chr2_9")


_GOOD = {"variant_id": np.array(["a", "b"]), "r": np.eye(2, dtype=np.float32)}


@pytest.mark.parametrize(
    "arrays",
    [
        {"r": _GOOD["r"]},
        _GOOD | {"r": np.ones((2, 3), dtype=np.float32)},
        _GOOD | {"r": np.eye(3, dtype=np.float32)},
        _GOOD | {"r": np.eye(2, dtype=np.float64)},
        _GOOD | {"variant_id": np.array(["a", "a"])},
        _GOOD | {"variant_id": np.array([1, 2])},
        _GOOD | {"variant_id": np.array(["a", "b"], dtype=object)},
        _GOOD | {"r": np.array([[1, np.nan], [np.nan, 1]], dtype=np.float32)},
        _GOOD | {"r": np.array([[1, 0.5], [0.2, 1]], dtype=np.float32)},
        _GOOD | {"r": np.array([[0.9, 0], [0, 1]], dtype=np.float32)},
    ],
    ids=["no_ids", "not_square", "length", "float64", "repeated", "numbers", "pickled", "nan",
         "asymmetric", "diagonal"],
)
def test_load_ld_refuses_a_file_of_another_form(tmp_path: Path, arrays: dict[str, object]):
    _ld(tmp_path / "chr1_5.npz", **arrays)
    with pytest.raises(ValueError, match=r"chr1_5\.npz") as raised:
        load_ld(tmp_path, "chr1_5")
    assert not isinstance(raised.value, LdCoverageError)  # an error, not a fallback


def test_load_ld_refuses_a_file_that_is_no_npz(tmp_path: Path):
    (tmp_path / "chr1_5.npz").write_bytes(b"not a zip file")
    with pytest.raises(ValueError, match=r"chr1_5\.npz"):
        load_ld(tmp_path, "chr1_5")


# ---- fits, with the stand-in of tests/fixtures/susie_standin.py (U14 a and d) ----


def _two_signals(score: np.ndarray | None = None) -> tuple[AlignedLocus, np.ndarray, np.ndarray]:
    x, z, causal = two_signal_locus(n=5000, m=200, seed=0)
    locus = AlignedLocus(
        rows=np.arange(200), z=z, r=np.corrcoef(x.T).astype(np.float32), n=5000,
        n_no_ld=0, n_no_direction=0,
    )
    return locus, causal, np.zeros(200) if score is None else score


def test_two_signals_in_low_ld(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bridge, "susie_rss", standin_susie_rss)
    locus, causal, score = _two_signals()
    assert abs(locus.r[causal[0], causal[1]]) < 0.1
    fitted = fit_locus(locus, score, "locus")
    alpha = np.exp(fitted.log_alpha)
    assert (pip_from_alpha(alpha, fitted.keep)[causal] > 0.9).all()
    assert fitted.keep.sum() == 2  # the other effects end with a prior variance of 0
    sets = effect_credible_sets(alpha[fitted.keep], locus.r)
    assert [s["kept"] for s in sets] == [True, True]
    assert sorted(m for s in sets for m in s["members"] if m in causal) == causal.tolist()


def _changed(change: float, version: str | None = None, constant: bool = False):
    def fit(*args: object, **_: object) -> SusieFit:
        made = standin_susie_rss(*args)  # pyright: ignore[reportArgumentType]
        alpha = made.alpha
        if constant:  # as susieR releases after 0.12.35 compute it
            weights = np.asarray(args[3]) / np.sum(args[3])  # pyright: ignore[reportArgumentType, reportCallIssue]
            alpha = np.exp(effect_ledger(made.lbf, np.log(weights + 2.0**-26))[0])
        alpha = alpha.copy()
        alpha[0, 0] += change
        return dataclasses.replace(made, alpha=alpha, version=version)

    return fit


def test_the_alpha_check_raises(monkeypatch: pytest.MonkeyPatch):
    locus, _, score = _two_signals()
    monkeypatch.setattr(bridge, "susie_rss", _changed(1e-5))
    with pytest.raises(RuntimeError, match="locus_7: the alpha of susieR"):
        fit_locus(locus, score, "locus_7")


def test_the_alpha_check_uses_the_formula_of_the_version(monkeypatch: pytest.MonkeyPatch):
    # Two variants with one signal between them, whose prior weights are as small as the
    # sqrt(eps) that the later releases add: the two formulas then give different alphas.
    score = np.linspace(0.0, -16.0, 200)
    locus, _, _ = _two_signals()
    z, r = np.zeros(200), np.eye(200, dtype=np.float32)
    z[[180, 199]] = 12.0
    r[180, 199] = r[199, 180] = 1.0
    locus = dataclasses.replace(locus, z=z, r=r)
    for version, constant in (("0.12.35", False), ("0.14.2", True), ("2.0.0", True), (None, False)):
        monkeypatch.setattr(bridge, "susie_rss", _changed(0.0, version, constant))
        fitted = fit_locus(locus, score, "locus")
        # The tables always use the exact formula, and the locus records how far it is off.
        assert np.allclose(fitted.log_alpha, fitted.lbf + score - fitted.log_z[:, None], atol=1e-9)
        assert (fitted.alpha_max_abs_diff > 1e-12) == constant
    monkeypatch.setattr(bridge, "susie_rss", _changed(0.0, "0.12.35", constant=True))
    with pytest.raises(RuntimeError, match=r"0\.12\.35"):
        fit_locus(locus, score, "locus")


def test_the_inputs_of_the_r_test_tell_the_formulas_apart(monkeypatch: pytest.MonkeyPatch):
    x, z, causal, score = uneven_prior_locus()
    locus = AlignedLocus(
        rows=np.arange(200), z=z, r=np.corrcoef(x.T).astype(np.float32), n=5000,
        n_no_ld=0, n_no_direction=0,
    )
    weights = np.exp(score - np.log(np.exp(score).sum()))
    made = standin_susie_rss(z, locus.r, locus.n, weights)
    assert formula_gap(made.lbf, score) > 100 * ALPHA_TOLERANCE
    # Each formula, taken for the other one, is refused; taken for its own it passes.
    for version, constant in (("0.12.35", True), ("2.0.0", False)):
        monkeypatch.setattr(bridge, "susie_rss", _changed(0.0, version, constant))
        with pytest.raises(RuntimeError, match="alpha of susieR"):
            fit_locus(locus, score, "locus")
    for version, constant in (("0.12.35", False), ("2.0.0", True)):
        monkeypatch.setattr(bridge, "susie_rss", _changed(0.0, version, constant))
        fitted = fit_locus(locus, score, "locus")
        assert fitted.keep.sum() >= 2
        assert (pip_from_alpha(np.exp(fitted.log_alpha), fitted.keep)[causal] > 0.5).all()


def test_the_alpha_error_names_the_way_out(monkeypatch: pytest.MonkeyPatch):
    locus, _, score = _two_signals()
    monkeypatch.setattr(bridge, "susie_rss", _changed(1e-5, "2.0.0", constant=True))
    with pytest.raises(RuntimeError) as raised:
        fit_locus(locus, score, "locus_7")
    for part in ("locus_7", "susieR 2.0.0", "finemap.method: abf"):
        assert part in str(raised.value)


def test_load_ld_refuses_an_npy_array_under_the_name(tmp_path: Path):
    with (tmp_path / "chr1_5.npz").open("wb") as handle:
        np.save(handle, np.eye(2, dtype=np.float32))
    with pytest.raises(ValueError, match=r"chr1_5\.npz: it is not an npz archive"):
        load_ld(tmp_path, "chr1_5")


@pytest.mark.parametrize("value", [7.0, -1.001])
def test_load_ld_refuses_a_correlation_beyond_one(tmp_path: Path, value: float):
    r = np.array([[1, value], [value, 1]], dtype=np.float32)
    _ld(tmp_path / "chr1_5.npz", variant_id=np.array(["a", "b"]), r=r)
    with pytest.raises(ValueError, match=r"chr1_5\.npz.*above 1"):
        load_ld(tmp_path, "chr1_5")


def test_candidates_of_several_effects():
    alpha = np.array([[0.9, 0.06, 0.04, 0.0], [0.0, 0.02, 0.08, 0.9]])
    assert select_candidates(alpha, 0.95).tolist() == [True, True, True, True]
    assert select_candidates(alpha, 0.9).tolist() == [True, False, False, True]
    # The cap keeps the variants with the largest alpha of any effect.
    assert select_candidates(alpha, 0.999, 3).tolist() == [True, False, True, True]
    assert select_candidates(alpha[0], 0.95).tolist() == [True, True, False, False]
