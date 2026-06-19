"""PerModalityStandardizer — fit-on-train-only guard + save/load round-trip.

Per §0.5 + P5: the `fit_fold_id` field is the audit trail. `transform` must
raise if called pre-fit. Save/load must produce byte-identical numbers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import pytest

from epispectra.features.standardize import (
    PerModalityStandardizer,
    StandardizerNotFitError,
)


def _toy_frame(seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    return pl.DataFrame(
        {
            "variant_id": [f"chr1_{i}_A_G" for i in range(100)],
            "ag_rna__bin_0": rng.normal(loc=5.0, scale=2.0, size=100),
            "ag_rna__bin_1": rng.normal(loc=-3.0, scale=4.0, size=100),
            "ag_atac__bin_0": rng.normal(loc=0.0, scale=1.0, size=100),
            "dft_atac__F_1": rng.standard_normal(100),  # non-AG → pass-through
            "graph__dirichlet_energy": rng.uniform(0, 1, size=100),
        }
    )


@pytest.mark.math
def test_transform_before_fit_raises() -> None:
    s = PerModalityStandardizer()
    with pytest.raises(StandardizerNotFitError):
        s.transform(_toy_frame())


@pytest.mark.math
def test_fit_records_fold_id() -> None:
    s = PerModalityStandardizer()
    df = _toy_frame()
    s.fit(df, fold_id=3)
    assert s.fit_fold_id == 3
    assert s.is_fit


@pytest.mark.math
def test_transform_produces_zero_mean_unit_std_on_train() -> None:
    """When fit and transformed on the SAME data, AG columns are exactly z-scored."""
    s = PerModalityStandardizer()
    df = _toy_frame(seed=42)
    s.fit(df, fold_id=0)
    out = s.transform(df)

    for col in ("ag_rna__bin_0", "ag_rna__bin_1", "ag_atac__bin_0"):
        arr = out[col].to_numpy()
        assert arr.mean() == pytest.approx(0.0, abs=1e-9)
        assert arr.std() == pytest.approx(1.0, rel=1e-6)


@pytest.mark.math
def test_non_ag_columns_passthrough() -> None:
    """DFT / graph columns must NOT be standardized (different scale semantics)."""
    s = PerModalityStandardizer()
    df = _toy_frame(seed=1)
    s.fit(df, fold_id=0)
    out = s.transform(df)
    np.testing.assert_array_equal(
        df["dft_atac__F_1"].to_numpy(),
        out["dft_atac__F_1"].to_numpy(),
    )
    np.testing.assert_array_equal(
        df["graph__dirichlet_energy"].to_numpy(),
        out["graph__dirichlet_energy"].to_numpy(),
    )


@pytest.mark.math
def test_save_load_roundtrip_byte_identical(tmp_path: Path) -> None:
    """save() → load() → transform() must produce numerically identical output."""
    s1 = PerModalityStandardizer()
    df_train = _toy_frame(seed=1)
    s1.fit(df_train, fold_id=2)

    path = tmp_path / "std.json"
    s1.save(path)

    s2 = PerModalityStandardizer.load(path)
    assert s2.fit_fold_id == 2
    assert s2.means == s1.means
    assert s2.stds == s1.stds

    df_test = _toy_frame(seed=99)
    out1 = s1.transform(df_test)
    out2 = s2.transform(df_test)
    for col in ("ag_rna__bin_0", "ag_atac__bin_0"):
        np.testing.assert_array_equal(out1[col].to_numpy(), out2[col].to_numpy())


@pytest.mark.math
def test_fit_rejects_zero_variance_column() -> None:
    """A zero-variance AG column would cause division-by-zero on transform.
    fit() must raise rather than silently produce inf/NaN downstream."""
    df = pl.DataFrame(
        {
            "ag_rna__bin_0": [1.0] * 10,  # zero variance
        }
    )
    s = PerModalityStandardizer()
    with pytest.raises(ValueError, match="zero or non-finite standard deviation"):
        s.fit(df, fold_id=0)


@pytest.mark.math
def test_unseen_column_pass_through_with_warning() -> None:
    """An AG column unseen at fit time is passed through (with a warning)."""
    s = PerModalityStandardizer()
    df_train = _toy_frame()
    s.fit(df_train, fold_id=0)

    df_test = df_train.with_columns(pl.lit(7.0).alias("ag_rna__bin_99"))
    out = s.transform(df_test)
    # The unseen column has the same values as input
    np.testing.assert_array_equal(out["ag_rna__bin_99"].to_numpy(), np.full(100, 7.0))
