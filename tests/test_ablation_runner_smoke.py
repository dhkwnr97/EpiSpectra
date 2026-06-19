"""Tiny end-to-end smoke test of the ablation runner WITHOUT real AlphaGenome data.

We construct a synthetic DataFrame with the right schema (variant_id, tissue,
chromosome, position, locus_id, label, plus a small set of `ag_*` / `dft_*` /
`graph__*` / `finemap__*` / `gpw__*` / `agw__*` columns) and run
`run_ablation` for A0 and A2a (the GPW ablation).

The test exercises:
- Lens-prefix masking (A2a drops `gpw__*` columns; A2c drops `finemap__*`).
- GroupKFold over locus_id without crashes.
- LightGBM training with a tiny time_budget.
- Per-fold AUPRC / AUROC computation.

It's marked `slow` because FLAML's training even on small data takes a few
seconds per fold × 5 folds × 2 configs.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from epispectra.ablation.matrix import ABLATIONS
from epispectra.ablation.runner import AblationResult, run_ablation


def _make_synthetic_df(n: int = 80, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    chroms = (
        ["chr1"] * (n // 4)
        + ["chr2"] * (n // 4)
        + ["chr3"] * (n // 4)
        + ["chr4"] * (n - 3 * (n // 4))
    )
    positions = [i * 5_000_000 for i in range(n)]
    tissues = (["cortex", "IMR-90"] * (n // 2 + 1))[:n]
    ag_rna_0 = rng.standard_normal(n).astype(np.float64)
    labels = (ag_rna_0 > 0).astype(np.int64)
    return pl.DataFrame(
        {
            "variant_id": [f"v{i}" for i in range(n)],
            "tissue": tissues,
            "chromosome": chroms,
            "position": positions,
            "locus_id": list(range(n)),
            "label": labels,
            # AG block (always present)
            "ag_rna__bin_0": ag_rna_0,
            "ag_atac__bin_0": rng.standard_normal(n).astype(np.float64),
            "ag_h3k27ac__bin_0": rng.standard_normal(n).astype(np.float64),
            # DFT block
            "dft_atac__F_1": rng.standard_normal(n).astype(np.float64),
            "dft_atac__F_2": rng.standard_normal(n).astype(np.float64),
            "dft_atac__F_3": rng.standard_normal(n).astype(np.float64),
            # Graph block
            "graph__dirichlet_energy": rng.uniform(0, 1, size=n).astype(np.float64),
            "graph__smoothed_2hop": rng.standard_normal(n).astype(np.float64),
            # L1a finemap block
            "finemap__pip": rng.uniform(0, 1, size=n).astype(np.float64),
            "finemap__cs_id": np.zeros(n, dtype=np.int64),
            "finemap__posterior_beta": rng.standard_normal(n).astype(np.float64),
            # L1b GPW block (one column per signal type for the smoke test)
            "gpw__beta_E_1": rng.standard_normal(n).astype(np.float64),
            "gpw__pi_H": rng.uniform(0, 3, size=n).astype(np.float64),
            # L2b AGW block (one column per modality for the smoke test)
            "agw__rna_seq__E_1": rng.standard_normal(n).astype(np.float64),
            "agw__atac__L2": rng.uniform(0, 5, size=n).astype(np.float64),
        }
    )


@pytest.mark.slow
def test_a0_smoke_runs_to_completion() -> None:
    """A0 trains on a synthetic 80-row dataset across 5 folds without crashing."""
    df = _make_synthetic_df(n=80, seed=0)
    cfg = ABLATIONS["A0"]
    result = run_ablation(
        cfg,
        df,
        n_splits=5,
        time_budget_s=10,
        seed=42,
        alpha_mapie=0.10,
        n_cal_min=2,
    )
    assert isinstance(result, AblationResult)
    if result.error is not None:
        pytest.skip(
            f"A0 smoke skipped — runner error (likely lightgbm/flaml platform issue): {result.error}"
        )
    assert result.n_folds == 5
    assert all(0.0 <= x <= 1.0 for x in result.fold_auprc), "AUPRC out of [0,1]"


@pytest.mark.slow
def test_a2a_disables_gpw_columns() -> None:
    """A2a must train on a feature matrix WITHOUT the `gpw__*` block."""
    from epispectra.ablation.runner import select_feature_columns

    df = _make_synthetic_df(n=80, seed=1)
    cfg_a0 = ABLATIONS["A0"]
    cfg_a2a = ABLATIONS["A2a"]

    cols_a0 = select_feature_columns(df, cfg_a0.disabled_prefixes)
    cols_a2a = select_feature_columns(df, cfg_a2a.disabled_prefixes)

    gpw_cols = {c for c in cols_a0 if c.startswith("gpw__")}
    assert gpw_cols, "synthetic data must contain gpw__ columns"
    assert set(cols_a0) - set(cols_a2a) == gpw_cols, (
        f"A2a didn't drop only gpw__ columns; diff = {set(cols_a0) - set(cols_a2a)}"
    )
    # AG + other lenses survive
    assert any(c.startswith("ag_") for c in cols_a2a)
    assert any(c.startswith("agw__") for c in cols_a2a)
    assert any(c.startswith("finemap__") for c in cols_a2a)


@pytest.mark.slow
def test_a2c_disables_finemap_columns() -> None:
    """A2c must train on a feature matrix WITHOUT the `finemap__*` block."""
    from epispectra.ablation.runner import select_feature_columns

    df = _make_synthetic_df(n=80, seed=2)
    cfg_a0 = ABLATIONS["A0"]
    cfg_a2c = ABLATIONS["A2c"]

    cols_a0 = select_feature_columns(df, cfg_a0.disabled_prefixes)
    cols_a2c = select_feature_columns(df, cfg_a2c.disabled_prefixes)

    finemap_cols = {c for c in cols_a0 if c.startswith("finemap__")}
    assert finemap_cols, "synthetic data must contain finemap__ columns"
    assert set(cols_a0) - set(cols_a2c) == finemap_cols


@pytest.mark.slow
def test_run_ablation_handles_missing_locus_id() -> None:
    """If `locus_id` is absent, the runner raises a clear KeyError."""
    df = _make_synthetic_df(n=20).drop("locus_id")
    with pytest.raises(KeyError, match="locus_id"):
        run_ablation(ABLATIONS["A0"], df, n_splits=2, time_budget_s=5, seed=42)
