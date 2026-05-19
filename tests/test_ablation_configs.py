"""Ablation config dataclass + canonical A0..A5 matrix."""

from __future__ import annotations

import polars as pl
import pytest

from epispectra.ablation.configs import LENS_PREFIXES, AblationConfig
from epispectra.ablation.matrix import (
    ABLATIONS,
    CONTRAST_IDS,
    N_CONTRASTS,
)
from epispectra.ablation.runner import select_feature_columns


def test_a0_has_all_lenses_enabled() -> None:
    a0 = ABLATIONS["A0"]
    assert a0.use_fsusie
    assert a0.use_dft
    assert a0.use_heat
    assert a0.use_alphagenome
    assert a0.classifier == "lightgbm"
    assert a0.apply_conformal
    assert a0.disabled_prefixes == ()


def test_a1_disables_conformal_only() -> None:
    a1 = ABLATIONS["A1"]
    assert not a1.apply_conformal
    assert a1.use_fsusie and a1.use_dft and a1.use_heat
    assert a1.disabled_prefixes == ()


def test_a2_disables_fsusie_prefix_only() -> None:
    a2 = ABLATIONS["A2"]
    assert not a2.use_fsusie
    assert a2.disabled_prefixes == ("fsusie__",)


def test_a3_disables_dft_prefix_only() -> None:
    a3 = ABLATIONS["A3"]
    assert not a3.use_dft
    assert a3.disabled_prefixes == ("dft_",)


def test_a4_disables_heat_prefix_only() -> None:
    a4 = ABLATIONS["A4"]
    assert not a4.use_heat
    assert a4.disabled_prefixes == ("graph__",)


def test_a5_uses_tabpfn_wide() -> None:
    a5 = ABLATIONS["A5"]
    assert a5.classifier == "tabpfn_wide"
    # All lenses still enabled in A5; classifier is the variable
    assert a5.use_fsusie and a5.use_dft and a5.use_heat


def test_contrast_ids_match_blueprint() -> None:
    """Per docs/v2_06 §2: 5 contrasts (A1..A5 vs A0)."""
    assert CONTRAST_IDS == ("A1", "A2", "A3", "A4", "A5")
    assert N_CONTRASTS == 5


def test_lens_prefixes_align_with_features_assemble() -> None:
    """The prefix table must match `features/assemble.py` exactly."""
    assert LENS_PREFIXES["fsusie"] == "fsusie__"
    assert LENS_PREFIXES["dft"] == "dft_"
    assert LENS_PREFIXES["heat"] == "graph__"


def test_alphagenome_never_ablated() -> None:
    """AG is the substrate, never the disabled lens."""
    for cid, cfg in ABLATIONS.items():
        assert cfg.use_alphagenome, f"{cid} attempts to disable AG"


# ----- select_feature_columns -----

def _make_columns_df() -> pl.DataFrame:
    return pl.DataFrame({
        "variant_id": ["v1"], "tissue": ["cortex"], "label": [1],
        "chromosome": ["chr1"], "position": [100], "locus_id": [0],
        "ag_rna__bin_0": [0.5], "ag_atac__bin_0": [-0.3],
        "dft_atac__F_1": [1.0], "dft_atac__F_2": [2.0],
        "graph__dirichlet_energy": [0.1],
        "fsusie__pip": [0.2],
    })


@pytest.mark.parametrize(
    "config_id, expected_in, expected_out",
    [
        ("A0", ["ag_rna__bin_0", "ag_atac__bin_0", "dft_atac__F_1", "graph__dirichlet_energy", "fsusie__pip"], []),
        ("A2", ["ag_rna__bin_0", "dft_atac__F_1", "graph__dirichlet_energy"], ["fsusie__pip"]),
        ("A3", ["ag_rna__bin_0", "graph__dirichlet_energy", "fsusie__pip"], ["dft_atac__F_1", "dft_atac__F_2"]),
        ("A4", ["ag_rna__bin_0", "dft_atac__F_1", "fsusie__pip"], ["graph__dirichlet_energy"]),
    ],
)
def test_select_feature_columns_respects_lens_mask(
    config_id: str, expected_in: list[str], expected_out: list[str],
) -> None:
    df = _make_columns_df()
    cfg = ABLATIONS[config_id]
    cols = select_feature_columns(df, cfg.disabled_prefixes)
    for col in expected_in:
        assert col in cols, f"{config_id}: expected {col} in feature set"
    for col in expected_out:
        assert col not in cols, f"{config_id}: expected {col} OUT of feature set"
    # Non-feature columns are always excluded
    for col in ("variant_id", "tissue", "label", "chromosome", "position", "locus_id"):
        assert col not in cols


def test_lens_summary_matches_config() -> None:
    a0 = ABLATIONS["A0"]
    assert "+fsusie" in a0.lens_summary()
    assert "+dft" in a0.lens_summary()

    a2 = ABLATIONS["A2"]
    assert "-fsusie" in a2.lens_summary()
    assert "+dft" in a2.lens_summary()


def test_ablation_config_is_frozen() -> None:
    a = AblationConfig(id="X", name="Test")
    with pytest.raises(Exception):
        a.use_fsusie = False  # type: ignore[misc]
