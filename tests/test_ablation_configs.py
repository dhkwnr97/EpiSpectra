"""Ablation config dataclass + canonical A0..A7 matrix (v0.3.1)."""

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
    assert a0.use_finemap
    assert a0.use_gpw
    assert a0.use_agw
    assert a0.use_dft
    assert a0.use_heat
    assert a0.use_alphagenome
    assert a0.classifier == "lightgbm"
    assert a0.apply_conformal
    assert a0.disabled_prefixes == ()


def test_a1_disables_conformal_only() -> None:
    a1 = ABLATIONS["A1"]
    assert not a1.apply_conformal
    assert a1.use_finemap and a1.use_gpw and a1.use_agw
    assert a1.use_dft and a1.use_heat
    assert a1.disabled_prefixes == ()


def test_a2a_disables_gpw_only() -> None:
    a2a = ABLATIONS["A2a"]
    assert not a2a.use_gpw
    assert a2a.use_finemap and a2a.use_agw and a2a.use_dft and a2a.use_heat
    assert a2a.disabled_prefixes == ("gpw__",)


def test_a2b_disables_agw_only() -> None:
    a2b = ABLATIONS["A2b"]
    assert not a2b.use_agw
    assert a2b.use_finemap and a2b.use_gpw and a2b.use_dft and a2b.use_heat
    assert a2b.disabled_prefixes == ("agw__",)


def test_a2c_disables_finemap_only() -> None:
    a2c = ABLATIONS["A2c"]
    assert not a2c.use_finemap
    assert a2c.use_gpw and a2c.use_agw and a2c.use_dft and a2c.use_heat
    assert a2c.disabled_prefixes == ("finemap__",)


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
    assert a5.use_finemap and a5.use_gpw and a5.use_agw
    assert a5.use_dft and a5.use_heat


def test_contrast_ids_match_blueprint() -> None:
    """Per docs/v3_06 §2: 9 contrasts (A1..A7 + A2 split into A2a/A2b/A2c)."""
    assert CONTRAST_IDS == (
        "A1",
        "A2a",
        "A2b",
        "A2c",
        "A3",
        "A4",
        "A5",
        "A6",
        "A7",
    )
    assert N_CONTRASTS == 9


def test_a6_a7_rows_present_with_v21_backends() -> None:
    a6 = ABLATIONS["A6"]
    a7 = ABLATIONS["A7"]
    assert a6.classifier == "flaml_catboost"
    assert a7.classifier == "autogluon"
    assert a6.use_finemap and a6.use_gpw and a6.use_agw
    assert a7.use_finemap and a7.use_gpw and a7.use_agw
    assert a6.apply_conformal and a7.apply_conformal


def test_lens_prefixes_align_with_features_assemble() -> None:
    """The prefix table must match `features/assemble.py` exactly."""
    assert LENS_PREFIXES["finemap"] == "finemap__"
    assert LENS_PREFIXES["gpw"] == "gpw__"
    assert LENS_PREFIXES["agw"] == "agw__"
    assert LENS_PREFIXES["dft"] == "dft_"
    assert LENS_PREFIXES["heat"] == "graph__"


def test_alphagenome_never_ablated() -> None:
    """AG is the substrate, never the disabled lens."""
    for cid, cfg in ABLATIONS.items():
        assert cfg.use_alphagenome, f"{cid} attempts to disable AG"


# ----- select_feature_columns -----


def _make_columns_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "variant_id": ["v1"],
            "tissue": ["cortex"],
            "label": [1],
            "chromosome": ["chr1"],
            "position": [100],
            "locus_id": [0],
            "ag_rna__bin_0": [0.5],
            "ag_atac__bin_0": [-0.3],
            "dft_atac__F_1": [1.0],
            "dft_atac__F_2": [2.0],
            "graph__dirichlet_energy": [0.1],
            "finemap__pip": [0.2],
            "gpw__beta_E_1": [0.7],
            "agw__rna_seq__E_1": [0.6],
        }
    )


@pytest.mark.parametrize(
    "config_id, expected_in, expected_out",
    [
        (
            "A0",
            [
                "ag_rna__bin_0",
                "ag_atac__bin_0",
                "dft_atac__F_1",
                "graph__dirichlet_energy",
                "finemap__pip",
                "gpw__beta_E_1",
                "agw__rna_seq__E_1",
            ],
            [],
        ),
        ("A2a", ["ag_rna__bin_0", "finemap__pip", "agw__rna_seq__E_1"], ["gpw__beta_E_1"]),
        ("A2b", ["ag_rna__bin_0", "finemap__pip", "gpw__beta_E_1"], ["agw__rna_seq__E_1"]),
        ("A2c", ["ag_rna__bin_0", "gpw__beta_E_1", "agw__rna_seq__E_1"], ["finemap__pip"]),
        (
            "A3",
            ["ag_rna__bin_0", "graph__dirichlet_energy", "finemap__pip"],
            ["dft_atac__F_1", "dft_atac__F_2"],
        ),
        (
            "A4",
            ["ag_rna__bin_0", "dft_atac__F_1", "finemap__pip"],
            ["graph__dirichlet_energy"],
        ),
    ],
)
def test_select_feature_columns_respects_lens_mask(
    config_id: str,
    expected_in: list[str],
    expected_out: list[str],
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
    summary = a0.lens_summary()
    assert "+finemap" in summary
    assert "+gpw" in summary
    assert "+agw" in summary
    assert "+dft" in summary

    a2a = ABLATIONS["A2a"]
    assert "-gpw" in a2a.lens_summary()
    assert "+agw" in a2a.lens_summary()
    a2b = ABLATIONS["A2b"]
    assert "-agw" in a2b.lens_summary()
    a2c = ABLATIONS["A2c"]
    assert "-finemap" in a2c.lens_summary()


def test_ablation_config_is_frozen() -> None:
    a = AblationConfig(id="X", name="Test")
    with pytest.raises(Exception):
        a.use_gpw = False  # type: ignore[misc]
