"""V1: TraitGym matched sets ranked by the prior (acceptance A4)."""
# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportUnknownLambdaType=false

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.bundle.reader import Bundle
from epispectra.core.theta import ANNOTATIONS, LOCAL, PRESPECIFIED, Theta, prespecified_theta
from epispectra.m2.cache import LookupCache
from epispectra.m2.fake import FakeBackend
from epispectra.m2.transform import AgTransform
from epispectra.validate.report import InputLoader
from epispectra.validate.traitgym import (
    load_traitgym,
    score_traitgym,
    traitgym_summary,
    v1_table,
)
from tests.fixtures.mini_bundle import MiniBundle

T_AVI = AgTransform(version="test", source="avi", input_scale="quantile")
_COLUMNS = ["variant_id", "chrom", "pos", "ref", "alt", "label", "match_group"]
_ROWS = [
    "prior_score",
    "ag_raw",
    "local_score",
    *ANNOTATIONS,
    "prior_score_no_interaction",
    "diff",
    "diff_no_interaction",
    "random",
]


def synthetic_matched_sets(
    n_pos: int, controls: int, chroms: Sequence[str], informative: str, seed: int
) -> pl.DataFrame:
    """Scored matched sets in which the column ``informative`` ranks the positives higher.

    Every other score column is noise.
    """
    rng = np.random.default_rng(seed)
    group = np.repeat(np.arange(n_pos), controls + 1)
    label = (np.arange(group.size) % (controls + 1) == 0).astype(np.int8)
    chrom = np.array(list(chroms))[group % len(chroms)]
    scores = ("prior_score", "ag_raw", "local_score", "prior_score_no_interaction", *ANNOTATIONS)
    columns = {name: rng.random(group.size) for name in scores}
    columns[informative] = rng.random(group.size) + 0.8 * label
    return pl.DataFrame(
        {"chrom": chrom, "label": label, "match_group": [f"{c}|g{i}" for c, i in zip(chrom, group, strict=True)]}
        | columns
    )


def traitgym_like(mini: MiniBundle) -> pl.DataFrame:
    """The eight spots of the synthetic bundle as variants in the frame of ``load_traitgym``."""
    rows = [
        (f"{chrom}:{pos}:A:C", chrom, pos, "A", "C", int(i == 0), f"{chrom}|g{i // 4}")
        for i, (chrom, pos) in enumerate(mini.spots.values())
    ]
    return pl.DataFrame(rows, schema=_COLUMNS, orient="row")


def new_cache(tmp_path: Path) -> LookupCache:
    backend = FakeBackend()
    return LookupCache(
        tmp_path / "lookups.sqlite", backend.name, backend.model_version, backend.track_table().hash()
    )


def _by_name(table: pl.DataFrame) -> dict[str, dict[str, Any]]:
    return {row["name"]: row for row in table.iter_rows(named=True)}


def test_v1_table_on_synthetic_sets():
    s = synthetic_matched_sets(n_pos=200, controls=9, chroms=["chr2", "chr4", "chr8"], informative="prior_score", seed=0)
    t = {r["name"]: r for r in v1_table(s, {"chr2", "chr4"}, n_boot=200).iter_rows(named=True)}
    assert t["prior_score"]["auprc"] > 0.5 and abs(t["ag_raw"]["auprc"] - 0.1) < 0.05          # ag_raw is random
    assert t["diff"]["ci_low"] > 0 and t["prior_score"]["n_total"] == 10 * t["prior_score"]["n_pos"]
    assert t["prior_score"]["n_pos"] == s.filter(pl.col("chrom").is_in(["chr2", "chr4"]) & (pl.col("label") == 1)).height


def test_identical_scores_give_zero_diff():
    s = synthetic_matched_sets(50, 9, ["chr2"], informative="prior_score", seed=1).with_columns(ag_raw=pl.col("prior_score"))
    d = v1_table(s, {"chr2"}, n_boot=100).filter(pl.col("name") == "diff").row(0, named=True)
    assert (d["auprc"], d["ci_low"], d["ci_high"]) == (0.0, 0.0, 0.0)


def test_v1_table_rows_and_differences():
    s = synthetic_matched_sets(60, 4, ["chr2", "chr4"], informative="prior_score", seed=2)
    table = v1_table(s, {"chr2", "chr4"}, n_boot=100)
    assert table.columns == ["name", "auprc", "ci_low", "ci_high", "n_pos", "n_total", "n_dropped"]
    assert table["name"].to_list() == _ROWS
    t = _by_name(table)
    for name, other in (("diff", "prior_score"), ("diff_no_interaction", "prior_score_no_interaction")):
        assert t[name]["auprc"] == pytest.approx(t[other]["auprc"] - t["ag_raw"]["auprc"], abs=1e-12)
        assert t[name]["ci_low"] <= t[name]["auprc"] <= t[name]["ci_high"]
    random = t["random"]
    assert (random["auprc"], random["ci_low"], random["ci_high"]) == (0.2, None, None)
    assert set(table["n_pos"]) == {60} and set(table["n_total"]) == {300}


def test_load_traitgym_reads_the_real_columns(tmp_path):
    path = _write_file(tmp_path / "test.parquet")
    frame = load_traitgym(path)
    assert frame.columns == _COLUMNS
    assert frame.row(0) == ("chr1:100:A:C", "chr1", 100, "A", "C", 1, "chr1|dELS_0")
    assert frame["label"].to_list() == [1, 0, 0, 1, 0, 1, 0]
    # chr8 and chr22 are dropped without the hold-out, and dELS_0 is on two chromosomes
    assert frame["chrom"].unique().sort().to_list() == ["chr1", "chr2"]
    assert frame["match_group"].n_unique() == 3
    summary = dict(traitgym_summary(frame).iter_rows())
    assert summary == {
        "rows": 7,
        "match groups": 3,
        "positives": 3,
        "smallest group size": 2,
        "median group size": 2,
        "largest group size": 3,
        "original match_group labels on more than one chromosome": 1,
        "rows whose variant is in another row": 0,
    }


def test_load_traitgym_lets_the_holdout_through_when_it_is_open(tmp_path):
    path = _write_file(tmp_path / "test.parquet")
    loader = InputLoader()
    loader.open_holdout(tmp_path / "log.tsv", "v1", "ab" * 32, None)
    frame = load_traitgym(path, loader)
    assert frame.height == 11 and {"chr8", "chr22"} <= set(frame["chrom"])


@pytest.mark.parametrize("column", ["pos", "ref", "alt", "label", "match_group"])
def test_load_traitgym_names_a_missing_column(tmp_path, column):
    path = _write_file(tmp_path / "test.parquet")
    pl.read_parquet(path).drop(column).write_parquet(tmp_path / "less.parquet")
    with pytest.raises(ValueError, match=f"lacks the columns? {column}"):
        load_traitgym(tmp_path / "less.parquet")


def _write_file(path: Path) -> Path:
    """A file with the column names and types of ``complex_traits_matched_9/test.parquet``."""
    groups = [
        ("1", "dELS_0", 3),
        ("2", "dELS_0", 2),
        ("2", "PLS_flank_0", 2),
        ("8", "dELS_1", 2),
        ("22", "dELS_2", 2),
    ]
    rows = []
    for chrom, group, size in groups:
        for i in range(size):
            pos = 100 * (len(rows) + 1)
            trait = "Height" if i == 0 else ""
            rows.append((chrom, pos, "A", "C", 0.95 if i == 0 else 0.0, trait, i == 0, 0.2, 10.0, "dELS", 5000, group))
    schema = {
        "chrom": pl.String,
        "pos": pl.Int64,
        "ref": pl.String,
        "alt": pl.String,
        "pip": pl.Float64,
        "trait": pl.String,
        "label": pl.Boolean,
        "maf": pl.Float64,
        "ld_score": pl.Float64,
        "consequence": pl.String,
        "tss_dist": pl.Int64,
        "match_group": pl.String,
    }
    pl.DataFrame(rows, schema=schema, orient="row").write_parquet(path)
    return path


def test_score_traitgym_uses_pipeline_annotations(mini, genome, tmp_path):
    v = traitgym_like(mini)                                            # 8 variants at the spots of the mini bundle
    out = score_traitgym(v, Bundle(mini.root), FakeBackend(), new_cache(tmp_path), prespecified_theta(), T_AVI)
    row = out.filter(pl.col("pos") == mini.spots["active_enhancer"][1]).row(0, named=True)
    assert row["ctx_active"] >= 0.5 and row["prior_score"] == pytest.approx(sum(PRESPECIFIED[k] * row[k] for k in ANNOTATIONS))
    assert row["local_score"] == pytest.approx(sum(PRESPECIFIED[k] * row[k] for k in LOCAL))


def test_score_traitgym_keeps_rows_and_fills_missing_scores_per_variant(mini, tmp_path):
    v = traitgym_like(mini)
    v = pl.concat([v, v.head(1).with_columns(match_group=pl.lit("chr1|again"))])
    ids = v["variant_id"].to_list()
    backend = FakeBackend(missing=[ids[1]])
    for variant_id, avi in zip(ids[:8], [0.95, 0.5, 0.91, 0.99, 0.3, 0.2, 0.92, 0.1], strict=True):
        backend.plant(variant_id, avi=avi)
    out = score_traitgym(v, Bundle(mini.root), backend, new_cache(tmp_path), prespecified_theta(), T_AVI)
    assert out.select(_COLUMNS).equals(v)
    assert out["backend_missing"].to_list() == [False, True, False, False, False, False, False, False, False]
    missing = out.row(1, named=True)
    assert (missing["ag_impact"], missing["ag_x_ctx"]) == (0.0, 0.0)  # no median over other variants
    assert missing["ag_raw"] == pytest.approx(0.1) == out["ag_raw"].min()  # ties at the bottom
    assert out["ag_raw"][8] == out["ag_raw"][0] == pytest.approx(0.95)
    assert out["ag_impact"][0] == pytest.approx(0.5, abs=1e-5)
    assert np.allclose(out["ag_x_ctx"], out["ag_impact"] * out["ctx_active"], atol=1e-12)
    no_interaction = out["prior_score"] - math.log(2) * out["ag_x_ctx"]
    assert np.allclose(out["prior_score_no_interaction"], no_interaction, atol=1e-12)


def test_no_interaction_score_equals_the_prior_score_without_that_weight(mini, tmp_path):
    theta = Theta({**PRESPECIFIED, "ag_x_ctx": 0.0}, source={}, version="t")
    backend = FakeBackend()
    v = traitgym_like(mini)
    backend.plant(v["variant_id"][0], avi=0.99)
    out = score_traitgym(v, Bundle(mini.root), backend, new_cache(tmp_path), theta, T_AVI)
    assert (out["ag_x_ctx"] > 0).any()
    assert out["prior_score_no_interaction"].equals(out["prior_score"], check_names=False)
