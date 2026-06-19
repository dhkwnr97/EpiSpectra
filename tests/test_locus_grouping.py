"""Locus grouping (DSU transitive closure) — independent-reference cross-check.

Reference implementation: explicit overlap-graph + `scipy.sparse.csgraph.connected_components`.
Our DSU implementation must produce equivalent partitions (same number of
groups, same membership up to relabeling).
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components

from epispectra.cv.locus_grouping import (
    _DSU,
    assign_locus_id,
    group_kfold_splits,
)


def _reference_partition(
    chroms: list[str],
    positions: list[int],
    window_bp: int,
) -> np.ndarray:
    """Reference: build explicit overlap graph + scipy.connected_components."""
    n = len(chroms)
    rows: list[int] = []
    cols: list[int] = []
    for i in range(n):
        for j in range(i + 1, n):
            if chroms[i] != chroms[j]:
                continue
            if abs(positions[i] - positions[j]) <= 2 * window_bp:
                rows.append(i)
                cols.append(j)
    if not rows:
        return np.arange(n, dtype=np.int64)
    A = sp.csr_matrix(
        (np.ones(len(rows)), (rows, cols)),
        shape=(n, n),
    )
    A = A + A.T
    _, labels = connected_components(A, directed=False)
    return labels.astype(np.int64)


def _partitions_equivalent(a: np.ndarray, b: np.ndarray) -> bool:
    """Two partitions are equivalent if they induce the same equivalence
    relation, regardless of label numbering."""
    if a.shape != b.shape:
        return False
    n = len(a)
    for i in range(n):
        for j in range(i + 1, n):
            if (a[i] == a[j]) != (b[i] == b[j]):
                return False
    return True


# ----- DSU primitive -----


@pytest.mark.math
def test_dsu_basic_operations() -> None:
    """Standard DSU contract: find returns roots; union joins two trees."""
    dsu = _DSU(10)
    assert all(dsu.find(i) == i for i in range(10))

    dsu.union(0, 1)
    dsu.union(2, 3)
    dsu.union(1, 3)
    assert dsu.find(0) == dsu.find(2)
    assert dsu.find(0) == dsu.find(3)
    assert dsu.find(4) != dsu.find(0)


@pytest.mark.math
def test_dsu_idempotent_union() -> None:
    dsu = _DSU(5)
    dsu.union(0, 1)
    root_before = dsu.find(0)
    dsu.union(0, 1)
    dsu.union(1, 0)
    assert dsu.find(0) == root_before


# ----- Transitive closure correctness -----


@pytest.mark.math
def test_assign_locus_id_matches_scipy_connected_components() -> None:
    """Random synthetic variants: DSU partition ≡ scipy.connected_components."""
    rng = np.random.default_rng(0)
    n = 200
    chroms = ["chr1"] * (n // 2) + ["chr2"] * (n - n // 2)
    positions = sorted(rng.integers(1, 10_000_000, size=n).tolist())
    df = pl.DataFrame({"chromosome": chroms, "position": positions})

    window_kb = 100
    df_out = assign_locus_id(df, window_kb=window_kb)

    ours = df_out["locus_id"].to_numpy()
    ref = _reference_partition(chroms, positions, window_bp=window_kb * 1000)

    assert _partitions_equivalent(ours, ref), (
        f"DSU partition differs from scipy.connected_components reference; "
        f"got n_groups={len(np.unique(ours))}, ref n_groups={len(np.unique(ref))}"
    )


@pytest.mark.math
def test_chain_overlap_forms_single_group() -> None:
    """A-B-C-D chain where each consecutive pair overlaps but A-D doesn't:
    transitive closure must collapse all four to one group."""
    # window=500kb → overlap iff |pos_i - pos_j| ≤ 1Mb
    df = pl.DataFrame(
        {
            "chromosome": ["chr1"] * 4,
            "position": [1_000_000, 1_800_000, 2_600_000, 3_400_000],
        }
    )
    out = assign_locus_id(df, window_kb=500)
    assert out["locus_id"].n_unique() == 1, (
        f"chain should collapse to 1 group, got "
        f"{out['locus_id'].n_unique()}: {out['locus_id'].to_list()}"
    )


@pytest.mark.math
def test_far_apart_variants_separate_groups() -> None:
    df = pl.DataFrame(
        {
            "chromosome": ["chr1", "chr1", "chr1"],
            "position": [1_000_000, 10_000_000, 20_000_000],
        }
    )
    out = assign_locus_id(df, window_kb=500)
    assert out["locus_id"].n_unique() == 3


@pytest.mark.math
def test_cross_chromosome_never_grouped() -> None:
    df = pl.DataFrame(
        {
            "chromosome": ["chr1", "chr2"],
            "position": [100, 100],
        }
    )
    out = assign_locus_id(df, window_kb=500)
    assert out["locus_id"].n_unique() == 2


def test_assign_locus_id_preserves_row_order() -> None:
    df = pl.DataFrame(
        {
            "chromosome": ["chr1", "chr2", "chr1"],
            "position": [50, 50, 60],
        }
    )
    out = assign_locus_id(df, window_kb=500)
    assert out["chromosome"].to_list() == ["chr1", "chr2", "chr1"]
    assert out["position"].to_list() == [50, 50, 60]


def test_assign_locus_id_empty_df() -> None:
    df = pl.DataFrame(
        {
            "chromosome": pl.Series([], dtype=pl.String),
            "position": pl.Series([], dtype=pl.Int64),
        }
    )
    out = assign_locus_id(df)
    assert out.height == 0
    assert "locus_id" in out.columns


def test_assign_locus_id_missing_columns_raises() -> None:
    df = pl.DataFrame({"chrom": ["chr1"], "pos": [1]})
    with pytest.raises(KeyError):
        assign_locus_id(df)


# ----- GroupKFold integration -----


def _make_grouped_frame(n_per_group: int = 10, n_groups: int = 10, seed: int = 1) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    rows: list[dict[str, int | str]] = []
    for g in range(n_groups):
        for _ in range(n_per_group):
            rows.append(
                {
                    "chromosome": f"chr{(g % 22) + 1}",
                    "position": int(rng.integers(g * 10_000_000, (g + 1) * 10_000_000)),
                    "locus_id": g,
                }
            )
    return pl.DataFrame(rows)


def test_groupkfold_no_train_val_overlap() -> None:
    df = _make_grouped_frame(n_per_group=10, n_groups=10)
    folds = group_kfold_splits(df, n_splits=5)
    for train_idx, val_idx in folds:
        train_groups = set(df["locus_id"].to_numpy()[train_idx].tolist())
        val_groups = set(df["locus_id"].to_numpy()[val_idx].tolist())
        assert train_groups.isdisjoint(val_groups), (
            f"train/val locus_id overlap: {train_groups & val_groups}"
        )


def test_groupkfold_covers_every_sample_once_in_val() -> None:
    df = _make_grouped_frame(n_per_group=10, n_groups=10)
    folds = group_kfold_splits(df, n_splits=5)
    val_unions = np.concatenate([val for _, val in folds])
    assert len(set(val_unions.tolist())) == df.height
    assert sorted(val_unions.tolist()) == list(range(df.height))


def test_groupkfold_too_few_groups_raises() -> None:
    df = _make_grouped_frame(n_per_group=10, n_groups=3)
    with pytest.raises(ValueError, match="distinct groups"):
        group_kfold_splits(df, n_splits=5)
