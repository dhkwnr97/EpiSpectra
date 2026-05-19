"""Locus grouping via Union-Find (Disjoint Set Union) — transitive closure on overlap.

Per `docs/v2_04 §3.1`:

    Define a locus as a ±500 kb window around each candidate variant.
    Two variants whose loci overlap belong to the SAME fold.
    (transitive closure on overlap.)

The transitive-closure requirement is critical: if variant A overlaps B, and
B overlaps C, then A and C may be > 1 Mb apart yet must still share a fold.
Naively pairing only direct overlaps misses this and lets LD-correlated
signal leak across folds.

Algorithm: Union-Find (DSU) with path compression and union-by-rank.

For variants sorted by `(chromosome, position)`, we only need to check the
predecessor whose window still overlaps — once a predecessor's window ends
before the current variant's window starts, all earlier predecessors also
end before, so we can stop. This gives `O(N · α(N))` where `α` is the inverse
Ackermann function (effectively constant in practice).

§0.5 reference cross-check: independent reference implementation via
`scipy.sparse.csgraph.connected_components` on an explicit overlap graph.
The two implementations must produce equivalent partitions (same number of
groups; same group membership up to relabeling) for any input.
"""

from __future__ import annotations

import numpy as np
import polars as pl


class _DSU:
    """Disjoint Set Union with path compression and union-by-rank.

    Parent / rank arrays use numpy int64 for speed. The intent is read-clear,
    not optimized to the bone — at our scale (≤ 100k variants per build),
    the constant matters less than the algorithm correctness.
    """

    __slots__ = ("parent", "rank")

    def __init__(self, n: int) -> None:
        self.parent: np.ndarray = np.arange(n, dtype=np.int64)
        self.rank: np.ndarray = np.zeros(n, dtype=np.int64)

    def find(self, x: int) -> int:
        # Path compression
        root = x
        while self.parent[root] != root:
            root = int(self.parent[root])
        # Two-pass for clarity; the textbook one-pass version with parent[x] = parent[parent[x]]
        # is also fine but obscures the algorithm.
        node = x
        while self.parent[node] != root:
            nxt = int(self.parent[node])
            self.parent[node] = root
            node = nxt
        return root

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            self.parent[ra] = rb
        elif self.rank[ra] > self.rank[rb]:
            self.parent[rb] = ra
        else:
            self.parent[rb] = ra
            self.rank[ra] += 1


def assign_locus_id(
    variants: pl.DataFrame,
    window_kb: int = 500,
    chrom_col: str = "chromosome",
    pos_col: str = "position",
    output_col: str = "locus_id",
) -> pl.DataFrame:
    """Add a `locus_id` column, transitively grouping overlapping ±`window_kb` windows.

    Parameters
    ----------
    variants:
        Polars DataFrame with `chrom_col` (str) and `pos_col` (int, 1-based).
    window_kb:
        Half-window width in kilobases. Default 500 per `docs/v2_04 §3.1`.
    chrom_col, pos_col:
        Column names for chromosome and position.
    output_col:
        Name of the locus_id column to write.

    Returns
    -------
    pl.DataFrame
        Same rows, same column order, with one extra column `output_col` of
        type `Int64`. locus_ids are integer-coded but the IDs themselves
        carry no ordering meaning — they only partition the variants.

    Notes
    -----
    Window definition: variant at `pos` covers `[pos − window, pos + window]`
    (closed interval, both sides). Two variants overlap iff their windows
    have non-empty intersection, i.e. `|pos_a − pos_b| ≤ 2 · window`.

    Cross-chromosome variants NEVER overlap (LD does not cross chromosomes),
    so the DSU is built per-chromosome and the union global ID space is
    just an offset.

    Output `locus_id` is reproducible across runs given the same input
    (deterministic ordering by `chromosome` then `position`).
    """
    if chrom_col not in variants.columns or pos_col not in variants.columns:
        raise KeyError(
            f"variants must contain columns {chrom_col!r} and {pos_col!r}; "
            f"got {variants.columns}"
        )
    if window_kb <= 0:
        raise ValueError(f"window_kb must be > 0, got {window_kb}")

    n = variants.height
    if n == 0:
        return variants.with_columns(
            pl.Series(output_col, [], dtype=pl.Int64),
        )

    # Stable ordering inside each chromosome by position; record original index
    # so we can write the locus_id back in the input's row order.
    sorted_view = (
        variants.with_row_index("__orig_idx__")
        .sort([chrom_col, pos_col])
    )
    chroms = sorted_view[chrom_col].to_list()
    positions = np.asarray(sorted_view[pos_col].to_list(), dtype=np.int64)
    orig_idx = np.asarray(sorted_view["__orig_idx__"].to_list(), dtype=np.int64)

    window_bp = window_kb * 1000
    overlap_max_dist = 2 * window_bp  # |pos_a − pos_b| ≤ 2·W iff windows overlap

    dsu = _DSU(n)

    # Two-pointer sweep within each chromosome.
    start = 0
    for i in range(n):
        # Move start forward until positions[start] is within overlap range of positions[i].
        # Same chromosome required.
        if start < i and chroms[start] != chroms[i]:
            # advance start to first index on the same chromosome
            while start < i and chroms[start] != chroms[i]:
                start += 1
        # Now scan from start to i-1 on the same chromosome
        j = start
        while j < i:
            if chroms[j] != chroms[i]:
                # Skip cross-chromosome (defensive — should not happen after sorting + advance)
                j += 1
                continue
            if positions[i] - positions[j] > overlap_max_dist:
                # j's window ends too early to overlap i (and any earlier j's too,
                # since positions is sorted ascending per chromosome)
                start = j + 1
                j += 1
                continue
            dsu.union(int(i), int(j))
            j += 1

    # Map each variant to its root, then re-label roots to 0..n_groups-1 for cleanliness.
    roots = np.fromiter((dsu.find(int(i)) for i in range(n)), dtype=np.int64, count=n)
    # Stable group numbering: first-occurrence order of root in sorted layout.
    unique_roots, group_ids = np.unique(roots, return_inverse=True)
    _ = unique_roots  # placeholder for downstream uses

    # Scatter group_ids back to the original row order.
    locus_id = np.empty(n, dtype=np.int64)
    locus_id[orig_idx] = group_ids

    return variants.with_columns(
        pl.Series(output_col, locus_id, dtype=pl.Int64),
    )


def group_kfold_splits(
    variants: pl.DataFrame,
    n_splits: int = 5,
    group_col: str = "locus_id",
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Wrapper around `sklearn.model_selection.GroupKFold`.

    Returns `[(train_idx, val_idx), …]` for each of `n_splits` folds. Row indices
    are positional (`0 .. height-1`), matching Polars `variants[idx]` semantics.

    Notes
    -----
    `GroupKFold` (sklearn) does NOT shuffle — its splits are deterministic given
    the input group labels. We expose a `seed` argument for API symmetry but it
    is currently a no-op; this is intentional, because shuffling the groups
    would not change which groups land in which fold (`GroupKFold` partitions
    by group count, not by index).

    The deterministic-without-seed behavior is a feature for reproducibility.
    If you need shuffled groups, wrap with `GroupShuffleSplit` instead — but
    note that prevents exhaustive coverage of all groups.
    """
    from sklearn.model_selection import GroupKFold  # noqa: PLC0415

    if group_col not in variants.columns:
        raise KeyError(
            f"variants missing {group_col!r}; "
            "call assign_locus_id() first"
        )
    if variants.height < n_splits:
        raise ValueError(
            f"n_splits={n_splits} exceeds number of variants ({variants.height})"
        )

    groups = variants[group_col].to_numpy()
    if len(np.unique(groups)) < n_splits:
        raise ValueError(
            f"only {len(np.unique(groups))} distinct groups but n_splits={n_splits}; "
            "increase locus window or reduce n_splits"
        )

    splitter = GroupKFold(n_splits=n_splits)
    # X is unused by GroupKFold (it only inspects groups), but the API requires
    # a positional argument with the same length as groups.
    X = np.zeros(variants.height, dtype=np.float32)
    folds: list[tuple[np.ndarray, np.ndarray]] = []
    for train_idx, val_idx in splitter.split(X, groups=groups):
        folds.append((train_idx.astype(np.int64), val_idx.astype(np.int64)))

    _ = seed  # see docstring; deterministic by design
    return folds
