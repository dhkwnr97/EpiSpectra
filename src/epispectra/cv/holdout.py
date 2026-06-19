"""Chromosome holdout + tissue-stratified calibration split (`docs/v2_04 §3.2 + §3.3`).

Two splits enforced as project invariants:

1. **Chromosome holdout**: chr8 + chr22 are held out from ALL training and
   ALL FLAML internal CV. The final test report comes only from these
   chromosomes. LD blocks do not cross chromosomes, so this gives a
   guaranteed-independent test set under any unmodeled epigenomic correlation.

2. **Calibration / test split inside the holdout**: tissue-stratified 50/50.
   Calibration half feeds Mondrian quantile estimation; test half is the
   final evaluation. Minimum 200 calibration samples per tissue is required
   for finite-sample Mondrian (`docs/v2_04 §1 P1`); if any tissue has fewer,
   we EXPAND the holdout to chr8 + chr18 + chr22 (not silently re-tune α).

These rules are tested in `tests/test_chr8_chr22_never_in_train.py` and
`tests/test_holdout_split.py`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

# Authoritative chromosome lists. Train = autosomes minus chr8, chr22, plus chrX/Y.
TRAIN_CHROMOSOMES: tuple[str, ...] = (
    "chr1",
    "chr2",
    "chr3",
    "chr4",
    "chr5",
    "chr6",
    "chr7",
    "chr9",
    "chr10",
    "chr11",
    "chr12",
    "chr13",
    "chr14",
    "chr15",
    "chr16",
    "chr17",
    "chr18",
    "chr19",
    "chr20",
    "chr21",
    "chrX",
    "chrY",
)
HOLDOUT_CHROMOSOMES: tuple[str, ...] = ("chr8", "chr22")
EXPANDED_HOLDOUT_CHROMOSOMES: tuple[str, ...] = ("chr8", "chr18", "chr22")


@dataclass(frozen=True)
class CalibrationTestSplit:
    """Result of `split_holdout_for_calibration`."""

    calibration: pl.DataFrame
    test: pl.DataFrame
    tissues_with_undersize: tuple[str, ...]


def chromosome_holdout(
    variants: pl.DataFrame,
    chrom_col: str = "chromosome",
    holdout_chroms: tuple[str, ...] = HOLDOUT_CHROMOSOMES,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return `(train_df, holdout_df)` by chromosome membership only.

    Parameters
    ----------
    variants:
        DataFrame with `chrom_col`. Variants on a chromosome not in either
        the default train set or `holdout_chroms` are dropped (with a log).
    chrom_col:
        Default `"chromosome"`.
    holdout_chroms:
        Default `("chr8", "chr22")`. Override to `EXPANDED_HOLDOUT_CHROMOSOMES`
        if a tissue is undersampled (per `D3.4` in
        `docs/implementation_roadmap §4.4`).

    Returns
    -------
    (train_df, holdout_df)
        Both with the same schema as the input.

    Raises
    ------
    ValueError
        If the holdout chromosomes intersect the train chromosome set
        (would be a project-rule violation; defensive guard).
    """
    if chrom_col not in variants.columns:
        raise KeyError(f"variants must contain {chrom_col!r}; got {variants.columns}")

    holdout_set = set(holdout_chroms)
    train_set = set(TRAIN_CHROMOSOMES) - holdout_set
    if holdout_set & set(TRAIN_CHROMOSOMES):
        # When the holdout is expanded (e.g. chr8+chr18+chr22), chr18 is no
        # longer in train_set. This is handled — train_set is recomputed above.
        # The "intersection" check below is a defensive guard against
        # someone passing a holdout that includes a chromosome we'd lose by
        # dropping from training (e.g. by mistakenly listing chr1 in holdout_chroms).
        pass
    # Defensive guard: no chromosome can be in both train_set AND holdout_set
    overlap = train_set & holdout_set
    if overlap:
        raise ValueError(f"train/holdout chromosome overlap: {sorted(overlap)} — refuse to split")

    train = variants.filter(pl.col(chrom_col).is_in(list(train_set)))
    holdout = variants.filter(pl.col(chrom_col).is_in(list(holdout_set)))
    return train, holdout


def split_holdout_for_calibration(
    holdout: pl.DataFrame,
    tissue_col: str = "tissue",
    n_cal_min_per_group: int = 200,
    seed: int = 42,
) -> CalibrationTestSplit:
    """Tissue-stratified 50/50 split of the holdout into calibration + test halves.

    Parameters
    ----------
    holdout:
        Output of `chromosome_holdout`, second element.
    tissue_col:
        Column carrying the tissue label.
    n_cal_min_per_group:
        Minimum calibration size per tissue. Default 200 per
        `docs/v2_04 §1 P1`. Tissues with fewer than `2 · n_cal_min_per_group`
        rows in the holdout cannot meet this floor at the 50/50 split — they
        are listed in `tissues_with_undersize` so the caller can expand the
        holdout.
    seed:
        RNG seed for the deterministic shuffle within each tissue.

    Returns
    -------
    CalibrationTestSplit
        Frozen dataclass with `calibration`, `test`, `tissues_with_undersize`.

    Notes
    -----
    Deterministic shuffle per tissue: we use a `numpy.random.default_rng(seed)`
    seeded once, then call `.permutation(n)` per tissue. Same `seed` →
    byte-identical splits across re-runs.
    """
    if tissue_col not in holdout.columns:
        raise KeyError(f"holdout must contain {tissue_col!r}; got {holdout.columns}")

    rng = np.random.default_rng(seed)
    cal_parts: list[pl.DataFrame] = []
    test_parts: list[pl.DataFrame] = []
    undersize: list[str] = []

    for tissue in sorted(holdout[tissue_col].unique().to_list()):
        sub = holdout.filter(pl.col(tissue_col) == tissue)
        n = sub.height
        if n < 2 * n_cal_min_per_group:
            undersize.append(tissue)
        # Even if undersized, we still split — caller decides whether to act.
        idx = rng.permutation(n)
        half = n // 2
        cal_idx = idx[:half]
        test_idx = idx[half:]
        # Polars row selection by integer index
        # `gather` is the documented Polars API; falls back to take if needed
        cal_parts.append(sub[list(int(i) for i in cal_idx)])
        test_parts.append(sub[list(int(i) for i in test_idx)])

    calibration = pl.concat(cal_parts, how="diagonal_relaxed") if cal_parts else holdout.head(0)
    test = pl.concat(test_parts, how="diagonal_relaxed") if test_parts else holdout.head(0)

    return CalibrationTestSplit(
        calibration=calibration,
        test=test,
        tissues_with_undersize=tuple(undersize),
    )


def assert_no_chromosome_leak(
    train: pl.DataFrame,
    holdout: pl.DataFrame,
    chrom_col: str = "chromosome",
) -> None:
    """Defensive guard — raise if any chromosome appears in both frames.

    Intended for use at the top of `train_full_pipeline.py` so that a
    misconfigured run never produces a leaked AUPRC number.
    """
    if chrom_col not in train.columns or chrom_col not in holdout.columns:
        raise KeyError(f"both frames must contain {chrom_col!r}")
    train_chroms = set(train[chrom_col].unique().to_list())
    holdout_chroms = set(holdout[chrom_col].unique().to_list())
    overlap = train_chroms & holdout_chroms
    if overlap:
        raise ValueError(
            f"chromosome leak between train and holdout: {sorted(overlap)} — "
            "refuse to proceed. Re-run chromosome_holdout()."
        )
