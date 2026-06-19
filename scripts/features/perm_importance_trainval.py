#!/usr/bin/env python3
r"""Per-column permutation importance on TRAINVAL ONLY (leakage-free).

Answers Gerard's question: *is there another F1-like column whose removal would
help?*  F1 is only "special" because P3 happens to check it. This script checks
EVERY feature column the same way — permutation importance under
GroupKFold(locus_id), computed on the TRAINING chromosomes only. chr8/chr22 are
never touched, so the result can be used to prune features without test leakage.

Sign convention:
    importance = baseline_OOF_AUPRC - permuted_OOF_AUPRC
    > 0  -> model genuinely relies on the column (KEEP)
    <= 0 -> permuting it does not hurt (or helps) -> DROP_CANDIDATE  (F1-like)

Caveats:
    * Permutation importance under-credits *correlated* features (they share
      importance). Treat the output as a SCREEN, not a final verdict.
    * After screening, drop the candidate set, re-fit, confirm trainval CV AUPRC
      does not drop, and only THEN evaluate once on chr8/chr22.
    * Strong L1 (reg_alpha) already zeroes most noise columns; expect few
      genuinely harmful columns.

Example
-------
PYTHONPATH=src python scripts/features/perm_importance_trainval.py \
  --features epispectra_data/processed/features/mpra_gm12878_primary_full_agw/all.features.noF1.parquet \
  --labels   epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --out-tsv  results/ablation/perm_importance_trainval.tsv
"""

from __future__ import annotations

from pathlib import Path

import warnings

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)

import numpy as np
import polars as pl
import typer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupKFold

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError("Requires lightgbm (EpiSpectra env).") from exc

app = typer.Typer(no_args_is_help=True)

HOLDOUT_CHROMS = {"chr8", "chr22", "8", "22"}
ID_LIKE = {"variant_id", "chromosome", "position", "tissue", "label", "locus_id"}

# Frozen shallow-regularized config — MUST match the final pipeline config so
# the screen reflects the actual deployed model, not a different one.
FIXED_LGBM: dict = dict(
    n_estimators=200,
    num_leaves=8,
    min_child_samples=40,
    learning_rate=0.02,
    colsample_bytree=0.7,
    subsample=0.8,
    subsample_freq=1,
    reg_alpha=30.0,
    reg_lambda=3.0,
    is_unbalance=False,
    n_jobs=-1,
    verbosity=-1,
    random_state=42,
)


def _assign_locus(df: pl.DataFrame, window_kb: int = 500) -> pl.DataFrame:
    w = window_kb * 1000
    d = df.with_row_index("._r").sort(["chromosome", "position"])
    chrom = d["chromosome"].to_list()
    pos = d["position"].to_list()
    locus = np.empty(len(pos), dtype=np.int64)
    cur = -1
    lc = lp = None
    for i, (c, p) in enumerate(zip(chrom, pos, strict=True)):
        if c != lc or p - lp > w:
            cur += 1
        locus[i] = cur
        lc, lp = c, p
    return d.with_columns(pl.Series("locus_id", locus)).sort("._r").drop("._r")


@app.command()
def run(
    features: list[Path] = typer.Option(..., "--features"),
    labels: Path = typer.Option(..., "--labels"),
    out_tsv: Path = typer.Option(
        Path("results/ablation/perm_importance_trainval.tsv"), "--out-tsv"
    ),
    n_splits: int = typer.Option(5, "--n-splits"),
    n_repeats: int = typer.Option(5, "--n-repeats", help="Permutation repeats per fold."),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    feat = pl.concat([pl.read_parquet(p) for p in features], how="vertical_relaxed")
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")
    if "chromosome" not in df.columns or "position" not in df.columns:
        raise ValueError("features need chromosome + position columns")

    # TRAINVAL ONLY — chr8/chr22 holdout excluded (no leakage).
    df = df.filter(~pl.col("chromosome").cast(pl.String).is_in(list(HOLDOUT_CHROMS)))
    df = _assign_locus(df)

    cols = [
        c
        for c, dt in zip(df.columns, df.dtypes, strict=True)
        if c not in ID_LIKE and dt.is_numeric()
    ]
    X = df.select(cols).to_pandas().astype("float64").to_numpy()
    y = df["label"].to_numpy().astype(np.int64)
    g = df["locus_id"].to_numpy().astype(np.int64)
    print(f"trainval rows={len(y)}  prevalence={y.mean():.4f}  features={len(cols)}")

    rng = np.random.default_rng(seed)
    gkf = GroupKFold(n_splits=n_splits)

    import_acc: dict[str, list[float]] = {c: [] for c in cols}
    base_aps: list[float] = []
    for fold, (tr, va) in enumerate(gkf.split(X, y, g)):
        m = LGBMClassifier(**FIXED_LGBM).fit(X[tr], y[tr])
        pos = list(m.classes_).index(1)
        base = average_precision_score(y[va], m.predict_proba(X[va])[:, pos])
        base_aps.append(base)
        Xva = X[va]
        for j, c in enumerate(cols):
            drops = []
            col_backup = Xva[:, j].copy()
            for _ in range(n_repeats):
                Xva[:, j] = rng.permutation(col_backup)
                permuted = average_precision_score(y[va], m.predict_proba(Xva)[:, pos])
                drops.append(base - permuted)
            Xva[:, j] = col_backup  # restore
            import_acc[c].append(float(np.mean(drops)))
        print(f"  fold {fold}: baseline OOF AUPRC={base:.4f}")

    rows = []
    for c in cols:
        arr = np.asarray(import_acc[c])
        mean = float(arr.mean())
        std = float(arr.std(ddof=1)) if arr.size > 1 else 0.0
        decision = "DROP_CANDIDATE" if mean <= 0.0 else "KEEP"
        rows.append((c, mean, std, decision))
    rows.sort(key=lambda r: r[1])  # most negative (best drop candidates) first

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema=["feature", "perm_importance_mean", "perm_importance_std", "decision"],
        orient="row",
    ).write_csv(out_tsv, separator="\t")

    n_drop = sum(1 for r in rows if r[3] == "DROP_CANDIDATE")
    print(f"\nbaseline OOF AUPRC (mean over folds) = {np.mean(base_aps):.4f}")
    print(f"DROP_CANDIDATE columns: {n_drop} / {len(cols)}")
    print("Most negative importance (top drop candidates):")
    for c, m, s, d in rows[:15]:
        print(f"  {c:55s} imp={m:+.5f} ± {s:.5f}  {d}")
    print(f"\n[OK] wrote {out_tsv}")
    print("NEXT: drop the DROP_CANDIDATE set, re-fit, confirm trainval CV AUPRC "
          "holds, THEN evaluate once on chr8/chr22.")


if __name__ == "__main__":
    app()