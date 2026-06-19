#!/usr/bin/env python3
r"""Staged feature-drop ablation on TRAINVAL CV (leakage-free, paired bootstrap).

Decides empirically whether removing weakly-negative permutation-importance
columns helps. Compares feature sets under the SAME frozen LightGBM config and
the SAME GroupKFold(locus_id) splits, then paired-bootstraps ΔAUPRC vs the full
set. chr8/chr22 are NEVER touched.

Drop sets (built from perm_importance_trainval.tsv):
    full            : all features (baseline)
    safe_zero       : exact-zero importance (unused by frozen model)
    strict_neg      : perm_importance_mean < -0.001
    moderate_neg    : perm_importance_mean < -0.0005
    all_drop        : decision == DROP_CANDIDATE

Interpretation:
    A drop set is only worth adopting if its ΔAUPRC vs full is positive AND the
    paired-bootstrap 95% CI excludes 0. Given F_2..F_7 are noise-level
    (|t|<2.78), expect every CI to straddle 0 -> evidence of INSENSITIVITY, which
    is the result to report (not a pruning justification).

Example
-------
PYTHONPATH=src python scripts/features/staged_drop_ablation.py \
  --features epispectra_data/processed/features/mpra_gm12878_primary_full_agw/all.features.parquet \
  --labels   epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --imp-tsv  results/ablation/perm_importance_trainval.tsv \
  --out-tsv  results/ablation/staged_drop_ablation.tsv
"""

from __future__ import annotations

from pathlib import Path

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

FIXED_LGBM: dict = dict(
    n_estimators=200, num_leaves=8, min_child_samples=40, learning_rate=0.02,
    colsample_bytree=0.7, subsample=0.8, subsample_freq=1, reg_alpha=30.0,
    reg_lambda=3.0, is_unbalance=False, n_jobs=-1, verbosity=-1, random_state=42,
)


def _assign_locus(df: pl.DataFrame, window_kb: int = 500) -> pl.DataFrame:
    w = window_kb * 1000
    d = df.with_row_index("._r").sort(["chromosome", "position"])
    chrom, pos = d["chromosome"].to_list(), d["position"].to_list()
    locus = np.empty(len(pos), dtype=np.int64)
    cur, lc, lp = -1, None, None
    for i, (c, p) in enumerate(zip(chrom, pos, strict=True)):
        if c != lc or p - lp > w:
            cur += 1
        locus[i] = cur
        lc, lp = c, p
    return d.with_columns(pl.Series("locus_id", locus)).sort("._r").drop("._r")


def _oof_auprc(X, y, g, cols_idx, n_splits, seed):
    """Out-of-fold AUPRC + per-fold list + per-row OOF probabilities."""
    gkf = GroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan)
    per_fold = []
    Xs = X[:, cols_idx]
    for tr, va in gkf.split(Xs, y, g):
        m = LGBMClassifier(**{**FIXED_LGBM, "random_state": seed}).fit(Xs[tr], y[tr])
        pos = list(m.classes_).index(1)
        pv = m.predict_proba(Xs[va])[:, pos]
        oof[va] = pv
        per_fold.append(float(average_precision_score(y[va], pv)))
    return float(average_precision_score(y, oof)), per_fold, oof


def _paired_boot(y, oof_a, oof_b, n_boot, seed):
    """Paired bootstrap ΔAUPRC = AUPRC(a) - AUPRC(b) over resampled rows."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            deltas[b] = np.nan
            continue
        deltas[b] = average_precision_score(yb, oof_a[idx]) - average_precision_score(yb, oof_b[idx])
    deltas = deltas[~np.isnan(deltas)]
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


@app.command()
def run(
    features: list[Path] = typer.Option(..., "--features"),
    labels: Path = typer.Option(..., "--labels"),
    imp_tsv: Path = typer.Option(..., "--imp-tsv"),
    out_tsv: Path = typer.Option(Path("results/ablation/staged_drop_ablation.tsv"), "--out-tsv"),
    n_splits: int = typer.Option(5, "--n-splits"),
    n_boot: int = typer.Option(2000, "--n-boot"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    feat = pl.concat([pl.read_parquet(p) for p in features], how="vertical_relaxed")
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")
    df = df.filter(~pl.col("chromosome").cast(pl.String).is_in(list(HOLDOUT_CHROMS)))
    df = _assign_locus(df)

    cols = [c for c, dt in zip(df.columns, df.dtypes, strict=True)
            if c not in ID_LIKE and dt.is_numeric()]
    col_pos = {c: i for i, c in enumerate(cols)}
    X = df.select(cols).to_pandas().astype("float64").to_numpy()
    y = df["label"].to_numpy().astype(np.int64)
    g = df["locus_id"].to_numpy().astype(np.int64)

    imp = pl.read_csv(imp_tsv, separator="\t")
    def feats_where(expr):
        return [f for f in imp.filter(expr)["feature"].to_list() if f in col_pos]
    safe_zero = feats_where((pl.col("perm_importance_mean") == 0.0) & (pl.col("perm_importance_std") == 0.0))
    strict_neg = feats_where(pl.col("perm_importance_mean") < -0.001)
    moderate_neg = feats_where(pl.col("perm_importance_mean") < -0.0005)
    all_drop = feats_where(pl.col("decision") == "DROP_CANDIDATE")

    drop_sets = {
        "full": [],
        "safe_zero": safe_zero,
        "strict_neg": strict_neg,
        "moderate_neg": moderate_neg,
        "all_drop": all_drop,
    }

    all_idx = list(range(len(cols)))
    results = {}
    print(f"trainval rows={len(y)}  prevalence={y.mean():.4f}  features={len(cols)}\n")
    for name, drop in drop_sets.items():
        keep_idx = [i for i in all_idx if cols[i] not in set(drop)]
        ap, folds, oof = _oof_auprc(X, y, g, keep_idx, n_splits, seed)
        results[name] = (ap, folds, oof, len(keep_idx))
        print(f"{name:14s} kept={len(keep_idx):3d}  OOF AUPRC={ap:.4f}  "
              f"folds=[{', '.join(f'{x:.3f}' for x in folds)}]")

    base_oof = results["full"][2]
    rows = []
    print("\nΔAUPRC vs full (paired bootstrap 95% CI):")
    for name, (ap, folds, oof, kept) in results.items():
        if name == "full":
            d, lo, hi, verdict = 0.0, 0.0, 0.0, "baseline"
        else:
            d, lo, hi = _paired_boot(y, oof, base_oof, n_boot, seed)
            verdict = "ADOPT" if lo > 0 else ("HARMFUL" if hi < 0 else "INSENSITIVE")
            print(f"  {name:14s} Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}]  {verdict}")
        rows.append((name, kept, ap, float(np.min(folds)), float(np.max(folds)), d, lo, hi, verdict))

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema=["drop_set", "n_features", "oof_auprc", "fold_min", "fold_max",
                "delta_vs_full", "ci_low", "ci_high", "verdict"],
        orient="row",
    ).write_csv(out_tsv, separator="\t")
    print(f"\n[OK] wrote {out_tsv}")
    print("Adopt a drop set ONLY if verdict==ADOPT (CI excludes 0). "
          "INSENSITIVE => keep full set for biological completeness; report as robustness.")


if __name__ == "__main__":
    app()