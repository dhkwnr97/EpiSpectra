#!/usr/bin/env python3
r"""Repeated StratifiedGroupKFold staged feature-drop ablation on TRAINVAL only.

Purpose
-------
Confirm whether permutation-importance-derived drop sets improve grouped OOF
AUPRC under repeated class-stratified, group-preserving CV. This is intended as
one confirmatory step before choosing a feature set for train_full_pipeline.

Key properties
--------------
* chr8/chr22 are excluded before any split: no holdout leakage.
* StratifiedGroupKFold preserves group integrity and attempts class balance.
* Multiple seeds are run in one command.
* LightGBM/scikit-learn feature-name warnings are suppressed.
* X is converted to NumPy before both fit() and predict_proba(), so fit/predict
  receive the same input type.
* Delta CIs are paired bootstrap CIs against the full feature set. By default,
  bootstrap resamples locus_id groups rather than individual rows.

Drop sets from --imp-tsv
-----------------------
full          : all features
safe_zero     : perm_importance_mean == 0 and perm_importance_std == 0
strict_neg    : perm_importance_mean < -0.001
moderate_neg  : perm_importance_mean < -0.0005
all_drop      : decision == DROP_CANDIDATE

Example
-------
PYTHONPATH=src python scripts/features/staged_drop_ablation_stratified.py \
  --features epispectra_data/processed/features/mpra_gm12878_primary_full_agw/all.features.parquet \
  --labels   epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --imp-tsv  results/ablation/perm_importance_trainval.tsv \
  --out-tsv  results/ablation/staged_drop_ablation_stratified.tsv \
  --seeds 1,2,3,4,5,11,17,23,37,42 \
  --n-boot 500
"""

from __future__ import annotations

from pathlib import Path
import warnings

# Silence the noisy sklearn warning caused by mixed feature-name metadata in
# some local script variants / LightGBM wrappers. This script also keeps fit and
# predict inputs as NumPy arrays, which should prevent the warning upstream.
warnings.filterwarnings(
    "ignore",
    message=r"X does not have valid feature names, but LGBMClassifier was fitted with feature names",
    category=UserWarning,
)

import numpy as np
import polars as pl
import typer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError("Requires lightgbm in the EpiSpectra environment.") from exc

app = typer.Typer(no_args_is_help=True)

HOLDOUT_CHROMS = {"chr8", "chr22", "8", "22"}
ID_LIKE = {"variant_id", "chromosome", "position", "tissue", "label", "locus_id"}

# Keep this synchronized with the final pipeline / previous ablation scripts.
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


def _parse_seeds(seeds: str) -> list[int]:
    out: list[int] = []
    for tok in seeds.replace(" ", "").split(","):
        if not tok:
            continue
        out.append(int(tok))
    if not out:
        raise ValueError("--seeds produced an empty seed list")
    return out


def _assign_locus(df: pl.DataFrame, window_kb: int = 500) -> pl.DataFrame:
    """Assign coarse genomic loci by chromosome and position gaps."""
    w = window_kb * 1000
    d = df.with_row_index("._r").sort(["chromosome", "position"])
    chrom = d["chromosome"].to_list()
    pos = d["position"].to_list()
    locus = np.empty(len(pos), dtype=np.int64)

    cur = -1
    last_chrom = None
    last_pos = None
    for i, (c, p) in enumerate(zip(chrom, pos, strict=True)):
        if c != last_chrom or last_pos is None or p - last_pos > w:
            cur += 1
        locus[i] = cur
        last_chrom = c
        last_pos = p

    return d.with_columns(pl.Series("locus_id", locus)).sort("._r").drop("._r")


def _feature_columns(df: pl.DataFrame) -> list[str]:
    return [
        c
        for c, dt in zip(df.columns, df.dtypes, strict=True)
        if c not in ID_LIKE and dt.is_numeric()
    ]


def _load_trainval(features: list[Path], labels: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    feat = pl.concat([pl.read_parquet(p) for p in features], how="vertical_relaxed")
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")

    if "chromosome" not in df.columns or "position" not in df.columns:
        raise ValueError("features need chromosome + position columns")

    # TRAINVAL ONLY: chr8/chr22 holdout excluded.
    df = df.filter(~pl.col("chromosome").cast(pl.String).is_in(list(HOLDOUT_CHROMS)))
    df = _assign_locus(df)

    cols = _feature_columns(df)
    X = df.select(cols).to_pandas().astype("float64").to_numpy()
    y = df["label"].to_numpy().astype(np.int64)
    g = df["locus_id"].to_numpy().astype(np.int64)

    if X.shape[0] != len(y) or len(y) != len(g):
        raise RuntimeError("X, y, and groups have inconsistent lengths")
    if len(np.unique(y)) != 2:
        raise ValueError("This script expects binary labels with both classes present")

    return X, y, g, cols


def _build_drop_sets(imp_tsv: Path, cols: list[str]) -> dict[str, list[str]]:
    col_pos = {c: i for i, c in enumerate(cols)}
    imp = pl.read_csv(imp_tsv, separator="\t")

    required = {"feature", "perm_importance_mean", "perm_importance_std", "decision"}
    missing = required.difference(set(imp.columns))
    if missing:
        raise ValueError(f"--imp-tsv missing required columns: {sorted(missing)}")

    def feats_where(expr) -> list[str]:
        return [f for f in imp.filter(expr)["feature"].to_list() if f in col_pos]

    safe_zero = feats_where(
        (pl.col("perm_importance_mean") == 0.0)
        & (pl.col("perm_importance_std") == 0.0)
    )
    strict_neg = feats_where(pl.col("perm_importance_mean") < -0.001)
    moderate_neg = feats_where(pl.col("perm_importance_mean") < -0.0005)
    all_drop = feats_where(pl.col("decision") == "DROP_CANDIDATE")

    return {
        "full": [],
        "safe_zero": safe_zero,
        "strict_neg": strict_neg,
        "moderate_neg": moderate_neg,
        "all_drop": all_drop,
    }


def _oof_auprc_sgkf(
    X: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    cols_idx: list[int],
    n_splits: int,
    seed: int,
) -> tuple[float, list[float], list[float], np.ndarray]:
    """Return global OOF AUPRC, per-fold AUPRC, per-fold prevalence, OOF probabilities."""
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    Xs = X[:, cols_idx]
    oof = np.full(len(y), np.nan, dtype=np.float64)
    per_fold_ap: list[float] = []
    per_fold_prev: list[float] = []

    for fold, (tr, va) in enumerate(splitter.split(Xs, y, groups=g)):
        if len(np.unique(y[tr])) != 2 or len(np.unique(y[va])) != 2:
            raise ValueError(
                f"Seed {seed}, fold {fold} has a single class in train or validation. "
                "Reduce n_splits or inspect group/label distribution."
            )

        model = LGBMClassifier(**{**FIXED_LGBM, "random_state": seed}).fit(Xs[tr], y[tr])
        pos = list(model.classes_).index(1)
        pv = model.predict_proba(Xs[va])[:, pos]
        oof[va] = pv
        per_fold_ap.append(float(average_precision_score(y[va], pv)))
        per_fold_prev.append(float(y[va].mean()))

    if np.isnan(oof).any():
        raise RuntimeError("OOF prediction contains NaN; split coverage failed")

    return float(average_precision_score(y, oof)), per_fold_ap, per_fold_prev, oof


def _paired_boot_rows(
    y: np.ndarray,
    oof_a: np.ndarray,
    oof_b: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    """Paired row bootstrap: ΔAUPRC = AUPRC(a) - AUPRC(b)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            deltas[b] = np.nan
            continue
        deltas[b] = average_precision_score(yb, oof_a[idx]) - average_precision_score(yb, oof_b[idx])
    deltas = deltas[~np.isnan(deltas)]
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def _paired_boot_groups(
    y: np.ndarray,
    oof_a: np.ndarray,
    oof_b: np.ndarray,
    groups: np.ndarray,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float]:
    """Paired locus-level bootstrap: resample locus_id groups with replacement."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    group_to_idx = {gid: np.flatnonzero(groups == gid) for gid in uniq}
    n_groups = len(uniq)

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        sampled = rng.choice(uniq, size=n_groups, replace=True)
        idx = np.concatenate([group_to_idx[gid] for gid in sampled])
        yb = y[idx]
        if yb.sum() == 0 or yb.sum() == len(yb):
            deltas[b] = np.nan
            continue
        deltas[b] = average_precision_score(yb, oof_a[idx]) - average_precision_score(yb, oof_b[idx])

    deltas = deltas[~np.isnan(deltas)]
    if deltas.size == 0:
        raise RuntimeError("All bootstrap samples were invalid single-class samples")
    return float(np.mean(deltas)), float(np.percentile(deltas, 2.5)), float(np.percentile(deltas, 97.5))


def _verdict(ci_low: float, ci_high: float) -> str:
    if ci_low > 0.0:
        return "ADOPT"
    if ci_high < 0.0:
        return "HARMFUL"
    return "INSENSITIVE"


@app.command()
def run(
    features: list[Path] = typer.Option(..., "--features", help="One or more feature parquet files."),
    labels: Path = typer.Option(..., "--labels", help="Ground-truth label parquet."),
    imp_tsv: Path = typer.Option(..., "--imp-tsv", help="perm_importance_trainval.tsv."),
    out_tsv: Path = typer.Option(
        Path("results/ablation/staged_drop_ablation_stratified.tsv"),
        "--out-tsv",
    ),
    n_splits: int = typer.Option(5, "--n-splits"),
    seeds: str = typer.Option(
        "1,2,3,4,5,11,17,23,37,42",
        "--seeds",
        help="Comma-separated random seeds for repeated StratifiedGroupKFold.",
    ),
    seed: int | None = typer.Option(
        None,
        "--seed",
        help="Optional single-seed override. If provided, ignores --seeds.",
    ),
    n_boot: int = typer.Option(
        500,
        "--n-boot",
        help="Bootstrap iterations per non-full drop set per seed. Use 2000 for final confirmation.",
    ),
    bootstrap: str = typer.Option(
        "group",
        "--bootstrap",
        help="Bootstrap unit for CI: 'group' or 'row'. Default: group/locus-level.",
    ),
) -> None:
    if bootstrap not in {"group", "row"}:
        raise ValueError("--bootstrap must be 'group' or 'row'")

    seed_list = [seed] if seed is not None else _parse_seeds(seeds)
    X, y, g, cols = _load_trainval(features, labels)
    drop_sets = _build_drop_sets(imp_tsv, cols)

    all_idx = list(range(len(cols)))
    col_pos = {c: i for i, c in enumerate(cols)}

    print(
        f"trainval rows={len(y)}  prevalence={y.mean():.4f}  "
        f"features={len(cols)}  groups={len(np.unique(g))}"
    )
    print(
        f"splitter=StratifiedGroupKFold  n_splits={n_splits}  "
        f"seeds={seed_list}  bootstrap={bootstrap}  n_boot={n_boot}\n"
    )
    print("drop-set sizes:")
    for name, drop in drop_sets.items():
        print(f"  {name:14s} drop={len(drop):3d}  keep={len(cols) - len(drop):3d}")
    print("")

    rows: list[tuple] = []
    summary: dict[str, list[float]] = {name: [] for name in drop_sets if name != "full"}
    summary_verdicts: dict[str, list[str]] = {name: [] for name in drop_sets if name != "full"}

    for s in seed_list:
        print(f"seed={s}")
        seed_results = {}

        for name, drop in drop_sets.items():
            drop_set = set(drop)
            keep_idx = [i for i in all_idx if cols[i] not in drop_set]
            ap, folds, fold_prev, oof = _oof_auprc_sgkf(X, y, g, keep_idx, n_splits, s)
            seed_results[name] = {
                "ap": ap,
                "folds": folds,
                "fold_prev": fold_prev,
                "oof": oof,
                "n_features": len(keep_idx),
            }
            print(
                f"  {name:14s} kept={len(keep_idx):3d}  OOF AUPRC={ap:.4f}  "
                f"folds=[{', '.join(f'{v:.3f}' for v in folds)}]  "
                f"prev=[{', '.join(f'{p:.3f}' for p in fold_prev)}]"
            )

        base = seed_results["full"]
        rows.append(
            (
                s,
                "full",
                base["n_features"],
                base["ap"],
                float(np.min(base["folds"])),
                float(np.max(base["folds"])),
                float(np.mean(base["folds"])),
                float(np.std(base["folds"], ddof=1)) if len(base["folds"]) > 1 else 0.0,
                float(np.min(base["fold_prev"])),
                float(np.max(base["fold_prev"])),
                0.0,
                0.0,
                0.0,
                "baseline",
                len(drop_sets["full"]),
            )
        )

        print("  ΔAUPRC vs full:")
        for name in [n for n in drop_sets if n != "full"]:
            cur = seed_results[name]
            if bootstrap == "group":
                d, lo, hi = _paired_boot_groups(y, cur["oof"], base["oof"], g, n_boot, s)
            else:
                d, lo, hi = _paired_boot_rows(y, cur["oof"], base["oof"], n_boot, s)
            v = _verdict(lo, hi)
            summary[name].append(d)
            summary_verdicts[name].append(v)
            print(f"    {name:14s} Δ={d:+.4f} [{lo:+.4f},{hi:+.4f}]  {v}")

            rows.append(
                (
                    s,
                    name,
                    cur["n_features"],
                    cur["ap"],
                    float(np.min(cur["folds"])),
                    float(np.max(cur["folds"])),
                    float(np.mean(cur["folds"])),
                    float(np.std(cur["folds"], ddof=1)) if len(cur["folds"]) > 1 else 0.0,
                    float(np.min(cur["fold_prev"])),
                    float(np.max(cur["fold_prev"])),
                    d,
                    lo,
                    hi,
                    v,
                    len(drop_sets[name]),
                )
            )
        print("")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(
        rows,
        schema=[
            "seed",
            "drop_set",
            "n_features",
            "oof_auprc",
            "fold_min",
            "fold_max",
            "fold_mean",
            "fold_std",
            "fold_prevalence_min",
            "fold_prevalence_max",
            "delta_vs_full",
            "ci_low",
            "ci_high",
            "verdict",
            "n_dropped",
        ],
        orient="row",
    ).write_csv(out_tsv, separator="\t")

    print("Repeated-seed summary:")
    print("drop_set        n  median_delta  mean_delta  min_delta  max_delta  adopt_frac  harmful_frac")
    for name, deltas in summary.items():
        arr = np.asarray(deltas, dtype=np.float64)
        verdicts = summary_verdicts[name]
        adopt_frac = sum(v == "ADOPT" for v in verdicts) / len(verdicts)
        harmful_frac = sum(v == "HARMFUL" for v in verdicts) / len(verdicts)
        print(
            f"{name:14s} {len(arr):2d}  "
            f"{np.median(arr):+0.4f}       {np.mean(arr):+0.4f}    "
            f"{np.min(arr):+0.4f}    {np.max(arr):+0.4f}    "
            f"{adopt_frac:0.2f}        {harmful_frac:0.2f}"
        )

    print(f"\n[OK] wrote {out_tsv}")
    print(
        "Decision rule: prefer all_drop only if it is positive across most seeds "
        "and ADOPT remains frequent under group-level bootstrap. Otherwise use "
        "moderate_neg as fallback or keep full/noF1."
    )


if __name__ == "__main__":
    app()
