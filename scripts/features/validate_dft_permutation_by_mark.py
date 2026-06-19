#!/usr/bin/env python3
r"""Validate DFT feature contribution by mark and feature using permutation importance.

FIXED version for EpiSpectra semi-wide DFT parquet schema:

    variant_id, tissue, modality, mark, pad_strategy,
    F_1...F_8, k_star, f_bar,
    truncated_left, truncated_right, coverage_frac,
    pad_left_bins, pad_right_bins, dist_telomere_bp, pad_baseline

This script pivots that schema into columns like:

    dft__ATAC__F_1
    dft__H3K27ac__F_2
    dft__CTCF__pad_baseline

Then it runs supervised mark × feature block permutation importance under
GroupKFold(locus_id). This is NOT the same as raw 1kb signal-order DFT
permutation; it tests predictive contribution of already-computed DFT summaries.

uv run python scripts/features/validate_dft_permutation_by_mark.py \
  --dft-features epispectra_data/processed/features/mpra_gm12878_primary/dft_features.GM12878.train_allpos_1to1neg.long.parquet \
  --dft-features epispectra_data/processed/features/mpra_gm12878_primary/dft_features.GM12878.test_anypos_chr8_chr22.long.parquet \
  --labels epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --out-tsv results/dft_validation/dft_block_permutation.tsv \
  --out-json results/dft_validation/dft_block_permutation.json \
  --n-permutations 100 \
  --n-splits 10 \
  --n-jobs 24 \
  --seed 42

"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import typer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError("This script requires lightgbm. Install the EpiSpectra env first.") from exc

try:
    from epispectra.cv.locus_grouping import assign_locus_id
except Exception:  # pragma: no cover
    assign_locus_id = None

app = typer.Typer(no_args_is_help=True)

ID_CANDIDATES = ("variant_id", "chromosome", "position", "tissue")
SEMI_WIDE_META_COLS = {
    "variant_id",
    "chromosome",
    "position",
    "tissue",
    "modality",
    "mark",
    "track",
    "track_mark",
    "pad_strategy",
}
VALUE_CANDIDATES = ("value", "feature_value", "score", "stat_value")
MARK_CANDIDATES = ("mark", "modality", "track", "track_mark")
FEATURE_CANDIDATES = ("feature", "feature_name", "metric", "stat", "name")
HOLDOUT_CHROMS = {"chr8", "chr22", "8", "22"}


@dataclass(frozen=True)
class BlockResult:
    mark: str
    feature: str
    columns: list[str]
    n_columns: int
    baseline_auprc: float
    permuted_auprc_mean: float
    delta_auprc_mean: float
    delta_auprc_ci_low: float
    delta_auprc_ci_high: float
    p_drop_positive: float
    baseline_auroc: float
    permuted_auroc_mean: float
    delta_auroc_mean: float
    decision: str
    test_type: str


def _first_present(columns: list[str], candidates: tuple[str, ...]) -> str | None:
    lower_to_actual = {c.lower(): c for c in columns}
    for cand in candidates:
        if cand.lower() in lower_to_actual:
            return lower_to_actual[cand.lower()]
    return None


def _sanitize_token(x: Any) -> str:
    s = str(x).strip()
    s = s.replace(" ", "_").replace("/", "_")
    return re.sub(r"[^A-Za-z0-9_.+-]+", "_", s)


def _numeric_feature_columns(df: pl.DataFrame) -> list[str]:
    """DFT numeric summary columns in the semi-wide schema."""
    out: list[str] = []
    for c, dt in zip(df.columns, df.dtypes, strict=True):
        if c in SEMI_WIDE_META_COLS:
            continue
        if dt in {
            pl.Float32,
            pl.Float64,
            pl.Int8,
            pl.Int16,
            pl.Int32,
            pl.Int64,
            pl.UInt8,
            pl.UInt16,
            pl.UInt32,
            pl.UInt64,
        }:
            out.append(c)
    return out


def _looks_like_wide_dft(cols: list[str]) -> list[str]:
    """Detect already-pivoted DFT columns."""
    return [c for c in cols if c.startswith("dft__") or c.startswith("dft_")]


def _read_one_dft(path: Path) -> pl.DataFrame:
    """Read DFT features and return one row per variant with dft__mark__feature columns.

    Supports three schemas:
    1. Already-wide: dft__ATAC__F_1 columns.
    2. Long-tidy: mark + feature + value columns.
    3. EpiSpectra semi-wide: mark column + F_1...pad_baseline numeric columns.
    """
    df = pl.read_parquet(path)
    cols = df.columns

    if "variant_id" not in cols:
        raise ValueError(f"{path} must contain variant_id")

    # 1) Already-wide DFT schema.
    wide_cols = _looks_like_wide_dft(cols)
    if wide_cols:
        keep = [c for c in ID_CANDIDATES if c in cols] + wide_cols
        return df.select(keep)

    mark_col = _first_present(cols, MARK_CANDIDATES)

    # 2) EpiSpectra semi-wide schema: mark + many numeric feature columns.
    # This must be checked BEFORE long-tidy because it has mark but no value/feature.
    numeric_features = _numeric_feature_columns(df)
    if mark_col is not None and numeric_features:
        id_cols = [c for c in ID_CANDIDATES if c in cols]
        if "variant_id" not in id_cols:
            raise ValueError(f"{path} must contain variant_id")

        # Avoid duplicate metadata rows causing pivot ambiguity.
        base = df.select(id_cols + [mark_col] + numeric_features)
        marks = (
            base.select(mark_col)
            .unique()
            .drop_nulls()
            .to_series()
            .to_list()
        )

        out: pl.DataFrame | None = None
        for feat in numeric_features:
            piv = (
                base.select(id_cols + [mark_col, feat])
                .group_by(id_cols + [mark_col])
                .agg(pl.col(feat).mean().alias(feat))
                .pivot(
                    index=id_cols,
                    on=mark_col,
                    values=feat,
                    aggregate_function="first",
                )
            )

            rename_map = {}
            for c in piv.columns:
                if c in id_cols:
                    continue
                rename_map[c] = f"dft__{_sanitize_token(c)}__{_sanitize_token(feat)}"
            piv = piv.rename(rename_map)

            if out is None:
                out = piv
            else:
                out = out.join(piv, on=id_cols, how="full", coalesce=True)

        if out is None:
            raise ValueError(f"No numeric DFT features found in {path}")
        return out

    # 3) Long-tidy schema: mark/feature/value.
    value_col = _first_present(cols, VALUE_CANDIDATES)
    feature_col = _first_present(cols, FEATURE_CANDIDATES)
    if value_col is None or mark_col is None or feature_col is None:
        raise ValueError(
            f"Cannot infer DFT schema for {path}. Expected one of: "
            "already-wide dft__mark__feature columns, "
            "semi-wide columns with mark + F_1... features, "
            "or long columns with mark/feature/value. "
            f"Observed columns={cols}"
        )

    id_cols = [c for c in ID_CANDIDATES if c in cols]
    tidy = (
        df.select(id_cols + [mark_col, feature_col, value_col])
        .with_columns(
            pl.concat_str(
                [
                    pl.lit("dft__"),
                    pl.col(mark_col).map_elements(_sanitize_token, return_dtype=pl.String),
                    pl.lit("__"),
                    pl.col(feature_col).map_elements(_sanitize_token, return_dtype=pl.String),
                ]
            ).alias("_dft_col")
        )
        .drop([mark_col, feature_col])
    )
    return (
        tidy.group_by(id_cols + ["_dft_col"])
        .agg(pl.col(value_col).mean().alias("_value"))
        .pivot(index=id_cols, on="_dft_col", values="_value", aggregate_function="first")
    )


def load_dft_features(paths: list[Path]) -> pl.DataFrame:
    dfs = [_read_one_dft(p) for p in paths]
    out = dfs[0] if len(dfs) == 1 else pl.concat(dfs, how="diagonal_relaxed")
    if out["variant_id"].is_duplicated().sum() > 0:
        out = out.unique(subset=["variant_id"], keep="first")
    return out


def parse_dft_column(col: str) -> tuple[str, str] | None:
    """Return (mark, feature) from dft__mark__feature column names."""
    m = re.match(r"^dft__([^_].*?)__(.+)$", col)
    if m:
        return _sanitize_token(m.group(1)), _sanitize_token(m.group(2))
    m = re.match(r"^dft_([^_].*?)__(.+)$", col)
    if m:
        return _sanitize_token(m.group(1)), _sanitize_token(m.group(2))
    return None


def fallback_assign_locus_id(df: pl.DataFrame, window_kb: int) -> pl.DataFrame:
    if "chromosome" not in df.columns or "position" not in df.columns:
        return df.with_row_index("locus_id")
    window = int(window_kb) * 1000
    tmp = df.with_columns(
        (
            pl.col("chromosome").cast(pl.String)
            + pl.lit(":")
            + (pl.col("position").cast(pl.Int64) // window).cast(pl.String)
        ).alias("_locus_key")
    )
    keys = tmp.select("_locus_key").unique().with_row_index("locus_id")
    return tmp.join(keys, on="_locus_key", how="left").drop("_locus_key")


def prepare_training_table(
    dft: pl.DataFrame,
    labels: Path,
    locus_window_kb: int,
    include_holdout: bool,
) -> pl.DataFrame:
    lab = pl.read_parquet(labels)
    lab_cols = [c for c in ["variant_id", "label", "chromosome", "position", "tissue"] if c in lab.columns]
    if "variant_id" not in lab_cols or "label" not in lab_cols:
        raise ValueError("labels parquet must contain variant_id and label")

    # Add chrom/position/tissue from labels only when DFT lacks them.
    extra_lab_cols = ["variant_id", "label"] + [
        c for c in lab_cols if c not in dft.columns and c not in {"variant_id", "label"}
    ]
    df = dft.join(lab.select(extra_lab_cols), on="variant_id", how="inner")
    if df.height == 0:
        raise ValueError("DFT features and labels joined to zero rows")

    if not include_holdout and "chromosome" in df.columns:
        df = df.filter(~pl.col("chromosome").cast(pl.String).is_in(list(HOLDOUT_CHROMS)))

    if assign_locus_id is not None and {"chromosome", "position"}.issubset(set(df.columns)):
        df = assign_locus_id(df, window_kb=locus_window_kb)
    else:
        df = fallback_assign_locus_id(df, window_kb=locus_window_kb)
    return df


def compute_oof_and_block_drops(
    df: pl.DataFrame,
    dft_cols: list[str],
    groups: dict[tuple[str, str], list[str]],
    n_splits: int,
    n_permutations: int,
    seed: int,
    n_jobs: int,
    min_delta_auprc: float,
) -> tuple[list[BlockResult], dict[str, Any]]:
    # Keep feature names through fit/predict.
    # scikit-learn stores feature_names_in_ when fitting from a DataFrame;
    # predicting with a raw numpy array then triggers:
    # "X does not have valid feature names...".
    # Use pandas DataFrame consistently for LightGBM fit and predict.
    X_df = df.select(dft_cols).to_pandas()
    X_df = X_df.astype("float64", copy=False)
    y = df["label"].to_numpy().astype(np.int64)
    locus = df["locus_id"].to_numpy().astype(np.int64)

    if np.unique(y).shape[0] != 2:
        raise ValueError("Need both label classes after filtering")
    if np.unique(locus).shape[0] < n_splits:
        raise ValueError(f"n_splits={n_splits} exceeds number of loci={np.unique(locus).shape[0]}")

    gkf = GroupKFold(n_splits=n_splits)
    base_oof = np.full(y.shape[0], np.nan, dtype=np.float64)
    perm_oof: dict[tuple[str, str], list[np.ndarray]] = {
        k: [np.full(y.shape[0], np.nan, dtype=np.float64) for _ in range(n_permutations)]
        for k in groups
    }

    params = {
        "n_estimators": 300,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "is_unbalance": True,
        "random_state": seed,
        "n_jobs": int(n_jobs),
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }

    for fold_id, (tr, va) in enumerate(gkf.split(X_df, y, locus)):
        clf = LGBMClassifier(**params)
        X_train = X_df.iloc[tr, :]
        X_valid = X_df.iloc[va, :]
        clf.fit(X_train, y[tr])
        proba = np.asarray(clf.predict_proba(X_valid), dtype=np.float64)
        classes = list(clf.classes_)
        pos_idx = classes.index(1) if 1 in classes else 0
        base_oof[va] = proba[:, pos_idx]

        for block, cols in groups.items():
            for b in range(n_permutations):
                # Python's built-in hash is process-randomized; use stable seed from block text.
                block_seed = sum(ord(ch) for ch in (block[0] + "::" + block[1])) % 100000
                rng = np.random.default_rng(seed + 100000 * fold_id + 1000 * b + block_seed)
                Xv = X_valid.copy()
                # Permute selected columns independently inside the validation fold,
                # preserving DataFrame column names for sklearn/LightGBM.
                for col in cols:
                    values = Xv[col].to_numpy(copy=True)
                    Xv[col] = values[rng.permutation(values.shape[0])]
                p = np.asarray(clf.predict_proba(Xv), dtype=np.float64)
                perm_oof[block][b][va] = p[:, pos_idx]

    baseline_auprc = float(average_precision_score(y, base_oof))
    try:
        baseline_auroc = float(roc_auc_score(y, base_oof))
    except ValueError:
        baseline_auroc = float("nan")

    results: list[BlockResult] = []
    for (mark, feat), preds in sorted(perm_oof.items()):
        perm_auprc = np.array([average_precision_score(y, p) for p in preds], dtype=np.float64)
        perm_auroc_vals = []
        for p in preds:
            try:
                perm_auroc_vals.append(float(roc_auc_score(y, p)))
            except ValueError:
                perm_auroc_vals.append(float("nan"))
        perm_auroc = np.array(perm_auroc_vals, dtype=np.float64)
        delta = baseline_auprc - perm_auprc
        ci_low, ci_high = np.nanpercentile(delta, [2.5, 97.5])
        finite_n = int(np.isfinite(delta).sum())
        p_drop_positive = float((1 + np.sum(delta <= 0.0)) / (1 + finite_n))
        delta_mean = float(np.nanmean(delta))

        if delta_mean >= min_delta_auprc and ci_low > 0:
            decision = "KEEP"
        elif delta_mean <= 0 or ci_high < min_delta_auprc:
            decision = "DROP_CANDIDATE"
        else:
            decision = "AMBIGUOUS"

        results.append(
            BlockResult(
                mark=mark,
                feature=feat,
                columns=groups[(mark, feat)],
                n_columns=len(groups[(mark, feat)]),
                baseline_auprc=baseline_auprc,
                permuted_auprc_mean=float(np.nanmean(perm_auprc)),
                delta_auprc_mean=delta_mean,
                delta_auprc_ci_low=float(ci_low),
                delta_auprc_ci_high=float(ci_high),
                p_drop_positive=p_drop_positive,
                baseline_auroc=baseline_auroc,
                permuted_auroc_mean=float(np.nanmean(perm_auroc)),
                delta_auroc_mean=float(baseline_auroc - np.nanmean(perm_auroc)),
                decision=decision,
                test_type="supervised_feature_block_permutation_importance",
            )
        )

    summary = {
        "n_rows": int(df.height),
        "n_positive": int(y.sum()),
        "prevalence": float(y.mean()),
        "n_loci": int(np.unique(locus).shape[0]),
        "n_dft_columns": len(dft_cols),
        "n_blocks": len(results),
        "baseline_auprc": baseline_auprc,
        "baseline_auroc": baseline_auroc,
        "n_splits": n_splits,
        "n_permutations": n_permutations,
        "min_delta_auprc": min_delta_auprc,
    }
    return results, summary


@app.command()
def run(
    dft_features: list[Path] = typer.Option(..., "--dft-features", help="One or more DFT feature parquet files."),
    labels: Path = typer.Option(..., "--labels", help="Parquet with variant_id + label."),
    out_tsv: Path = typer.Option(Path("results/dft_validation/dft_block_permutation.tsv"), "--out-tsv"),
    out_json: Path = typer.Option(Path("results/dft_validation/dft_block_permutation.json"), "--out-json"),
    n_permutations: int = typer.Option(200, "--n-permutations"),
    n_splits: int = typer.Option(5, "--n-splits"),
    n_jobs: int = typer.Option(8, "--n-jobs", help="Threads per LightGBM model."),
    seed: int = typer.Option(42, "--seed"),
    locus_window_kb: int = typer.Option(500, "--locus-window-kb"),
    min_delta_auprc: float = typer.Option(0.002, "--min-delta-auprc", help="Minimum AUPRC drop to call KEEP."),
    include_holdout: bool = typer.Option(False, "--include-holdout", help="Include chr8/chr22 in CV instead of excluding them."),
) -> None:
    """Run mark × DFT-feature supervised block permutation importance."""
    if n_permutations < 20:
        raise typer.BadParameter("Use at least --n-permutations 20; 200+ recommended")

    dft = load_dft_features(dft_features)
    df = prepare_training_table(
        dft=dft,
        labels=labels,
        locus_window_kb=locus_window_kb,
        include_holdout=include_holdout,
    )

    dft_cols: list[str] = []
    groups: dict[tuple[str, str], list[str]] = {}
    for c in df.columns:
        parsed = parse_dft_column(c)
        if parsed is None:
            continue
        dft_cols.append(c)
        groups.setdefault(parsed, []).append(c)

    if not dft_cols:
        raise ValueError(
            "No DFT columns detected after loading/pivoting. "
            f"Available columns sample={df.columns[:30]}"
        )

    results, summary = compute_oof_and_block_drops(
        df=df,
        dft_cols=dft_cols,
        groups=groups,
        n_splits=n_splits,
        n_permutations=n_permutations,
        seed=seed,
        n_jobs=n_jobs,
        min_delta_auprc=min_delta_auprc,
    )

    rows = [asdict(r) for r in results]
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_json.parent.mkdir(parents=True, exist_ok=True)

    # Polars/CSV cannot serialize nested list columns. Keep the JSON output
    # fully structured, but flatten list-valued fields for the TSV table.
    rows_tsv: list[dict[str, Any]] = []
    for row in rows:
        flat = dict(row)
        cols = flat.get("columns")
        if isinstance(cols, list):
            flat["columns"] = ",".join(str(c) for c in cols)
        rows_tsv.append(flat)

    pl.DataFrame(rows_tsv).write_csv(out_tsv, separator="\t")
    out_json.write_text(
        json.dumps({"summary": summary, "results": rows}, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(summary, indent=2))
    print(f"[OK] wrote {out_tsv}")
    print(f"[OK] wrote {out_json}")


if __name__ == "__main__":
    app()
