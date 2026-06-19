#!/usr/bin/env python3
r"""Lens-level leave-one-out ablation for EpiSpectra (Phase 0 diagnostic).

Answers the only question that matters right now: *which lens actually carries
predictive signal for the MPRA label?* This is the `06 §2` A2-A4 contract,
implemented at the **lens level** (not per-feature), evaluated on the chr8/chr22
holdout, with bootstrap 95% CI on ΔAUPRC.

It deliberately mirrors `validate_dft_permutation_by_mark.py`:
    * GroupKFold(locus_id) — no LD leakage (`04 §3.1`)
    * chr8/chr22 are the holdout test (`04 §3.2`), NOT in CV
    * LightGBM with is_unbalance=True (matches the existing harness)
    * primary metric AUPRC, secondary AUROC (`04 §4`)

It does NOT physically downsample. Pass the assembled feature parquet(s) you
already have. The script prints the detected lens->columns mapping FIRST so you
can fix the prefix map if your column names differ, then runs the ablation.

Example
-------
uv run python scripts/features/lens_ablation.py \
  --features epispectra_data/processed/features/mpra_gm12878_agw_enabled/all.features.parquet \
  --labels   epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos/ground_truth.variant_level_anypos.all_chr1_22.parquet \
  --out-tsv  results/ablation/lens_ablation.tsv \
  --n-boot 1000 --seed 42
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import typer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

try:
    from lightgbm import LGBMClassifier
except ImportError as exc:  # pragma: no cover
    raise ImportError("Requires lightgbm (use the EpiSpectra env).") from exc

app = typer.Typer(no_args_is_help=True)

HOLDOUT_CHROMS = {"chr8", "chr22", "8", "22"}
ID_LIKE = {
    "variant_id", "chromosome", "position", "tissue", "label",
    "locus_id", "modality", "mark", "track", "track_mark", "pad_strategy",
}

# --- Lens -> column-prefix map. EDIT if your assembled schema differs. --------
# Verified against the uploaded modules: L4 graph features are named
# dirichlet_energy / smoothed_2hop / smoothed_3hop / local_clustering_coef
# (see graph/features.py); DFT columns are dft__{mark}__*; AG Tier S are ag__*
# (see 04 §P5); AGW are agw__*; GPW are gpw__* (absent for MPRA).
LENS_PATTERNS: dict[str, list[str]] = {
    "AG_scores": [r"^ag__"],
    "AGW": [r"^agw__"],
    "GPW": [r"^gpw__"],
    "DFT": [r"^dft__", r"^dft_"],
    "HiC_graph": [
        r"^dirichlet_energy$", r"^smoothed_\d+hop$",
        r"^local_clustering_coef$", r"^heat__", r"^graph__", r"^hic__",
    ],
}


@dataclass(frozen=True)
class AblationRow:
    config: str
    n_features: int
    auprc: float
    auprc_ci_low: float
    auprc_ci_high: float
    auroc: float
    delta_auprc_vs_A0: float
    delta_ci_low: float
    delta_ci_high: float
    decision: str


def _fallback_locus_id(df: pl.DataFrame, window_kb: int = 500) -> pl.DataFrame:
    """Transitive-closure locus assignment by ±window on (chrom, position)."""
    w = window_kb * 1000
    d = df.with_row_index("._r").sort(["chromosome", "position"])
    chrom = d["chromosome"].to_list()
    pos = d["position"].to_list()
    locus = np.empty(len(pos), dtype=np.int64)
    cur = -1
    last_chrom, last_pos = None, None
    for i, (c, p) in enumerate(zip(chrom, pos, strict=True)):
        if c != last_chrom or p - last_pos > w:
            cur += 1
        locus[i] = cur
        last_chrom, last_pos = c, p
    return (
        d.with_columns(pl.Series("locus_id", locus))
        .sort("._r")
        .drop("._r")
    )


def _feature_columns(df: pl.DataFrame) -> list[str]:
    out = []
    for c, dt in zip(df.columns, df.dtypes, strict=True):
        if c in ID_LIKE:
            continue
        if dt.is_numeric():
            out.append(c)
    return out


def _lens_of(col: str) -> str:
    for lens, pats in LENS_PATTERNS.items():
        if any(re.search(p, col) for p in pats):
            return lens
    return "OTHER"


def _oof_scores(
    X: np.ndarray, y: np.ndarray, locus: np.ndarray, n_splits: int, seed: int, n_jobs: int
) -> np.ndarray:
    oof = np.full(y.shape[0], np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    params = dict(
        n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
        is_unbalance=True, random_state=seed, n_jobs=n_jobs, verbosity=-1,
        deterministic=True, force_col_wise=True,
    )
    for tr, va in gkf.split(X, y, locus):
        clf = LGBMClassifier(**params)
        clf.fit(X[tr], y[tr])
        cls = list(clf.classes_)
        pos = cls.index(1) if 1 in cls else 1
        oof[va] = clf.predict_proba(X[va])[:, pos]
    return oof


def _boot_ap(y: np.ndarray, s: np.ndarray, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = y.shape[0]
    vals = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            vals[b] = np.nan
            continue
        vals[b] = average_precision_score(yb, s[idx])
    return vals


@app.command()
def run(
    features: list[Path] = typer.Option(..., "--features", help="Assembled feature parquet(s)."),
    labels: Path = typer.Option(..., "--labels", help="Parquet with variant_id + label."),
    out_tsv: Path = typer.Option(Path("results/ablation/lens_ablation.tsv"), "--out-tsv"),
    n_splits: int = typer.Option(5, "--n-splits"),
    n_boot: int = typer.Option(1000, "--n-boot"),
    seed: int = typer.Option(42, "--seed"),
    n_jobs: int = typer.Option(16, "--n-jobs"),
    min_delta: float = typer.Option(0.01, "--min-delta", help="ΔAUPRC threshold for KEEP (06 §2.1)."),
    eval_on: str = typer.Option("holdout", "--eval-on", help="'holdout' = chr8/22 test; 'cv' = trainval OOF."),
) -> None:
    feat = pl.concat([pl.read_parquet(p) for p in features], how="vertical_relaxed")
    lab = pl.read_parquet(labels).select(
        [c for c in ("variant_id", "label") if c in pl.read_parquet(labels).columns]
    )
    df = feat.join(lab, on="variant_id", how="inner")
    if "label" not in df.columns:
        raise ValueError("No 'label' column after join.")
    if "chromosome" not in df.columns:
        raise ValueError("Need 'chromosome' to split holdout / assign locus.")

    df = _fallback_locus_id(df)
    is_holdout = df["chromosome"].cast(pl.String).is_in(list(HOLDOUT_CHROMS))

    feat_cols = _feature_columns(df)
    by_lens: dict[str, list[str]] = {}
    for c in feat_cols:
        by_lens.setdefault(_lens_of(c), []).append(c)

    typer.echo("=== Detected lens -> #columns (verify before trusting results) ===")
    for lens, cols in sorted(by_lens.items()):
        typer.echo(f"  {lens:12s} : {len(cols):4d}  e.g. {cols[:3]}")
    typer.echo(f"  prevalence(all)={float(df['label'].mean()):.4f}  "
               f"n_trainval={int((~is_holdout).sum())}  n_holdout={int(is_holdout.sum())}")

    tr_mask = (~is_holdout).to_numpy()
    te_mask = is_holdout.to_numpy()
    y_all = df["label"].to_numpy().astype(np.int64)
    locus_all = df["locus_id"].to_numpy().astype(np.int64)

    # Configs: A0 (all lenses present) then leave-one-lens-out.
    present = [l for l in LENS_PATTERNS if l in by_lens and by_lens[l]]
    configs: dict[str, list[str]] = {"A0_full": list(feat_cols)}
    for lens in present:
        drop = set(by_lens[lens])
        configs[f"minus_{lens}"] = [c for c in feat_cols if c not in drop]
    # also a scores-only reference (06 §6)
    if by_lens.get("AG_scores"):
        configs["AGscores_only"] = list(by_lens["AG_scores"])
        
    keep_lenses = {"AG_scores", "AGW", "HiC_graph"}
    configs["trimmed_EpiSpectra"] = [
        c for c in feat_cols
        if _lens_of(c) in keep_lenses
    ]
    # Per-mark DFT block ablation.
    # Purpose: test whether each DFT mark contributes only when evaluated
    # together with the rest of the full feature set.
    # Expected DFT naming examples:
    #   dft__atac__F1_abs
    #   dft_atac__F1_abs
    #   dft__h3k27ac__energy_band_low
    dft_marks: dict[str, list[str]] = {}
    for c in feat_cols:
        if _lens_of(c) != "DFT":
            continue
    
        parts = c.split("__")
        if len(parts) >= 3 and parts[0] == "dft":
            mark = parts[1]
        elif c.startswith("dft_") and "__" in c:
            mark = c.split("__", 1)[0].removeprefix("dft_")
        else:
            mark = "unknown"

        dft_marks.setdefault(mark, []).append(c)

    all_dft_cols = set(by_lens.get("DFT", []))
    non_dft_cols = [c for c in feat_cols if c not in all_dft_cols]

    for mark, mcols in sorted(dft_marks.items()):
        mark_cols = set(mcols)

        # Remove only this mark's DFT columns from the full feature set.
        configs[f"minus_DFT_{mark}"] = [
            c for c in feat_cols
            if c not in mark_cols
        ]

        # Full context with only this mark's DFT restored; all other DFT marks removed.
        configs[f"DFT_{mark}_only_in_full"] = non_dft_cols + list(mcols)
    
    def eval_config(cols: list[str]) -> tuple[float, np.ndarray, float]:
        X = df.select(cols).to_pandas().astype("float64").to_numpy()
        if eval_on == "cv":
            s = _oof_scores(X[tr_mask], y_all[tr_mask], locus_all[tr_mask], n_splits, seed, n_jobs)
            y = y_all[tr_mask]
        else:  # train on trainval, score the holdout
            clf = LGBMClassifier(
                n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                is_unbalance=True, random_state=seed, n_jobs=n_jobs, verbosity=-1,
                deterministic=True, force_col_wise=True,
            )
            clf.fit(X[tr_mask], y_all[tr_mask])
            cls = list(clf.classes_)
            pos = cls.index(1) if 1 in cls else 1
            s = clf.predict_proba(X[te_mask])[:, pos]
            y = y_all[te_mask]
        ap = float(average_precision_score(y, s))
        try:
            auroc = float(roc_auc_score(y, s))
        except ValueError:
            auroc = float("nan")
        return ap, s, auroc

    # A0 first (needed for deltas + paired bootstrap).
    a0_ap, a0_s, a0_auroc = eval_config(configs["A0_full"])
    y_eval = y_all[tr_mask] if eval_on == "cv" else y_all[te_mask]
    a0_boot = _boot_ap(y_eval, a0_s, n_boot, seed)

    rows: list[AblationRow] = []
    for name, cols in configs.items():
        ap, s, auroc = eval_config(cols)
        boot = _boot_ap(y_eval, s, n_boot, seed)
        ci_lo, ci_hi = np.nanpercentile(boot, [2.5, 97.5])
        if name == "A0_full":
            d, d_lo, d_hi, decision = 0.0, 0.0, 0.0, "reference"
        else:
            dboot = a0_boot - boot  # paired: how much AUPRC A0 gains over this config
            d = float(np.nanmean(dboot))
            d_lo, d_hi = np.nanpercentile(dboot, [2.5, 97.5])
            if name.startswith("minus_"):
                # lens is NECESSARY if removing it drops AUPRC by >= min_delta (CI>0)
                decision = "KEEP_LENS" if (d >= min_delta and d_lo > 0) else (
                    "DROP_CANDIDATE" if d_hi < min_delta else "AMBIGUOUS")
            else:
                decision = "ref"
        rows.append(AblationRow(
            config=name, n_features=len(cols), auprc=ap,
            auprc_ci_low=float(ci_lo), auprc_ci_high=float(ci_hi), auroc=auroc,
            delta_auprc_vs_A0=d, delta_ci_low=float(d_lo), delta_ci_high=float(d_hi),
            decision=decision,
        ))

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame([asdict(r) for r in rows]).write_csv(out_tsv, separator="\t")

    typer.echo(f"\n=== Lens ablation ({eval_on}); prevalence baseline AUPRC = "
               f"{float(y_eval.mean()):.4f} ===")
    for r in rows:
        typer.echo(
            f"  {r.config:16s} p={r.n_features:4d}  "
            f"AUPRC={r.auprc:.4f}[{r.auprc_ci_low:.3f},{r.auprc_ci_high:.3f}]  "
            f"AUROC={r.auroc:.4f}  ΔvsA0={r.delta_auprc_vs_A0:+.4f}"
            f"[{r.delta_ci_low:+.3f},{r.delta_ci_high:+.3f}]  {r.decision}"
        )
    typer.echo(f"\n[OK] wrote {out_tsv}")
    typer.echo("NOTE: Bonferroni-correct the per-lens CIs across the "
               f"{sum(r.config.startswith('minus_') for r in rows)} leave-one-out contrasts (06 §2.2).")


if __name__ == "__main__":
    app()
