r"""Label-permutation significance test for the L5 feature set (reviewer-grade).

Why this script exists
----------------------
``train_full_pipeline.py`` reports a test AUPRC/AUROC for the L5 model.  A
scholarly reviewer's first question is *"is that number better than chance, given
your data structure?"*  This script answers it with the **permutation test of a
classification score** (Ojala & Garriga, JMLR 2010 — the procedure behind
``sklearn.model_selection.permutation_test_score``):

1. Compute the cross-validated score on the TRUE labels (the observed statistic).
2. Repeatedly permute the labels, recompute the cross-validated score → a null
   distribution of "what this feature set scores when it carries no real
   information."
3. Empirical p-value  ``p = (1 + #{null ≥ observed}) / (1 + n_permutations)``.

Biological validity — the two things that make this test *honest* for EpiSpectra
(both enforced here, matching ``.claude/rules/statistical-safeguards.md``):

* **GroupKFold over ``locus_id``** — variants in one fine-mapped locus share LD
  and regulatory context, so they are NOT independent.  Group-disjoint folds
  mean the observed score can never be inflated by memorising a locus, and the
  null is built under the same constraint.  A plain ``KFold`` here would make
  the test scientifically meaningless (and is forbidden by the project rules).
* **chr8 + chr22 held out** exactly as the trainer does, so the test describes
  the same data regime the reported model was fit on.

Estimator choice: a single fixed-hyperparameter LightGBM (NOT AutoGluon/FLAML).
The permutation test asks "can a strong learner extract signal from these
features beyond chance"; a fixed GBDT is the standard, computationally feasible
surrogate.  Re-running AutoML for every permutation would (a) be infeasible at
1000 permutations and (b) conflate AutoML search variance with the null.  Trees
are invariant to monotone per-feature scaling, so no standardizer is needed and
NaNs are routed natively (LightGBM ``use_missing=True``).

Scheme
------
``--scheme global`` (default): permute labels globally.  Combined with the
group-disjoint CV this is the canonical, citable test.
``--scheme within_locus``: permute labels only *within* each locus (preserves
per-locus class balance) — a more conservative null that isolates within-locus
feature signal.  Offered for completeness.

Run (lab server, fast):
    uv run python scripts/permutation_test_model.py \\
        --features epispectra_data/processed/features/all.parquet \\
        --labels   epispectra_data/processed/labels/ground_truth.parquet \\
        --n-permutations 1000 --n-threads 80
"""

from __future__ import annotations

import os

# Must be set before importing numpy / lightgbm so each worker stays single-
# threaded (outer parallelism is over permutations — avoid thread oversubscribe).
_THREAD_ENV = {
    "OPENBLAS_NUM_THREADS": "1",
    "GOTO_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "OMP_THREAD_LIMIT": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "POLARS_MAX_THREADS": "4",
}
for _k, _v in _THREAD_ENV.items():
    os.environ.setdefault(_k, _v)

import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt
import polars as pl
import typer
from tqdm import tqdm

from epispectra.cv.holdout import HOLDOUT_CHROMOSOMES, chromosome_holdout
from epispectra.cv.locus_grouping import assign_locus_id
from epispectra.stats.metrics import auprc, auroc
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import MANIFESTS_ROOT, RESULTS_ROOT
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("permutation_test")
app = typer.Typer(no_args_is_help=True)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

# ----- Worker globals (populated once per process via the pool initializer) ----
_WX: FloatArray | None = None
_WY: IntArray | None = None
_WGROUPS: IntArray | None = None
_WPARAMS: dict[str, Any] | None = None
_WN_SPLITS: int = 5
_WBASE_SEED: int = SEED
_WSCHEME: str = "global"


def _permute_labels(y: IntArray, groups: IntArray, rng: np.random.Generator, scheme: str) -> IntArray:
    """Return a permuted copy of ``y`` under the requested null scheme."""
    if scheme == "global":
        return rng.permutation(y)
    if scheme == "within_locus":
        out = y.copy()
        for g in np.unique(groups):
            idx = np.flatnonzero(groups == g)
            out[idx] = rng.permutation(y[idx])
        return out
    raise ValueError(f"unknown scheme {scheme!r}")


def _cv_pooled_scores(
    X: FloatArray,
    y: IntArray,
    groups: IntArray,
    params: dict[str, Any],
    n_splits: int,
) -> tuple[float, float]:
    """Out-of-fold AUPRC + AUROC under GroupKFold(``locus_id``).

    Each sample gets exactly one held-out prediction; metrics are computed once
    over the pooled OOF vector (stable for class imbalance).
    """
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import GroupKFold

    oof = np.full(y.shape[0], np.nan, dtype=np.float64)
    gkf = GroupKFold(n_splits=n_splits)
    for tr, va in gkf.split(X, y, groups):
        clf = LGBMClassifier(**params)
        clf.fit(X[tr], y[tr])
        proba = np.asarray(clf.predict_proba(X[va]), dtype=np.float64)
        classes = list(clf.classes_)
        if 1 in classes:
            oof[va] = proba[:, classes.index(1)]
        else:
            # Degenerate training fold (single class after permutation): the
            # positive class was never seen → 0 probability of positive.
            oof[va] = 0.0
    return auprc(y, oof), auroc(y, oof)


def _init_worker(
    X: FloatArray,
    y: IntArray,
    groups: IntArray,
    params: dict[str, Any],
    n_splits: int,
    base_seed: int,
    scheme: str,
) -> None:
    global _WX, _WY, _WGROUPS, _WPARAMS, _WN_SPLITS, _WBASE_SEED, _WSCHEME
    _WX, _WY, _WGROUPS = X, y, groups
    _WPARAMS, _WN_SPLITS, _WBASE_SEED, _WSCHEME = params, n_splits, base_seed, scheme


def _perm_worker(perm_index: int) -> tuple[float, float]:
    """One permutation: shuffle labels, return (AUPRC, AUROC) under GroupKFold."""
    assert _WX is not None and _WY is not None and _WGROUPS is not None and _WPARAMS is not None
    rng = np.random.default_rng(_WBASE_SEED + 1 + perm_index)
    y_perm = _permute_labels(_WY, _WGROUPS, rng, _WSCHEME)
    return _cv_pooled_scores(_WX, y_perm, _WGROUPS, _WPARAMS, _WN_SPLITS)


def _select_feature_columns(train_df: pl.DataFrame, feature_cols: tuple[str, ...]) -> list[str]:
    """Mirror train_full_pipeline: drop non-numeric + zero/NaN-variance columns."""
    good: list[str] = []
    for col in feature_cols:
        arr = train_df[col].to_numpy()
        if not np.issubdtype(arr.dtype, np.number):
            continue
        sd = float(np.nanstd(arr))
        if sd == 0.0 or not np.isfinite(sd):
            continue
        good.append(col)
    return good


def _empirical_p(observed: float, null: FloatArray) -> float:
    """One-sided permutation p-value: P(null ≥ observed), +1 smoothing."""
    finite = null[np.isfinite(null)]
    n = finite.shape[0]
    if n == 0 or not np.isfinite(observed):
        return float("nan")
    return float((1 + int(np.sum(finite >= observed))) / (1 + n))


@app.command()
def run(
    features: Path = typer.Option(
        Path("epispectra_data/processed/features/all.parquet"), "--features"
    ),
    labels: Path = typer.Option(
        Path("epispectra_data/processed/labels/ground_truth.parquet"),
        "--labels",
        help="Parquet with columns variant_id + label (0/1).",
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        help="Output JSON. Default results/permutation_test/perm_<UTC>.json.",
    ),
    n_permutations: int = typer.Option(1000, "--n-permutations", help="Null draws (≥200 for a stable p)."),
    n_threads: int = typer.Option(
        8,
        "--n-threads",
        help="Parallel worker processes over permutations. Each runs a single-"
        "threaded 5-fold CV. Set to ~80 on the lab server, 1 to disable pooling.",
    ),
    n_splits: int = typer.Option(5, "--n-splits", help="GroupKFold folds over locus_id."),
    scheme: str = typer.Option(
        "global",
        "--scheme",
        help="Label-permutation null: 'global' (default, canonical) or 'within_locus' (conservative).",
    ),
    locus_window_kb: int = typer.Option(500, "--locus-window-kb"),
    n_estimators: int = typer.Option(300, "--n-estimators", help="Fixed LightGBM trees for the surrogate."),
    learning_rate: float = typer.Option(0.05, "--learning-rate"),
    num_leaves: int = typer.Option(31, "--num-leaves"),
    seed: int = typer.Option(SEED, "--seed"),
) -> None:
    """Run the label-permutation significance test and write a JSON verdict."""
    if scheme not in ("global", "within_locus"):
        raise typer.BadParameter("--scheme must be 'global' or 'within_locus'")
    set_global_seed(seed)
    t_start = time.perf_counter()

    if out is None:
        out = RESULTS_ROOT / "permutation_test" / (
            datetime.now(tz=UTC).strftime("perm_%Y%m%dT%H%M%SZ.json")
        )
    out.parent.mkdir(parents=True, exist_ok=True)

    # 0. Load + join, then mirror the trainer's leakage controls.
    feat = pl.read_parquet(features)
    lab = pl.read_parquet(labels).select(["variant_id", "label"])
    df = feat.join(lab, on="variant_id", how="inner")
    if "chromosome" not in df.columns or "position" not in df.columns:
        raise typer.BadParameter("features parquet must contain `chromosome` and `position` columns")
    _LOG.info("Joined features+labels: %d rows", df.height)

    df = assign_locus_id(df, window_kb=locus_window_kb)
    # chr8 + chr22 held out exactly as train_full_pipeline does — the test
    # describes the same data the reported model is trained on.
    train_df, _holdout_df = chromosome_holdout(df)
    _LOG.info("After chr8/chr22 holdout: %d train rows", train_df.height)

    non_feature_cols = {"variant_id", "tissue", "label", "chromosome", "position", "locus_id"}
    candidate_cols = tuple(c for c in train_df.columns if c not in non_feature_cols)
    feature_cols = _select_feature_columns(train_df, candidate_cols)
    if not feature_cols:
        raise typer.BadParameter("no usable numeric feature columns after filtering")

    X = train_df.select(feature_cols).to_numpy().astype(np.float64)  # NaNs preserved
    y = train_df["label"].to_numpy().astype(np.int64)
    groups = train_df["locus_id"].to_numpy().astype(np.int64)

    n_pos = int(y.sum())
    n_loci = int(np.unique(groups).shape[0])
    if len(np.unique(y)) < 2:
        raise typer.BadParameter("labels must contain both classes (0 and 1)")
    if n_loci < n_splits:
        raise typer.BadParameter(f"n_splits={n_splits} > n_loci={n_loci}; lower --n-splits")
    _LOG.info(
        "n=%d, positives=%d (prevalence=%.4f), loci=%d, features=%d, scheme=%s",
        y.shape[0], n_pos, n_pos / y.shape[0], n_loci, len(feature_cols), scheme,
    )

    params: dict[str, Any] = {
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "min_child_samples": 20,
        "is_unbalance": True,
        "random_state": seed,
        "n_jobs": 1,
        "verbosity": -1,
        "deterministic": True,
        "force_col_wise": True,
    }

    # 1. Observed cross-validated scores on the true labels.
    obs_auprc, obs_auroc = _cv_pooled_scores(X, y, groups, params, n_splits)
    _LOG.info("Observed: AUPRC=%.4f  AUROC=%.4f", obs_auprc, obs_auroc)

    # 2. Null distribution over permutations (parallel, with progress).
    null_auprc = np.full(n_permutations, np.nan, dtype=np.float64)
    null_auroc = np.full(n_permutations, np.nan, dtype=np.float64)

    if n_threads <= 1:
        _init_worker(X, y, groups, params, n_splits, seed, scheme)
        for i in tqdm(range(n_permutations), desc="permutations", unit="perm"):
            a, r = _perm_worker(i)
            null_auprc[i], null_auroc[i] = a, r
    else:
        with ProcessPoolExecutor(
            max_workers=n_threads,
            initializer=_init_worker,
            initargs=(X, y, groups, params, n_splits, seed, scheme),
        ) as ex:
            futures = {ex.submit(_perm_worker, i): i for i in range(n_permutations)}
            for fut in tqdm(
                as_completed(futures),
                total=n_permutations,
                desc="permutations",
                unit="perm",
                smoothing=0.1,
            ):
                i = futures[fut]
                a, r = fut.result()
                null_auprc[i], null_auroc[i] = a, r

    p_auprc = _empirical_p(obs_auprc, null_auprc)
    p_auroc = _empirical_p(obs_auroc, null_auroc)
    elapsed = time.perf_counter() - t_start

    result: dict[str, Any] = {
        "test": "label_permutation_significance",
        "reference": "Ojala & Garriga 2010 (JMLR); sklearn.permutation_test_score",
        "timestamp": datetime.now(tz=UTC).isoformat(),
        "features_path": str(features),
        "labels_path": str(labels),
        "holdout_chroms": list(HOLDOUT_CHROMOSOMES),
        "cv": f"GroupKFold(locus_id, n_splits={n_splits})",
        "scheme": scheme,
        "n_permutations": n_permutations,
        "n_threads": n_threads,
        "seed": seed,
        "n_samples": int(y.shape[0]),
        "n_positives": n_pos,
        "prevalence": n_pos / y.shape[0],
        "n_loci": n_loci,
        "n_features": len(feature_cols),
        "surrogate_estimator": "LightGBM (fixed HP)",
        "estimator_params": {k: params[k] for k in ("n_estimators", "learning_rate", "num_leaves")},
        "observed_auprc": obs_auprc,
        "observed_auroc": obs_auroc,
        "null_auprc_mean": float(np.nanmean(null_auprc)),
        "null_auprc_std": float(np.nanstd(null_auprc)),
        "null_auroc_mean": float(np.nanmean(null_auroc)),
        "null_auroc_std": float(np.nanstd(null_auroc)),
        "p_value_auprc": p_auprc,
        "p_value_auroc": p_auroc,
        "elapsed_s": round(elapsed, 1),
    }
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    _LOG.info(
        "AUPRC p=%.4g (obs %.4f vs null %.4f±%.4f) | AUROC p=%.4g | %.1fs → %s",
        p_auprc, obs_auprc, result["null_auprc_mean"], result["null_auprc_std"],
        p_auroc, elapsed, out,
    )

    append_run_log(
        {
            "phase": "M3",
            "step": "permutation_test_model",
            "scheme": scheme,
            "cv": result["cv"],
            "n_permutations": n_permutations,
            "observed_auprc": obs_auprc,
            "observed_auroc": obs_auroc,
            "p_value_auprc": p_auprc,
            "p_value_auroc": p_auroc,
            "n_samples": int(y.shape[0]),
            "n_features": len(feature_cols),
            "seed": seed,
            "out": str(out),
        },
        path=MANIFESTS_ROOT / "run_log.md",
    )


if __name__ == "__main__":
    app()
