"""Biologist-facing facade.

One object, four verbs. Construction is cheap (no I/O); the first inference
call lazy-loads the M3 artifacts (LightGBM booster + standardizer + Mondrian
calibrator) and the M2 feature parquet.

M5 brings the methods online by wiring them to the artifacts produced by
M3's `scripts/train_full_pipeline.py`. If artifacts are missing, methods
raise a clear `FileNotFoundError` naming the script that produces them.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

from epispectra.util.paths import (
    ARTIFACTS_ROOT,
    DATA_ROOT,
    DUCKDB_PATH,
    MANIFESTS_ROOT,
    PROCESSED_ROOT,
)
from epispectra.util.validate_layout import validate_raw_layout

if TYPE_CHECKING:
    from epispectra.conformal.mondrian import MondrianConformalClassifier
    from epispectra.features.standardize import PerModalityStandardizer
    from epispectra.shell.schemas import (
        CacheStatus,
        CredibleSetResult,
        PredictionSet,
    )


# Canonical artifact filenames (must match scripts/train_full_pipeline.py).
ARTIFACT_LIGHTGBM: str = "lightgbm_final.txt"
ARTIFACT_STANDARDIZER: str = "standardizer.json"
ARTIFACT_MONDRIAN: str = "mondrian_calibrator.json"
DEFAULT_FEATURES_PARQUET: Path = PROCESSED_ROOT / "features" / "all.parquet"


@dataclass(frozen=True)
class _LoadedArtifacts:
    """Lazy-loaded M3 outputs + feature lookup table."""

    booster: Any                                          # lightgbm.Booster
    standardizer: PerModalityStandardizer
    mondrian: MondrianConformalClassifier
    features_df: pl.DataFrame
    feature_columns: tuple[str, ...]


class ArtifactsNotFoundError(FileNotFoundError):
    """Raised when one or more required M3 artifacts are missing.

    The error message names exactly which file is missing and which script
    produces it, so the biologist user knows what to do.
    """


class EpiSpectra:
    """Top-level entry point for the EpiSpectra pipeline.

    Lazy-loads M3 artifacts on first inference call. Repeated calls reuse the
    same loaded state.
    """

    __slots__ = (
        "_artifacts",
        "alphagenome_api_key",
        "artifacts_dir",
        "data_root",
        "features_parquet",
        "model_version",
    )

    def __init__(
        self,
        data_root: Path | str = DATA_ROOT,
        alphagenome_api_key: str | None = None,
        model_version: str = "alphagenome-1.0.2",
        artifacts_dir: Path | str = ARTIFACTS_ROOT,
        features_parquet: Path | str = DEFAULT_FEATURES_PARQUET,
    ) -> None:
        self.data_root: Path = Path(data_root)
        self.alphagenome_api_key: str | None = (
            alphagenome_api_key
            if alphagenome_api_key is not None
            else os.environ.get("ALPHAGENOME_API_KEY")
        )
        self.model_version: str = model_version
        self.artifacts_dir: Path = Path(artifacts_dir)
        self.features_parquet: Path = Path(features_parquet)
        self._artifacts: _LoadedArtifacts | None = None

    # ----- validate_data (working since M0, populated REQUIRED_FILES in M1) -----

    def validate_data(self) -> dict[str, list[str]]:
        """Check raw data layout against the M1 manifest."""
        return validate_raw_layout(data_root=self.data_root)

    # ----- cache_status (M5 — now implemented) -----

    def cache_status(self) -> CacheStatus:
        """Inspect filesystem for AG Zarr cache, DuckDB, and trained artifacts."""
        from epispectra.shell.schemas import CacheStatus  # noqa: PLC0415

        zarr_root = self.data_root / "interim" / "zarr" / "alphagenome_cache"
        n_variants = 0
        n_tissues_set: set[str] = set()
        modalities_per_tissue: dict[str, int] = {}
        if zarr_root.exists():
            for mv_dir in zarr_root.iterdir():
                if not mv_dir.is_dir():
                    continue
                for variant_dir in mv_dir.iterdir():
                    if not variant_dir.is_dir():
                        continue
                    n_variants += 1
                    for tissue_dir in variant_dir.iterdir():
                        if not tissue_dir.is_dir():
                            continue
                        tissue = tissue_dir.name
                        n_tissues_set.add(tissue)
                        modalities = sum(
                            1 for p in tissue_dir.iterdir() if p.suffix == ".zarr"
                        )
                        modalities_per_tissue[tissue] = max(
                            modalities_per_tissue.get(tissue, 0), modalities,
                        )

        artifacts_present = {
            ARTIFACT_LIGHTGBM: (self.artifacts_dir / ARTIFACT_LIGHTGBM).exists(),
            ARTIFACT_STANDARDIZER: (self.artifacts_dir / ARTIFACT_STANDARDIZER).exists(),
            ARTIFACT_MONDRIAN: (self.artifacts_dir / ARTIFACT_MONDRIAN).exists(),
            "features_parquet": self.features_parquet.exists(),
        }

        return CacheStatus(
            n_variants_cached=n_variants,
            n_tissues_cached=len(n_tissues_set),
            n_modalities_per_tissue=modalities_per_tissue,
            zarr_root=str(zarr_root),
            duckdb_path=str(DUCKDB_PATH),
            checksums_path=str(MANIFESTS_ROOT / "checksums.sha256"),
            data_root_exists=self.data_root.exists(),
            artifacts_present=artifacts_present,
        )

    # ----- score (M5 — now implemented; was M3 stub) -----

    def score(
        self,
        variant_id: str,
        tissue: str,
        disease: str | None = None,
    ) -> PredictionSet:
        """Score one variant through the full L1 → L6 pipeline.

        Reads pre-computed features from `features_parquet`. If the variant is
        not in the parquet (cache miss), raises with the script name needed
        to compute features.
        """
        return self.score_batch([variant_id], tissue=tissue, disease=disease)[0]

    def score_batch(
        self,
        variants: list[str],
        tissue: str,
        disease: str | None = None,
    ) -> list[PredictionSet]:
        """Score many variants. Vectorized through a single LightGBM/Mondrian pass."""
        from epispectra.shell.schemas import PredictionSet  # noqa: PLC0415

        if not variants:
            return []

        art = self._load_artifacts()

        # Filter the parquet to (variant_id ∈ variants) and (tissue == tissue).
        # Variants requested but not in the parquet → cache miss.
        sub = art.features_df.filter(
            pl.col("variant_id").is_in(variants) & (pl.col("tissue") == tissue)
        )
        if sub.height == 0:
            raise FileNotFoundError(
                f"No pre-computed features for tissue={tissue!r} in {self.features_parquet}. "
                "Run `scripts/compute_features_for_all_variants.py --tissue ... --features ...` "
                "to populate the parquet, then retry."
            )

        # Order the rows by the request order; drop missing variants from the result
        # (we report on what we have rather than padding with errors).
        sub_by_id: dict[str, pl.DataFrame] = {
            row["variant_id"]: sub.filter(pl.col("variant_id") == row["variant_id"]).head(1)
            for row in sub.iter_rows(named=True)
        }
        ordered_rows = [sub_by_id[vid] for vid in variants if vid in sub_by_id]
        if not ordered_rows:
            raise FileNotFoundError(
                f"None of the requested variants are present for tissue={tissue!r}."
            )
        rows_df = pl.concat(ordered_rows, how="diagonal_relaxed")

        # Standardize → predict → Mondrian
        X = art.standardizer.transform(rows_df.select(art.feature_columns)).to_numpy()
        probs_pos = _booster_predict_proba_positive(art.booster, X)
        probs = np.column_stack([1.0 - probs_pos, probs_pos])  # binary 2-column
        tissues_arr = rows_df["tissue"].to_numpy()
        pred_sets = art.mondrian.predict_set(probs, tissues_arr)

        out: list[PredictionSet] = []
        for i, vid in enumerate(rows_df["variant_id"].to_list()):
            q_g = art.mondrian.quantiles_.get(str(tissues_arr[i]))
            labels_in_set = sorted(pred_sets[i])
            out.append(PredictionSet(
                variant_id=vid,
                tissue=str(tissues_arr[i]),
                disease=disease,
                prediction_probability_pathogenic=float(probs_pos[i]),
                labels_in_set=labels_in_set,
                set_contains_pathogenic=(1 in pred_sets[i]),
                alpha_mapie=float(art.mondrian.alpha),
                per_group_quantile=float(q_g) if q_g is not None else None,
                model_version=self.model_version,
                run_log_timestamp=datetime.now(tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            ))
        return out

    # ----- find_credible_set (still M2-deferred; partial fSuSiE) -----

    def find_credible_set(self, locus: str, tissue: str) -> CredibleSetResult:
        """Return the fSuSiE credible set for a locus.

        M2 ships the bridge but full Denault wavelet projection is partial
        (caveat M2.1). Calling this from M5 requires R + susieR installed and
        a pre-extracted (z, R) pair for the locus — not part of the default
        M5 pipeline. Raises with a clear message pointing to the bridge.
        """
        raise NotImplementedError(
            "find_credible_set requires the fSuSiE R bridge (M2). "
            "Use `epispectra.fsusie.bridge.FSusieBridge.fit()` directly with "
            "the locus's z-scores and LD matrix. See `docs/known_caveats.md "
            "§M2.1` for the wavelet-projection caveat."
        )

    # ----- artifact loading -----

    def _load_artifacts(self) -> _LoadedArtifacts:
        if self._artifacts is not None:
            return self._artifacts

        missing: list[str] = []
        lgbm_path = self.artifacts_dir / ARTIFACT_LIGHTGBM
        std_path = self.artifacts_dir / ARTIFACT_STANDARDIZER
        mondrian_path = self.artifacts_dir / ARTIFACT_MONDRIAN
        feat_path = self.features_parquet
        for label, p in (
            (ARTIFACT_LIGHTGBM, lgbm_path),
            (ARTIFACT_STANDARDIZER, std_path),
            (ARTIFACT_MONDRIAN, mondrian_path),
            ("features_parquet", feat_path),
        ):
            if not p.exists():
                missing.append(f"{label} (expected at {p})")

        if missing:
            raise ArtifactsNotFoundError(
                "M3 artifacts not found:\n  - "
                + "\n  - ".join(missing)
                + "\n\nRun `scripts/train_full_pipeline.py` to produce the LightGBM / "
                "standardizer / Mondrian artifacts, and "
                "`scripts/compute_features_for_all_variants.py` to produce the feature parquet."
            )

        import lightgbm as lgb  # noqa: PLC0415

        from epispectra.conformal.mondrian import MondrianConformalClassifier  # noqa: PLC0415
        from epispectra.features.standardize import PerModalityStandardizer  # noqa: PLC0415

        booster = lgb.Booster(model_file=str(lgbm_path))
        standardizer = PerModalityStandardizer.load(std_path)
        mondrian = MondrianConformalClassifier.load(mondrian_path)
        features_df = pl.read_parquet(feat_path)

        # Resolve the feature columns the standardizer was fit on.
        # The standardizer's `means.keys()` is the AG columns; we want all
        # non-meta columns present in features_df.
        meta_cols = {"variant_id", "tissue", "label",
                     "chromosome", "position", "locus_id"}
        feature_columns = tuple(c for c in features_df.columns if c not in meta_cols)
        if not feature_columns:
            raise ArtifactsNotFoundError(
                f"features_parquet {feat_path} has no feature columns after "
                f"excluding {meta_cols}"
            )

        self._artifacts = _LoadedArtifacts(
            booster=booster,
            standardizer=standardizer,
            mondrian=mondrian,
            features_df=features_df,
            feature_columns=feature_columns,
        )
        return self._artifacts


def _booster_predict_proba_positive(booster: Any, X: np.ndarray) -> np.ndarray:
    """LightGBM Booster.predict returns P(class=1) for binary by default.

    We make this explicit so the rest of the pipeline doesn't have to reason
    about LightGBM's return-shape conventions. Returns shape `(n,)` float64.
    """
    raw = np.asarray(booster.predict(X), dtype=np.float64)
    if raw.ndim == 2:
        # Multiclass output; take positive class column.
        if raw.shape[1] != 2:
            raise ValueError(
                f"LightGBM returned shape {raw.shape}; binary classification expected."
            )
        return raw[:, 1]
    return raw


def _serialize_load_audit(artifacts: _LoadedArtifacts) -> dict[str, object]:
    """Diagnostics dict for the artifact load (used by the MCP cache_status tool)."""
    return {
        "lightgbm_num_trees": artifacts.booster.num_trees(),
        "standardizer_fit_fold_id": artifacts.standardizer.fit_fold_id,
        "standardizer_n_cols": len(artifacts.standardizer.means),
        "mondrian_alpha": artifacts.mondrian.alpha,
        "mondrian_groups": sorted(artifacts.mondrian.quantiles_.keys()),
        "features_n_rows": artifacts.features_df.height,
        "features_n_cols": len(artifacts.feature_columns),
    }


# Optional convenience: a JSON serializer for `cache_status()` results from
# the CLI side.
def cache_status_json(es: EpiSpectra) -> str:
    return json.dumps(es.cache_status().model_dump(), indent=2)
