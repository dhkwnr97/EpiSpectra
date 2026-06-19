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
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import polars as pl

from epispectra.util.logging import get_logger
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
FloatArray = npt.NDArray[np.float64]
_LOG = get_logger(__name__)


@dataclass(frozen=True)
class _LoadedArtifacts:
    """Lazy-loaded M3 outputs + feature lookup table."""

    booster: Any  # lightgbm.Booster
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
        from epispectra.shell.schemas import CacheStatus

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
                        modalities = sum(1 for p in tissue_dir.iterdir() if p.suffix == ".zarr")
                        modalities_per_tissue[tissue] = max(
                            modalities_per_tissue.get(tissue, 0),
                            modalities,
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
        from epispectra.shell.schemas import PredictionSet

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
        X = (
            art.standardizer.transform(rows_df.select(art.feature_columns))
            .cast(pl.Float64)
            .to_numpy()
        )
        probs_pos = _booster_predict_proba_positive(art.booster, X)
        probs = np.column_stack([1.0 - probs_pos, probs_pos])  # binary 2-column
        tissues_arr = rows_df["tissue"].to_numpy()
        pred_sets = art.mondrian.predict_set(probs, tissues_arr)

        out: list[PredictionSet] = []
        for i, vid in enumerate(rows_df["variant_id"].to_list()):
            q_g = art.mondrian.quantiles_.get(str(tissues_arr[i]))
            labels_in_set = sorted(pred_sets[i])
            out.append(
                PredictionSet(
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
                )
            )
        return out

    # ----- find_credible_set (L1a SuSiE-RSS bridge, v0.3.1) -----

    def find_credible_set(self, locus: str, tissue: str) -> CredibleSetResult:
        """Return the SuSiE-RSS credible set for a locus.

        v0.3.1 ships the R bridge (`SusieRssBridge`). Calling this from M5
        requires R + susieR installed and a pre-extracted (z, R) pair for the
        locus — not part of the default M5 pipeline. Raises with a clear
        message pointing to the bridge.
        """
        raise NotImplementedError(
            "find_credible_set requires the SuSiE-RSS R bridge (M2, v0.3.1). "
            "Use `epispectra.finemap.bridge.SusieRssBridge.fit()` directly with "
            "the locus's z-scores and LD matrix. See `docs/known_caveats.md "
            "§M2.1` for the LD-mismatch caveat."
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

        import lightgbm as lgb

        from epispectra.conformal.mondrian import MondrianConformalClassifier
        from epispectra.features.standardize import PerModalityStandardizer

        booster = lgb.Booster(model_file=str(lgbm_path))
        standardizer = PerModalityStandardizer.load(std_path)
        mondrian = MondrianConformalClassifier.load(mondrian_path)
        features_df = pl.read_parquet(feat_path)

        # v2.1 defensive feature alignment.
        # Authoritative column list = booster.feature_name() (the exact order
        # the C-side predict expects).  Drift policy:
        #   - parquet has columns the booster doesn't know: WARN once, drop.
        #   - booster needs columns the parquet doesn't have: HARD FAIL.
        # See _align_feature_columns docstring for the trade-off.
        booster_features = tuple(booster.feature_name())
        feature_columns = _align_feature_columns(
            booster_features=booster_features,
            parquet_columns=tuple(features_df.columns),
            features_parquet=feat_path,
        )

        if not feature_columns:
            raise ArtifactsNotFoundError(
                f"booster artifact at {lgbm_path} reports zero trained features"
            )

        # Runtime schema guard:
        # LightGBM Booster.predict() requires purely numeric matrices.
        # Any stray string/object column (e.g. ref/alt alleles) must fail early
        # with a clear error instead of crashing deep inside LightGBM.
        bad_cols: list[str] = []

        for col in feature_columns:
            dtype = features_df.schema[col]

            if dtype not in (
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
                pl.Boolean,
            ):
                bad_cols.append(f"{col}:{dtype}")

        if bad_cols:
            raise ArtifactsNotFoundError(
                "Non-numeric columns detected in features_parquet feature matrix: "
                + ", ".join(bad_cols)
                + ". Add them to meta_cols or encode them numerically before inference."
            )

        self._artifacts = _LoadedArtifacts(
            booster=booster,
            standardizer=standardizer,
            mondrian=mondrian,
            features_df=features_df,
            feature_columns=feature_columns,
        )
        _LOG.debug("Artifact load audit: %s", _serialize_load_audit(self._artifacts))
        return self._artifacts

    @property
    def artifacts(self) -> _LoadedArtifacts:
        """Public read-only access to lazily loaded model artifacts."""
        return self._load_artifacts()


_META_COLUMNS: frozenset[str] = frozenset(
    {
        "variant_id",
        "tissue",
        "label",
        "chromosome",
        "position",
        "locus_id",
        "ref",
        "alt",
        "ref_allele",
        "alt_allele",
    }
)


_GENERIC_NAME_PATTERN = re.compile(r"^Column_\d+$")


def _booster_has_generic_names(booster_features: tuple[str, ...]) -> bool:
    """``True`` iff every booster feature name is a default ``Column_<i>`` placeholder.

    LightGBM assigns these defaults when training receives a numpy matrix
    with no column-name metadata.  An artifact with generic names has lost
    the provenance link between booster columns and parquet columns; alignment
    by name becomes impossible and positional alignment is unsafe (column
    order may have shifted between train and inference).  Such artifacts
    must be retrained with the v2.1 ``lightgbm_train`` path that propagates
    ``feature_name`` to the underlying LightGBM booster.
    """
    if not booster_features:
        return False
    return all(_GENERIC_NAME_PATTERN.match(name) is not None for name in booster_features)


def _align_feature_columns(
    booster_features: tuple[str, ...],
    parquet_columns: tuple[str, ...],
    features_parquet: Path,
) -> tuple[str, ...]:
    """Pick the inference feature list using booster.feature_name() as truth.

    Drift policy (v2.1 §B11 — Option B "warn + drop extras / hard fail missing"):

    * **parquet has columns the booster doesn't know** → drop them, emit one
      ``_LOG.warning`` with the count + a small sample.  Inference proceeds
      on the booster's known column subset.  This lets additive schema
      changes (e.g. v2.1 ChromHMM / regulatory / conservation NaN
      scaffolding, AG bin-count growth) ship without breaking existing
      artifacts.

    * **booster expects a column the parquet lacks** → ``ArtifactsNotFoundError``.
      No defensible silent default exists for a truly missing input feature
      — the artifact is incompatible with the parquet and the caller must
      retrain or restore the original parquet.

    Reproducibility note: the warning trail is persisted to the standard
    logging sink so a stale-artifact prediction is always discoverable in
    ``manifests/run_log.md`` post-hoc.  For final biological reports,
    retrain (``scripts/train_full_pipeline.py``) so the model actually
    learns from the new columns instead of ignoring them.
    """
    # Direction 0: artifact was trained without column-name metadata.
    # The booster's feature_name() returns generic Column_0..Column_N
    # placeholders.  We CANNOT silently positionally align — column order
    # may have shifted between train and inference, which would silently
    # corrupt predictions.  Force a retrain.
    if _booster_has_generic_names(booster_features):
        raise ArtifactsNotFoundError(
            f"booster at {features_parquet.parent / 'artifacts' / 'lightgbm_final.txt'} "
            "was trained without column-name metadata (feature names are "
            f"'Column_0..Column_{len(booster_features) - 1}'). Positional "
            "alignment is unsafe because parquet column order may have "
            "changed.  Retrain with the v2.1 lightgbm_train (which now "
            "propagates feature_name) via "
            "`uv run python scripts/train_full_pipeline.py --features ... --labels ...`."
        )

    parquet_set = set(parquet_columns)
    booster_set = set(booster_features)

    # Direction 1: booster expects something the parquet doesn't have.  Hard fail.
    missing = sorted(booster_set - parquet_set)
    if missing:
        sample = missing[:5]
        raise ArtifactsNotFoundError(
            f"booster expects {len(missing)} column(s) absent from "
            f"{features_parquet}: e.g. {sample}{'…' if len(missing) > 5 else ''}. "
            "The parquet is incompatible with this artifact — either restore the "
            "parquet shape the model was trained on, or retrain via "
            "scripts/train_full_pipeline.py against the current parquet."
        )

    # Direction 2: parquet has extras the booster doesn't know.  Warn + drop.
    parquet_feature_set = parquet_set - _META_COLUMNS
    extras = sorted(parquet_feature_set - booster_set)
    if extras:
        sample = extras[:5]
        _LOG.warning(
            "feature alignment: dropping %d parquet column(s) the booster was not "
            "trained on (e.g. %s%s). Inference uses the booster's %d-column "
            "subset. For biology-honest results on the new features, retrain via "
            "scripts/train_full_pipeline.py.",
            len(extras),
            sample,
            "…" if len(extras) > 5 else "",
            len(booster_features),
        )

    return booster_features


def _booster_predict_proba_positive(booster: Any, X: FloatArray) -> FloatArray:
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
