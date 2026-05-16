"""Biologist-facing facade.

One object, four verbs. Construction is cheap (no I/O); the first `score()`
call lazy-loads the model artifacts. M0 ships stub implementations that raise
`NotImplementedError`; downstream phases (M1 → M5) replace each method body in
place without changing the public signature.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from epispectra.util.paths import DATA_ROOT
from epispectra.util.validate_layout import validate_raw_layout

if TYPE_CHECKING:
    # M5 will materialize these pydantic schemas in src/epispectra/shell/schemas.py.
    # Forward-references keep M0 imports tiny without locking the schema design
    # before the M5 Context7 query for FastMCP / PydanticAI.
    from epispectra.shell.schemas import (
        CacheStatus,
        CredibleSetResult,
        PredictionSet,
    )


class EpiSpectra:
    """Top-level entry point for the EpiSpectra pipeline.

    Parameters
    ----------
    data_root:
        Directory containing `raw/`, `interim/`, `processed/`, `artifacts/`.
        Default: `./epispectra_data` (project-relative).
    alphagenome_api_key:
        Override for the AlphaGenome API key. If `None`, falls back to the
        `ALPHAGENOME_API_KEY` environment variable. Used only when an
        AlphaGenome inference cache miss occurs.
    model_version:
        Pinned AlphaGenome model version string. Recorded in the Zarr cache key
        per `docs/v2_03 §11.3` so the cache invalidates correctly across version
        upgrades.
    """

    __slots__ = ("alphagenome_api_key", "data_root", "model_version")

    def __init__(
        self,
        data_root: Path | str = DATA_ROOT,
        alphagenome_api_key: str | None = None,
        model_version: str = "alphagenome-1.0.2",
    ) -> None:
        self.data_root: Path = Path(data_root)
        self.alphagenome_api_key: str | None = (
            alphagenome_api_key
            if alphagenome_api_key is not None
            else os.environ.get("ALPHAGENOME_API_KEY")
        )
        self.model_version: str = model_version

    # ----- M0: working stubs (validate_data fully implemented) -----

    def validate_data(self) -> dict[str, list[str]]:
        """Check that raw data files are present under `data_root/raw/`.

        Returns
        -------
        dict
            `{"present": [...], "missing": [...], "remediation": [msgs]}`.
            `remediation` contains copy-paste-ready human-readable hints for
            each missing file (source URL, expected path). Never downloads.
        """
        return validate_raw_layout(data_root=self.data_root)

    # ----- M3+: replaced phase-by-phase -----

    def score(
        self,
        variant_id: str,
        tissue: str,
        disease: str | None = None,
    ) -> PredictionSet:
        """Score one variant through the full L1 → L6 pipeline.

        Implemented in M3 (classifier + UQ). Currently a stub.
        """
        raise NotImplementedError(
            "EpiSpectra.score() is implemented in phase M3. "
            "Current phase: M0 (repository bootstrap)."
        )

    def score_batch(
        self,
        variants: list[str],
        tissue: str,
        disease: str | None = None,
    ) -> list[PredictionSet]:
        """Vectorized score for many variants. Implemented in M3."""
        raise NotImplementedError(
            "EpiSpectra.score_batch() is implemented in phase M3."
        )

    def find_credible_set(self, locus: str, tissue: str) -> CredibleSetResult:
        """Return the fSuSiE credible set for a locus. Implemented in M2."""
        raise NotImplementedError(
            "EpiSpectra.find_credible_set() is implemented in phase M2."
        )

    def cache_status(self) -> CacheStatus:
        """Report AlphaGenome Zarr cache occupancy. Implemented in M1."""
        raise NotImplementedError(
            "EpiSpectra.cache_status() is implemented in phase M1."
        )
