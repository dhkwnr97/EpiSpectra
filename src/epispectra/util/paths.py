"""Default relative paths used by the run log and the ``research`` signal cache."""

from __future__ import annotations

from pathlib import Path

MANIFESTS_ROOT: Path = Path("manifests")
SIGNAL_CACHE_ROOT: Path = Path("epispectra_data") / "interim" / "signal_cache"
