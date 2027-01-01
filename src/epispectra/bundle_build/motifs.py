"""The motif files of the bundle from a JASPAR matrix file.

The same input gives the same bytes on every system.
"""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.m2.motifs import parse_jaspar, pfm_to_logodds, pwm_threshold

_SCHEMA = {
    "motif_id": pl.String,
    "tf_names": pl.List(pl.String),
    "length": pl.Int64,
    "offset": pl.Int64,
    "threshold": pl.Float64,
    "excluded": pl.Boolean,
}


def _write_npz(path: Path, logodds: NDArray[np.float32]) -> None:
    """``np.savez`` of one array, without the time and the system of the build."""
    array = io.BytesIO()
    np.lib.format.write_array(array, logodds, version=(1, 0))
    entry = zipfile.ZipInfo("logodds.npy", date_time=(1980, 1, 1, 0, 0, 0))
    entry.create_system = 3  # Unix; the default differs on Windows
    entry.external_attr = 0o600 << 16
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(entry, array.getvalue())


def build_motifs(jaspar_file: Path, out_dir: Path, release: str) -> pl.DataFrame:
    """Write ``motifs.parquet``, ``pwms.npz`` and ``release.json`` into ``out_dir``.

    ``out_dir`` is the ``motifs`` directory of the bundle. Returns the table of
    ``motifs.parquet``. A matrix without a threshold stays in the files and is
    marked ``excluded``.
    """
    matrices: list[NDArray[np.float32]] = []
    rows: list[dict[str, object]] = []
    offset = 0
    for motif_id, tf_names, counts in parse_jaspar(jaspar_file):
        matrix = pfm_to_logodds(counts)
        threshold = pwm_threshold(matrix)
        matrices.append(matrix)
        rows.append(
            {
                "motif_id": motif_id,
                "tf_names": tf_names,
                "length": len(matrix),
                "offset": offset,
                "threshold": threshold,
                "excluded": threshold is None,
            }
        )
        offset += len(matrix)
    table = pl.DataFrame(rows, schema=_SCHEMA)
    out_dir.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out_dir / "motifs.parquet")
    _write_npz(out_dir / "pwms.npz", np.concatenate(matrices))
    (out_dir / "release.json").write_text(
        json.dumps(
            {"release": release, "n_matrices": table.height},
            indent=2,
            sort_keys=True,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return table
