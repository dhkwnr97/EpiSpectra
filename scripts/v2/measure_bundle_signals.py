"""Time and peak memory of the signal build steps on synthetic data.

``python scripts/v2/measure_bundle_signals.py matrix --rows 200000 --columns 300``
writes a gzipped matrix and reads it once; ``tables --ccres 500000 --biosamples 200``
builds the group and top tables from random signal files. Each run is one process,
so its peak memory is its own. The peak comes from ``resource`` (Linux, macOS).
"""

import argparse
import gzip
import resource
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import polars as pl
import zstandard

from epispectra.bundle_build.signals import (
    BUILT_MARKS,
    MARKS,
    MatrixLayout,
    MatrixSignalSource,
    SignalMatrix,
    build_biosample_signals,
    build_group_signal,
    build_top_biosamples,
)


def peak_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def ccre_table(n: int) -> pl.DataFrame:
    return pl.DataFrame({"ccre_idx": np.arange(n, dtype=np.uint32)}).select(
        "ccre_idx", ccre_id=pl.format("EH38E{}", "ccre_idx")
    )


def write_matrix(path: Path, rows: int, columns: int, distinct: int) -> None:
    rng = np.random.default_rng(0)
    order = rng.permutation(rows)
    # Six decimals of a skewed value, as a signal would have; ``distinct`` rows are reused.
    pool = [
        "\t".join(f"{v:.6f}" for v in rng.gamma(0.5, 2.0, size=columns)) for _ in range(distinct)
    ]
    with gzip.open(path, "wt", compresslevel=1) as handle:
        handle.write("accession\t" + "\t".join(f"L{i}" for i in range(columns)) + "\n")
        for start in range(0, rows, 10_000):
            picks = rng.integers(0, len(pool), size=min(10_000, rows - start))
            handle.writelines(
                f"EH38E{order[start + i]}\t{pool[p]}\n" for i, p in enumerate(picks.tolist())
            )


def matrix_run(directory: Path, rows: int, columns: int, distinct: int, pass_only: bool) -> None:
    path = directory / "matrix.txt.gz"
    write_matrix(path, rows, columns, distinct)
    print(f"matrix {rows} x {columns}: {path.stat().st_size / 1e6:.0f} MB gzipped")
    matrix = SignalMatrix(
        "access",
        path,
        MatrixLayout(key_kind="ccre", key_column=0),
        {f"L{i}": f"s{i:05d}" for i in range(columns)},
    )
    source = MatrixSignalSource([matrix], directory / "scratch")
    ccre = ccre_table(rows)
    before = peak_gb()
    start = time.perf_counter()
    source.signal("s00000", "access", ccre)
    elapsed = time.perf_counter() - start
    scratch = (directory / "scratch" / "access.values.f32").stat().st_size
    print(f"pass: {elapsed:.1f} s, {elapsed / (rows * columns / 1e8):.1f} s per 1e8 values")
    print(
        f"peak memory {peak_gb():.2f} GB (before the pass {before:.2f}); scratch {scratch / 1e9:.2f} GB"
    )
    if pass_only:
        return
    start = time.perf_counter()
    made = build_biosample_signals(source, ccre, directory / "out")
    elapsed = time.perf_counter() - start
    size = sum(p.stat().st_size for p in (directory / "out").rglob("*.zst"))
    print(
        f"outputs: {made} files in {elapsed:.1f} s ({elapsed / made * 1e3:.0f} ms each), {size / 1e6:.0f} MB"
    )
    print(f"peak memory after the outputs {peak_gb():.2f} GB")


def tables_run(directory: Path, ccres: int, samples: int, groups: int, which: str) -> None:
    rng = np.random.default_rng(0)
    compressor = zstandard.ZstdCompressor(level=1)
    for mark in BUILT_MARKS:
        (directory / mark).mkdir(parents=True)
        for i in range(samples):
            data = rng.integers(0, 256, size=ccres, dtype=np.uint8).tobytes()
            (directory / mark / f"s{i:05d}.u8.zst").write_bytes(compressor.compress(data))
    biosamples = pl.DataFrame(
        {
            "biosample_idx": np.arange(samples),
            "biosample_id": [f"s{i:05d}" for i in range(samples)],
            "group": [f"g{i % groups:03d}" for i in range(samples)],
            **{f"has_{mark}": [mark in BUILT_MARKS] * samples for mark in MARKS},
        }
    )
    before = peak_gb()
    start = time.perf_counter()
    if which == "group":
        table = build_group_signal(directory, biosamples, ccres)
    else:
        table = build_top_biosamples(directory, biosamples, ccres)
    elapsed = time.perf_counter() - start
    print(
        f"{which}: {ccres} cCREs x {samples} biosamples, {groups} groups: {elapsed:.1f} s, {table.height} rows"
    )
    print(
        f"peak memory {peak_gb():.2f} GB (before {before:.2f}); table {table.estimated_size() / 1e9:.2f} GB"
    )
    start = time.perf_counter()
    table.write_parquet(directory / "table.parquet", compression="zstd")
    size = (directory / "table.parquet").stat().st_size
    print(
        f"parquet: {size / 1e6:.0f} MB, {size / table.height:.2f} bytes per row, {time.perf_counter() - start:.1f} s"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["matrix", "group", "top"])
    parser.add_argument("--rows", type=int, default=200_000)
    parser.add_argument("--columns", type=int, default=300)
    parser.add_argument("--ccres", type=int, default=500_000)
    parser.add_argument("--biosamples", type=int, default=200)
    parser.add_argument("--groups", type=int, default=20)
    parser.add_argument("--distinct", type=int, default=1000, help="distinct matrix rows")
    parser.add_argument("--pass-only", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if args.what == "matrix":
            matrix_run(Path(directory), args.rows, args.columns, args.distinct, args.pass_only)
        else:
            tables_run(Path(directory), args.ccres, args.biosamples, args.groups, args.what)


if __name__ == "__main__":
    main()
