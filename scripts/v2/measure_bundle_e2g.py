"""Time, peak memory and scratch disk of ``build_e2g`` on synthetic prediction files.

``python scripts/v2/measure_bundle_e2g.py --files 1460`` writes ``--distinct`` gzipped
files, links them under ``--files`` names and builds the link files in a process of its
own, so that the peak memory is that of the build. Every row passes the threshold and
names a known gene, which is the most that the build can have to keep. The peak comes
from ``resource`` (Linux, macOS).
"""

import argparse
import contextlib
import gzip
import hashlib
import io
import logging
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import polars as pl

from epispectra.bundle_build import e2g

# hg38 chromosome lengths in Mb, chr1 to chr22 and X: rows are spread in proportion.
_LENGTHS = (249, 242, 198, 190, 182, 171, 159, 145, 138, 134, 135, 133, 114, 107, 102, 90, 83, 80,
            59, 64, 47, 51, 156)  # fmt: skip
_CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
_EXTRA_FLOATS = 5  # brings a file to about the size of a real one, 3.5 MB


def peak_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def write_inputs(directory: Path, distinct: int, rows: int, genes: int) -> None:
    rng = np.random.default_rng(0)
    weights = np.array(_LENGTHS) / sum(_LENGTHS)
    for number in range(distinct):
        chrom = rng.choice(len(_CHROMS), size=rows, p=weights)
        start = rng.integers(0, 45_000_000, size=rows)
        gene = rng.integers(0, genes, size=rows)
        table = pl.DataFrame(
            {
                "#chr": pl.Series(_CHROMS).gather(chrom),
                "start": start,
                "end": start + 500,
                "class": ["intergenic"] * rows,
                "TargetGene": [f"GENE{g}" for g in gene],
                "TargetGeneEnsemblID": [f"ENSG{g:011d}" for g in gene],
                "CellType": [f"biosample_{number}"] * rows,
                **{f"feature{i}": rng.random(rows) for i in range(_EXTRA_FLOATS)},
                "Score": 0.2 + 0.8 * rng.random(rows),
            }
        )
        text = io.BytesIO()
        table.write_csv(text, separator="\t")
        path = directory / f"distinct{number}.bed.gz"
        path.write_bytes(gzip.compress(text.getvalue(), compresslevel=6))


def _size(directory: Path) -> int:
    total = 0
    for path in directory.rglob("*"):
        with contextlib.suppress(FileNotFoundError):  # removed while the sizes are added up
            total += path.stat().st_size if path.is_file() else 0
    return total


def build(directory: Path, files: int, distinct: int, genes: int) -> None:
    predictions: list[tuple[str, Path]] = []
    for number in range(files):
        path = directory / f"input{number}.bed.gz"
        path.symlink_to(directory / f"distinct{number % distinct}.bed.gz")
        predictions.append((f"bs{number:05d}", path))
    biosamples = pl.DataFrame(
        {"biosample_id": [name for name, _ in predictions], "biosample_idx": np.arange(files)}
    )
    gene_table = pl.DataFrame({"gene_id": [f"ENSG{g:011d}" for g in range(genes)]})

    # The build logs its summary once, between the input files and the chromosomes.
    inputs_done: dict[str, float] = {}
    start = time.perf_counter()

    class _Phase(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            inputs_done.update(peak=peak_gb(), seconds=time.perf_counter() - start)

    log = logging.getLogger(e2g.__name__)
    log.addHandler(_Phase())
    log.setLevel(logging.INFO)

    out = directory / "out"
    disk = [0]
    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(2.0):
            if out.is_dir():
                disk[0] = max(disk[0], _size(out))

    watcher = threading.Thread(target=watch)
    watcher.start()
    before = peak_gb()
    try:
        counts = e2g.build_e2g(predictions, biosamples, gene_table, 0.16, out)
    finally:
        stop.set()
        watcher.join()
    elapsed = time.perf_counter() - start

    total = sum(counts.values())
    final = _size(out)
    digest = hashlib.sha256()
    for path in sorted(out.iterdir()):
        digest.update(path.read_bytes())
    print(f"{files} files, {total} rows, largest chromosome {max(counts.values())} rows")
    print(f"wall {elapsed:.0f} s (input files {inputs_done['seconds']:.0f} s)")
    print(
        f"peak memory {peak_gb():.2f} GB (before the build {before:.2f}, "
        f"after the input files {inputs_done['peak']:.2f})"
    )
    print(f"peak disk in out_dir {max(disk[0], final) / 1e9:.2f} GB, outputs {final / 1e9:.2f} GB")
    print(f"sha256 of the outputs {digest.hexdigest()[:16]}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--files", type=int, default=1460)
    parser.add_argument("--rows", type=int, default=60_000)
    parser.add_argument("--genes", type=int, default=20_000)
    parser.add_argument("--distinct", type=int, default=40, help="distinct input files")
    parser.add_argument("--build-in", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.build_in:
        build(args.build_in, args.files, args.distinct, args.genes)
        return
    with tempfile.TemporaryDirectory() as directory:
        write_inputs(Path(directory), args.distinct, args.rows, args.genes)
        size = sum(p.stat().st_size for p in Path(directory).iterdir()) / args.distinct
        print(f"input: {args.rows} rows and {size / 1e6:.2f} MB gzipped per file", flush=True)
        # Writing the inputs took memory: the build gets a fresh process.
        command = [sys.executable, __file__, "--build-in", directory]
        for name in ("files", "genes", "distinct"):
            command += [f"--{name}", str(getattr(args, name))]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
