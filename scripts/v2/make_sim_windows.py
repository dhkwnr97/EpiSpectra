"""Genotype windows for the simulation V2, from 1000 Genomes high-coverage EAS VCFs.

Runs on the build host, which has the VCFs and ``bcftools``::

    uv run --extra dev python scripts/v2/make_sim_windows.py \\
        --vcf-template 'VCF_DIR/...{chrom}...vcf.gz' --samples eas_samples.txt --out WORK/windows

It writes ``<id>.npz`` (``g`` int8 samples x variants, ``pos``, ``ref``, ``alt``, ``maf``,
``chrom``) per window and the list of the windows, which is committed. The genotype files
are not.
"""

from __future__ import annotations

import argparse
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from epispectra.panel.traits import HOLDOUT_CHROMS

SEED = 20270101
WINDOW_BP = 250_000
N_WINDOWS = 400
MIN_MAF = 0.01
# A tile with fewer common variants lies in a gap of the assembly or close to one.
MIN_VARIANTS = 100
MHC = ("chr6", 25_000_000, 34_000_000)
LIST_PATH = Path("design/v2/validation/sim_windows.tsv")
# GRCh38 primary assembly lengths of chr1 to chr22.
AUTOSOME_LENGTHS = (
    248_956_422, 242_193_529, 198_295_559, 190_214_555, 181_538_259, 170_805_979,
    159_345_973, 145_138_636, 138_394_717, 133_797_422, 135_086_622, 133_275_309,
    114_364_328, 107_043_718, 101_991_189, 90_338_345, 83_257_441, 80_373_285,
    58_617_616, 64_444_167, 46_709_983, 50_818_468,
)  # fmt: skip

Interval = tuple[str, int, int]  # chrom, start, end (0-based, half-open)
Genotypes = tuple[NDArray[np.int8], NDArray[np.int64], list[str], list[str]]  # g, pos, ref, alt
Row = tuple[str, str, int, int, int]  # id, chrom, start, end, n_variants


def window_order(seed: int = SEED) -> list[Interval]:
    """Every 250 kb tile of the autosomes in the random order of ``seed``.

    Tiles that touch the MHC region are left out, and so are chr8 and chr22, which may not
    be read without ``--holdout``.
    """
    tiles: list[Interval] = []
    for number, length in enumerate(AUTOSOME_LENGTHS, 1):
        chrom = f"chr{number}"
        if chrom in HOLDOUT_CHROMS:
            continue
        for start in range(0, length - WINDOW_BP + 1, WINDOW_BP):
            end = start + WINDOW_BP
            if not (chrom == MHC[0] and start < MHC[2] and end > MHC[1]):
                tiles.append((chrom, start, end))
    return [tiles[i] for i in np.random.default_rng(seed).permutation(len(tiles))]


def write_window(
    path: Path,
    chrom: str,
    g: NDArray[np.int8],
    pos: NDArray[np.int64],
    ref: Sequence[str],
    alt: Sequence[str],
) -> int:
    """Write the variants with MAF >= 0.01 and return their number.

    A window with fewer than ``MIN_VARIANTS`` of them is not written, and 0 is returned.
    """
    if g.shape[1] == 0:
        return 0
    frequency = g.mean(axis=0) / 2.0
    maf = np.minimum(frequency, 1.0 - frequency)
    keep = maf >= MIN_MAF
    if int(keep.sum()) < MIN_VARIANTS:
        return 0
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        g=g[:, keep].astype(np.int8),
        pos=np.asarray(pos, dtype=np.int64)[keep],
        ref=np.asarray(ref, dtype=np.str_)[keep],
        alt=np.asarray(alt, dtype=np.str_)[keep],
        maf=maf[keep],
        chrom=np.asarray(chrom),
    )
    return int(keep.sum())


def make_windows(
    order: Sequence[Interval],
    extract: Callable[[str, int, int], Genotypes],
    out_dir: Path,
    n_windows: int = N_WINDOWS,
) -> list[Row]:
    """Go down ``order`` until ``n_windows`` windows are written; return them in order."""
    rows: list[Row] = []
    for chrom, start, end in order:
        if len(rows) == n_windows:
            break
        name = f"{chrom}_{start}_{end}"
        kept = write_window(out_dir / f"{name}.npz", chrom, *extract(chrom, start, end))
        if kept:
            rows.append((name, chrom, start, end, kept))
    if len(rows) < n_windows:
        raise ValueError(f"only {len(rows)} of {n_windows} windows have enough variants")
    return rows


def write_window_list(path: Path, rows: Sequence[Row]) -> None:
    lines = [("id", "chrom", "start", "end", "n_variants"), *rows]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes("".join("\t".join(map(str, line)) + "\n" for line in lines).encode("utf-8"))


def parse_query(text: str, start: int, end: int) -> Genotypes:
    """Genotypes from ``%POS %REF %ALT [%GT]`` lines of biallelic records.

    Records whose position is outside ``(start, end]`` are skipped: ``bcftools`` also
    returns indels that only overlap the region. A missing or non-diploid genotype is an
    error.
    """
    dosage = {f"{a}{sep}{b}": a + b for a in (0, 1) for b in (0, 1) for sep in "|/"}
    columns: list[list[int]] = []
    positions: list[int] = []
    refs: list[str] = []
    alts: list[str] = []
    for line in text.splitlines():
        position, ref, alt, *genotypes = line.split("\t")
        if not start < int(position) <= end:
            continue
        try:
            columns.append([dosage[gt] for gt in genotypes])
        except KeyError as error:
            raise ValueError(f"position {position}: unusable genotype {error}") from None
        positions.append(int(position))
        refs.append(ref)
        alts.append(alt)
    g = np.array(columns, dtype=np.int8).T if columns else np.zeros((0, 0), dtype=np.int8)
    return g, np.array(positions, dtype=np.int64), refs, alts


def query_region(vcf: str, samples: Path, chrom: str, start: int, end: int) -> str:
    """The biallelic records of a region for the given samples, as ``parse_query`` reads them."""
    view = [
        "bcftools", "view",
        "--regions", f"{chrom}:{start + 1}-{end}",
        "--samples-file", str(samples),
        "--min-alleles", "2",
        "--max-alleles", "2",
        "--output-type", "u",
        vcf,
    ]  # fmt: skip
    query = ["bcftools", "query", "--format", "%POS\t%REF\t%ALT[\t%GT]\n", "-"]
    with subprocess.Popen(view, stdout=subprocess.PIPE) as first:
        second = subprocess.run(
            query, stdin=first.stdout, capture_output=True, text=True, check=False
        )
    if first.returncode or second.returncode:
        raise RuntimeError(f"bcftools failed on {chrom}:{start + 1}-{end}: {second.stderr}")
    return second.stdout


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--vcf-template", required=True, help="VCF path with {chrom} for chr1 etc.")
    parser.add_argument("--samples", required=True, type=Path, help="EAS sample IDs, one per line.")
    parser.add_argument("--out", required=True, type=Path, help="Directory of the .npz files.")
    parser.add_argument("--list", type=Path, default=LIST_PATH, help="List of the windows.")
    args = parser.parse_args()

    def extract(chrom: str, start: int, end: int) -> Genotypes:
        vcf = args.vcf_template.format(chrom=chrom)
        return parse_query(query_region(vcf, args.samples, chrom, start, end), start, end)

    if any(args.out.glob("*.npz")):
        parser.error("--out already holds windows; give an empty directory")
    write_window_list(args.list, make_windows(window_order(), extract, args.out))


if __name__ == "__main__":
    main()
