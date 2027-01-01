"""Time and peak memory of M0 on a synthetic genome, chain file and GWAS file of N rows.

``python scripts/v2/measure_harmonize.py --rows 5000000 20000000`` measures
``read_sumstats``, ``harmonize`` and the M0 stage, for hg19 and hg38 input. Run it from
the repository root (Linux: the peaks are ``VmHWM`` of ``/proc/self/status``). The
genome has the autosome lengths of hg38. Every step that holds data runs in its own
process under an address-space limit, and the files, in a temporary directory outside
the repository, are removed at the end.

``--gzip`` compresses the GWAS file, as GWAS files usually are. ``--stray-quote`` puts a
quote inside the last field of the last line, so that the file is read whole.
``--read-only`` stops after ``read_sumstats``. ``--src DIR`` measures another version of the code, for example one extracted with
``git archive 13f1b98 src | tar -x -C DIR`` (then ``--src DIR/src``).
"""

import argparse
import gzip
import json
import logging
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import TYPE_CHECKING, BinaryIO, cast

import numpy as np
import polars as pl
import yaml
from numpy.typing import NDArray
from scipy.special import ndtr

if TYPE_CHECKING:
    from epispectra.m0.refseq import RefGenome

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))  # for tests.fixtures

# hg38 lengths of chr1 to chr22
LENGTHS = (
    248956422, 242193529, 198295559, 190214555, 181538259, 170805979, 159345973, 145138636,
    138394717, 133797422, 135086622, 133275309, 114364328, 107043718, 101991189, 90338345,
    83257441, 80373285, 58617616, 64444167, 46709983, 50818468,
)  # fmt: skip
CHROMS = {f"chr{i}": length for i, length in enumerate(LENGTHS, 1)}
BLOCK, GAP, SHIFT = 1_000_000, 1_000, 500  # of the chain file
CHUNK = 500_000  # rows generated at a time
AS_LIMIT = 13 * 1024**3
BASES = np.frombuffer(b"ACGT", dtype="S1")


def blocks(chrom: str) -> list[tuple[str, int, int, str, int, str]]:
    """The chain blocks of one chromosome, as ``make_chain`` takes them.

    Every 25th block is on the minus strand and every 40th goes to another chromosome.
    """
    result: list[tuple[str, int, int, str, int, str]] = []
    names = list(CHROMS)
    for k in range((CHROMS[chrom] - SHIFT) // BLOCK):
        other = names[(names.index(chrom) + 1) % len(names)]
        target = other if k % 40 == 39 and k * BLOCK + BLOCK < CHROMS[other] else chrom
        strand = "-" if k % 25 == 24 else "+"
        result.append((chrom, k * BLOCK, BLOCK - GAP, target, k * BLOCK + SHIFT, strand))
    return result


def generate(directory: Path, rows: int, build: str, compress: bool) -> None:
    """Write genome.fa (once), hg19.chain (once), the GWAS file and config.yaml."""
    from tests.fixtures.genome import make_chain, make_genome

    genome_path = directory / "genome.fa"
    if not genome_path.exists():
        make_genome(directory, CHROMS)
        make_chain(directory, [block for chrom in CHROMS for block in blocks(chrom)]).rename(
            directory / "hg19.chain"
        )
    from epispectra.m0.refseq import RefGenome

    genome = RefGenome(genome_path)
    rng = np.random.default_rng(20270101)
    total = sum(LENGTHS)
    header = True
    sumstats = directory / ("sumstats.tsv.gz" if compress else "sumstats.tsv")
    handle = gzip.GzipFile(sumstats, "wb", compresslevel=1) if compress else sumstats.open("wb")
    with handle:
        for chrom, length in CHROMS.items():
            wanted = round(rows * length / total)
            # Distinct sorted positions: one in every stretch of ``step`` bases.
            step = length // wanted
            positions = np.arange(wanted) * step + rng.integers(0, step, wanted)
            positions = positions[positions < length - 20]
            for start in range(0, positions.size, CHUNK):
                chunk = _rows(genome, chrom, positions[start : start + CHUNK], build, rng)
                chunk.write_csv(cast(BinaryIO, handle), separator="\t", include_header=header)
                header = False
    config = {
        "input": {
            "sumstats": str(sumstats),
            "build": build,
            "trait_type": "quantitative",
        },
        "reference": {
            "genome": str(genome_path),
            "bundle": str(directory / "bundle"),
            "chain": str(directory / "hg19.chain"),
        },
        "context": {"groups": ["b_cell"]},
        "runtime": {"out_dir": str(directory / "runs"), "cache_dir": str(directory / "cache")},
    }
    (directory / "config.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")


def _rows(
    genome: "RefGenome",
    chrom: str,
    source0: NDArray[np.int64],
    build: str,
    rng: np.random.Generator,
) -> pl.DataFrame:
    """Rows at the 0-based positions ``source0`` of ``chrom``, in the input build.

    A tenth are indels, 3% of the SNVs are on the other strand and 0.5% have alleles
    that match neither strand. Alleles match the hg38 position that the row lifts to.
    """
    n = source0.size
    target0 = source0.copy()
    minus = np.zeros(n, dtype=bool)
    targets = np.full(n, chrom, dtype=object)
    if build == "hg19":
        for _, start, length, target, target_start, strand in blocks(chrom):
            inside = (source0 >= start) & (source0 < start + length)
            offset = source0[inside] - start
            targets[inside] = target
            if strand == "-":
                minus |= inside
                target0[inside] = target_start + length - 1 - offset
            else:
                target0[inside] = target_start + offset
    ref = np.empty(n, dtype="S1")
    for name in set(targets):
        which = targets == name
        here = target0[which]
        first, end = int(here.min()), int(here.max()) + 1
        sequence = np.frombuffer(genome.fetch(name, first, end).encode("ascii"), dtype="S1")
        ref[which] = sequence[here - first]
    code = np.searchsorted(BASES, ref)
    alt = BASES[(code + rng.integers(1, 4, n)) % 4]
    flip = (rng.random(n) < 0.03) | minus
    ref_text = np.where(flip, BASES[3 - code], ref).astype("U")
    alt_text = np.where(flip, BASES[3 - np.searchsorted(BASES, alt)], alt).astype("U")
    ref_list, alt_list = ref_text.astype(object), alt_text.astype(object)
    for i in np.flatnonzero((rng.random(n) < 0.1) & ~minus):
        name, pos = targets[i], int(target0[i])
        if i % 2:  # deletion: REF is the stretch of the genome
            ref_list[i] = genome.fetch(str(name), pos, pos + 2 + int(i % 5))
            alt_list[i] = ref_list[i][0]
        else:  # insertion
            ref_list[i] = genome.fetch(str(name), pos, pos + 1)
            alt_list[i] = ref_list[i] + "ACGT"[i % 4] * (1 + int(i % 3))
    mismatch = rng.random(n) < 0.005
    ref_list[mismatch], alt_list[mismatch] = "ACACAC", "GTGT"
    effect_is_alt = rng.random(n) < 0.55
    z = rng.standard_normal(n)
    eaf = rng.uniform(0.001, 0.999, n)
    se = np.sqrt(1.0 / (2.0 * 1e5 * eaf * (1.0 - eaf)))
    name = chrom.removeprefix("chr")
    return pl.DataFrame(
        {
            "chromosome": pl.repeat(name, n, eager=True),
            "base_pair_location": source0 + 1,
            "effect_allele": np.where(effect_is_alt, alt_list, ref_list).tolist(),
            "other_allele": np.where(effect_is_alt, ref_list, alt_list).tolist(),
            "beta": (z * se).round(6),
            "standard_error": se.round(6),
            "effect_allele_frequency": eaf.round(4),
            "p_value": 2.0 * ndtr(-np.abs(z)),
            "n": np.full(n, 100_000),
            "info": rng.uniform(0.799, 1.0, n).round(3),
        }
    ).with_columns(
        rsid=pl.format("rs{}", "base_pair_location"),
        variant_id=pl.format(
            "{}_{}_{}_{}", "chromosome", "base_pair_location", "other_allele", "effect_allele"
        ),
    )


def _status(field: str) -> float:
    """A size of /proc/self/status in GB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field):
            return int(line.split()[1]) * 1024 / 1e9
    raise RuntimeError(f"no {field} in /proc/self/status")


def work(directory: Path, mode: str) -> None:
    """One measurement, printed as a line of JSON."""
    from epispectra.config import load_config
    from epispectra.m0 import harmonize as m0
    from epispectra.m0.liftover import Lifter
    from epispectra.m0.refseq import RefGenome
    from epispectra.pipeline import RunContext

    cfg = load_config(directory / "config.yaml")
    result: dict[str, object] = {"code": str(Path(m0.__file__).parents[2])}
    started = time.perf_counter()
    if mode == "stage":
        ctx = RunContext(cfg=cfg, run_dir=directory / "run", log=logging.getLogger("m0"))
        record = m0.run(ctx)
        result |= {"stage_s": time.perf_counter() - started, "stage_gb": _status("VmHWM")}
        result["rows_out"] = record.rows[m0.OUTPUT]
    else:
        raw = m0.read_sumstats(cfg.input.sumstats, cfg.input.columns)
        result |= {"read_s": time.perf_counter() - started, "read_gb": _status("VmHWM")}
        result["raw_table_gb"] = raw.estimated_size() / 1e9
        if mode == "read":
            print(json.dumps(result))
            return
        Path("/proc/self/clear_refs").write_text("5")  # restart the peak from here
        started = time.perf_counter()
        chain = cfg.reference.chain
        lifter = Lifter(chain) if cfg.input.build == "hg19" and chain else None
        table, counts = m0.harmonize(raw, cfg.input, RefGenome(cfg.reference.genome), lifter)
        result |= {"harmonize_s": time.perf_counter() - started, "harmonize_gb": _status("VmHWM")}
        result |= {"rows_out": table.height, "table_gb": table.estimated_size() / 1e9}
        result["dropped"] = counts
    print(json.dumps(result))


def limited(arguments: list[str], source: Path | None) -> str:
    """This script in a new process under the address-space limit; returns its output."""

    def limit() -> None:
        resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT, AS_LIMIT))

    environment = dict(os.environ)
    if source is not None:
        environment["PYTHONPATH"] = str(source.resolve())
    done = subprocess.run(
        [sys.executable, __file__, *arguments],
        env=environment,
        preexec_fn=limit,
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode:
        tail = done.stderr.strip().splitlines()[-3:]
        return json.dumps({"failed": done.returncode, "stderr": tail})
    return done.stdout


def add_stray_quote(path: Path) -> None:
    """End the last field of the plain file ``path`` with a quote that opens nothing."""
    with path.open("r+b") as handle:
        handle.seek(-1, os.SEEK_END)  # the last line end
        handle.write(b'"\n')


def load_sumstats_path(directory: Path) -> Path:
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    return Path(config["input"]["sumstats"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, nargs="+", default=[5_000_000, 10_000_000, 20_000_000])
    parser.add_argument("--build", nargs="+", default=["hg19", "hg38"])
    parser.add_argument("--gzip", action="store_true", help="compress the GWAS file")
    parser.add_argument("--stray-quote", action="store_true", help="see above; not with --gzip")
    parser.add_argument("--read-only", action="store_true", help="measure read_sumstats only")
    parser.add_argument("--src", type=Path, help="measure the code under this src directory")
    parser.add_argument("--keep", type=Path, help="write the files here and keep them")
    parser.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--generate", nargs=4, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.generate:
        directory, rows, build, compress = args.generate
        generate(Path(directory), int(rows), build, compress == "1")
        return
    if args.worker:
        work(Path(args.worker[0]), args.worker[1])
        return

    if args.stray_quote and args.gzip:
        parser.error("--stray-quote needs a plain file")
    directory = args.keep or Path(tempfile.mkdtemp(prefix="measure_m0_"))
    directory.mkdir(parents=True, exist_ok=True)
    try:
        for rows in args.rows:
            # Genome 3 GB, sumstats and output about 150 bytes per row.
            needed = 4e9 + 150 * rows
            if shutil.disk_usage(directory).free < needed:
                raise SystemExit(f"{needed / 1e9:.0f} GB of free disk space are needed")
            for build in args.build:
                compress = str(int(args.gzip))
                done = limited(["--generate", str(directory), str(rows), build, compress], None)
                if "failed" in done:
                    raise SystemExit(done)
                path = load_sumstats_path(directory)
                if args.stray_quote:
                    add_stray_quote(path)
                size = path.stat().st_size / 1e9
                print(f"rows={rows:,} build={build} {path.name}={size:.2f} GB", flush=True)
                for mode in ("read",) if args.read_only else ("library", "stage"):
                    print(limited(["--worker", str(directory), mode], args.src).strip(), flush=True)
                    shutil.rmtree(directory / "run", ignore_errors=True)
    finally:
        if args.keep is None:
            shutil.rmtree(directory)


if __name__ == "__main__":
    main()
