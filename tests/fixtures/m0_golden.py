"""Seeded random inputs of the M0 golden tests.

The inputs are built from code, so only the outputs are stored (``m0_golden/``); the
digest of each input is stored with them (see ``input_digest``). ``make_m0_goldens.py``
writes them.
"""

import gzip
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl

from epispectra.config import InputConfig
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from tests.fixtures.genome import make_chain, make_genome

GOLDEN_DIR = Path(__file__).with_name("m0_golden")

_LENGTH = 30_000
_CHROMS = ("chr1", "chr2", "chr3", "chr8", "chr22", "chrX", "chrY", "chrM")
# (source chrom, source start0, length, target chrom, target start0, strand)
_BLOCKS = [
    ("chr1", 0, 6000, "chr1", 500, "+"),
    ("chr1", 6100, 3000, "chr1", 7000, "-"),
    ("chr1", 9200, 3000, "chr2", 100, "+"),
    ("chr1", 12300, 3000, "chr3", 4000, "-"),
    ("chr1", 15400, 2000, "chr1", 11000, "+"),
    ("chr1", 16400, 2000, "chr8", 11000, "+"),  # overlaps the block before: two targets
    ("chr1", 18500, 1000, "chr1_KI270706v1_random", 0, "+"),
    ("chr1", 19600, 2000, "chrX", 200, "+"),
    ("chr1", 21700, 1000, "chrM", 200, "-"),
    ("chr1", 22800, 2000, "chr1", 29_000, "+"),  # runs past the end of the genome
    ("chr2", 0, 25_000, "chr2", 3000, "+"),
    ("chr3", 100, 20_000, "chr8", 50, "+"),
    ("chr8", 0, 20_000, "chr22", 900, "-"),
    ("chr22", 0, 28_000, "chr22", 1000, "+"),
    ("chrX", 0, 20_000, "chrX", 5000, "+"),
    ("chrY", 0, 20_000, "chrY", 10, "+"),
    ("chrM", 0, 20_000, "chrM", 0, "+"),
]
_NAMES = {
    "chr1": ("1", "1", "chr1", "CHR01", " 1 "),
    "chr2": ("2", "chr2"),
    "chr3": ("3", "Chr3"),
    "chr8": ("8", "08"),
    "chr22": ("22", "chr22"),
    "chrX": ("X", "chrX", "23", "25"),
    "chrY": ("Y", "24"),
    "chrM": ("MT", "M", "26"),
}
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


@dataclass(frozen=True)
class Case:
    """One input file and the arguments that go with it."""

    build: str
    style: str  # "tab", "comma_gz", "spaces" or "tab_bom_crlf"
    seed: int
    trait_type: str = "quantitative"
    case_fraction: float | None = None
    n_total: float | None = None
    autosomes_only: bool = True
    min_maf: float = 0.005
    min_info: float = 0.8
    rows: int = 2500
    columns: tuple[tuple[str, str], ...] = ()  # standard name -> name in the file
    absent: tuple[str, ...] = ()  # standard columns that the file does not have


CASES = {
    "hg19_autosomes": Case("hg19", "tab", 1),
    "hg19_all_chroms": Case(
        "hg19",
        "comma_gz",
        2,
        trait_type="case_control",
        case_fraction=0.3,
        n_total=50_000,
        autosomes_only=False,
        columns=(("z", "zscore"), ("beta", "BETA")),
    ),
    "hg38_spaces": Case("hg38", "spaces", 3, n_total=80_000, min_maf=0.01, min_info=0.9),
    "hg38_case_control_se": Case(
        "hg38",
        "tab_bom_crlf",
        4,
        trait_type="case_control",
        autosomes_only=False,
        absent=("n", "info", "odds_ratio", "z"),
    ),
}
_FILE_NAMES = {
    "chrom": "chromosome",
    "pos": "base_pair_location",
    "ea": "effect_allele",
    "nea": "other_allele",
    "beta": "beta",
    "odds_ratio": "odds_ratio",
    "se": "standard_error",
    "z": "z",
    "p": "p_value",
    "eaf": "effect_allele_frequency",
    "n": "n",
    "info": "info",
}
# Text pools: repeated values keep the stored outputs small.
_POOLS: dict[str, tuple[list[str], list[str]]] = {
    # column: (usual values, unusual values)
    "beta": (
        ["0.1", "-0.1", "0.02", "-0.05", "0.25", "1e-3", " 0.3 "],
        ["0", "-0", "NA", "", "inf", "nan", "x", "1e308"],
    ),
    "odds_ratio": (["1.1", "0.9", "1.5"], ["1", "0", "-1", "NA", "inf", ""]),
    "se": (["0.02", "0.01", "0.05", "0.1"], ["0", "-1", "1e-200", "1e200", "NA", "", "inf"]),
    "z": (["NA", "NA", "NA", "2.5", "-6"], ["0", "-0", "nan", "inf", ""]),
    "p": (
        ["0.5", "1e-3", "5e-8", "0.04", "1e-300", "3.2E-12"],
        ["1e-400", "2.5E-400", "0." + "0" * 330 + "1", "1e-320", "0", "-0", "1", "1.5", "-1", "NA"],
    ),
    "eaf": (
        ["0.3", "0.7", "0.12", "0.5", "0.4", "0.6", "0.9"],
        ["0", "1", "1.5", "0.004", "0.005", "0.995", "0.996", "0.0099", "NA", "nan", ""],
    ),
    "n": (["1000", "5000", "100000"], ["0", "-5", "NA", "", "inf"]),
    "info": (["0.95", "0.99", "1"], ["0.8", "0.79", "0.9", "0.85", "NA", "inf"]),
}


def _other(base: str, rng: np.random.Generator) -> str:
    return "ACGT"[("ACGT".index(base) + int(rng.integers(1, 4))) % 4]


def _alleles(
    genome: RefGenome, chrom: str, pos1: int, strand: str, rng: np.random.Generator
) -> tuple[str, str]:
    """A pair of alleles, in the input build, around the reference at the target."""
    here = genome.fetch(chrom, pos1 - 1, pos1 + 8) if chrom in _CHROMS else ""
    here = here or "ACGTACGTA"
    base = here[0]
    long = (here + "ACGTACGTA")[: int(rng.integers(2, 6))]
    complement = base.translate(_COMPLEMENT)
    pairs = [
        (base, _other(base, rng)),  # SNV
        (base, _other(base, rng)),
        (base, _other(base, rng)),
        (base, complement),  # palindromic
        (complement, _other(base, rng).translate(_COMPLEMENT)),  # other strand
        tuple(b for b in "ACGT" if b not in (base, complement)),  # neither strand
        (long, long[0]),  # deletion
        (long[0], long[0] + "GT"),  # insertion
        (long[0], long),  # duplication or deletion
        (long[::-1].translate(_COMPLEMENT), long[0].translate(_COMPLEMENT)),  # indel, other strand
        (long, long.translate(_COMPLEMENT)),  # same length
        ("G" + long, "C"),  # matches nothing
        (long * 4, long[0]),
    ]
    first, second = pairs[int(rng.integers(len(pairs)))]
    if strand == "-" and len(first) == len(second) == 1:
        first, second = first.translate(_COMPLEMENT), second.translate(_COMPLEMENT)
    if rng.random() < 0.1:
        first, second = first.lower(), second.lower()
    return (first, second) if rng.random() < 0.5 else (second, first)


def _rows(case: Case, genome: RefGenome, lifter: Lifter) -> list[dict[str, str]]:
    rng = np.random.default_rng(case.seed)

    def pick(name: str, unusual: float) -> str:
        usual, odd = _POOLS[name]
        pool = odd if rng.random() < unusual else usual
        return pool[int(rng.integers(len(pool)))]

    sources = [chrom for chrom in _CHROMS if case.build == "hg19" or chrom != "chr3"]
    weights = np.array([8 if chrom == "chr1" else 1 for chrom in sources], dtype=np.float64)
    result: list[dict[str, str]] = []
    for _ in range(case.rows):
        if result and rng.random() < 0.1:  # the same variant again, with other statistics
            row = dict(result[int(rng.integers(len(result)))])
        else:
            source = sources[int(rng.choice(len(sources), p=weights / weights.sum()))]
            pos = int(rng.integers(1, 25_000 if case.build == "hg19" else _LENGTH + 5))
            chrom, target_pos, strand = source, pos, "+"
            if case.build == "hg19":
                chrom, target_pos, strand = lifter.lift(source, pos) or (source, pos, "+")
            ea, nea = _alleles(genome, chrom, target_pos, strand, rng)
            names = _NAMES[source]
            row = {
                "chrom": names[int(rng.integers(len(names)))],
                "pos": str(pos),
                "ea": ea,
                "nea": nea,
            }
            if rng.random() < 0.06:  # a missing or unusable field
                field = ("chrom", "pos", "ea", "nea")[int(rng.integers(4))]
                bad = {
                    "chrom": ["0", "Un", "NA", "", "27"],
                    "pos": ["0", "-3", "1.5", "NA", "", "1e30", "nan", "inf", "x"],
                    "ea": ["N", "I", "-", "", "<DEL>", "NA", row["nea"]],
                    "nea": ["N", "D", "", row["ea"]],
                }[field]
                row[field] = bad[int(rng.integers(len(bad)))]
        row.update({name: pick(name, 0.12) for name in _POOLS})
        result.append(row)
    return result


def write_input(case: Case, directory: Path, genome: RefGenome, lifter: Lifter) -> Path:
    """Write the summary statistics file of ``case`` and return its path."""
    rows = _rows(case, genome, lifter)
    names = [name for name in _FILE_NAMES if name not in case.absent]
    renamed = dict(case.columns)
    header = [renamed.get(name, _FILE_NAMES[name]) for name in names]
    lines = [header, *([row[name] for name in names] for row in rows)]
    if case.style == "spaces":
        # A blank field cannot be written; quotes around a field are removed on reading.
        text = "".join(
            "  ".join(
                f'"{field.strip()}"' if i % 7 == 0 and field else field.strip() or "NA"
                for i, field in enumerate(line)
            )
            + "\n"
            for line in lines
        )
        data, suffix = text.encode(), "txt"
    elif case.style == "comma_gz":
        text = "".join(
            ",".join(f'"{f}"' if i % 5 == 0 else f for i, f in enumerate(line)) + "\n"
            for line in lines
        )
        data, suffix = gzip.compress(text.encode(), mtime=0), "csv.gz"
    else:
        end = "\r\n" if case.style == "tab_bom_crlf" else "\n"
        text = "".join("\t".join(line) + end for line in lines)
        data = text.encode("utf-8-sig" if case.style == "tab_bom_crlf" else "utf-8")
        suffix = "tsv"
    path = directory / f"sumstats.{suffix}"
    path.write_bytes(data)
    return path


def input_digest(path: Path) -> str:
    """The SHA-256 of an input file; of the text inside it if it is gzip-compressed.

    The compressed bytes are not the same everywhere: the gzip header names the operating
    system, and the deflate stream is up to the zlib build.
    """
    data = path.read_bytes()
    if path.suffix == ".gz":
        data = gzip.decompress(data)
    return hashlib.sha256(data).hexdigest()


def make_reference(directory: Path) -> tuple[RefGenome, Lifter]:
    """The genome and the chain that all cases share."""
    genome = RefGenome(make_genome(directory, {name: _LENGTH for name in _CHROMS}, seed=5))
    return genome, Lifter(make_chain(directory, _BLOCKS))


def input_config(case: Case, path: Path) -> InputConfig:
    return InputConfig.model_validate(
        {
            "sumstats": path,
            "build": case.build,
            "trait_type": case.trait_type,
            "case_fraction": case.case_fraction,
            "n_total": case.n_total,
            "columns": dict(case.columns),
        }
    )


def typed(raw: pl.DataFrame) -> pl.DataFrame:
    """``raw`` as a caller with numeric positions and p-values would pass it."""
    return raw.with_columns(
        pl.col("pos").cast(pl.Float64, strict=False), pl.col("p").cast(pl.Float64, strict=False)
    )


def missing_chromosome_error_genome(directory: Path) -> RefGenome:
    """A genome without chr2, chr8 and chr22."""
    lengths = {"chr1": _LENGTH, "chr3": _LENGTH}
    return RefGenome(make_genome(directory / "short", lengths, seed=5))
