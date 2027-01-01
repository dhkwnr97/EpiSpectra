"""Read GWAS summary statistics and write the ``m0_variants`` table.

Variants are placed on hg38, REF and ALT are taken from the reference sequence, and z
and the variance of the effect estimate are derived. ``beta``, ``z`` and ``eaf`` stay
on the effect allele; ``ea_is_alt`` tells which allele that is.
"""

import gzip
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import ndtri_exp

from epispectra.config import InputConfig, config_hash
from epispectra.core.abf import approx_variance
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from epispectra.pipeline import RunContext
from epispectra.provenance import StageRecord, make_stage_record, sha256_file
from epispectra.schemas import M0_VARIANTS

STAGE = "m0"
SECTIONS = ("input", "reference")
OUTPUT = "m0_variants.parquet"

STANDARD = ("chrom", "pos", "ea", "nea", "beta", "odds_ratio", "se", "z", "p", "eaf", "n", "info")
GWAS_SSF: dict[str, str] = {
    "chrom": "chromosome",
    "pos": "base_pair_location",
    "ea": "effect_allele",
    "nea": "other_allele",
    "beta": "beta",
    "odds_ratio": "odds_ratio",
    "se": "standard_error",
    "p": "p_value",
    "eaf": "effect_allele_frequency",
    "n": "n",
    "info": "info",
}

_REQUIRED = ("chrom", "pos", "ea", "nea")
# Kept as text for harmonize: it counts bad positions, and a p below the float range is
# read from its digits.
_STRINGS = ("chrom", "pos", "ea", "nea", "p")
_NUMBERS = tuple(name for name in STANDARD if name not in _STRINGS)
_MAX_POS = 2**40  # far beyond any chromosome; larger values are not positions
_AUTOSOMES = {str(i): f"chr{i}" for i in range(1, 23)}
_OTHER_CHROMS = {
    "X": "chrX",
    "Y": "chrY",
    "M": "chrM",
    "MT": "chrM",
    "23": "chrX",
    "24": "chrY",
    "25": "chrX",  # pseudoautosomal region
    "26": "chrM",
}
_CHROM_ORDER = {name: i for i, name in enumerate([*_AUTOSOMES.values(), "chrX", "chrY", "chrM"])}
_COMPLEMENT = str.maketrans("ACGT", "TGCA")


@dataclass(frozen=True)
class Filters:
    autosomes_only: bool = True
    min_maf: float = 0.005
    min_info: float = 0.8


def _read_whitespace(path: Path) -> pl.DataFrame:
    """A table whose fields are separated by runs of blanks, every field as a string."""
    # One column per line first: the separator is a control character no file holds.
    lines = pl.read_csv(
        path, separator="\x01", has_header=False, infer_schema=False, quote_char=None
    ).to_series()
    lines = lines.drop_nulls().str.strip_chars()
    fields = lines.filter(lines != "").str.replace_all(r"\s+", "\t")
    names = [name.strip('"') for name in fields[0].split("\t")]
    body = fields.slice(1)
    ragged = (body.str.count_matches("\t") != len(names) - 1).arg_true()
    if ragged.len():
        raise ValueError(
            f"{path.name}: data line {ragged[0] + 1} does not have {len(names)} fields"
        )
    return (
        body.to_frame("line")
        .select(pl.col("line").str.split_exact("\t", len(names) - 1).struct.rename_fields(names))
        .unnest("line")
        .with_columns(pl.all().str.strip_chars('"'))
    )


def read_sumstats(path: Path, columns: Mapping[str, str]) -> pl.DataFrame:
    """Read a delimited summary statistics file, plain or gzip, into the standard columns.

    ``columns`` maps standard names to names in the file and wins over ``GWAS_SSF``.
    The delimiter (tab, comma or blanks) is taken from the header line. An optional
    column that the file does not have is all null.
    """
    unknown = sorted(set(columns) - set(STANDARD))
    if unknown:
        raise ValueError(f"unknown names in input.columns: {', '.join(unknown)}")
    with path.open("rb") as handle:
        compressed = handle.read(2) == b"\x1f\x8b"
    opener = gzip.open if compressed else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        header = handle.readline().rstrip("\r\n")
    if "\t" in header:
        table = pl.read_csv(path, separator="\t", infer_schema=False)
    elif "," in header:
        table = pl.read_csv(path, separator=",", infer_schema=False)
    else:
        table = _read_whitespace(path)
    table = table.rename({name: name.lstrip("\ufeff").strip() for name in table.columns})

    names = {**GWAS_SSF, **columns}
    # A column the caller named must be there, and so must the four that every row needs.
    wanted = [*columns.values(), *(names[name] for name in _REQUIRED)]
    absent = sorted(set(wanted) - set(table.columns))
    if absent:
        raise ValueError(f"{path.name} is missing columns: {', '.join(absent)}")
    return table.select(
        _parsed(name, names[name]) if names.get(name) in table.columns else _empty(name)
        for name in STANDARD
    )


def _empty(name: str) -> pl.Expr:
    dtype = pl.String if name in _STRINGS else pl.Float64
    return pl.lit(None, dtype=dtype).alias(name)


def _parsed(name: str, source: str) -> pl.Expr:
    """``source`` as the standard column ``name``; text that is no number becomes null."""
    text = pl.col(source).cast(pl.String).str.strip_chars()
    if name in _STRINGS:
        return text.alias(name)
    return text.cast(pl.Float64, strict=False).alias(name)


def _finite(name: str) -> pl.Expr:
    """The column with NaN and infinities as null."""
    return pl.when(pl.col(name).is_finite()).then(pl.col(name)).alias(name)


def _standardize(raw: pl.DataFrame) -> pl.DataFrame:
    missing = [name for name in _REQUIRED if name not in raw.columns]
    if missing:
        raise ValueError(f"summary statistics are missing columns: {', '.join(missing)}")
    table = raw.select(
        _parsed(name, name) if name in raw.columns else _empty(name) for name in STANDARD
    )
    return table.with_columns(_finite(name) for name in _NUMBERS)


def _drop(table: pl.DataFrame, bad: pl.Expr, reason: str, counts: dict[str, int]) -> pl.DataFrame:
    """Remove the rows where ``bad`` is true and count them under ``reason``."""
    kept = table.filter(~bad.fill_null(False))
    removed = table.height - kept.height
    if removed:
        counts[reason] = counts.get(reason, 0) + removed
    return kept


def _clean_variants(table: pl.DataFrame, filters: Filters, counts: dict[str, int]) -> pl.DataFrame:
    """Steps 1 and 2: chromosome names, positions and alleles."""
    chroms = dict(_AUTOSOMES) if filters.autosomes_only else _AUTOSOMES | _OTHER_CHROMS
    key = pl.col("chrom").str.to_uppercase().str.strip_prefix("CHR").str.strip_chars_start("0")
    table = table.with_columns(
        key.replace_strict(chroms, default=None, return_dtype=pl.String).alias("chrom"),
        pl.col("pos").cast(pl.Float64, strict=False),
        pl.col("ea").str.to_uppercase(),
        pl.col("nea").str.to_uppercase(),
    )
    table = _drop(table, pl.col("chrom").is_null(), "non_autosomal", counts)
    pos = pl.col("pos")
    valid = (pos >= 1) & (pos <= _MAX_POS) & (pos == pos.floor())
    table = _drop(table, ~valid.fill_null(False), "bad_position", counts)
    dna = [pl.col(name).str.contains("^[ACGT]+$").fill_null(False) for name in ("ea", "nea")]
    table = _drop(
        table, ~(dna[0] & dna[1]) | (pl.col("ea") == pl.col("nea")), "unsupported_allele", counts
    )
    return table.with_columns(pl.col("pos").cast(pl.Int64))


def _log_p(text: pl.Series) -> NDArray[np.float64]:
    """ln p where p is in (0, 1], NaN elsewhere.

    A positive p too small for a float (it parses as 0 or as a subnormal with few
    digits) gets its logarithm from the text.
    """
    value = text.cast(pl.Float64, strict=False).to_numpy()
    result: NDArray[np.float64] = np.full(len(value), np.nan)
    ordinary = (value >= sys.float_info.min) & (value <= 1)
    result[ordinary] = np.log(value[ordinary])
    tiny = np.flatnonzero((value >= 0) & (value < sys.float_info.min))
    for row, digits in zip(tiny, text.gather(tiny).to_list(), strict=True):
        exact = Decimal(digits)
        if exact > 0:
            result[row] = float(exact.ln())
    return result


def _add_z(table: pl.DataFrame, counts: dict[str, int]) -> pl.DataFrame:
    """Steps 3 and 4: beta from the odds ratio, then z from z, beta and SE, or p."""
    odds = pl.col("odds_ratio")
    table = table.with_columns(
        pl.coalesce("beta", pl.when(odds > 0).then(odds.log())).alias("beta"),
        # A standard error counts only if its square is a usable variance.
        pl.when((pl.col("se") > 0) & (pl.col("se") ** 2 > 0) & (pl.col("se") ** 2).is_finite())
        .then(pl.col("se"))
        .alias("se"),
    )
    # |z| = isf(p / 2), computed from ln p so that no p underflows.
    size = -ndtri_exp(_log_p(table["p"]) - np.log(2)) + 0.0  # + 0.0 turns -0.0 into 0.0
    table = table.with_columns(pl.Series("abs_z_p", size).fill_nan(None))
    ratio = pl.col("beta") / pl.col("se")
    from_p = pl.when(pl.col("beta") < 0).then(-pl.col("abs_z_p")).otherwise(pl.col("abs_z_p"))
    given = pl.col("z")
    computed = pl.when(ratio.is_finite()).then(ratio)
    table = table.with_columns(
        (given.is_null() & computed.is_null() & pl.col("beta").is_null()).alias(
            "direction_unknown"
        ),
        pl.coalesce(given, computed, pl.when(from_p.is_finite()).then(from_p)).alias("z"),
    )
    return _drop(table, pl.col("z").is_null(), "no_usable_statistic", counts)


def _add_variance(table: pl.DataFrame, cfg: InputConfig, counts: dict[str, int]) -> pl.DataFrame:
    """Step 5: V from the standard error, otherwise from sample size and allele frequency."""
    table = table.with_columns(
        pl.coalesce(
            pl.when(pl.col("n") > 0).then(pl.col("n")),
            pl.lit(cfg.n_total if cfg.n_total and cfg.n_total > 0 else None, dtype=pl.Float64),
        ).alias("n")
    )
    approx: NDArray[np.float64] = np.full(table.height, np.nan)
    if cfg.trait_type == "quantitative" or cfg.case_fraction is not None:
        eaf = table["eaf"].to_numpy()
        n = table["n"].to_numpy()
        usable = (eaf > 0) & (eaf < 1) & (n > 0)
        with np.errstate(divide="ignore", over="ignore"):
            # V is proportional to 1 / N, and approx_variance takes one N for all rows.
            approx[usable] = (
                approx_variance(1.0, eaf[usable], cfg.trait_type, cfg.case_fraction) / n[usable]
            )
    table = table.with_columns(pl.Series("v_approx", approx).fill_nan(None))
    table = table.with_columns(pl.coalesce(pl.col("se") ** 2, "v_approx").alias("v"))
    return _drop(
        table,
        ~(pl.col("v").is_finite() & (pl.col("v") > 0)).fill_null(False),
        "no_variance",
        counts,
    )


def _lift(
    table: pl.DataFrame, lifter: Lifter, filters: Filters, counts: dict[str, int]
) -> pl.DataFrame:
    """Step 6: move hg19 positions to hg38 and complement alleles on the minus strand."""
    targets = set(_AUTOSOMES.values())
    if not filters.autosomes_only:
        targets |= set(_OTHER_CHROMS.values())
    chroms: list[str | None] = []
    positions: list[int | None] = []
    eas: list[str] = []
    neas: list[str] = []
    for chrom, pos, effect, other in table.select("chrom", "pos", "ea", "nea").iter_rows():
        ea, nea = effect, other
        hit = lifter.lift(chrom, pos)
        if hit is not None and hit[0] not in targets:
            hit = None
        if hit is not None and hit[2] == "-":
            if len(ea) > 1 or len(nea) > 1:
                hit = None  # an indel would need a new anchor base
            else:
                ea, nea = ea.translate(_COMPLEMENT), nea.translate(_COMPLEMENT)
        chroms.append(hit[0] if hit else None)
        positions.append(hit[1] if hit else None)
        eas.append(ea)
        neas.append(nea)
    table = table.with_columns(
        pl.Series("chrom", chroms, dtype=pl.String),
        pl.Series("pos", positions, dtype=pl.Int64),
        pl.Series("ea", eas, dtype=pl.String),
        pl.Series("nea", neas, dtype=pl.String),
    )
    return _drop(table, pl.col("chrom").is_null(), "liftover_failed", counts)


def _matches_reference(
    genome: RefGenome,
    lengths: Mapping[str, int],
    chrom: str,
    pos0: NDArray[np.int64],
    alleles: list[str],
) -> NDArray[np.bool_]:
    """Whether each allele is the reference sequence at its 0-based position.

    The stretch that covers all variants of the chromosome is read once.
    """
    result = np.zeros(len(alleles), dtype=np.bool_)
    width = np.array([len(allele) for allele in alleles], dtype=np.int64)
    inside = pos0 + width <= lengths[chrom]
    if not inside.any():
        return result
    first = int(pos0[inside].min())
    sequence = genome.fetch(chrom, first, int((pos0 + width)[inside].max()))
    offsets = pos0 - first
    single = inside & (width == 1)
    bases = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    wanted = np.frombuffer(
        "".join(a for a, take in zip(alleles, single, strict=True) if take).encode("ascii"),
        dtype=np.uint8,
    )
    result[single] = bases[offsets[single]] == wanted
    for i in np.flatnonzero(inside & (width > 1)):
        result[i] = sequence.startswith(alleles[i], int(offsets[i]))
    return result


def _reverse_complement(name: str) -> pl.Expr:
    return pl.col(name).str.reverse().str.replace_many(["A", "C", "G", "T"], ["T", "G", "C", "A"])


def _orient(table: pl.DataFrame, genome: RefGenome, counts: dict[str, int]) -> pl.DataFrame:
    """Step 7: take REF and ALT from the reference, trying the other strand last.

    NEA is tried before EA, except that of two alleles of different length the longer
    one is tried first: the shorter one of a deletion is a prefix of the reference
    allele and matches too. Such a pair also fits a duplication written as an
    insertion, so it is marked ``indel_ref_ambiguous``.

    Only single bases are tried on the other strand. A reverse-complemented indel is
    anchored at its other end, so a match at the same position is a different variant.
    """
    lengths = genome.lengths()
    unknown = sorted(set(table["chrom"].to_list()) - set(lengths), key=_CHROM_ORDER.__getitem__)
    if unknown:
        raise ValueError(
            f"the reference FASTA has no sequence for {', '.join(unknown)}; "
            f"its sequences include: {', '.join(list(lengths)[:5])}"
        )
    table = table.with_columns(nea_rc=_reverse_complement("nea"), ea_rc=_reverse_complement("ea"))
    candidates = ("nea", "ea", "nea_rc", "ea_rc")  # possible REF alleles, in order of preference
    hits: NDArray[np.bool_] = np.zeros((len(candidates), table.height), dtype=np.bool_)
    chroms = table["chrom"].to_numpy()
    pos0 = table["pos"].to_numpy() - 1
    for chrom in table["chrom"].unique().to_list():
        rows = np.flatnonzero(chroms == chrom)
        for hit, name in zip(hits, candidates, strict=True):
            alleles = table[name].gather(rows).to_list()
            hit[rows] = _matches_reference(genome, lengths, chrom, pos0[rows], alleles)

    nea, ea, nea_rc, ea_rc = (pl.lit(pl.Series(hit)) for hit in hits)
    ea_length, nea_length = pl.col("ea").str.len_chars(), pl.col("nea").str.len_chars()
    snv = (ea_length == 1) & (nea_length == 1)
    nea_rc, ea_rc = nea_rc & snv, ea_rc & snv
    ambiguous = (ea_length != nea_length) & nea & ea
    nea = nea & ~((ea_length > nea_length) & ea)  # the longer allele goes first
    direct = nea | ea
    table = table.with_columns(
        pl.when(nea)
        .then("nea")
        .when(ea)
        .then("ea")
        .when(nea_rc)
        .then("nea_rc")
        .when(ea_rc)
        .then("ea_rc")
        .alias("ref"),
        pl.when(nea)
        .then("ea")
        .when(ea)
        .then("nea")
        .when(nea_rc)
        .then("ea_rc")
        .when(ea_rc)
        .then("nea_rc")
        .alias("alt"),
        (nea | (~direct & nea_rc)).alias("ea_is_alt"),
        (~direct & (nea_rc | ea_rc)).alias("strand_flipped"),
        ambiguous.alias("indel_ref_ambiguous"),
    )
    return _drop(table, pl.col("ref").is_null(), "ref_mismatch", counts)


def _add_flags(table: pl.DataFrame) -> pl.DataFrame:
    """Step 8 and the ``flags`` column, a sorted list."""
    pair = pl.concat_str("ref", "alt")
    eaf = pl.col("eaf")
    flags = {
        "direction_ambiguous": pair.is_in(["AT", "TA", "CG", "GC"])
        & (eaf.is_null() | eaf.is_between(0.4, 0.6)),
        "direction_unknown": pl.col("direction_unknown"),
        "eaf_missing": eaf.is_null(),
        "indel_ref_ambiguous": pl.col("indel_ref_ambiguous"),
        "strand_flipped": pl.col("strand_flipped"),
    }
    names = [pl.when(condition).then(pl.lit(name)) for name, condition in flags.items()]
    return table.with_columns(pl.concat_list(names).list.drop_nulls().list.sort().alias("flags"))


def harmonize(
    raw: pl.DataFrame,
    cfg: InputConfig,
    genome: RefGenome,
    lifter: Lifter | None,
    filters: Filters = Filters(),  # noqa: B008 (frozen, and part of the contract)
) -> tuple[pl.DataFrame, dict[str, int]]:
    """Harmonize and filter a table with the standard column names.

    Returns the ``M0_VARIANTS`` table, ordered by chromosome, position, REF and ALT,
    and the number of rows dropped for each reason that dropped any.
    """
    table = _standardize(raw)
    if cfg.build == "hg19" and lifter is None:
        raise ValueError("a chain file is required when input.build is hg19")
    if cfg.trait_type == "case_control" and cfg.case_fraction is None and table.height:
        has_se = table.select((pl.col("se") > 0).any()).item()
        if not has_se:
            raise ValueError(
                "input.case_fraction is required for a case-control trait without standard errors"
            )
    counts: dict[str, int] = {}
    table = _clean_variants(table.with_row_index("row"), filters, counts)
    table = _add_z(table, counts)
    table = _add_variance(table, cfg, counts)
    if cfg.build == "hg19" and lifter is not None:
        table = _lift(table, lifter, filters, counts)
    table = _add_flags(_orient(table, genome, counts))

    # Step 9: filters. A missing frequency or INFO value keeps the row.
    maf = pl.min_horizontal("eaf", 1 - pl.col("eaf"))
    table = _drop(table, maf < filters.min_maf, "low_maf", counts)
    table = _drop(table, pl.col("info") < filters.min_info, "low_info", counts)

    # Step 10: of one variant keep the row with the largest n, then the earliest.
    table = table.with_columns(
        pl.format("{}:{}:{}:{}", "chrom", "pos", "ref", "alt").alias("variant_id")
    ).sort(["n", "row"], descending=[True, False], nulls_last=True)
    unique = table.unique(subset="variant_id", keep="first", maintain_order=True)
    if unique.height < table.height:
        counts["duplicate"] = table.height - unique.height

    # Step 11.
    order = pl.col("chrom").replace_strict(_CHROM_ORDER, return_dtype=pl.Int8)
    return unique.sort(order, "pos", "ref", "alt").select(M0_VARIANTS), counts


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads."""
    files = {"sumstats": ctx.cfg.input.sumstats, "genome": ctx.cfg.reference.genome}
    chain = ctx.cfg.reference.chain
    if ctx.cfg.input.build == "hg19" and chain is not None:
        files["chain"] = chain
    return files


def run(ctx: RunContext) -> StageRecord:
    """Write ``m0_variants.parquet`` and return the record, which the caller writes."""
    started = datetime.now(UTC)
    files = inputs(ctx)
    input_hashes = {name: sha256_file(path) for name, path in files.items()}
    raw = read_sumstats(files["sumstats"], ctx.cfg.input.columns)
    lifter = Lifter(files["chain"]) if "chain" in files else None
    table, counts = harmonize(raw, ctx.cfg.input, RefGenome(files["genome"]), lifter)
    ctx.write(OUTPUT, table, M0_VARIANTS)
    warnings = [f"excluded {reason}: {count}" for reason, count in sorted(counts.items())]
    for warning in warnings:
        ctx.log.info(warning)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=[OUTPUT],
        rows={OUTPUT: table.height},
        warnings=warnings,
        started=started,
    )
