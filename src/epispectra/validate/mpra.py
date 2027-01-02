"""V4: how often the variants of each PIP bin are confirmed by an MPRA. No verdict.

The MPRA table is prepared by its user and is not part of the repository or the bundle.
"""

import math
from collections.abc import Mapping, Sequence
from pathlib import Path

import polars as pl

from epispectra.panel.traits import HOLDOUT_CHROMS, VAL_CHROMS
from epispectra.validate.metrics import cluster_bootstrap, pip_bin_index, regions
from epispectra.validate.report import InputLoader, ItemResult, uses_backend

_N_BOOT = 2000
_SEED = 20270101
_MIN_N = 20
_HI, _LO = 0.5, 0.01
_METHODS = (("prior", "pip"), ("uniform", "alpha_uniform"))
_ALLELE_COLUMNS = ("chrom", "pos", "ref", "alt")
_NAMES = ("variant_id", *_ALLELE_COLUMNS, "emvar", "cell_type")
_VARIANT_ID = r"^chr([0-9]{1,2}|X|Y|M|MT):[1-9][0-9]*:[ACGT]+:[ACGT]+$"
_TRUTH = {
    **dict.fromkeys(("true", "t", "yes", "1"), True),
    **dict.fromkeys(("false", "f", "no", "0"), False),
}
_NOTE = "The cell types of the MPRA may differ from the cell-type groups of the traits."
_POPULATION = (
    "every variant of the windows of the kept loci of each run that the MPRA tested; a variant "
    "that is no candidate has PIP 0 (its PIP is below 0.001)"
)
_BINS: dict[str, type[pl.DataType]] = {
    "method": pl.String,
    "bin": pl.String,
    "n_tested": pl.Int64,
    "n_emvar": pl.Int64,
    "frac": pl.Float64,
    "sufficient": pl.Boolean,
}
_ENRICHMENT: dict[str, type[pl.DataType]] = {
    "method": pl.String,
    "enrichment": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "n_hi": pl.Int64,
    "n_lo": pl.Int64,
    "n_dropped": pl.Int64,
}


def check_mpra_columns(path: Path, columns: Mapping[str, str] | None = None) -> dict[str, str]:
    """The names in the file of the columns that ``load_mpra`` reads, from its header only.

    ``columns`` maps ``variant_id`` (or ``chrom``, ``pos``, ``ref``, ``alt``), ``emvar``
    and ``cell_type`` to the names in the file. A missing column is a ``ValueError``.
    """
    given = dict(columns or {})
    unknown = sorted(set(given) - set(_NAMES))
    if unknown:
        known = ", ".join(_NAMES)
        raise ValueError(f"unknown column name {', '.join(unknown)}; the names are {known}")
    names = {name: name for name in _NAMES} | given
    if path.suffix == ".parquet":
        header = pl.scan_parquet(path, glob=False).collect_schema().names()
    else:
        header = pl.read_csv(path, separator="\t", n_rows=0, infer_schema=False).columns
    absent = [names[n] for n in ("emvar", "cell_type") if names[n] not in header]
    if names["variant_id"] in header:
        wanted = ("variant_id", "emvar", "cell_type")
    elif "variant_id" not in given and all(names[n] in header for n in _ALLELE_COLUMNS):
        wanted = (*_ALLELE_COLUMNS, "emvar", "cell_type")
    else:
        absent.append(f"{names['variant_id']} (or {', '.join(names[n] for n in _ALLELE_COLUMNS)})")
        wanted = ()
    if absent:
        raise ValueError(f"{path.name} lacks the column {', '.join(absent)}")
    return {name: names[name] for name in wanted}


def load_mpra(
    path: Path,
    columns: Mapping[str, str] | None = None,
    cell_types: Sequence[str] | None = None,
    loader: InputLoader | None = None,
) -> pl.DataFrame:
    """``variant_id``, ``emvar`` (bool) and ``cell_type`` of a TSV (plain or gzip) or
    parquet table, without the rows of the cell types outside ``cell_types``.

    Without a ``loader`` the rows of chr8 and chr22 are dropped. A missing column, an ID
    that does not parse, an ``emvar`` that is not a truth value or a cell type of the list
    that the file lacks is a ``ValueError``. The error about a value names the column and
    the data row, not the value: ``emvar`` is the outcome, and the row may be held out.
    """
    names = check_mpra_columns(path, columns)
    if path.suffix == ".parquet":
        raw = pl.read_parquet(path, glob=False)
    else:
        raw = pl.read_csv(path, separator="\t", infer_schema=False)
    table = raw.select(pl.col(file).alias(name) for name, file in names.items())
    if "variant_id" not in table.columns:
        chrom = pl.col("chrom").cast(pl.String).str.strip_prefix("chr")
        alleles = (pl.col(n).cast(pl.String).str.to_uppercase() for n in ("ref", "alt"))
        table = table.with_columns(
            variant_id=pl.concat_str(
                pl.lit("chr") + chrom, pl.col("pos").cast(pl.String), *alleles, separator=":"
            )
        )
    table = table.select(
        pl.col("variant_id").cast(pl.String), "emvar", pl.col("cell_type").cast(pl.String)
    ).with_row_index("row", offset=1)  # of the data rows of the file
    bad = table.filter(~pl.col("variant_id").str.contains(_VARIANT_ID).fill_null(False))
    if bad.height:
        if "variant_id" in names:
            column = f"column {names['variant_id']}"
        else:
            column = f"columns {', '.join(names[n] for n in _ALLELE_COLUMNS)}"
        raise ValueError(
            f"{path.name}: {column}, data row {bad['row'][0]}: not a variant ID chr:pos:ref:alt"
        )
    if cell_types is not None:
        missing = sorted(set(cell_types) - set(table["cell_type"].drop_nulls().to_list()))
        if missing:
            raise ValueError(f"{path.name} has no row of the cell type {', '.join(missing)}")
    if cell_types is not None:
        table = table.filter(pl.col("cell_type").is_in(list(cell_types)))
    # Every row is checked, also the held-out ones, before those are dropped: a check with a
    # closed loader must find all that can be wrong, before a use of the hold-out is recorded.
    text = table["emvar"].cast(pl.String)
    truth = [None if v is None else _TRUTH.get(v.strip().lower()) for v in text.to_list()]
    if None in truth:
        row = table["row"][truth.index(None)]
        raise ValueError(
            f"{path.name}: column {names['emvar']}, data row {row}: not a truth value"
        )
    table = table.drop("row").with_columns(emvar=pl.Series(truth, dtype=pl.Boolean))
    return (loader or InputLoader()).rows(table, path.name)


def _key(column: str = "variant_id") -> pl.Expr:
    """The variant without the order of its two alleles."""
    parts = pl.col(column).str.split(":")
    first, second = parts.list.get(2, null_on_oob=True), parts.list.get(3, null_on_oob=True)
    swapped = pl.concat_str(
        parts.list.get(0), parts.list.get(1, null_on_oob=True), second, first, separator=":"
    )
    return pl.when(first > second).then(swapped).otherwise(pl.col(column)).alias("key")


def match_counts(variant_ids: pl.Series, mpra: pl.DataFrame) -> dict[str, int]:
    """How many variants of the MPRA are among ``variant_ids``, and how."""
    run = pl.DataFrame({"variant_id": variant_ids})
    keys = run.select(_key()).unique()
    as_written = mpra.join(run.unique(), on="variant_id", how="semi").select(_key()).unique()
    variants = mpra.select(_key()).unique()
    matched = variants.join(keys, on="key", how="semi")
    swapped = matched.join(as_written, on="key", how="anti")
    return {
        "variants": variants.height,
        "matched": matched.height,
        "matched only after swapping the alleles": swapped.height,
        "matched nothing": variants.height - matched.height,
    }


def _tested(posteriors: pl.DataFrame, mpra: pl.DataFrame) -> pl.DataFrame:
    """The rows of ``posteriors`` that the MPRA tested; true if true in any cell type."""
    truth = mpra.group_by(_key()).agg(pl.col("emvar").any())
    return posteriors.with_columns(_key()).join(
        truth, on="key", how="inner", maintain_order="left"
    )


def mpra_table(posteriors: pl.DataFrame, mpra: pl.DataFrame, min_n: int = _MIN_N) -> pl.DataFrame:
    """``method``, ``bin``, ``n_tested``, ``n_emvar``, ``frac``, ``sufficient``.

    The bins are those of the calibration. ``frac`` is null for a bin without a tested
    variant; ``sufficient`` says that a bin has at least ``min_n``.
    """
    tested = _tested(posteriors, mpra)
    emvar = tested["emvar"].to_numpy()
    rows: list[tuple[object, ...]] = []
    for method, column in _METHODS:
        member, labels = pip_bin_index(tested[column].to_numpy())
        for i, label in enumerate(labels):
            n = int((member == i).sum())
            confirmed = int(emvar[member == i].sum())
            rows.append((method, label, n, confirmed, confirmed / n if n else None, n >= min_n))
    return pl.DataFrame(rows, schema=_BINS, orient="row")


def _ratio(counts: pl.DataFrame) -> float:
    n_hi, e_hi, n_lo, e_lo = (int(counts[c].sum()) for c in ("n_hi", "e_hi", "n_lo", "e_lo"))
    if not n_hi or not n_lo or not e_lo:
        return math.nan
    return (e_hi / n_hi) / (e_lo / n_lo)


def mpra_enrichment(
    posteriors: pl.DataFrame,
    mpra: pl.DataFrame,
    hi: float = _HI,
    lo: float = _LO,
    n_boot: int = _N_BOOT,
    seed: int = _SEED,
) -> pl.DataFrame:
    """``method``, ``enrichment``, ``ci_low``, ``ci_high``, ``n_hi``, ``n_lo``, ``n_dropped``.

    The enrichment is the confirmed fraction of the tested variants with a PIP of at least
    ``hi`` over that of those below ``lo``; null if a group is empty or none below ``lo``
    is confirmed, and a bootstrap replicate like that is dropped. The clusters are the
    column ``cluster`` of ``posteriors`` if it has one, else ``locus_id``.
    """
    tested = _tested(posteriors, mpra)
    cluster = "cluster" if "cluster" in tested.columns else "locus_id"
    rows: list[tuple[object, ...]] = []
    for method, column in _METHODS:
        high, low = pl.col(column) >= hi, pl.col(column) < lo
        counts = tested.group_by(cluster, maintain_order=True).agg(
            n_hi=high.sum(),
            e_hi=(high & pl.col("emvar")).sum(),
            n_lo=low.sum(),
            e_lo=(low & pl.col("emvar")).sum(),
        )
        interval = cluster_bootstrap(counts, _ratio, cluster, n_boot, seed)
        point, ci_low, ci_high = (None if math.isnan(v) else v for v in interval)
        if point is None:
            ci_low = ci_high = None
        totals = (int(counts["n_hi"].sum()), int(counts["n_lo"].sum()))
        rows.append((method, point, ci_low, ci_high, *totals, interval.n_dropped))
    return pl.DataFrame(rows, schema=_ENRICHMENT, orient="row")


def _population(runs: Sequence[Path], loader: InputLoader) -> pl.DataFrame:
    """One row per (run, variant) of the windows: ``variant_id``, ``locus_id``, ``chrom``,
    ``pip``, ``alpha_uniform`` and ``cluster``.

    A cluster is a connected component of the union of the locus intervals of all runs.
    """
    windows: list[pl.DataFrame] = []
    loci: list[pl.DataFrame] = []
    for number, run in enumerate(runs):
        here = pl.lit(number).alias("run")
        own = loader.table(run / "m1_loci.parquet", ("locus_id", "chrom", "start", "end"))
        loci.append(own.with_columns(here))
        pip = loader.table(run / "m5_posterior.parquet").select("locus_id", "variant_id", "pip")
        table = loader.table(run / "m1_variants.parquet")
        windows.append(
            table.select("locus_id", "variant_id", "alpha_uniform")
            .join(pip, on=["locus_id", "variant_id"], how="left", validate="1:1")
            .with_columns(here, pl.col("pip").fill_null(0.0))
        )
    union = pl.concat(loci)
    names = regions(union["chrom"].to_list(), union["start"].to_list(), union["end"].to_list())
    union = union.with_columns(cluster=pl.Series(names, dtype=pl.String))
    return (
        pl.concat(windows)
        .join(union, on=["run", "locus_id"], how="left", validate="m:1", maintain_order="left")
        # A variant in two windows of a run is counted once; the two share a cluster.
        .group_by("run", "variant_id", maintain_order=True)
        .agg(pl.col("locus_id", "chrom", "cluster").first(), pl.col("pip", "alpha_uniform").max())
    )


def run_v4(
    mpra_path: Path,
    columns: Mapping[str, str],
    cell_types: Sequence[str] | None,
    runs: Sequence[Path],
    loader: InputLoader,
    run_notes: Mapping[str, str],
) -> ItemResult:
    """V4 on the concatenated windows of ``runs``.

    The tables are for the validation chromosomes; with the hold-out open there are the
    same ones once more for chr8 and chr22. ``run_notes`` are added to the notes.
    """
    mpra = load_mpra(mpra_path, columns, cell_types, loader)
    population = _population(runs, loader)
    sections: dict[str, pl.DataFrame] = {}
    notes = {"note": _NOTE, "population": _POPULATION, "cell types": "all of the file"}
    if cell_types is not None:
        notes["cell types"] = ", ".join(cell_types)
    scopes = [("", VAL_CHROMS)] + ([("_holdout", HOLDOUT_CHROMS)] if loader.holdout else [])
    for suffix, chroms in scopes:
        posteriors = population.filter(pl.col("chrom").is_in(chroms))
        inside = mpra.filter(pl.col("variant_id").str.extract(r"^([^:]+):").is_in(chroms))
        sections[f"v4_bins{suffix}"] = mpra_table(posteriors, inside)
        sections[f"v4_enrichment{suffix}"] = mpra_enrichment(posteriors, inside)
        counts = match_counts(posteriors["variant_id"], inside)
        for key, count in counts.items():
            label = "MPRA variants" if key == "variants" else f"MPRA variants {key}"
            notes[f"{label}{suffix}"] = str(count)
    notes |= {
        **run_notes,
        "chromosomes": ", ".join(VAL_CHROMS),
        "runs": str(len(runs)),
        "enrichment": f"PIP >= {_HI} over PIP < {_LO}",
        "bootstrap replicates": str(_N_BOOT),
        "seed": str(_SEED),
    }
    sections["v4_notes"] = pl.DataFrame({"key": list(notes), "value": list(notes.values())})
    return ItemResult(sections=sections, ag_output=uses_backend(runs))
