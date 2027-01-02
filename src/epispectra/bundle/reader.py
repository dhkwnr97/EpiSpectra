"""Read the tables of an annotation bundle.

Every ``start``/``end`` pair is a BED interval (0-based, half-open) and every ``pos``
is 1-based. A ``q_*`` column holds a quantile times 255 and is null where the group
has no biosample with that mark. Each table comes with the columns and types below.
"""

import difflib
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import polars as pl

from epispectra.bundle.manifest import BundleError, is_safe_name, load_manifest
from epispectra.core.theta import Theta, load_theta_frozen

_Schema = dict[str, pl.DataType | type[pl.DataType]]

_MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")

CCRE_SCHEMA: _Schema = {
    "ccre_idx": pl.UInt32,
    "ccre_id": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "ccre_class": pl.String,
}
GROUPS_SCHEMA: _Schema = {
    "group": pl.String,
    "family": pl.String,
    "curated": pl.Boolean,
    "description": pl.String,
    "n_biosamples": pl.UInt32,
    **{f"n_{mark}": pl.UInt32 for mark in _MARKS},
}
BIOSAMPLES_SCHEMA: _Schema = {
    "biosample_idx": pl.UInt16,
    "biosample_id": pl.String,
    "name": pl.String,
    "ontology_id": pl.String,
    "group": pl.String,
    **{f"has_{mark}": pl.Boolean for mark in _MARKS},
}
GROUP_SIGNAL_SCHEMA: _Schema = {
    "ccre_idx": pl.UInt32,
    "group": pl.String,
    **{f"q_{mark}": pl.UInt8 for mark in _MARKS},
}
TOP_BIOSAMPLES_SCHEMA: _Schema = {
    "ccre_idx": pl.UInt32,
    "rank": pl.UInt8,
    "biosample_idx": pl.UInt16,
    "q_access": pl.UInt8,
    "q_h3k27ac": pl.UInt8,
}
E2G_SCHEMA: _Schema = {
    "start": pl.Int64,
    "end": pl.Int64,
    "gene_id": pl.String,
    "biosample_idx": pl.UInt16,
    "score": pl.Float32,
}
GENES_SCHEMA: _Schema = {
    "gene_id": pl.String,
    "gene_symbol": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "strand": pl.String,
    "gene_type": pl.String,
}
TSS_SCHEMA: _Schema = {
    "gene_id": pl.String,
    "chrom": pl.String,
    "pos": pl.Int64,
    "strand": pl.String,
}
EXONS_SCHEMA: _Schema = {
    "gene_id": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "is_cds": pl.Boolean,
}
SPLICE_SITES_SCHEMA: _Schema = {
    "gene_id": pl.String,
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
}
MOTIFS_SCHEMA: _Schema = {
    "motif_id": pl.String,
    "tf_names": pl.List(pl.String),
    "length": pl.Int64,
    "offset": pl.Int64,
    "threshold": pl.Float64,
    "excluded": pl.Boolean,
}
COMPARTMENTS_SCHEMA: _Schema = {
    "chrom": pl.String,
    "start": pl.Int64,
    "end": pl.Int64,
    "group": pl.String,
    "compartment": pl.String,
}


class Bundle:
    """An annotation bundle in a directory.

    Opening it reads the manifest only and computes no checksums (``verify_bundle``
    does that). Every failure to read a file is a ``BundleError`` that names the file.
    """

    version: str
    doi: str | None

    def __init__(self, root: Path) -> None:
        self.root = root
        self._manifest = load_manifest(root)
        self.version = self._manifest.bundle_version
        self.doi = self._manifest.doi

    def _table(self, name: str, schema: _Schema, where: pl.Expr | None = None) -> pl.DataFrame:
        try:
            # Without glob=False a "[" in the bundle path would be read as a pattern.
            table = pl.scan_parquet(self.root / name, glob=False)
            if where is not None:
                table = table.filter(where)
            return table.select(pl.col(key).cast(dtype) for key, dtype in schema.items()).collect()
        except (OSError, pl.exceptions.PolarsError) as error:
            raise BundleError(f"{name}: cannot read ({type(error).__name__})") from error

    def groups(self) -> pl.DataFrame:
        return self._table("groups.parquet", GROUPS_SCHEMA)

    def resolve_groups(self, names: Sequence[str] | Literal["auto", "all"]) -> list[str]:
        """The group names to use: sorted, without repeats, each one in ``groups.parquet``.

        ``"auto"`` depends on the data and is resolved by context matching, not here.
        """
        if names == "all":
            return ["all"]
        if names == "auto":
            raise BundleError(
                "context.groups 'auto' needs the context-matching step, which chooses the "
                "group from the data; name the groups or use 'all'"
            )
        valid = sorted(self.groups()["group"].to_list())
        listing = f"valid names: {', '.join(valid)}"
        if isinstance(names, str):
            raise BundleError(f"groups must be a list of names, not {names!r}; {listing}")
        if not names:
            raise BundleError(f"no group is named; {listing}")
        unknown: list[str] = []
        for name in sorted(set(names) - set(valid)):
            close = difflib.get_close_matches(name, valid)
            hint = f" (did you mean {', '.join(close)}?)" if close else ""
            unknown.append(f"{name!r}{hint}")
        if unknown:
            raise BundleError(f"unknown group {', '.join(unknown)}; {listing}")
        return sorted(set(names))

    def biosamples(self) -> pl.DataFrame:
        return self._table("biosamples.parquet", BIOSAMPLES_SCHEMA)

    def ccre(self) -> pl.DataFrame:
        return self._table("ccre.parquet", CCRE_SCHEMA)

    def group_signal(self, groups: Sequence[str]) -> pl.DataFrame:
        """The signal rows of the named groups only."""
        # The filter goes into the scan: one group of a real bundle has about 1e6 rows.
        where = pl.col("group").is_in(self.resolve_groups(groups))
        return self._table("ccre_group_signal.parquet", GROUP_SIGNAL_SCHEMA, where)

    def top_biosamples(self) -> pl.DataFrame:
        return self._table("ccre_top_biosamples.parquet", TOP_BIOSAMPLES_SCHEMA)

    def e2g(self, chrom: str, start: int, end: int) -> pl.DataFrame:
        """The enhancer-gene links whose element overlaps ``[start, end)``.

        A chromosome for which the bundle has no link file gives an empty frame.
        """
        name = f"e2g_links/{chrom}.parquet"
        # A chrom that is not a plain file name has no link file either.
        plain = "/" not in chrom and is_safe_name(name)
        if not plain or (not (self.root / name).is_file() and name not in self._manifest.files):
            return pl.DataFrame(schema=E2G_SCHEMA)
        # A listed file that is gone fails here: no links would be a wrong answer.
        where = (pl.col("start") < end) & (pl.col("end") > start)
        return self._table(name, E2G_SCHEMA, where)

    def genes(self) -> pl.DataFrame:
        return self._table("genes.parquet", GENES_SCHEMA)

    def tss(self) -> pl.DataFrame:
        return self._table("tss.parquet", TSS_SCHEMA)

    def exons(self) -> pl.DataFrame:
        return self._table("exons.parquet", EXONS_SCHEMA)

    def splice_sites(self) -> pl.DataFrame:
        return self._table("splice_sites.parquet", SPLICE_SITES_SCHEMA)

    def motifs(self) -> pl.DataFrame:
        """One row per matrix of ``motifs/pwms.npz``."""
        return self._table("motifs/motifs.parquet", MOTIFS_SCHEMA)

    def compartments(self) -> pl.DataFrame | None:
        """The A/B compartment table, or None for a bundle without one."""
        name = "compartments.parquet"
        if not (self.root / name).is_file():
            return None
        return self._table(name, COMPARTMENTS_SCHEMA)

    def theta_frozen(self) -> Theta:
        name = "theta_frozen.json"
        try:
            return load_theta_frozen(self.root / name)
        # AttributeError: a list where an object belongs.
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
            raise BundleError(f"{name}: {type(error).__name__}: {_reason(error)}") from error

    def read_json(self, name: str) -> dict[str, Any]:
        """The object in a JSON file of the bundle."""
        try:
            data: object = json.loads((self.root / name).read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise BundleError(f"{name}: {type(error).__name__}: {_reason(error)}") from error
        if not isinstance(data, dict):
            raise BundleError(f"{name}: does not hold a JSON object")
        return cast(dict[str, Any], data)


def _reason(error: Exception) -> str:
    """The text of an error, without the full path that an ``OSError`` carries."""
    if isinstance(error, OSError):
        return error.strerror or "cannot read"
    return str(error)
