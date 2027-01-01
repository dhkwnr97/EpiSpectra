"""The traits of the panel, the input files that go with them and the panel conditions."""

import csv
import math
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Literal, cast, get_args

import yaml

from epispectra.core.abf import TraitType

_AUTOSOMES = tuple(f"chr{i}" for i in range(1, 23))
HOLDOUT_CHROMS = ("chr8", "chr22")
EST_CHROMS: tuple[str, ...] = _AUTOSOMES[::2]  # the odd autosomes
VAL_CHROMS: tuple[str, ...] = tuple(c for c in _AUTOSOMES[1::2] if c not in HOLDOUT_CHROMS)

# The conditions of the panel (design spec).
MIN_TRAITS = 10
MIN_LOCI = 1000
MIN_FAMILIES = 3
MIN_LOCI_PER_TRAIT = 20
REQUIRED_ANCESTRY = "EAS"

_EXTRA_COLUMNS = ("n_gws_loci_reported", "meets_conditions")
_BUILDS: dict[str, Literal["hg19", "hg38"]] = {
    "GRCh37": "hg19",
    "hg19": "hg19",
    "GRCh38": "hg38",
    "hg38": "hg38",
}


@dataclass(frozen=True)
class PanelTrait:
    """One GWAS of the panel."""

    trait_id: str
    trait_name: str
    ancestry: str
    accession: str
    url: str
    license: str
    trait_type: TraitType
    n_total: float
    case_fraction: float | None
    build: Literal["hg19", "hg38"]
    context_groups: tuple[str, ...]
    group_rationale: str
    reference_doi: str


TRAIT_COLUMNS: tuple[str, ...] = tuple(field.name for field in fields(PanelTrait))


def _read_tsv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of a tab-separated file without quoting."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = [row for row in csv.reader(handle, delimiter="\t", quoting=csv.QUOTE_NONE) if row]
    if not lines:
        raise ValueError(f"{path.name} is empty")
    header = [name.strip() for name in lines[0]]
    if len(set(header)) != len(header):
        raise ValueError(f"{path.name}: a column name is repeated")
    for number, row in enumerate(lines[1:], 1):
        if len(row) != len(header):
            raise ValueError(f"{path.name}: data row {number} does not have {len(header)} fields")
    return header, [
        {name: value.strip() for name, value in zip(header, row, strict=True)} for row in lines[1:]
    ]


def _number(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise ValueError(f"{what} is not a number: {text!r}") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"{what} must be a positive number: {text!r}")
    return value


def _trait(row: Mapping[str, str], where: str) -> PanelTrait:
    meets = row.get("meets_conditions")
    if meets is not None and meets != "yes":
        raise ValueError(f"{where}: meets_conditions is {meets!r}, not 'yes'")
    if row["trait_type"] not in get_args(TraitType):
        raise ValueError(f"{where}: unknown trait_type {row['trait_type']!r}")
    if row["build"] not in _BUILDS:
        raise ValueError(f"{where}: unknown build {row['build']!r}")
    groups = tuple(g.strip() for g in row["context_groups"].split(";") if g.strip())
    if not groups:
        raise ValueError(f"{where}: context_groups is empty")
    case_fraction = None
    if row["case_fraction"]:
        case_fraction = _number(row["case_fraction"], f"{where}: case_fraction")
        if case_fraction >= 1:
            raise ValueError(f"{where}: case_fraction must be below 1")
    return PanelTrait(
        trait_id=row["trait_id"],
        trait_name=row["trait_name"],
        ancestry=row["ancestry"],
        accession=row["accession"],
        url=row["url"],
        license=row["license"],
        trait_type=cast(TraitType, row["trait_type"]),
        n_total=_number(row["n_total"], f"{where}: n_total"),
        case_fraction=case_fraction,
        build=_BUILDS[row["build"]],
        context_groups=groups,
        group_rationale=row["group_rationale"],
        reference_doi=row["reference_doi"],
    )


def load_panel_traits(path: Path) -> list[PanelTrait]:
    """Read the trait table: the fields of ``PanelTrait`` as tab-separated columns.

    The columns ``n_gws_loci_reported`` and ``meets_conditions`` of the candidate list
    may be there too. A row that cannot be used is a ``ValueError`` that names it.
    """
    header, rows = _read_tsv(path)
    missing = [name for name in TRAIT_COLUMNS if name not in header]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    unknown = [name for name in header if name not in (*TRAIT_COLUMNS, *_EXTRA_COLUMNS)]
    if unknown:
        raise ValueError(f"{path.name} has unknown columns: {', '.join(unknown)}")
    traits: list[PanelTrait] = []
    seen: set[str] = set()
    for number, row in enumerate(rows, 1):
        trait_id = row["trait_id"]
        where = f"{path.name}: row {number} ({trait_id or 'no trait_id'})"
        if not trait_id:
            raise ValueError(f"{where}: trait_id is empty")
        if trait_id in seen:
            raise ValueError(f"{where}: trait_id is repeated")
        seen.add(trait_id)
        traits.append(_trait(row, where))
    if not traits:
        raise ValueError(f"{path.name} holds no trait")
    return traits


def check_panel_conditions(
    traits: Sequence[PanelTrait],
    n_loci_est: Mapping[str, int],
    family_of: Mapping[str, str],
    reference_trait: str,
) -> list[str]:
    """One sentence per violated condition; empty if the panel may be used.

    ``n_loci_est`` counts the estimation loci of each ``trait_id`` (absent means 0) and
    ``family_of`` maps a context group to its family. The family ``all`` is not a
    cell-type family. ``reference_trait`` is compared, ignoring case, with the name and
    the ID of every trait.
    """
    unknown = sorted({g for t in traits for g in t.context_groups} - set(family_of))
    if unknown:
        raise ValueError(f"no family is known for the groups: {', '.join(unknown)}")
    violations: list[str] = []
    if len(traits) < MIN_TRAITS:
        violations.append(f"the panel has {len(traits)} traits, at least {MIN_TRAITS} are needed")
    counts = {t.trait_id: n_loci_est.get(t.trait_id, 0) for t in traits}
    total = sum(counts.values())
    if total < MIN_LOCI:
        violations.append(f"the panel has {total} estimation loci, at least {MIN_LOCI} are needed")
    families = sorted({family_of[g] for t in traits for g in t.context_groups} - {"all"})
    if len(families) < MIN_FAMILIES:
        violations.append(
            f"the panel covers {len(families)} cell-type families, "
            f"at least {MIN_FAMILIES} are needed"
        )
    short = [f"{name} ({n})" for name, n in counts.items() if n < MIN_LOCI_PER_TRAIT]
    if short:
        violations.append(
            f"traits with fewer than {MIN_LOCI_PER_TRAIT} estimation loci: {', '.join(short)}"
        )
    if not Counter(t.ancestry for t in traits)[REQUIRED_ANCESTRY]:
        violations.append(f"the panel has no {REQUIRED_ANCESTRY} trait")
    wanted = reference_trait.strip().casefold()
    same = [
        t.trait_id for t in traits if wanted in (t.trait_name.casefold(), t.trait_id.casefold())
    ]
    if same:
        violations.append(f"the panel holds the reference trait: {', '.join(same)}")
    return violations


def load_controls(path: Path) -> list[tuple[str, int, int]]:
    """The windows to leave out, from a table with ``chrom``, ``start``, ``end``, ``name``.

    ``start`` and ``end`` are a BED interval (0-based, half-open).
    """
    header, rows = _read_tsv(path)
    missing = [name for name in ("chrom", "start", "end", "name") if name not in header]
    if missing:
        raise ValueError(f"{path.name} is missing columns: {', '.join(missing)}")
    windows: list[tuple[str, int, int]] = []
    for number, row in enumerate(rows, 1):
        where = f"{path.name}: row {number}"
        chrom = row["chrom"]
        # "1" instead of "chr1" would silently exclude nothing.
        if not chrom.startswith("chr"):
            raise ValueError(f"{where}: chrom must be of the form chr1, not {chrom!r}")
        try:
            start, end = int(row["start"]), int(row["end"])
        except ValueError:
            raise ValueError(f"{where}: start and end must be integers") from None
        if not 0 <= start < end:
            raise ValueError(f"{where}: start and end must satisfy 0 <= start < end")
        windows.append((chrom, start, end))
    return windows


def find_sumstats(directory: Path, trait_id: str) -> Path:
    """The one file of ``directory`` named ``<trait_id>.*``, not counting ``<trait_id>.yaml``."""
    found = sorted(
        path
        for path in directory.iterdir()
        if path.name.startswith(f"{trait_id}.")
        and path.name != f"{trait_id}.yaml"
        and path.is_file()
    )
    if len(found) != 1:
        names = ", ".join(path.name for path in found) or "none"
        raise ValueError(
            f"trait {trait_id}: one summary statistics file {trait_id}.* is needed, found {names}"
        )
    return found[0]


def _description(directory: Path, trait_id: str) -> dict[str, object]:
    """The content of the optional ``<trait_id>.yaml``; empty if there is no such file.

    It reads like the ``input`` section of a run config: ``columns:`` with standard
    names as keys and the names in the summary statistics as values. It may state the
    ``build:`` of the file, and ``source:``, where ``panel fetch`` took the file from.
    """
    path = directory / f"{trait_id}.yaml"
    if not path.is_file():
        return {}
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        top = cast("dict[str, object]", data)
        if set(top) <= {"columns", "build", "source"} and isinstance(top.get("columns"), dict):
            return top
    raise ValueError(
        f"{path.name}: must hold a mapping named columns, and beside it build and source only"
    )


def load_columns(directory: Path, trait_id: str) -> dict[str, str]:
    """The column names of a trait's file, from its ``<trait_id>.yaml``, if there is one."""
    columns = _description(directory, trait_id).get("columns", {})
    pairs = cast("dict[object, object]", columns)
    return {str(key): str(value) for key, value in pairs.items()}


def load_build(directory: Path, trait_id: str) -> Literal["hg19", "hg38"] | None:
    """The genome build that ``<trait_id>.yaml`` states for the file, or None."""
    described = _description(directory, trait_id)
    if "build" not in described:
        return None
    build = described["build"]
    if not isinstance(build, str) or build not in _BUILDS:
        raise ValueError(
            f"{trait_id}.yaml: unknown build {build!r}; one of {', '.join(_BUILDS)} is needed"
        )
    return _BUILDS[build]
