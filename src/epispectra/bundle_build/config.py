"""The configuration of a bundle build, and the recipe that a bundle carries.

The configuration is a YAML file beside the source list. It holds what the source list
cannot: which biosample a matrix column or a link file belongs to, the layout of the
source files and the parameters of the build. Its side tables are tab-separated files
with a header line; paths are relative to the configuration file.

The recipe (``build_recipe.json``) is the part of it that a rebuild of a component from
its sources needs, with the side tables resolved. It names sources by their
``accession_or_url`` and holds no path, no time and nothing about the build machine.
"""

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self, cast

import numpy as np
import polars as pl
import yaml
import zstandard
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from epispectra import __version__
from epispectra.bundle.download import is_https
from epispectra.bundle.manifest import RECIPE_NAME, REQUIRED_FILES, BundleError, covers
from epispectra.bundle_build.assemble import COMPONENT_PATHS, DEFAULT_OPTIONAL, NEVER_SHIPPED
from epispectra.bundle_build.biosamples import draft_groups
from epispectra.bundle_build.e2g import E2gLayout
from epispectra.bundle_build.signals import (
    BUILT_MARKS,
    MARKS,
    MatrixLayout,
    check_biosample_ids,
)
from epispectra.bundle_build.sources import Source, load_sources

RECIPE_SCHEMA = 1
_METADATA = ("biosample_id", "name", "ontology_id", "organ")
# Components that are made from exactly one source file.
_SINGLE_FILE = ("ccre", "genes", "motifs")
# The components that a step builds; the others of ``COMPONENT_PATHS`` have none yet.
BUILT_COMPONENTS = (*_SINGLE_FILE, "signals", "e2g")


class ConfigError(ValueError):
    """The build configuration, a side table or the source list is wrong."""


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# --- the parts that the configuration and the recipe share ----------------------------


class MatrixForm(_Model):
    """The fields of ``MatrixLayout`` that do not name a file."""

    key_kind: Literal["ccre", "rdhs"]
    key_column: int | None = None
    delimiter: str = MatrixLayout.delimiter
    missing: tuple[str, ...] = MatrixLayout.missing

    def layout(self, keys_file: Path | None, labels_file: Path | None) -> MatrixLayout:
        return MatrixLayout(
            key_kind=self.key_kind,
            key_column=self.key_column,
            keys_file=keys_file,
            labels_file=labels_file,
            delimiter=self.delimiter,
            missing=self.missing,
        )


class LinkColumns(_Model):
    """The header names of an rE2G file, as in ``E2gLayout``."""

    chrom: str = E2gLayout.chrom
    start: str = E2gLayout.start
    end: str = E2gLayout.end
    gene_id: str = E2gLayout.gene_id
    score: str = E2gLayout.score

    def layout(self) -> E2gLayout:
        return E2gLayout(**self.model_dump())


class _Matrix(_Model):
    """One matrix; ``source``, ``keys_file`` and ``labels_file`` name source rows."""

    source: str
    keys_file: str | None = None
    labels_file: str | None = None
    layout: MatrixForm

    @model_validator(mode="after")
    def _check_layout(self) -> Self:
        # MatrixLayout knows which fields go together; the paths do not matter here.
        keys = None if self.keys_file is None else Path(self.keys_file)
        labels = None if self.labels_file is None else Path(self.labels_file)
        self.layout.layout(keys, labels)
        return self

    def named_sources(self) -> list[str]:
        return [s for s in (self.source, self.keys_file, self.labels_file) if s is not None]


def _check_marks(marks: Sequence[str]) -> None:
    unknown = sorted(set(marks) - set(BUILT_MARKS))
    if unknown:
        raise ValueError(
            f"marks that are not built: {', '.join(unknown)}; the marks are {', '.join(BUILT_MARKS)}"
        )
    if not marks:
        raise ValueError("no matrix is named")


# --- the configuration file -----------------------------------------------------------


class MotifsConfig(_Model):
    release: str = Field(min_length=1)


class BiosamplesConfig(_Model):
    metadata: Path
    rules: Path


class MatrixConfig(_Matrix):
    columns: Path


class SignalsConfig(_Model):
    matrices: dict[str, MatrixConfig]
    top_k: int = Field(default=3, ge=1, le=255)
    delete_matrices: bool = False

    @field_validator("matrices")
    @classmethod
    def _marks(cls, matrices: dict[str, MatrixConfig]) -> dict[str, MatrixConfig]:
        _check_marks(list(matrices))
        return matrices


class E2gConfig(_Model):
    threshold: float = Field(allow_inf_nan=False)
    layout: LinkColumns = LinkColumns()
    files: Path


class BuildConfig(_Model):
    """The build configuration file."""

    version: str = Field(min_length=1)
    motifs: MotifsConfig
    biosamples: BiosamplesConfig
    signals: SignalsConfig
    e2g: E2gConfig
    optional: tuple[str, ...] = DEFAULT_OPTIONAL

    @field_validator("optional")
    @classmethod
    def _required_stay(cls, optional: tuple[str, ...]) -> tuple[str, ...]:
        # ``assemble`` refuses this too, but only after the hours of the other steps.
        both = [name for name in REQUIRED_FILES if covers(optional, name)]
        if both:
            raise ValueError(f"required files cannot be optional: {', '.join(both)}")
        return optional


# --- the recipe -----------------------------------------------------------------------


def library_versions() -> dict[str, str]:
    """The installed versions of the libraries that decide the bytes of the built files.

    Each step records them in its state; the recipe names those that the states agree on.

    polars writes the Parquet files, zstd compresses the signal files and NumPy writes
    the array of the motif matrices.
    """
    return {
        "numpy": np.__version__,
        "polars": pl.__version__,
        "zstd": ".".join(map(str, zstandard.ZSTD_VERSION)),  # the library, not its binding
    }


class MatrixRecipe(_Matrix):
    columns: dict[str, str]  # column label -> biosample_id


class SignalsRecipe(_Model):
    top_k: int = Field(ge=1, le=255)
    matrices: dict[str, MatrixRecipe]  # by mark

    @field_validator("matrices")
    @classmethod
    def _check(cls, matrices: dict[str, MatrixRecipe]) -> dict[str, MatrixRecipe]:
        _check_marks(list(matrices))
        check_biosample_ids(sorted({b for m in matrices.values() for b in m.columns.values()}))
        return matrices


class E2gRecipe(_Model):
    threshold: float = Field(allow_inf_nan=False)
    layout: LinkColumns
    files: dict[str, str]  # accession_or_url -> biosample_id


class Recipe(_Model):
    """Everything that a rebuild needs besides the source files and the shipped tables."""

    schema_number: Literal[1] = Field(default=RECIPE_SCHEMA, alias="schema")
    epispectra_version: str
    built_with: dict[str, str]  # library -> version, as in ``library_versions``
    motifs: MotifsConfig
    signals: SignalsRecipe
    e2g: E2gRecipe

    def text(self) -> str:
        """The content of ``build_recipe.json``; the same recipe gives the same text."""
        data = self.model_dump(mode="json", by_alias=True)
        return json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"


def _problems(error: ValidationError) -> str:
    return "; ".join(
        f"{'.'.join(map(str, item['loc'])) or 'top level'}: {item['msg']}"
        for item in error.errors()
    )


def load_recipe(bundle_dir: Path) -> Recipe:
    """Read the recipe of a bundle; a ``BundleError`` says why it cannot be used."""
    try:
        text = (bundle_dir / RECIPE_NAME).read_text(encoding="utf-8")
        data: object = json.loads(text)
    except FileNotFoundError as error:
        raise BundleError(f"{RECIPE_NAME}: not found in the bundle directory") from error
    except (OSError, ValueError) as error:
        raise BundleError(f"{RECIPE_NAME}: cannot read ({type(error).__name__})") from error
    schema = cast(dict[str, Any], data).get("schema") if isinstance(data, dict) else None
    if schema != RECIPE_SCHEMA:
        raise BundleError(
            f"{RECIPE_NAME}: schema {schema!r} is not supported; this EpiSpectra release "
            f"supports {RECIPE_SCHEMA}"
        )
    try:
        return Recipe.model_validate(data)
    except ValidationError as error:
        raise BundleError(f"{RECIPE_NAME}: {_problems(error)}") from error


# --- reading the configuration --------------------------------------------------------


@dataclass(frozen=True)
class BuildPlan:
    """A checked configuration with its side tables and the source list."""

    version: str
    optional: tuple[str, ...]
    delete_matrices: bool
    recipe: Recipe
    sources: dict[str, list[Source]]  # by component
    biosamples: pl.DataFrame
    groups: pl.DataFrame
    biosamples_hash: str  # of what the two tables are made from
    messages: tuple[str, ...]  # for the log


def read_config(path: Path) -> BuildConfig:
    """Read the YAML file alone, without its side tables."""
    try:
        data: object = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except OSError as error:
        raise ConfigError(f"{path.name}: cannot read ({error.strerror})") from error
    except (yaml.YAMLError, UnicodeError) as error:
        raise ConfigError(f"{path.name}: {error}") from error
    try:
        return BuildConfig.model_validate(data)
    except ValidationError as error:
        raise ConfigError(f"{path.name}: {_problems(error)}") from error


def _read_table(path: Path) -> tuple[list[str], list[tuple[int, list[str]]]]:
    """The header and the numbered rows of a side table. Blank lines are skipped."""
    try:
        lines = path.read_text(encoding="utf-8-sig").split("\n")
    except (OSError, UnicodeError) as error:
        raise ConfigError(f"{path.name}: cannot read ({type(error).__name__})") from error
    header = [name.strip() for name in lines[0].split("\t")]
    rows: list[tuple[int, list[str]]] = []
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) != len(header):
            raise ConfigError(
                f"{path.name}: line {number}: {len(fields)} fields, expected {len(header)}"
            )
        rows.append((number, fields))
    return header, rows


def _read_map(path: Path, key: str, known: set[str]) -> dict[str, str]:
    """A two-column table ``key``, ``biosample_id``; every id has to be in ``known``."""
    header, rows = _read_table(path)
    if header != [key, "biosample_id"]:
        raise ConfigError(f"{path.name}: the header has to be the two columns {key}, biosample_id")
    found: dict[str, str] = {}
    for number, (name, biosample_id) in rows:
        where = f"{path.name}: line {number}"
        if not name or not biosample_id:
            raise ConfigError(f"{where}: an empty field")
        if name in found:
            raise ConfigError(f"{where}: {name!r} is listed twice")
        if biosample_id not in known:
            raise ConfigError(f"{where}: biosample_id {biosample_id!r} is not in the metadata")
        found[name] = biosample_id
    if not found:
        raise ConfigError(f"{path.name}: no row")
    return found


def _read_columns(path: Path, known: set[str]) -> dict[str, str]:
    columns = _read_map(path, "label", known)
    label_of: dict[str, str] = {}
    for label, biosample_id in columns.items():
        other = label_of.setdefault(biosample_id, label)
        if other != label:
            raise ConfigError(
                f"{path.name}: {other!r} and {label!r} both map to {biosample_id!r}; keep one"
            )
    return columns


def _read_metadata(path: Path) -> dict[str, dict[str, str]]:
    """The metadata rows by biosample id, still without the marks."""
    header, rows = _read_table(path)
    missing = [name for name in _METADATA if name not in header]
    if missing:
        raise ConfigError(f"{path.name}: missing column {', '.join(missing)}")
    if len(set(header)) != len(header):
        raise ConfigError(f"{path.name}: repeated column")
    unknown = [n for n in header if n.startswith("has_") and n.removeprefix("has_") not in MARKS]
    if unknown:
        raise ConfigError(f"{path.name}: {', '.join(unknown)} names no mark")
    found: dict[str, dict[str, str]] = {}
    for number, fields in rows:
        row = dict(zip(header, fields, strict=True))
        biosample_id = row["biosample_id"]
        for name in ("biosample_id", "name", "ontology_id"):
            if not row[name]:
                raise ConfigError(f"{path.name}: line {number}: {name} is empty")
        if biosample_id in found:
            raise ConfigError(
                f"{path.name}: line {number}: biosample_id {biosample_id!r} is listed twice"
            )
        found[biosample_id] = row
    if not found:
        raise ConfigError(f"{path.name}: no row")
    return found


def _with_marks(
    name: str, metadata: dict[str, dict[str, str]], marks: Mapping[str, set[str]]
) -> pl.DataFrame:
    """The table ``draft_groups`` expects. Flags that the metadata states have to agree."""
    rows: list[dict[str, object]] = []
    for biosample_id, row in metadata.items():
        flags: dict[str, bool] = {}
        for mark in MARKS:
            column = f"has_{mark}"
            flags[column] = biosample_id in marks.get(mark, set())
            stated = row.get(column)
            if stated is not None and stated.lower() != str(flags[column]).lower():
                raise ConfigError(
                    f"{name}: {biosample_id}: {column} is {stated!r}, but the column maps "
                    f"of the matrices say {str(flags[column]).lower()}"
                )
        rows.append({**{c: row[c] or None for c in _METADATA}, **flags})
    text = dict.fromkeys(_METADATA, pl.String)
    flag = {f"has_{mark}": pl.Boolean for mark in MARKS}
    return pl.DataFrame(rows, schema={**text, **flag})


def _by_component(sources: Path) -> dict[str, list[Source]]:
    try:
        rows = load_sources(sources)
    except OSError as error:
        raise ConfigError(f"{sources.name}: cannot read ({error.strerror})") from error
    except ValueError as error:
        raise ConfigError(str(error)) from error
    found: dict[str, list[Source]] = {}
    for row in rows:
        found.setdefault(row.component, []).append(row)
    unknown = sorted(set(found) - set(COMPONENT_PATHS) - {NEVER_SHIPPED})
    if unknown:
        raise ConfigError(f"{sources.name}: unknown component {', '.join(unknown)}")
    for component in sorted(set(found) - set(BUILT_COMPONENTS) - {NEVER_SHIPPED}):
        raise ConfigError(
            f"{sources.name}: {len(found[component])} rows of component {component!r}, which "
            "this version has no step for; take them out"
        )
    for component in _SINGLE_FILE:
        if len(found.get(component, [])) != 1:
            raise ConfigError(
                f"{sources.name}: {len(found.get(component, []))} rows of component "
                f"{component!r}, expected 1"
            )
    for component in BUILT_COMPONENTS:
        seen: set[str] = set()
        for row in found.get(component, []):
            url = row.accession_or_url
            if not is_https(url):  # the text is not repeated: it may hold a password
                raise ConfigError(
                    f"{sources.name}: {row.source}: accession_or_url is not an https:// URL "
                    "without user name"
                )
            if url in seen:
                raise ConfigError(f"{sources.name}: {url} is listed twice for {component!r}")
            seen.add(url)
    return found


def _check_named(config: BuildConfig, name: str, sources: dict[str, list[Source]]) -> list[str]:
    """Check the source rows that the matrices name; return the unused ones."""
    component_of = {r.accession_or_url: c for c, rows in sources.items() for r in rows}
    signals = {row.accession_or_url for row in sources.get("signals", [])}
    used: set[str] = set()
    matrices: set[str] = set()
    for mark, matrix in config.signals.matrices.items():
        for url in matrix.named_sources():
            if url not in signals:
                other = component_of.get(url)
                problem = (
                    "is not in the source list"
                    if other is None
                    else f"is a source of component {other!r}, not 'signals'"
                )
                raise ConfigError(f"{name}: signals.matrices.{mark}: {url} {problem}")
        if matrix.source in matrices:  # a keys or labels file may serve several marks
            raise ConfigError(f"{name}: signals.matrices.{mark}: {matrix.source} is named twice")
        matrices.add(matrix.source)
        used.update(matrix.named_sources())
    return sorted(signals - used)


def _check_files(table: Path, files: Mapping[str, str], rows: Sequence[Source]) -> None:
    """Every rE2G source row has a line in the table, and the other way round."""
    listed = {row.accession_or_url for row in rows}
    without = sorted(listed - set(files))
    if without:
        raise ConfigError(
            f"{table.name}: no line for {len(without)} e2g source rows: {', '.join(without[:3])}"
        )
    unknown = sorted(set(files) - listed)
    if unknown:
        raise ConfigError(
            f"{table.name}: {len(unknown)} lines name no e2g source row: {', '.join(unknown[:3])}"
        )


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_plan(config_path: Path, sources_path: Path, version: str | None = None) -> BuildPlan:
    """Read and check the configuration, its side tables and the source list.

    Nothing is downloaded. Every problem is a ``ConfigError``. ``version`` overrides the
    one of the configuration.
    """
    config = read_config(config_path)
    if version is not None and not version.strip():
        raise ConfigError("the bundle version is empty")
    sources = _by_component(sources_path)
    unused = _check_named(config, config_path.name, sources)

    directory = config_path.parent
    metadata_path = directory / config.biosamples.metadata
    rules_path = directory / config.biosamples.rules
    metadata = _read_metadata(metadata_path)
    known = set(metadata)
    columns = {
        mark: _read_columns(directory / matrix.columns, known)
        for mark, matrix in config.signals.matrices.items()
    }
    files_path = directory / config.e2g.files
    files = _read_map(files_path, "accession_or_url", known)
    _check_files(files_path, files, sources.get("e2g", []))

    marks = {mark: set(labels.values()) for mark, labels in columns.items()}
    try:
        check_biosample_ids(metadata)
        biosamples, groups = draft_groups(
            _with_marks(metadata_path.name, metadata, marks), rules_path
        )
        rules_hash = _sha256(rules_path)
    except ConfigError:
        raise
    except OSError as error:
        raise ConfigError(f"{rules_path.name}: cannot read ({error.strerror})") from error
    except (ValueError, yaml.YAMLError) as error:
        raise ConfigError(str(error)) from error

    recipe = Recipe(
        epispectra_version=__version__,
        built_with={},  # ``assemble`` takes them from the steps that wrote the files
        motifs=config.motifs,
        signals=SignalsRecipe(
            top_k=config.signals.top_k,
            matrices={
                mark: MatrixRecipe(
                    source=matrix.source,
                    keys_file=matrix.keys_file,
                    labels_file=matrix.labels_file,
                    layout=matrix.layout,
                    columns=columns[mark],
                )
                for mark, matrix in config.signals.matrices.items()
            },
        ),
        e2g=E2gRecipe(threshold=config.e2g.threshold, layout=config.e2g.layout, files=files),
    )
    with_signal = set[str]().union(*marks.values())
    with_links = set(files.values())
    messages = [
        f"{len(known)} biosamples: {len(with_signal - with_links)} with signals only, "
        f"{len(with_links - with_signal)} with links only, "
        f"{len(with_signal & with_links)} with both, "
        f"{len(known - with_signal - with_links)} with neither"
    ]
    if unused:
        messages.append(f"signals sources that no matrix names: {', '.join(unused)}")
    return BuildPlan(
        version=version or config.version,
        optional=config.optional,
        delete_matrices=config.signals.delete_matrices,
        recipe=recipe,
        sources=sources,
        biosamples=biosamples,
        groups=groups,
        biosamples_hash=hashlib.sha256(
            json.dumps(
                [
                    _sha256(metadata_path),
                    rules_hash,
                    {mark: sorted(ids) for mark, ids in marks.items()},
                ],
                sort_keys=True,
            ).encode()
        ).hexdigest(),
        messages=tuple(messages),
    )
