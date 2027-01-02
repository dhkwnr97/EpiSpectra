"""``bundle_manifest.json``: the bundle version, its compatibility and the file checksums.

File names in the manifest are paths relative to the bundle root, with forward slashes.
A manifest with a name that could lead out of the root is refused as a whole, because
it may come from a download.
An ``optional`` entry names a file that may be absent; one that ends in ``/`` covers
every file below that directory. It may not cover a required file.

A usable bundle holds ``REQUIRED_FILES``, and ``PANEL_FILES`` too when
``theta_frozen.json`` says that its local weights come from a panel. A component that
may not be redistributed is not in the download: ``fetch_from_source`` names it, the
paths it produces and its source files, and ``build_recipe.json``, which has to be
shipped then, says how they are built. The files that are then built locally are listed
in ``local_files.json``, which has the form of ``files``.
"""

import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any, Self, cast

from pydantic import (
    BaseModel,
    ConfigDict,
    TypeAdapter,
    ValidationError,
    field_validator,
    model_validator,
)

from epispectra.provenance import sha256_file

SUPPORTED_BUNDLE_MAJOR = 2
MANIFEST_NAME = "bundle_manifest.json"
LOCAL_FILES_NAME = "local_files.json"
RECIPE_NAME = "build_recipe.json"
# What a bundle has to hold as well when its local weights come from a panel.
PANEL_FILES: tuple[str, ...] = (
    "panel/panel_report.md",
    "panel/panel_traits.tsv",
    "panel/per_trait.tsv",
)
# A name that ends in "/" asks for at least one ``<chrom>.parquet`` in that directory.
REQUIRED_FILES: tuple[str, ...] = (
    "ccre.parquet",
    "ccre_group_signal.parquet",
    "ccre_top_biosamples.parquet",
    "groups.parquet",
    "biosamples.parquet",
    "genes.parquet",
    "tss.parquet",
    "exons.parquet",
    "splice_sites.parquet",
    "theta_frozen.json",
    "motifs/motifs.parquet",
    "motifs/pwms.npz",
    "motifs/release.json",
    "e2g_links/",
)


class BundleError(Exception):
    """The bundle cannot be used, or a request names something it does not hold."""


def is_safe_name(name: str) -> bool:
    """Whether ``name`` stays below the directory that it is joined to, on any system.

    A backslash and a colon are refused because Windows reads them as a separator, a
    drive or a UNC path. Windows also drops trailing dots and spaces of a segment, so
    a segment of nothing else counts as ``.`` or ``..``.
    """
    if "\\" in name or ":" in name:
        return False
    return all(segment.rstrip(". ") for segment in name.split("/"))


def backend_outputs(names: Iterable[str]) -> list[str]:
    """The ``names`` with a segment that is named like an output of the sequence model.

    Every such file of a run starts with ``m2_``; none of them may be in a bundle.
    """
    return [
        name
        for name in names
        if any(segment.lower().startswith("m2_") for segment in name.split("/"))
    ]


def _check_name(name: str, path: str) -> None:
    if not is_safe_name(path):
        raise ValueError(f"{name!r} is not a relative path inside the bundle")


class BundleFile(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    sha256: str
    bytes: int


class SourceFile(BaseModel):
    """One row of the source list of a component that is built locally."""

    model_config = ConfigDict(strict=True, frozen=True)

    source: str
    url: str
    assembly: str
    file_format: str
    bytes: int
    sha256: str | None = None


class FetchComponent(BaseModel):
    """A component that is not shipped; a path that ends in ``/`` is a directory."""

    model_config = ConfigDict(strict=True, frozen=True)

    component: str
    paths: list[str]
    sources: list[SourceFile]

    @field_validator("paths")
    @classmethod
    def _check_paths(cls, paths: list[str]) -> list[str]:
        for path in paths:
            _check_name(path, path.removesuffix("/"))
        return paths


class BundleManifest(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    bundle_version: str
    schema_major: int
    doi: str | None
    created: str
    files: dict[str, BundleFile]
    optional: list[str]
    notes: list[str]
    fetch_from_source: list[FetchComponent] = []

    @field_validator("files")
    @classmethod
    def _check_file_names(cls, files: dict[str, BundleFile]) -> dict[str, BundleFile]:
        for name in files:
            _check_name(name, name)
        return files

    @field_validator("optional")
    @classmethod
    def _check_optional_names(cls, entries: list[str]) -> list[str]:
        for entry in entries:
            _check_name(entry, entry.removesuffix("/"))  # "dir/" names a directory
        return entries

    @model_validator(mode="after")
    def _check_required_are_not_optional(self) -> Self:
        # An optional file may be absent without being a problem, which a required one
        # may not. ``optional`` itself is looked at too: a fetched component lists no file.
        names = {*self.files, *self.optional, *REQUIRED_FILES}
        both = sorted(n for n in names if self.is_optional(n) and covers(REQUIRED_FILES, n))
        if both:
            raise ValueError(f"required files cannot be optional: {', '.join(both)}")
        return self

    def is_optional(self, name: str) -> bool:
        """Whether the file may be absent from a bundle."""
        return covers(self.optional, name)

    def is_fetched(self, name: str) -> bool:
        """Whether the file is built from its source instead of being shipped."""
        return any(covers(component.paths, name) for component in self.fetch_from_source)


def covers(entries: Iterable[str], name: str) -> bool:
    """Whether ``name`` is one of ``entries`` or lies below one that ends in ``/``."""
    return any(
        name == entry or (entry.endswith("/") and name.startswith(entry)) for entry in entries
    )


def _holds(names: Iterable[str], required: str) -> bool:
    """Whether ``names`` satisfy one entry of ``REQUIRED_FILES``."""
    if not required.endswith("/"):
        return required in names
    return any(
        name.startswith(required)
        and name.endswith(".parquet")
        and "/" not in name.removeprefix(required)
        for name in names
    )


def _is_there(root: Path, required: str) -> bool:
    if not required.endswith("/"):
        return (root / required).is_file()
    return any(path.is_file() for path in (root / required).glob("*.parquet"))


def load_manifest(root: Path) -> BundleManifest:
    """Read the manifest of the bundle in ``root``.

    The major version is checked first, so that a bundle of another major is reported
    as such even when the rest of its manifest has a different form.
    """
    try:
        text = (root / MANIFEST_NAME).read_text(encoding="utf-8")
        data: object = json.loads(text)
    except FileNotFoundError as error:
        raise BundleError(f"{MANIFEST_NAME}: not found in the bundle directory") from error
    except (OSError, ValueError) as error:
        raise BundleError(f"{MANIFEST_NAME}: cannot read ({type(error).__name__})") from error
    if isinstance(data, dict):
        major = cast(dict[str, Any], data).get("schema_major")
        if isinstance(major, int) and major != SUPPORTED_BUNDLE_MAJOR:
            raise BundleError(
                f"{MANIFEST_NAME}: bundle major {major} is not supported; "
                f"this EpiSpectra release supports {SUPPORTED_BUNDLE_MAJOR}"
            )
    try:
        return BundleManifest.model_validate_json(text)
    except ValidationError as error:
        problems = "; ".join(
            f"{'.'.join(map(str, item['loc'])) or 'top level'}: {item['msg']}"
            for item in error.errors()
        )
        raise BundleError(f"{MANIFEST_NAME}: {problems}") from error


def _file_problem(path: Path, expected: BundleFile, checksums: bool) -> str | None:
    """What is wrong with one file that is there, or None."""
    size = path.stat().st_size
    if size != expected.bytes:
        return f"size differs (expected {expected.bytes} bytes, found {size})"
    if checksums and sha256_file(path) != expected.sha256:
        return "sha256 differs"
    return None


_FILES = TypeAdapter(dict[str, BundleFile])


def load_local_files(root: Path) -> dict[str, BundleFile]:
    """The entries of ``local_files.json``, or none when there is no such file."""
    try:
        text = (root / LOCAL_FILES_NAME).read_text(encoding="utf-8")
        files = _FILES.validate_json(text, strict=True)
    except FileNotFoundError:
        return {}
    except ValidationError as error:
        raise BundleError(
            f"{LOCAL_FILES_NAME}: not a list of files with sha256 and bytes"
        ) from error
    except (OSError, ValueError) as error:
        raise BundleError(f"{LOCAL_FILES_NAME}: cannot read ({type(error).__name__})") from error
    for name in files:
        if not is_safe_name(name):
            raise BundleError(
                f"{LOCAL_FILES_NAME}: {name!r} is not a relative path inside the bundle"
            )
    return files


def _listed_problem(
    root: Path, name: str, expected: BundleFile, manifest: BundleManifest, checksums: bool
) -> str | None:
    path = root / name
    try:
        if path.is_file():
            return _file_problem(path, expected, checksums)
        return None if manifest.is_optional(name) else "missing"
    except OSError as error:  # the message of the error would hold the full path
        return f"unreadable ({type(error).__name__})"


def _required_problem(
    root: Path, required: str, manifest: BundleManifest, complete: bool
) -> str | None:
    """What is wrong with one required name, apart from the checks of listed files."""
    if _holds(manifest.files, required):
        return None
    if not manifest.is_fetched(required):
        return "not listed in the manifest"
    try:
        if not complete or _is_there(root, required):
            return None
    except OSError as error:
        return f"unreadable ({type(error).__name__})"
    return "not built yet; build it from its source with `epispectra bundle fetch`"


def _recipe_problem(root: Path, manifest: BundleManifest) -> str | None:
    """What is wrong with the recipe of a bundle that has components to build."""
    if not manifest.fetch_from_source:
        return None
    if RECIPE_NAME not in manifest.files:
        return "not listed in the manifest, but fetch_from_source cannot be built without it"
    return None if (root / RECIPE_NAME).is_file() else "missing"


def _panel_problems(root: Path, manifest: BundleManifest) -> list[tuple[str, str]]:
    """The panel files that are lacking, if the local weights come from a panel."""
    try:
        theta = json.loads((root / "theta_frozen.json").read_text(encoding="utf-8"))
        if theta["source"]["local"] != "panel":
            return []
    except (OSError, ValueError, KeyError, TypeError):  # reported as a required file
        return []
    return [
        (name, "missing" if name in manifest.files else "not listed in the manifest")
        for name in PANEL_FILES
        if name not in manifest.files or not (root / name).is_file()
    ]


def identity_files(root: Path) -> dict[str, Path]:
    """The files whose content tells one bundle from another, by the name a run records.

    ``local_files.json`` is one of them when there is one: the manifest does not cover
    the files that were built locally.
    """
    files = {"bundle_manifest": root / MANIFEST_NAME}
    if (root / LOCAL_FILES_NAME).exists():
        files["bundle_local_files"] = root / LOCAL_FILES_NAME
    return files


def verify_bundle(root: Path, checksums: bool = True, *, complete: bool = True) -> list[str]:
    """Check the files of a bundle and return one ``name: reason`` per problem.

    An empty list means that the bundle is usable. With ``checksums=False`` only the
    presence and size of each file are checked. With ``complete=False`` a component
    that is built from its source may still be missing, as right after a download.
    """
    try:
        manifest = load_manifest(root)
    except BundleError as error:
        return [str(error)]
    problems: list[tuple[str, str]] = []
    files = dict(manifest.files)
    try:
        local = load_local_files(root)
    except BundleError as error:
        local = {}
        name, _, reason = str(error).partition(": ")
        problems.append((name, reason))
    for name, expected in local.items():
        if name in files:
            problems.append((name, f"listed in both {MANIFEST_NAME} and {LOCAL_FILES_NAME}"))
        else:
            files[name] = expected
    for name, expected in files.items():
        problem = _listed_problem(root, name, expected, manifest, checksums)
        if problem is not None:
            problems.append((name, problem))
    recipe = _recipe_problem(root, manifest)
    if recipe is not None and not any(name == RECIPE_NAME for name, _ in problems):
        problems.append((RECIPE_NAME, recipe))
    for required in REQUIRED_FILES:
        # A file of local_files.json that is gone has its own line already.
        if any(covers([required], name) for name, _ in problems):
            continue
        problem = _required_problem(root, required, manifest, complete)
        if problem is not None:
            problems.append((required, problem))
    reported = {name for name, _ in problems}
    problems += [p for p in _panel_problems(root, manifest) if p[0] not in reported]
    return [f"{name}: {problem}" for name, problem in sorted(problems)]
