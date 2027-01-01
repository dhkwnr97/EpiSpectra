"""``bundle_manifest.json``: the bundle version, its compatibility and the file checksums.

File names in the manifest are paths relative to the bundle root, with forward slashes.
A manifest with a name that could lead out of the root is refused as a whole, because
it may come from a download.
An ``optional`` entry names a file that may be absent; one that ends in ``/`` covers
every file below that directory.
"""

import json
from pathlib import Path
from typing import Any, cast

from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

from epispectra.provenance import sha256_file

SUPPORTED_BUNDLE_MAJOR = 2
MANIFEST_NAME = "bundle_manifest.json"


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


def _check_name(name: str, path: str) -> None:
    if not is_safe_name(path):
        raise ValueError(f"{name!r} is not a relative path inside the bundle")


class BundleFile(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    sha256: str
    bytes: int


class BundleManifest(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True)

    bundle_version: str
    schema_major: int
    doi: str | None
    created: str
    files: dict[str, BundleFile]
    optional: list[str]
    notes: list[str]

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

    def is_optional(self, name: str) -> bool:
        """Whether the file may be absent from a bundle."""
        return any(
            name == entry or (entry.endswith("/") and name.startswith(entry))
            for entry in self.optional
        )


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


def verify_bundle(root: Path, checksums: bool = True) -> list[str]:
    """Check the files that the manifest lists and return one ``name: reason`` per problem.

    An empty list means that the bundle is complete. With ``checksums=False`` only the
    presence and size of each file are checked.
    """
    try:
        manifest = load_manifest(root)
    except BundleError as error:
        return [str(error)]
    problems: list[str] = []
    for name, expected in sorted(manifest.files.items()):
        path = root / name
        try:
            if path.is_file():
                problem = _file_problem(path, expected, checksums)
            else:
                problem = None if manifest.is_optional(name) else "missing"
        except OSError as error:  # the message of the error would hold the full path
            problem = f"unreadable ({type(error).__name__})"
        if problem is not None:
            problems.append(f"{name}: {problem}")
    return problems
