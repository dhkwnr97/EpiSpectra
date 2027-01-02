"""Pack a bundle directory into the files of a Zenodo record.

``record_file_name`` says which record file carries a file of the bundle. The archives
are deterministic: packing the same bundle twice gives the same bytes.
"""

import shutil
import tarfile
import uuid
from collections.abc import Sequence
from pathlib import Path

from epispectra.bundle.fetch import record_file_name
from epispectra.bundle.manifest import (
    LOCAL_FILES_NAME,
    MANIFEST_NAME,
    BundleError,
    backend_outputs,
    load_manifest,
    verify_bundle,
)

MAX_RECORD_FILES = 100  # of a Zenodo record
_PUBLISHED = ("SHA256SUMS", "LICENSES.md", "SOURCES.tsv")


def _check_out_dir(bundle_dir: Path, out_dir: Path) -> None:
    bundle, out = bundle_dir.resolve(), out_dir.resolve()
    if out.is_relative_to(bundle) or bundle.is_relative_to(out):
        raise ValueError("out_dir and bundle_dir must not lie inside each other")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"out_dir exists and is not an empty directory: {out_dir.name}")


def _published_names(bundle_dir: Path) -> list[str]:
    """The files to publish, which must be all the files of ``bundle_dir``."""
    if (bundle_dir / LOCAL_FILES_NAME).exists():
        raise BundleError(
            f"{LOCAL_FILES_NAME}: the bundle holds files that were built from their "
            "sources and may not be redistributed; pack a bundle as assembled"
        )
    problems = verify_bundle(bundle_dir, complete=False)
    if problems:
        raise BundleError(f"the bundle does not verify: {'; '.join(problems)}")
    listed = load_manifest(bundle_dir).files
    unlisted = [name for name in _PUBLISHED if name not in listed]
    if unlisted:
        raise BundleError(f"not listed in the manifest: {', '.join(unlisted)}")
    outputs = backend_outputs(sorted(listed))
    if outputs:
        raise BundleError(f"AlphaGenome outputs must not be published: {', '.join(outputs)}")
    names = {MANIFEST_NAME, *listed}
    found: set[str] = set()
    for path in bundle_dir.rglob("*"):
        name = path.relative_to(bundle_dir).as_posix()
        if path.is_symlink():
            raise BundleError(f"{name}: links are not published")
        if not path.is_dir():
            found.add(name)
    if found - names:
        raise BundleError(f"not part of the published bundle: {', '.join(sorted(found - names))}")
    if names - found:  # an optional file, which verify_bundle lets be absent
        raise BundleError(f"listed in the manifest but missing: {', '.join(sorted(names - found))}")
    return sorted(names)


def _write_archive(path: Path, bundle_dir: Path, names: Sequence[str]) -> None:
    with tarfile.open(path, mode="w", format=tarfile.PAX_FORMAT, encoding="utf-8") as archive:
        for name in sorted(names):
            source = bundle_dir / name
            info = tarfile.TarInfo(name)  # owner, group and time are 0 or empty
            info.size = source.stat().st_size
            info.mode = 0o644
            with source.open("rb") as handle:
                archive.addfile(info, handle)


def pack_bundle(bundle_dir: Path, out_dir: Path) -> list[Path]:
    """Write the record files of the bundle in ``bundle_dir`` to ``out_dir``.

    Publishes the files that the manifest lists and the manifest itself; any other file
    is refused. ``out_dir`` must be absent or empty, and appears only when every file
    is written. Raises ``BundleError`` for a bundle that may not be published and
    ``ValueError`` for an ``out_dir`` that cannot be used. Returns the record files.
    """
    _check_out_dir(bundle_dir, out_dir)
    groups: dict[str, list[str]] = {}
    for name in _published_names(bundle_dir):
        groups.setdefault(record_file_name(name), []).append(name)
    for record_file, members in groups.items():
        if members != [record_file] and (bundle_dir / record_file).exists():
            raise BundleError(f"{record_file}: both a file and the name of an archive")
    if len(groups) > MAX_RECORD_FILES:
        raise BundleError(
            f"the record would hold {len(groups)} files; Zenodo allows {MAX_RECORD_FILES}"
        )

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = out_dir.parent / f".{out_dir.name}.partial-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        for record_file, members in groups.items():
            if members == [record_file]:
                shutil.copyfile(bundle_dir / record_file, staging / record_file)
            else:
                _write_archive(staging / record_file, bundle_dir, members)
        if out_dir.exists():
            out_dir.rmdir()  # empty, as checked above
        staging.rename(out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return [out_dir / name for name in sorted(groups)]
