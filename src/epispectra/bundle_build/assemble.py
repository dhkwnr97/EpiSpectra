"""Assemble the built components of a work directory into a bundle directory.

The work directory holds the files under their names in the bundle. A component of the
source list is shipped only if every one of its rows may be redistributed; otherwise
the manifest lists it under ``fetch_from_source``.
"""

import json
import os
import re
import shutil
import uuid
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from epispectra.bundle.manifest import (
    MANIFEST_NAME,
    RECIPE_NAME,
    REQUIRED_FILES,
    SUPPORTED_BUNDLE_MAJOR,
    BundleFile,
    BundleManifest,
    FetchComponent,
    SourceFile,
    covers,
    verify_bundle,
)
from epispectra.bundle_build.e2g import LINK_FILE_STEM
from epispectra.bundle_build.signals import BUILT_MARKS
from epispectra.bundle_build.sources import Source, load_sources
from epispectra.core.theta import prespecified_theta, save_theta_frozen
from epispectra.provenance import sha256_file

_THETA_NAME = "theta_frozen.json"
DEFAULT_OPTIONAL = ("ccre_signal/", "compartments.parquet")
_EXTRA = (RECIPE_NAME, "ag_transform.json", "panel/", "validation/")
# Component of the source list -> the bundle paths that are made from it.
COMPONENT_PATHS: dict[str, tuple[str, ...]] = {
    "ccre": ("ccre.parquet",),
    "signals": ("ccre_signal/", "ccre_group_signal.parquet", "ccre_top_biosamples.parquet"),
    "e2g": ("e2g_links/",),
    "compartments": ("compartments.parquet",),
    "genes": ("genes.parquet", "tss.parquet", "exons.parquet", "splice_sites.parquet"),
    "motifs": ("motifs/",),
}
NEVER_SHIPPED = "reference"
_SIGNAL_NAME = re.compile(rf"ccre_signal/({'|'.join(BUILT_MARKS)})/[^/]+\.u8\.zst")
# Left by editors, file managers and interrupted writes or downloads.
_LEFTOVER_SUFFIXES = (".tmp", ".part")
_NOTES = [
    "No AlphaGenome output is part of this bundle.",
    "Licences and citations of the sources are in LICENSES.md; cite them when you "
    "publish results made with this bundle.",
]


def write_prespecified_theta(work_dir: Path) -> Path:
    """Write the pre-specified ``theta_frozen.json`` into ``work_dir`` and return its path."""
    work_dir.mkdir(parents=True, exist_ok=True)
    path = work_dir / _THETA_NAME
    save_theta_frozen(prespecified_theta(), path, estimation=None)
    return path


def _work_files(work_dir: Path) -> list[str]:
    """The names of all files below ``work_dir``, sorted, with forward slashes."""
    if not work_dir.is_dir():
        raise ValueError(f"work directory not found: {work_dir.name}")

    def refuse(error: OSError) -> None:
        raise error

    names: list[str] = []
    links: list[str] = []
    for directory, subdirectories, files in os.walk(work_dir, onerror=refuse):
        for entry in [*subdirectories, *files]:
            path = Path(directory, entry)
            if path.is_symlink():
                links.append(path.relative_to(work_dir).as_posix())
        names += [Path(directory, name).relative_to(work_dir).as_posix() for name in files]
    names.sort()
    outputs = [name for name in names if name.rsplit("/", 1)[-1].lower().startswith("m2_")]
    if outputs:
        raise ValueError(
            f"AlphaGenome outputs must not go into a bundle; remove from the work "
            f"directory: {', '.join(outputs)}"
        )
    if links:
        raise ValueError(f"links are not followed in a work directory: {', '.join(sorted(links))}")
    return names


def _is_leftover(segment: str) -> bool:
    return segment.startswith(".") or segment.lower().endswith(_LEFTOVER_SUFFIXES)


def _is_allowed(name: str, optional: Sequence[str]) -> bool:
    if any(_is_leftover(segment) for segment in name.split("/")):
        return False
    if name.startswith("ccre_signal/"):
        return _SIGNAL_NAME.fullmatch(name) is not None
    if name.startswith("e2g_links/"):
        stem = name.removeprefix("e2g_links/").removesuffix(".parquet")
        return name.endswith(".parquet") and LINK_FILE_STEM.fullmatch(stem) is not None
    if name in REQUIRED_FILES:
        return True
    return covers([*DEFAULT_OPTIONAL, *optional, *_EXTRA], name)


def _component_of(name: str) -> str | None:
    """The component of the source list that a bundle file is made from, if any."""
    for component, paths in COMPONENT_PATHS.items():
        if covers(paths, name):
            return component
    return None


def _check_out_dir(work_dir: Path, out_dir: Path) -> None:
    work, out = work_dir.resolve(), out_dir.resolve()
    if out.is_relative_to(work) or work.is_relative_to(out):
        raise ValueError("out_dir and work_dir must not lie inside each other")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise ValueError(f"out_dir exists and is not an empty directory: {out_dir.name}")


def _by_component(sources: Sequence[Source]) -> dict[str, list[Source]]:
    found: dict[str, list[Source]] = {}
    for row in sorted(sources, key=lambda s: (s.component, s.source, s.accession_or_url)):
        found.setdefault(row.component, []).append(row)
    unknown = sorted(set(found) - set(COMPONENT_PATHS) - {NEVER_SHIPPED})
    if unknown:
        raise ValueError(f"unknown component in the source list: {', '.join(unknown)}")
    return found


def _fetch_entry(component: str, rows: Sequence[Source]) -> FetchComponent:
    return FetchComponent(
        component=component,
        paths=list(COMPONENT_PATHS[component]),
        sources=[
            SourceFile(
                source=row.source,
                url=row.accession_or_url,
                assembly=row.assembly,
                file_format=row.file_format,
                bytes=row.bytes,
                sha256=row.sha256,
            )
            for row in rows
        ],
    )


def _cell(text: str) -> str:
    """Text as a markdown table cell."""
    return " ".join(text.split()).replace("|", "\\|")


def _licences(components: dict[str, list[Source]], shipped: set[str], names: Sequence[str]) -> str:
    lines = [
        "# Licences and sources",
        "",
        "For every source file of the bundle: its licence as the source words it, how its",
        "data reach you and what to cite. Files that no source is listed for were made by",
        "the EpiSpectra authors; biosamples.parquet and groups.parquet among them are",
        "drafted from ENCODE biosample metadata.",
        "",
        "When you publish results made with this bundle, cite the sources of the data",
        "you used, as the Citation column states them.",
    ]
    for component, rows in sorted(components.items()):
        if component not in shipped:
            status = "fetched from the source"
        elif any(_component_of(name) == component for name in names):
            status = "redistributed here"
        else:
            status = "not included"
        lines += [
            "",
            f"## {component}",
            "",
            "| Source | URL | Licence | In this bundle | Citation |",
            "| --- | --- | --- | --- | --- |",
        ]
        lines += [
            f"| {_cell(row.source)} | {_cell(row.accession_or_url)} | {_cell(row.license)} "
            f"| {status} | {_cell(row.citation)} |"
            for row in rows
        ]
    return "\n".join(lines) + "\n"


def _entry(path: Path) -> BundleFile:
    return BundleFile(sha256=sha256_file(path), bytes=path.stat().st_size)


def _select_names(
    found: Sequence[str], components: dict[str, list[Source]], shipped: set[str]
) -> list[str]:
    """The files of the work directory to copy; every required one has to be among them."""

    def listed(name: str) -> str | None:
        component = _component_of(name)
        if component is not None and component not in components:
            raise ValueError(f"{name}: the source list has no row of component {component!r}")
        return component

    names = [name for name in found if (c := listed(name)) is None or c in shipped]
    for required in REQUIRED_FILES:
        component = listed(required)  # the directory entry stands for its files
        if component is not None and component not in shipped:
            continue
        if not any(covers([required], name) for name in names):
            raise ValueError(f"{required}: missing from the work directory")
    return names


def assemble(
    work_dir: Path,
    out_dir: Path,
    version: str,
    sources: Path,
    optional: Sequence[str] = DEFAULT_OPTIONAL,
) -> Path:
    """Write the bundle of ``work_dir`` to ``out_dir`` and return ``out_dir``.

    Writes the shipped files, ``bundle_manifest.json``, ``SHA256SUMS``, ``LICENSES.md``
    and ``SOURCES.tsv`` (a copy of ``sources``). ``out_dir`` must be absent or empty.
    It appears only once ``verify_bundle(..., complete=False)`` has passed; any failure
    is a ``ValueError`` or ``OSError`` that leaves no bundle behind.
    """
    required_but_optional = [name for name in REQUIRED_FILES if covers(optional, name)]
    if required_but_optional:
        raise ValueError(f"required files cannot be optional: {', '.join(required_but_optional)}")
    _check_out_dir(work_dir, out_dir)
    components = _by_component(load_sources(sources))
    found = _work_files(work_dir)
    stray = [name for name in found if not _is_allowed(name, optional)]
    if stray:
        raise ValueError(f"not part of a bundle, found in the work directory: {', '.join(stray)}")

    shipped = {
        component
        for component, rows in components.items()
        if component != NEVER_SHIPPED and all(row.redistribution == "yes" for row in rows)
    }
    names = _select_names(found, components, shipped)

    fetched = [
        _fetch_entry(component, rows)
        for component, rows in sorted(components.items())
        if component != NEVER_SHIPPED and component not in shipped
    ]

    out_dir.parent.mkdir(parents=True, exist_ok=True)
    # Built beside out_dir and renamed at the end, so that a failure leaves no bundle.
    staging = out_dir.parent / f".{out_dir.name}.partial-{uuid.uuid4().hex[:8]}"
    staging.mkdir()
    try:
        _write_bundle(
            work_dir, staging, names, sources, components, shipped, version, optional, fetched
        )
        problems = verify_bundle(staging, complete=False)
        if problems:
            raise ValueError(f"the assembled bundle does not verify: {'; '.join(problems)}")
        if out_dir.exists():
            out_dir.rmdir()  # empty, as checked above
        staging.rename(out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return out_dir


def _write_bundle(
    work_dir: Path,
    out_dir: Path,
    names: Sequence[str],
    sources: Path,
    components: dict[str, list[Source]],
    shipped: set[str],
    version: str,
    optional: Sequence[str],
    fetched: list[FetchComponent],
) -> None:
    for name in names:
        target = out_dir / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(work_dir / name, target)
    shutil.copyfile(sources, out_dir / "SOURCES.tsv")
    (out_dir / "LICENSES.md").write_text(
        _licences(components, shipped, names), encoding="utf-8", newline="\n"
    )
    files = {name: _entry(out_dir / name) for name in [*names, "LICENSES.md", "SOURCES.tsv"]}
    sums = "".join(f"{files[name].sha256}  {name}\n" for name in sorted(files))
    (out_dir / "SHA256SUMS").write_text(sums, encoding="utf-8", newline="\n")
    files["SHA256SUMS"] = _entry(out_dir / "SHA256SUMS")
    manifest = BundleManifest(
        bundle_version=version,
        schema_major=SUPPORTED_BUNDLE_MAJOR,
        doi=None,
        created=datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        files=dict(sorted(files.items())),
        optional=list(optional),
        notes=_NOTES,
        fetch_from_source=fetched,
    )
    (out_dir / MANIFEST_NAME).write_text(
        json.dumps(manifest.model_dump(), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
