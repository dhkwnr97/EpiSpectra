"""Fetch a published bundle record, and the reference genome files, into directories.

A Zenodo record holds at most 100 files, so it does not hold the bundle file by file:
``record_file_name`` says which record file carries a file of the bundle. Top-level
files are stored as they are, every top-level directory as one uncompressed tar
archive, and ``ccre_signal/`` as one archive per mark. Archive members carry the
paths of the bundle.
"""

import gzip
import json
import os
import re
import shutil
import tarfile
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import httpx
from pyfaidx import Fasta, FastaIndexingError

from epispectra.bundle.download import (
    FetchError,
    download,
    file_digest,
    is_https,
    mismatch,
    open_https,
)
from epispectra.bundle.manifest import (
    LOCAL_FILES_NAME,
    MANIFEST_NAME,
    BundleError,
    BundleFile,
    BundleManifest,
    covers,
    is_safe_name,
    load_local_files,
    load_manifest,
    verify_bundle,
)
from epispectra.provenance import sha256_file

# The Zenodo record that `bundle fetch` takes without --record; none is published yet.
DEFAULT_RECORD: str | None = None
_RECORD_API = "https://zenodo.org/api/records/{record}"
_SIGNAL_DIRECTORY = "ccre_signal"
_CHUNK = 1 << 20

# The URLs of the `reference` rows of the source list.
FASTA_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg38/bigZips/hg38.fa.gz"
CHAIN_URL = "https://hgdownload.soe.ucsc.edu/goldenPath/hg19/liftOver/hg19ToHg38.over.chain.gz"
CHAIN_LICENCE_URL = "https://genome.ucsc.edu/license/EULA.pdf"
_FASTA_NAME = "hg38.fa"
_CHAIN_NAME = "hg19ToHg38.over.chain.gz"
_REFERENCE_INFO = "reference.json"
# Files in the making. The names are this command's own: a user may well keep a
# ``hg38.fa.gz`` beside the reference, which is neither overwritten nor deleted.
_FASTA_DOWNLOAD = "hg38.download.gz"
_FASTA_UNPACKED = "hg38.download.fa"


class DestinationError(BundleError):
    """The destination directory cannot take the download; it is left as it is."""


def record_file_name(name: str) -> str:
    """The file of a record that carries the bundle file ``name``."""
    top, _, rest = name.partition("/")
    if not rest:
        return name
    if top != _SIGNAL_DIRECTORY:
        return f"{top}.tar"
    mark, _, below = rest.partition("/")
    if not below:
        raise BundleError(f"{name}: a file of {_SIGNAL_DIRECTORY}/ must lie in a mark directory")
    return f"{top}.{mark}.tar"


# --- the record -----------------------------------------------------------------------


@dataclass(frozen=True)
class RecordFile:
    name: str
    bytes: int
    checksum: tuple[str, str]  # algorithm, hex digest
    url: str


def _parse_record(data: object) -> dict[str, RecordFile]:
    """The files in the JSON of a published Zenodo record, by name.

    Zenodo's developer documentation gives the URL of a record but not the form of its
    file list, so the form read here is what clients of the API use and is not
    confirmed by that documentation: ``files`` is a list of objects with ``key``,
    ``size``, ``checksum`` (``md5:<hex>``) and the download URL in ``links``, under
    ``content`` or else ``self``. An entry of another form is left out.
    """
    files = cast(dict[str, Any], data).get("files") if isinstance(data, dict) else None
    if not isinstance(files, list):
        raise BundleError("the record has no list of files")
    found: dict[str, RecordFile] = {}
    for entry in cast(list[Any], files):
        try:
            name, size = entry["key"], entry["size"]
            algorithm, _, digest = entry["checksum"].rpartition(":")
            url = entry["links"].get("content") or entry["links"]["self"]
        except (AttributeError, KeyError, TypeError):
            continue
        if (
            isinstance(name, str)
            and type(size) is int
            and size >= 0
            and (algorithm or "md5") == "md5"
            and re.fullmatch(r"[0-9a-fA-F]{32}", digest)
            and isinstance(url, str)
        ):
            found[name] = RecordFile(name, size, ("md5", digest.lower()), url)
    return found


def _read_record(record: str, client: httpx.Client) -> dict[str, RecordFile]:
    name = f"record {record}"
    url = _RECORD_API.format(record=record)
    with open_https(url, client, {"Accept": "application/json"}, name) as response:
        if response.status_code != 200:
            raise FetchError(f"{name}: the server answered {response.status_code}")
        body = response.read()
    try:
        data: object = json.loads(body)
    except ValueError as error:
        raise FetchError(f"{name}: the answer is not JSON") from error
    return _parse_record(data)


def _download_record_file(file: RecordFile, dest: Path, client: httpx.Client) -> Path:
    if not is_https(file.url):
        raise FetchError(f"{file.name}: its download link is not HTTPS")
    try:
        return download(file.url, dest / file.name, client, size=file.bytes, checksum=file.checksum)
    except httpx.HTTPError as error:
        raise FetchError(f"{file.name}: {type(error).__name__}: {error}") from error


# --- the destination ------------------------------------------------------------------


def _walk(dest: Path) -> tuple[list[str], list[str]]:
    """The files and directories below ``dest``; a link among them is refused."""

    def refuse(error: OSError) -> None:
        raise error

    base = os.path.realpath(dest)
    files: list[str] = []
    directories: list[str] = []
    for directory, subdirectories, names in os.walk(dest, onerror=refuse):
        for entry, found in [
            *((name, directories) for name in subdirectories),
            *((name, files) for name in names),
        ]:
            path = os.path.join(directory, entry)
            name = Path(path).relative_to(dest).as_posix()
            # The real path also shows a Windows junction, which is not a symlink.
            real = os.path.normcase(os.path.realpath(path))
            if os.path.islink(path) or real != os.path.normcase(os.path.join(base, name)):
                raise DestinationError(f"{dest.name}: {name} is a link; nothing was written")
            found.append(name)
    return files, directories


def _check_start(dest: Path, manifest: RecordFile) -> None:
    """Refuse a ``dest`` that is neither empty nor a copy of the record of ``manifest``."""
    if not dest.exists() and not dest.is_symlink():
        return
    if not dest.is_dir():
        raise DestinationError(f"{dest.name}: exists and is not a directory")
    files, directories = _walk(dest)
    existing = dest / MANIFEST_NAME
    if not existing.is_file():
        if directories or set(files) - {f"{MANIFEST_NAME}.part"}:
            raise DestinationError(
                f"{dest.name}: not empty and not a partly fetched bundle: "
                f"{', '.join(sorted([*directories, *files])[:5])}"
            )
    elif existing.stat().st_size != manifest.bytes or (
        file_digest(existing, manifest.checksum[0]) != manifest.checksum[1]
    ):
        raise DestinationError(f"{dest.name}: holds another bundle than this record")


def _local_names(dest: Path) -> list[str]:
    """The files that ``local_files.json`` lists; ``verify_bundle`` checks its form."""
    try:
        data: object = json.loads((dest / LOCAL_FILES_NAME).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [str(name) for name in cast(dict[str, Any], data)] if isinstance(data, dict) else []


def _check_contents(dest: Path, manifest: BundleManifest, archives: Iterable[str]) -> None:
    """Refuse anything in ``dest`` that a fetch or a later build of this bundle cannot leave."""
    listed = {MANIFEST_NAME, *manifest.files}
    allowed = {*listed, *(f"{name}.part" for name in (*listed, *archives)), *archives}
    allowed |= {LOCAL_FILES_NAME, *_local_names(dest)}
    # What an interrupted build from the sources leaves beside the files it moves in.
    allowed |= {f"{p}.part" for c in manifest.fetch_from_source for p in c.paths}
    allowed.add(f"{LOCAL_FILES_NAME}.part")
    expected = [*listed, *(p for c in manifest.fetch_from_source for p in c.paths)]
    parents = {
        "/".join(parts[:end])
        for parts in (name.split("/") for name in expected)
        for end in range(1, len(parts))
    }
    files, directories = _walk(dest)
    other = [name for name in files if name not in allowed and not manifest.is_fetched(name)]
    other += [
        name for name in directories if name not in parents and not manifest.is_fetched(f"{name}/")
    ]
    if other:
        raise DestinationError(
            f"{dest.name}: holds what is not part of this bundle: {', '.join(sorted(other)[:5])}"
        )


def _is_valid(path: Path, expected: BundleFile) -> bool:
    return (
        path.is_file()
        and path.stat().st_size == expected.bytes
        and sha256_file(path) == expected.sha256
    )


def _check_space(dest: Path, needed: int) -> None:
    free = shutil.disk_usage(dest).free
    if needed > free:
        raise BundleError(
            f"{dest.name}: the download needs {needed:,} bytes of disk space, "
            f"but {free:,} bytes are free"
        )


# --- archives -------------------------------------------------------------------------


def _member_problem(
    member: tarfile.TarInfo, expected: Mapping[str, BundleFile], seen: set[str]
) -> str | None:
    """Why a member may not be extracted, or None."""
    name = member.name
    if member.type not in (tarfile.REGTYPE, tarfile.AREGTYPE) or member.issparse():
        return "is not a regular file"
    if not is_safe_name(name):
        return "is not a relative path with forward slashes"
    if name not in expected:  # the exact name: also no other case and no other directory
        return "is not a file that the manifest lists for this archive"
    if name in seen:
        return "is in the archive twice"
    if member.size != expected[name].bytes:
        return "has another size than the manifest says"
    return None


def _extract(path: Path, dest: Path, expected: Mapping[str, BundleFile]) -> None:
    """Extract an archive into ``dest``; ``expected`` are the files that it must hold.

    The first member that is not one of them ends the extraction.
    """
    seen: set[str] = set()
    try:
        with tarfile.open(path, mode="r|", encoding="utf-8") as archive:
            for member in archive:
                problem = _member_problem(member, expected, seen)
                if problem is not None:
                    raise BundleError(f"{path.name}: member {member.name!r} {problem}")
                seen.add(member.name)
                source = archive.extractfile(member)
                assert source is not None  # a regular file
                target = dest / member.name
                target.parent.mkdir(parents=True, exist_ok=True)
                part = target.with_name(f"{target.name}.part")
                part.unlink(missing_ok=True)
                with source, part.open("xb") as handle:
                    shutil.copyfileobj(source, handle, _CHUNK)
                part.replace(target)
    except tarfile.TarError as error:
        raise BundleError(f"{path.name}: not a readable tar archive ({error})") from error
    missing = sorted(set(expected) - seen)
    if missing:
        raise BundleError(f"{path.name}: the archive lacks {', '.join(missing[:5])}")


# --- fetch ----------------------------------------------------------------------------


def _group_by_record_file(manifest: BundleManifest) -> dict[str, dict[str, BundleFile]]:
    """The listed files of the bundle by the record file that carries them."""
    if len({name.casefold() for name in manifest.files}) != len(manifest.files):
        raise BundleError(f"{MANIFEST_NAME}: two file names differ only in case")
    groups: dict[str, dict[str, BundleFile]] = {}
    for name, entry in manifest.files.items():
        groups.setdefault(record_file_name(name), {})[name] = entry
    for record_file, members in groups.items():
        if record_file in manifest.files and list(members) != [record_file]:
            raise BundleError(f"{MANIFEST_NAME}: {record_file} is both a file and an archive")
    return groups


def _is_archive(record_file: str, members: Mapping[str, BundleFile]) -> bool:
    return list(members) != [record_file]


def fetch_bundle(
    record: str,
    dest: Path,
    include_optional: bool = False,
    client: httpx.Client | None = None,
) -> Path:
    """Download the bundle of the Zenodo record ``record`` into ``dest`` and verify it.

    ``dest`` may be absent, empty or a partly fetched copy of the same record, which is
    completed. Record files that only carry optional files are taken with
    ``include_optional``. Raises ``FetchError`` for a failed download, ``BundleError``
    for a record or bundle that cannot be used and ``DestinationError`` for a ``dest``
    that holds something else.
    """
    if not re.fullmatch(r"[0-9]+", record):
        raise ValueError(f"record id {record!r} is not a number")
    if client is None:
        with httpx.Client() as own:
            return fetch_bundle(record, dest, include_optional, own)
    try:
        return _fetch(record, dest, include_optional, client)
    except httpx.HTTPError as error:
        raise FetchError(f"record {record}: {type(error).__name__}: {error}") from error


def _fetch_manifest(
    record: str, dest: Path, files: Mapping[str, RecordFile], client: httpx.Client
) -> BundleManifest:
    """Bring the manifest of the record into ``dest`` and read it."""
    if MANIFEST_NAME not in files:
        raise BundleError(f"record {record} has no {MANIFEST_NAME}")
    _check_start(dest, files[MANIFEST_NAME])
    created = not dest.exists()
    present = (dest / MANIFEST_NAME).is_file()
    _download_record_file(files[MANIFEST_NAME], dest, client)
    try:
        return load_manifest(dest)
    except BundleError:
        # Nothing of a bundle that cannot be read is left by this call. A manifest that
        # was there may be the one of a newer release that can read it.
        if not present:
            (dest / MANIFEST_NAME).unlink()
        if created:
            dest.rmdir()
        raise


def _size_of(path: Path) -> int:
    return path.stat().st_size if path.is_file() else 0


def _fetch(record: str, dest: Path, include_optional: bool, client: httpx.Client) -> Path:
    files = _read_record(record, client)
    manifest = _fetch_manifest(record, dest, files, client)
    groups = _group_by_record_file(manifest)
    archives = [name for name, members in groups.items() if _is_archive(name, members)]
    _check_contents(dest, manifest, archives)

    wanted = {
        name: members
        for name, members in groups.items()
        if include_optional or not all(covers(manifest.optional, member) for member in members)
    }
    missing = sorted(set(wanted) - set(files))
    if missing:
        raise BundleError(f"record {record} lacks {', '.join(missing)}")
    pending = {
        name: members
        for name, members in sorted(wanted.items())
        if not all(_is_valid(dest / member, entry) for member, entry in members.items())
    }

    # Archives are deleted after their extraction, so only one lies beside its content.
    content = sum(entry.bytes for members in pending.values() for entry in members.values())
    largest = max(
        (files[n].bytes - _size_of(dest / f"{n}.part") for n in pending if n in archives),
        default=0,
    )
    parts = sum(_size_of(dest / f"{n}.part") for n in pending if n not in archives)
    _check_space(dest, content - parts + largest)

    for name, members in pending.items():
        path = _download_record_file(files[name], dest, client)
        if name in archives:
            try:
                _extract(path, dest, members)
            finally:
                path.unlink()

    # What an interrupted or earlier call left behind.
    for name in [*groups, *manifest.files]:
        (dest / f"{name}.part").unlink(missing_ok=True)
    for name in archives:
        (dest / name).unlink(missing_ok=True)

    problems = verify_bundle(dest, complete=False)
    if problems:
        raise BundleError(f"the fetched bundle does not verify: {'; '.join(problems)}")
    return dest


def unbuilt_components(bundle: Path) -> list[str]:
    """The components of a fetched bundle that still have to be built from their sources.

    A component counts as built once ``local_files.json`` records a file for every path
    that it produces and that is not optional, every recorded file is there, and no file
    is there that is not recorded. One that makes only optional files is not missed.
    """
    manifest = load_manifest(bundle)
    recorded = load_local_files(bundle)

    def built(paths: Sequence[str]) -> bool:
        own = {name for name in recorded if covers(paths, name)}
        there = files_below(bundle, paths)
        needed = [path for path in paths if not manifest.is_optional(path)]
        if not (own or there or needed):
            return True
        return own == there and all(any(covers([p], name) for name in own) for p in needed)

    return [c.component for c in manifest.fetch_from_source if not built(c.paths)]


def files_below(root: Path, paths: Iterable[str]) -> set[str]:
    """The names of the files in ``root`` that ``paths`` cover."""
    found: set[str] = set()
    for path in paths:
        if path.endswith("/"):
            entries = (root / path).rglob("*")
            found |= {p.relative_to(root).as_posix() for p in entries if p.is_file()}
        elif (root / path).is_file():
            found.add(path)
    return found


def source_bytes(bundle: Path, components: Iterable[str]) -> int:
    """The total size of the source files of these components, as the manifest states it."""
    wanted = set(components)
    return sum(
        source.bytes
        for component in load_manifest(bundle).fetch_from_source
        if component.component in wanted
        for source in component.sources
    )


# --- the reference files --------------------------------------------------------------


def _ucsc_md5(url: str, client: httpx.Client) -> str:
    """The md5 that the ``md5sum.txt`` beside ``url`` states for its file."""
    folder, _, name = url.rpartition("/")
    with open_https(f"{folder}/md5sum.txt", client, {}, "md5sum.txt") as response:
        if response.status_code != 200:
            raise FetchError(f"md5sum.txt of {name}: the server answered {response.status_code}")
        text = response.read().decode("utf-8", errors="replace")
    for line in text.splitlines():
        fields = line.split()
        if (
            len(fields) == 2
            and fields[1].lstrip("*").removeprefix("./") == name
            and re.fullmatch(r"[0-9a-f]{32}", fields[0])
        ):
            return fields[0]
    raise FetchError(f"md5sum.txt states no md5 for {name}")


def _load_info(dest: Path) -> dict[str, dict[str, Any]]:
    """``reference.json`` as this command writes it, or nothing when there is none."""
    path = dest / _REFERENCE_INFO
    if not path.exists():
        return {}
    try:
        data: object = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise DestinationError(f"{_REFERENCE_INFO}: cannot be read; move it away") from error
    entries = cast(dict[str, Any], data).items() if isinstance(data, dict) else None
    if entries is None or not all(
        key in ("fasta", "chain") and isinstance(value, dict) for key, value in entries
    ):
        raise DestinationError(f"{_REFERENCE_INFO}: not what this command writes; move it away")
    return cast(dict[str, dict[str, Any]], data)


def _save_info(dest: Path, info: Mapping[str, Mapping[str, Any]]) -> None:
    part = dest / f"{_REFERENCE_INFO}.part"
    part.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    part.replace(dest / _REFERENCE_INFO)


def _download_reference(url: str, path: Path, client: httpx.Client) -> dict[str, Any]:
    """Download ``url`` against the md5 that UCSC states now; return what was downloaded."""
    md5 = _ucsc_md5(url, client)
    download(url, path, client, checksum=("md5", md5))
    return {"url": url, "download_bytes": path.stat().st_size, "download_md5": md5}


def _refuse_links(dest: Path, names: Sequence[str]) -> None:
    for name in names:
        if (dest / name).is_symlink():
            raise DestinationError(f"{dest.name}: {name} is a link; nothing was written")


def _fetch_fasta(dest: Path, info: dict[str, dict[str, Any]], client: httpx.Client) -> None:
    """Bring ``hg38.fa`` and its index into ``dest``."""
    fasta, fai = dest / _FASTA_NAME, dest / f"{_FASTA_NAME}.fai"
    entry = info.get("fasta")
    for path in (fasta, fai):
        if path.exists() and entry is None:
            raise DestinationError(
                f"{dest.name}: {path.name} was not fetched by this command; move it away"
            )
    if entry is None or not fasta.is_file() or fasta.stat().st_size != entry.get("bytes"):
        packed = dest / _FASTA_DOWNLOAD
        entry = _download_reference(FASTA_URL, packed, client)
        part = dest / _FASTA_UNPACKED
        try:
            with gzip.open(packed, "rb") as source, part.open("wb") as handle:
                shutil.copyfileobj(source, handle, _CHUNK)
        except (EOFError, gzip.BadGzipFile, zlib.error) as error:
            part.unlink(missing_ok=True)
            packed.unlink()
            raise FetchError(f"{packed.name}: cannot be decompressed ({error})") from error
        entry["bytes"] = part.stat().st_size
        info["fasta"] = entry
        # Recorded before the file gets its name, so that it is never taken for a
        # file of the user's after an interruption.
        _save_info(dest, info)
        fai.unlink(missing_ok=True)
        part.replace(fasta)
    (dest / _FASTA_DOWNLOAD).unlink(missing_ok=True)
    if fai.is_file() and fai.stat().st_size == entry.get("fai_bytes"):
        return
    fai.unlink(missing_ok=True)  # it may be cut short
    try:
        Fasta(str(fasta)).close()  # builds the index as the reader of the project expects it
    except (FastaIndexingError, ValueError) as error:
        raise FetchError(f"{_FASTA_NAME}: cannot be indexed ({error})") from error
    entry["fai_bytes"] = fai.stat().st_size
    info["fasta"] = entry
    _save_info(dest, info)


def _fetch_chain(dest: Path, info: dict[str, dict[str, Any]], client: httpx.Client) -> None:
    """Bring the chain file into ``dest``, gzipped as it is served."""
    chain = dest / _CHAIN_NAME
    entry = info.get("chain")
    if entry is not None and chain.is_file():
        if mismatch(chain, entry.get("download_bytes"), ("md5", str(entry.get("download_md5")))):
            chain.unlink()
        else:
            return
    elif chain.exists() and file_digest(chain, "md5") != _ucsc_md5(CHAIN_URL, client):
        raise DestinationError(
            f"{dest.name}: {_CHAIN_NAME} was not fetched by this command; move it away"
        )
    info["chain"] = _download_reference(CHAIN_URL, chain, client)
    _save_info(dest, info)


def fetch_reference(
    dest: Path, with_chain: bool = True, client: httpx.Client | None = None
) -> dict[str, Path]:
    """Download the hg38 FASTA, and the hg19 to hg38 chain, from UCSC into ``dest``.

    Each download is checked against the md5 list of its directory at UCSC. The FASTA is
    decompressed to ``hg38.fa`` and indexed; the chain stays gzipped. ``reference.json``
    records what was downloaded, and what it records and is still there is not
    downloaded again. Returns the paths under ``fasta``, ``fai`` and ``chain``.
    The chain has a licence of its own, which the caller must have shown to the user.
    """
    if client is None:
        with httpx.Client() as own:
            return fetch_reference(dest, with_chain, own)
    if dest.exists() and not dest.is_dir():
        raise DestinationError(f"{dest.name}: exists and is not a directory")
    dest.mkdir(parents=True, exist_ok=True)
    names = (
        _FASTA_NAME,
        f"{_FASTA_NAME}.fai",
        _FASTA_DOWNLOAD,
        _FASTA_UNPACKED,
        _CHAIN_NAME,
        _REFERENCE_INFO,
    )
    _refuse_links(dest, [*names, *(f"{name}.part" for name in names)])
    info = _load_info(dest)
    paths = {"fasta": dest / _FASTA_NAME, "fai": dest / f"{_FASTA_NAME}.fai"}
    try:
        _fetch_fasta(dest, info, client)
        if with_chain:
            _fetch_chain(dest, info, client)
            paths["chain"] = dest / _CHAIN_NAME
    except httpx.HTTPError as error:
        raise FetchError(f"reference files: {type(error).__name__}: {error}") from error
    return paths
