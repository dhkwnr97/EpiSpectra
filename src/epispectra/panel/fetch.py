"""Download the summary statistics of the panel traits and describe them for ``panel fit``.

Every trait's ``url`` is a study directory of the GWAS Catalog. Of it one file is taken,
the harmonised one if there is exactly one. Beside the file goes ``<trait_id>.yaml``
with its column names and genome build, and one row per trait goes to a checksum table.
A file that is there as the table records it is left alone, and the command replaces
or removes no other file than such a one.
"""

import csv
import gzip
import io
import os
import re
import uuid
import zlib
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import cast
from urllib.parse import unquote, urljoin

import httpx
import yaml

from epispectra.bundle.download import FetchError, download, file_digest, is_https, open_https
from epispectra.m0.harmonize import GWAS_SSF
from epispectra.m0.sumstats_file import is_gzip
from epispectra.panel.traits import PanelTrait, load_columns

CHECKSUMS_NAME = "sumstats_checksums.tsv"
CHECKSUM_COLUMNS = (
    "trait_id",
    "accession",
    "file_url",
    "file_name",
    "bytes",
    "sha256",
    "md5_listed",
    "build",
    "convention",
)
_SERVER = "http://ftp.ebi.ac.uk/"
_HARMONISED_DIR = "harmonised"
_HARMONISED_ENDING = ".h.tsv.gz"
_META_ENDING = "-meta.yaml"
_MD5_NAME = "md5sum.txt"
_TEMP_DIR = ".fetch"
_BUILD_NAMES = {"hg19": "GRCh37", "hg38": "GRCh38"}
_MAX_TEXT = 1 << 24  # bytes of a listing, a metadata or a checksum file
_MAX_HEADER = 1 << 20  # characters of a header line
_CHUNK = 1 << 20
_UNREADABLE = (OSError, EOFError, UnicodeDecodeError, csv.Error, zlib.error)
# Files of a study directory that are never the summary statistics.
_NOT_DATA = re.compile(
    r"^readme|md5|sha256|checksum|\.ya?ml$|\.(tbi|csi|idx)$|^index\.html?$", re.IGNORECASE
)


@dataclass(frozen=True)
class Convention:
    """One way to name the columns: M0's keys to the names in the file.

    A header follows it if it has all the ``required`` names, one of the ``markers``
    if there are any, and an effect (``beta``, ``odds_ratio`` or ``z``). A header
    with ``hm_`` columns follows only a convention that ``uses_hm``: the other columns
    beside them are the submitted ones, on the submitted build and alleles.
    """

    name: str
    required: Mapping[str, str]
    optional: Mapping[str, str]
    z: tuple[str, ...] = ()  # names of a z column, used only without beta and odds_ratio
    markers: tuple[str, ...] = ()
    uses_hm: bool = False
    # A column that may stand in for that of p. M0 has no key for it, so it is then
    # only accepted with an effect and its standard error, from which z comes.
    instead_of_p: str = ""


_HM_MARKERS = ("hm_code", "hm_coordinate_conversion")  # present in both harmonised forms
_SSF = {
    "chrom": "chromosome",
    "pos": "base_pair_location",
    "ea": "effect_allele",
    "nea": "other_allele",
    "p": "p_value",
}
_SSF_OPTIONAL = {
    "beta": "beta",
    "odds_ratio": "odds_ratio",
    "se": "standard_error",
    "eaf": "effect_allele_frequency",
    "n": "n",
    "info": "info",
}
_SSF_Z = ("z-score", "zscore")
_NEG_LOG_P = "neg_log_10_p_value"

# In the order in which they are tried.
CONVENTIONS: tuple[Convention, ...] = (
    # Harmonised files from before the GWAS-SSF standard.
    Convention(
        name="harmonised_hm",
        required={
            "chrom": "hm_chrom",
            "pos": "hm_pos",
            "ea": "hm_effect_allele",
            "nea": "hm_other_allele",
            # All three, because M0 would take a missing one from the submitted column
            # of the GWAS-SSF name, which may be for the other allele.
            "beta": "hm_beta",
            "odds_ratio": "hm_odds_ratio",
            "eaf": "hm_effect_allele_frequency",
            "p": "p_value",
        },
        optional={"se": "standard_error", "n": "n", "info": "info"},
        uses_hm=True,
    ),
    Convention(
        "harmonised_gwas_ssf",
        _SSF,
        _SSF_OPTIONAL,
        z=_SSF_Z,
        markers=_HM_MARKERS,
        instead_of_p=_NEG_LOG_P,
    ),
    Convention("gwas_ssf", _SSF, _SSF_OPTIONAL, z=_SSF_Z, instead_of_p=_NEG_LOG_P),
)


# In a file that has them, the columns without hm_ are as the study submitted them:
# positions on its own build, and effects for its own allele.
_HM_PLACE = {
    "chrom": "hm_chrom",
    "pos": "hm_pos",
    "ea": "hm_effect_allele",
    "nea": "hm_other_allele",
}
_HM_EFFECTS = {
    "beta": "hm_beta",
    "odds_ratio": "hm_odds_ratio",
    "eaf": "hm_effect_allele_frequency",
}


def check_hm_columns(header: Sequence[str], columns: Mapping[str, str]) -> None:
    """Refuse column names that read a harmonised file from its submitted columns.

    ``columns`` is the mapping of a description. When the header has a harmonised
    position or allele column, M0 has to read all four from those, and every effect
    and frequency that has a harmonised column from that one.
    """
    names = {**GWAS_SSF, **columns}
    if not set(header) & set(_HM_PLACE.values()):
        return
    wanted = _HM_PLACE | {key: name for key, name in _HM_EFFECTS.items() if name in header}
    wrong = [f"{key}: {name}" for key, name in wanted.items() if names[key] != name]
    if wrong:
        raise ValueError(
            "the file has harmonised (hm_) columns, and they are the ones to read: "
            f"under `columns:` set {', '.join(wrong)}"
        )


def check_columns_of_files(
    files: Mapping[str, Path], columns: Mapping[str, Mapping[str, str]]
) -> None:
    """``check_hm_columns`` for the file of each trait; only the header line is read."""
    for trait_id, path in files.items():
        try:
            header = _header(path)
        except _UNREADABLE:
            continue  # reading the file reports it
        try:
            check_hm_columns(header, columns[trait_id])
        except ValueError as error:
            raise ValueError(f"trait {trait_id} ({path.name}, {trait_id}.yaml): {error}") from error


def match_header(header: Sequence[str]) -> tuple[str, dict[str, str]] | None:
    """The convention that a header follows and its columns, or None."""
    names = set(header)
    if len(names) != len(header):
        return None
    hm = any(name.startswith("hm_") and name not in _HM_MARKERS for name in names)
    for convention in CONVENTIONS:
        if hm and not convention.uses_hm:
            continue
        required = dict(convention.required)
        without_p = required["p"] not in names and convention.instead_of_p in names
        if without_p:
            del required["p"]
        if not set(required.values()) <= names:
            continue
        if convention.markers and not names.intersection(convention.markers):
            continue
        columns = required
        columns |= {key: name for key, name in convention.optional.items() if name in names}
        effect = "beta" in columns or "odds_ratio" in columns
        if without_p and not (effect and "se" in columns):
            continue
        if not effect:
            found = [name for name in convention.z if name in names]
            if not found:
                continue
            columns["z"] = found[0]
        return convention.name, columns
    return None


@dataclass(frozen=True)
class FetchResult:
    trait_id: str
    ok: bool
    message: str


@dataclass(frozen=True)
class _Chosen:
    url: str
    name: str  # on the server
    harmonised: bool
    listed_md5: str | None
    md5_listed: str  # yes, no (no md5sum.txt) or not_listed


class _Links(HTMLParser):
    """The entries of a directory listing: links to names directly below it."""

    def __init__(self) -> None:
        super().__init__()
        self.entries: dict[str, str] = {}  # name, with "/" for a directory -> href

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        href = dict(attrs).get("href")
        if tag != "a" or not href or href.startswith(("?", "#")):
            return
        name = unquote(href.removesuffix("/"))
        if name in ("", ".", "..") or any(sign in name for sign in "/\\:\t\r\n"):
            return
        self.entries[f"{name}/" if href.endswith("/") else name] = href


def _text(url: str, client: httpx.Client) -> str:
    """The content of a small file."""
    name = url.rstrip("/").rsplit("/", 1)[-1]
    with open_https(url, client, {}, name) as response:
        if response.status_code != 200:
            raise FetchError(f"{url}: the server answered {response.status_code}")
        data = bytearray()
        for chunk in response.iter_bytes():
            data += chunk
            if len(data) > _MAX_TEXT:
                raise FetchError(f"{url}: larger than expected")
    return data.decode("utf-8", errors="replace")


def _listing(url: str, client: httpx.Client) -> dict[str, str]:
    """Name to URL of the entries of a directory."""
    parser = _Links()
    parser.feed(_text(url, client))
    return {name: urljoin(url, href) for name, href in parser.entries.items()}


def _directory(url: str) -> str:
    """The url of a study as its files are asked for."""
    if url.startswith(_SERVER):
        url = f"https://{url.removeprefix('http://')}"
    return url if url.endswith("/") else f"{url}/"


def _directory_url(url: str) -> str:
    url = _directory(url)
    if not is_https(url):
        raise FetchError(f"the url is not an HTTPS URL: {url}")
    return url


def _same_study(row: Mapping[str, str], trait: PanelTrait) -> bool:
    """Whether the recorded file is of the study that the traits table names."""
    return row["accession"] == trait.accession and row["file_url"].startswith(_directory(trait.url))


def _listed_md5(listing: Mapping[str, str], name: str, client: httpx.Client) -> tuple[bool, str]:
    """Whether the directory has an ``md5sum.txt``, and its sum for ``name`` or ""."""
    if _MD5_NAME not in listing:
        return False, ""
    for line in _text(listing[_MD5_NAME], client).splitlines():
        fields = line.split(maxsplit=1)
        if len(fields) != 2 or not re.fullmatch("[0-9a-fA-F]{32}", fields[0]):
            continue
        if fields[1].strip().lstrip("*").rsplit("/", 1)[-1] == name:
            return True, fields[0].lower()
    return True, ""


def _check_assembly(url: str, client: httpx.Client) -> None:
    """A harmonised file is on GRCh38; its metadata may not say otherwise."""
    data: object = yaml.safe_load(_text(url, client))
    stated = cast("dict[object, object]", data).get("genome_assembly") if data else None
    if stated is not None and not str(stated).casefold().startswith(("grch38", "hg38")):
        raise ValueError(
            f"the metadata of the harmonised file states genome_assembly {stated}, not GRCh38"
        )


def _choose(trait: PanelTrait, submitted: bool, client: httpx.Client) -> _Chosen:
    """The file to take from the study directory of a trait."""
    top_url = _directory_url(trait.url)
    top = _listing(top_url, client)
    sub: dict[str, str] = {}
    if f"{_HARMONISED_DIR}/" in top:
        sub = _listing(top[f"{_HARMONISED_DIR}/"].rstrip("/") + "/", client)
    found = [name for name in sub if name.endswith(_HARMONISED_ENDING)]
    harmonised = len(found) == 1 and not submitted
    if harmonised:
        where = sub
        if f"{found[0]}{_META_ENDING}" in sub:
            _check_assembly(sub[f"{found[0]}{_META_ENDING}"], client)
    else:
        where = top
        found = [name for name in top if not name.endswith("/") and not _NOT_DATA.search(name)]
        if len(found) != 1:
            names = [*top, *(f"{_HARMONISED_DIR}/{name}" for name in sub)]
            raise FetchError(
                f"{'no' if not found else 'more than one'} file to take; found: "
                f"{', '.join(sorted(names)) or 'nothing'}. Place the file by hand as "
                f"{trait.trait_id}.<ending>"
            )
    name = found[0]
    listed, md5 = _listed_md5(where, name, client)
    if harmonised and not md5:
        in_top, md5 = _listed_md5(top, name, client)
        listed = listed or in_top
    status = "yes" if md5 else "not_listed" if listed else "no"
    return _Chosen(where[name], name, harmonised, md5 or None, status)


def _is_harmonised(url: str) -> bool:
    return url.split("/")[-2:-1] == [_HARMONISED_DIR]


def _recorded(row: Mapping[str, str] | None, present: bool, submitted: bool) -> _Chosen | None:
    """The file of the record, if it is there and is the kind asked for."""
    if row is None or not present or (submitted and _is_harmonised(row["file_url"])):
        return None
    url = row["file_url"]
    name = unquote(url.rsplit("/", 1)[-1])
    return _Chosen(url, name, _is_harmonised(url), None, row["md5_listed"])


def _ending(name: str) -> str:
    """The ending of a file name, such as ``.tsv.gz``; ``.txt`` if it has none."""
    suffixes = Path(name).suffixes
    take = 2 if suffixes and suffixes[-1].lower() in (".gz", ".bgz", ".bz2", ".zip") else 1
    ending = "".join(suffixes[-take:])
    if ending.lower() in (".gz", ".bgz"):
        return f".txt{ending}"
    return ending or ".txt"


def _header(path: Path) -> list[str]:
    """The names of the first line, split as M0 splits them."""
    opener = gzip.open if is_gzip(path) else open
    with opener(path, "rt", encoding="utf-8-sig") as handle:
        line = handle.readline(_MAX_HEADER).rstrip("\r\n")
    separator = "\t" if "\t" in line else "," if "," in line else None
    if separator is None:
        return line.split()
    return [name.strip() for name in next(csv.reader(io.StringIO(line), delimiter=separator))]


def _shown(header: Sequence[str]) -> str:
    """A header for a message. A line with numbers may hold data and is not shown."""
    if any(re.fullmatch(r"[-+]?[0-9.]+([eE][-+]?[0-9]+)?", name) for name in header):
        return "none: the first line holds numbers, not column names"
    return ", ".join(name[:60] for name in header[:60]) or "none"


def _read_yaml(path: Path) -> dict[object, object] | None:
    """The mapping of a description that the author wrote; None if there is none to keep."""
    if not path.is_file():
        return None
    data: object = yaml.safe_load(path.read_text(encoding="utf-8"))
    mapping = cast("dict[object, object]", data) if isinstance(data, dict) else {}
    return None if "source" in mapping else mapping


def _write_atomic(path: Path, text: str) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_text(text, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def load_checksums(path: Path) -> dict[str, dict[str, str]]:
    """The rows of a checksum table by ``trait_id``; none if the file does not exist."""
    if not path.exists():
        return {}
    lines = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines() if line]
    if not lines or tuple(lines[0]) != CHECKSUM_COLUMNS:
        raise ValueError(f"{path.name}: the columns must be {', '.join(CHECKSUM_COLUMNS)}")
    if any(len(row) != len(CHECKSUM_COLUMNS) for row in lines[1:]):
        raise ValueError(f"{path.name}: a row does not have {len(CHECKSUM_COLUMNS)} fields")
    return {row[0]: dict(zip(CHECKSUM_COLUMNS, row, strict=True)) for row in lines[1:]}


def _save_checksums(path: Path, rows: Mapping[str, Mapping[str, str]]) -> None:
    lines = [CHECKSUM_COLUMNS, *([rows[t][c] for c in CHECKSUM_COLUMNS] for t in sorted(rows))]
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_atomic(path, "".join("\t".join(line) + "\n" for line in lines))


def check_record(
    directory: Path,
    traits: Sequence[PanelTrait],
    files: Mapping[str, Path],
    builds: Mapping[str, str],
) -> None:
    """Check the files that ``panel fit`` is about to read against the record of the fetch.

    ``files`` holds the file of each trait in ``directory`` and ``builds`` the build,
    ``hg19`` or ``hg38``, that it would be read on. A trait without a row in the table
    of ``directory``, such as one whose file was placed by hand, is not checked; any
    other has to have its recorded file, unchanged, of the study that ``traits`` names, a
    ``<trait_id>.yaml`` and the recorded build.
    What does not agree is a ``ValueError``.
    """
    rows = load_checksums(directory / CHECKSUMS_NAME)
    for trait in traits:
        trait_id, found = trait.trait_id, files[trait.trait_id]
        row = rows.get(trait_id)
        if row is None:
            continue
        where, name = f"trait {trait_id}", f"{trait_id}.yaml"
        if found.name != row["file_name"]:
            raise ValueError(
                f"{where}: {found.name} is there, but {CHECKSUMS_NAME} records "
                f"{row['file_name']}; run `panel fetch` again, or delete the row if you "
                "placed the file by hand"
            )
        if not _same_study(row, trait):
            raise ValueError(
                f"{where}: {found.name} was fetched as {row['accession']} from "
                f"{row['file_url']}, but the traits table says {trait.accession} at "
                f"{trait.url}; run `panel fetch` again"
            )
        if not (directory / name).is_file():
            raise ValueError(
                f"{where}: {found.name} was fetched but has no {name}; write it with "
                f"`columns:` and `build: {row['build']}`"
            )
        used = _BUILD_NAMES[builds[trait_id]]
        if used != row["build"]:
            raise ValueError(
                f"{where}: {found.name} is recorded on {row['build']} but would be read on "
                f"{used}; `build:` in {name}, or without it the traits table, decides that"
            )
    for trait in traits:  # last, because it reads the files whole
        row, found = rows.get(trait.trait_id), files[trait.trait_id]
        if row is not None and file_digest(found, "sha256") != row["sha256"]:
            raise ValueError(
                f"trait {trait.trait_id}: {found.name} does not have the sha256 that "
                f"{CHECKSUMS_NAME} records for it: it was changed or damaged after the fetch"
            )


def _download(chosen: _Chosen, temporary: Path, client: httpx.Client) -> None:
    """Download to ``temporary``; only a file with a listed md5 is ever resumed."""
    if chosen.listed_md5 is None:
        temporary.with_name(f"{temporary.name}.part").unlink(missing_ok=True)
        download(chosen.url, temporary, client)
    else:
        download(chosen.url, temporary, client, checksum=("md5", chosen.listed_md5))


def _remove_if_empty(*directories: Path) -> None:
    for directory in directories:
        if directory.is_dir() and not any(directory.iterdir()):
            directory.rmdir()


def _check_gzip(path: Path, name: str) -> None:
    """Read a compressed download to its end, so that a damaged one is not kept."""
    if not (name.lower().endswith((".gz", ".bgz")) or is_gzip(path)):
        return
    try:
        with gzip.open(path, "rb") as handle:
            while handle.read(_CHUNK):
                pass
    except (OSError, EOFError, zlib.error) as error:
        raise FetchError(
            f"{name}: cannot be read as gzip ({type(error).__name__}); it was not kept"
        ) from error


def _select(
    out: Path,
    trait: PanelTrait,
    row: Mapping[str, str] | None,
    present: bool,
    submitted: bool,
    client: httpx.Client,
) -> tuple[_Chosen, Path, bool]:
    """The file of a trait, its place in ``out`` and whether it is there already."""
    if row is not None and not _same_study(row, trait):
        row = None  # neither its file nor the choice made for it is kept
    kept = _recorded(row, present, submitted)
    if row is not None and kept is not None:
        return kept, out / Path(row["file_name"]).name, True
    # A choice once made is kept, also when the file has to be downloaded again.
    theirs = row is not None and not _is_harmonised(row["file_url"])
    chosen = _choose(trait, submitted or theirs, client)
    return chosen, out / f"{trait.trait_id}{_ending(chosen.name)}", False


def _check_own(out: Path, trait_id: str, table: Path, row: Mapping[str, str] | None) -> bool:
    """Whether the recorded file of a trait is there; any other <trait_id>.* is an error.

    Only a file that the table records, with the recorded sha256, is the command's own:
    nothing else is replaced or removed.
    """
    present = False
    for path in sorted(out.iterdir()):
        name = path.name
        if not name.startswith(f"{trait_id}.") or name == f"{trait_id}.yaml" or not path.is_file():
            continue
        if row is None or name != row["file_name"]:
            problem = f"is there and is not recorded in {table.name}"
        elif file_digest(path, "sha256") != row["sha256"]:
            problem = f"does not have the sha256 that {table.name} records for it"
        else:
            present = True
            continue
        raise ValueError(f"{name} {problem}; it was not touched. Move it away to fetch the trait")
    return present


def _fetch_trait(
    trait: PanelTrait,
    out: Path,
    table: Path,
    rows: dict[str, dict[str, str]],
    submitted: bool,
    client: httpx.Client,
) -> str:
    """Fetch and describe one trait; returns what was done, raises if it is not usable."""
    trait_id = trait.trait_id
    description = out / f"{trait_id}.yaml"
    by_hand = _read_yaml(description)
    row = rows.get(trait_id)
    present = _check_own(out, trait_id, table, row)
    changed = row["accession"] if row and not _same_study(row, trait) else None
    chosen, target, there = _select(out, trait, row, present, submitted, client)
    build = "GRCh38" if chosen.harmonised else _BUILD_NAMES[trait.build]
    temporary = out / _TEMP_DIR / trait_id / chosen.name
    try:
        if not there:
            _download(chosen, temporary, client)
            _check_gzip(temporary, chosen.name)
        source = target if there else temporary
        try:
            header = _header(source)
        except _UNREADABLE as error:
            header, problem = [], f"{type(error).__name__}"
        else:
            problem = ""
        matched = match_header(header)
        entry = {
            "trait_id": trait_id,
            "accession": trait.accession,
            "file_url": chosen.url,
            "file_name": target.name,
            "bytes": str(source.stat().st_size),
            "sha256": row["sha256"] if there and row else file_digest(source, "sha256"),
            "md5_listed": chosen.md5_listed,
            "build": build,
            "convention": matched[0] if matched else "unknown",
        }
        # In this order a run that stops anywhere leaves nothing under the final name
        # that the table does not record, so that the next run can go on.
        if not there:
            if by_hand is None:  # a description of the earlier file must not survive it
                description.unlink(missing_ok=True)
            if present and row:
                (out / Path(row["file_name"]).name).unlink()
        rows[trait_id] = entry
        _save_checksums(table, rows)
        if not there:
            os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
        _remove_if_empty(temporary.parent, temporary.parent.parent)
    done = "already there" if there else "downloaded"
    note = ""
    if changed is not None:
        note = f"; the study changed (the record had {changed}, the table says {trait.accession})"

    if by_hand is not None:
        if "build" not in by_hand and build != _BUILD_NAMES[trait.build]:
            raise ValueError(
                f"{description.name} was written by hand and has no build, but the file is "
                f"on {build}: add `build: {build}`"
            )
        message = f"{done} {target.name}, {build}; {description.name} written by hand was kept"
        message += note + (" and was written for the earlier study" if note else "")
        check_hm_columns(header, load_columns(description.parent, trait.trait_id))
        stated = str(by_hand.get("build", build))
        if _BUILD_NAMES.get(stated, stated) != build:
            message += f"; `panel fit` will refuse its build {stated}, the record says {build}"
        return message
    columns = _describe(description, target.name, header, problem, chosen.url, build)
    return f"{done} {target.name} from {chosen.name} ({columns}, {build}){note}"


def _describe(
    description: Path, name: str, header: list[str], problem: str, url: str, build: str
) -> str:
    """Write the description of a downloaded file; returns the name of its convention."""
    matched = match_header(header)
    if matched is None:
        description.unlink(missing_ok=True)
        found = f"it cannot be read ({problem})" if problem else f"header: {_shown(header)}"
        raise ValueError(
            f"{name} follows no known convention; {found}. Write {description.name} "
            f"by hand, with `columns:` and `build: {build}`"
        )
    text = yaml.safe_dump(
        {"columns": matched[1], "build": build, "source": url},
        sort_keys=False,
        allow_unicode=True,
    )
    _write_atomic(description, text)
    return matched[0]


def fetch_panel(
    traits: Sequence[PanelTrait],
    out: Path,
    checksums: Path | None = None,
    *,
    submitted: Collection[str] = (),
    client: httpx.Client | None = None,
    report: Callable[[FetchResult], None] | None = None,
) -> list[FetchResult]:
    """Fetch the summary statistics of ``traits`` into ``out``, one result per trait.

    A trait that fails does not stop the others. ``submitted`` names the traits whose
    submitted file is wanted instead of the harmonised one and ``report`` is called with
    each result as it comes. The record is ``out / CHECKSUMS_NAME``; ``checksums`` is a
    second table, such as the one of the repository, that gets the rows of the record
    and keeps the others it has. An unusable table is a ``ValueError``.
    """
    unsafe = [t.trait_id for t in traits if not re.fullmatch(r"[A-Za-z0-9_-]+", t.trait_id)]
    if unsafe:
        raise ValueError(f"trait_id may hold letters, digits, _ and - only: {', '.join(unsafe)}")
    table = out / CHECKSUMS_NAME
    rows = load_checksums(table)
    copied = {} if checksums is None else load_checksums(checksums)
    out.mkdir(parents=True, exist_ok=True)
    own = client is None
    client = client if client is not None else httpx.Client()
    results: list[FetchResult] = []
    try:
        for trait in traits:
            try:
                try:
                    message = _fetch_trait(
                        trait, out, table, rows, trait.trait_id in submitted, client
                    )
                finally:  # also a trait that failed may have a row
                    if checksums is not None and rows:
                        _save_checksums(checksums, copied | rows)
                result = FetchResult(trait.trait_id, True, message)
            except (FetchError, ValueError) as error:
                result = FetchResult(trait.trait_id, False, str(error))
            except Exception as error:  # one trait must not stop the others
                detail = error.strerror if isinstance(error, OSError) else str(error)
                result = FetchResult(trait.trait_id, False, f"{type(error).__name__}: {detail}")
            results.append(result)
            if report is not None:
                report(result)
    finally:
        if own:
            client.close()
    return results
