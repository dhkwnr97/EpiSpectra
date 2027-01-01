"""The list of source files of a bundle build, and their download.

The list is a tab-separated file with a header line. Its columns are the fields of
``Source``; ``sha256`` is optional. A downloaded file is named after the last path
segment of its URL, so two different URLs of a list may not end in the same one, whatever
their case. One URL may be listed more than once, but not with two different sha256.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal
from urllib.parse import unquote, urlsplit

import httpx

from epispectra.provenance import sha256_file

_REQUIRED = (
    "component",
    "source",
    "accession_or_url",
    "assembly",
    "file_format",
    "bytes",
    "license",
    "redistribution",
    "citation",
)
_OPTIONAL = ("sha256",)
# The columns that together name one file; two rows with the same values are a duplicate.
_IDENTITY = ("component", "source", "accession_or_url", "assembly", "file_format")

_USER_AGENT = "bundle-build-fetch"
_TIMEOUT = httpx.Timeout(60.0)
_MAX_REDIRECTS = 10
# Characters and device names that Windows does not take in a file name.
_UNSAFE_CHARACTERS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_DEVICE_NAMES = re.compile(r"(CON|PRN|AUX|NUL|COM[0-9]|LPT[0-9]) *(\..*)?", re.IGNORECASE)


@dataclass(frozen=True)
class Source:
    component: str
    source: str
    accession_or_url: str
    assembly: str
    file_format: str
    bytes: int
    license: str
    redistribution: Literal["yes", "no", "unknown"]
    citation: str
    sha256: str | None


class FetchError(Exception):
    """A source file cannot be downloaded, or what arrived is not that file."""


def load_sources(path: Path) -> list[Source]:
    """Read a source list. A ``ValueError`` names the file and the line of the problem."""

    def fail(number: int, problem: object) -> ValueError:
        return ValueError(f"{path.name}: line {number}: {problem}")

    lines = path.read_text(encoding="utf-8-sig").split("\n")
    header = [name.strip() for name in lines[0].split("\t")]
    try:
        _check_header(header)
    except ValueError as error:
        raise fail(1, error) from error

    sources: list[Source] = []
    seen: dict[tuple[str, ...], int] = {}
    saved: dict[str, tuple[int, str]] = {}  # file name -> line and URL that first use it
    checksums: dict[str, tuple[int, str]] = {}  # URL -> line and sha256 that first state one
    for number, line in enumerate(lines[1:], start=2):
        if not line.strip():
            continue
        fields = [field.strip() for field in line.split("\t")]
        if len(fields) != len(header):
            raise fail(number, f"{len(fields)} fields, expected {len(header)}")
        row = dict(zip(header, fields, strict=True))
        try:
            source = _parse_row(row)
        except ValueError as error:
            raise fail(number, error) from error
        identity = tuple(row[name] for name in _IDENTITY)
        if identity in seen:
            raise fail(number, f"same file as line {seen[identity]}")
        seen[identity] = number
        if _is_https(source.accession_or_url):
            name = _last_segment(source.accession_or_url)
            # Names that differ only in case are one file on Windows and macOS.
            if name:
                url = source.accession_or_url
                other, first = saved.setdefault(name.casefold(), (number, url))
                if first != url:
                    raise fail(number, f"saved under the same file name {name!r} as line {other}")
        if source.sha256 is not None:  # an empty sha256 states nothing
            url = source.accession_or_url
            other, sha256 = checksums.setdefault(url, (number, source.sha256))
            if sha256 != source.sha256:
                raise fail(number, f"same URL as line {other} with another sha256")
        sources.append(source)
    return sources


def _check_header(header: list[str]) -> None:
    for name in _REQUIRED:
        if name not in header:
            raise ValueError(f"missing column {name}")
    # A misspelt "sha256" must not silently drop the checksum.
    for name in header:
        if name not in (*_REQUIRED, *_OPTIONAL):
            raise ValueError(f"unknown column {name!r}")
    if len(set(header)) != len(header):
        raise ValueError("repeated column")


def _parse_row(row: dict[str, str]) -> Source:
    for name in ("component", "source", "accession_or_url"):
        if not row[name]:
            raise ValueError(f"{name} is empty")
    if not re.fullmatch(r"[0-9]+", row["bytes"]):
        raise ValueError(f"bytes {row['bytes']!r} is not a whole number of 0 or more")
    redistribution = row["redistribution"]
    if redistribution not in ("yes", "no", "unknown"):
        raise ValueError(f"redistribution {redistribution!r} is not yes, no or unknown")
    sha256 = row.get("sha256", "").lower() or None
    if sha256 is not None and not re.fullmatch(r"[0-9a-f]{64}", sha256):
        raise ValueError("sha256 is not 64 hexadecimal digits")
    return Source(
        component=row["component"],
        source=row["source"],
        accession_or_url=row["accession_or_url"],
        assembly=row["assembly"],
        file_format=row["file_format"],
        bytes=int(row["bytes"]),
        license=row["license"],
        redistribution=redistribution,
        citation=row["citation"],
        sha256=sha256,
    )


def sources_hash(sources: Sequence[Source]) -> str:
    """Hex SHA-256 of the sources as sorted JSON records, whatever their order."""
    records = sorted(
        json.dumps(asdict(s), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
        for s in sources
    )
    return hashlib.sha256("\n".join(records).encode("utf-8")).hexdigest()


def fetch(source: Source, dest_dir: Path, client: httpx.Client | None = None) -> Path:
    """Download the file of ``source`` into ``dest_dir`` and return its path.

    A file that is there with the right size (and sha256, when the source has one) is
    not downloaded again. The download goes to ``<name>.part``, which a later call
    resumes after an interruption, and gets its name only once it is complete. A
    ``.part`` file of the wrong size or checksum is deleted. Only HTTPS is used, and
    no cookies or credentials are sent.
    """
    name = _file_name(source.accession_or_url)
    destination = dest_dir / name
    if destination.is_file() and _mismatch(destination, source) is None:
        return destination
    dest_dir.mkdir(parents=True, exist_ok=True)
    part = dest_dir / f"{name}.part"
    have = part.stat().st_size if part.is_file() else 0
    if have > source.bytes:
        part.unlink()
        have = 0
    if have < source.bytes or not part.is_file():
        if client is None:
            with httpx.Client() as own:
                _download(source, part, have, own)
        else:
            _download(source, part, have, client)
    problem = _mismatch(part, source)
    if problem is not None:
        part.unlink()
        raise FetchError(f"{name}: {problem}")
    part.replace(destination)
    return destination


def _is_https(url: str) -> bool:
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and "@" not in parts.netloc


def _last_segment(url: str) -> str:
    return unquote(urlsplit(url).path.rsplit("/", 1)[-1])


def _file_name(url: str) -> str:
    """The last path segment of an HTTPS URL, if it is a plain file name on any system."""
    if not _is_https(url):
        # The text is not repeated: it may hold a password.
        raise FetchError(
            "accession_or_url is not an https:// URL without user name "
            "(accessions are not resolved here)"
        )
    name = _last_segment(url)
    if (
        not name
        or name.endswith((".", " "))
        or ".." in name
        or _UNSAFE_CHARACTERS.search(name)
        or _DEVICE_NAMES.fullmatch(name)
    ):
        raise FetchError(f"the URL does not end in a plain file name: {name!r}")
    return name


def _mismatch(path: Path, source: Source) -> str | None:
    """How the file differs from what the source says, or None."""
    size = path.stat().st_size
    if size != source.bytes:
        return f"has {size} bytes, expected {source.bytes}"
    if source.sha256 is not None and sha256_file(path) != source.sha256.lower():
        return "sha256 differs"
    return None


def _download(source: Source, part: Path, have: int, client: httpx.Client) -> None:
    """Write the file to ``part``, after its first ``have`` bytes if the server can."""
    url = source.accession_or_url
    # Identity: the size, the checksum and the range are all of the bytes as stored.
    headers = {"User-Agent": _USER_AGENT, "Accept-Encoding": "identity"}
    if have:
        headers["Range"] = f"bytes={have}-"
    # Redirects are followed here, so that each target is checked before it is asked.
    for _ in range(_MAX_REDIRECTS + 1):
        request = client.build_request("GET", url, headers=headers, timeout=_TIMEOUT)
        for header in ("Cookie", "Authorization"):
            request.headers.pop(header, None)
        response = client.send(request, stream=True, auth=None, follow_redirects=False)
        try:
            if response.has_redirect_location:
                url = str(request.url.join(response.headers["Location"]))
                if not _is_https(url):
                    raise FetchError(f"{part.stem}: redirected to a URL that is not HTTPS")
                continue
            _write(response, part, have, source.bytes)
            return
        finally:
            response.close()
    raise FetchError(f"{part.stem}: more than {_MAX_REDIRECTS} redirects")


def _write(response: httpx.Response, part: Path, have: int, size: int) -> None:
    status = response.status_code
    resumed = have > 0 and status == 206
    if resumed and not response.headers.get("Content-Range", "").startswith(f"bytes {have}-"):
        resumed = False
    if not resumed and status != 200:
        if status in (206, 416):  # the partial file does not fit what the server has
            part.unlink(missing_ok=True)
        raise FetchError(f"{part.stem}: the server answered {status}")
    with part.open("ab" if resumed else "wb") as handle:
        for chunk in response.iter_raw():
            handle.write(chunk)
            if handle.tell() > size:  # do not let a wrong answer fill the disk
                break
