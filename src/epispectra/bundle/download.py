"""A resumable HTTPS download that is checked against a size and a checksum.

Only HTTPS is used, also for redirects, and no cookies or credentials are sent.
"""

import hashlib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import urlsplit

import httpx

USER_AGENT = "bundle-build-fetch"
_TIMEOUT = httpx.Timeout(60.0)
_MAX_REDIRECTS = 10
_CHUNK = 1 << 20


class FetchError(Exception):
    """A file cannot be downloaded, or what arrived is not that file."""


def is_https(url: str) -> bool:
    """Whether ``url`` is an HTTPS URL without user name or password."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return False
    return parts.scheme == "https" and bool(parts.hostname) and "@" not in parts.netloc


def file_digest(path: Path, algorithm: str) -> str:
    """Hex digest of the bytes of a file, read in chunks."""
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def mismatch(path: Path, size: int | None, checksum: tuple[str, str] | None) -> str | None:
    """How the file differs from the expected size and (algorithm, hex digest), or None."""
    found = path.stat().st_size
    if size is not None and found != size:
        return f"has {found} bytes, expected {size}"
    if checksum is not None and file_digest(path, checksum[0]) != checksum[1].lower():
        return f"{checksum[0]} differs"
    return None


@contextmanager
def open_https(
    url: str, client: httpx.Client, headers: dict[str, str], name: str
) -> Generator[httpx.Response]:
    """The streamed answer to a GET of ``url``; ``name`` stands for it in messages."""
    # Identity: sizes, checksums and ranges are all of the bytes as stored.
    headers = {"User-Agent": USER_AGENT, "Accept-Encoding": "identity", **headers}
    # Redirects are followed here, so that each target is checked before it is asked.
    for _ in range(_MAX_REDIRECTS + 1):
        if not is_https(url):
            raise FetchError(f"{name}: redirected to a URL that is not HTTPS")
        request = client.build_request("GET", url, headers=headers, timeout=_TIMEOUT)
        for header in ("Cookie", "Authorization"):
            request.headers.pop(header, None)
        response = client.send(request, stream=True, auth=None, follow_redirects=False)
        try:
            if response.has_redirect_location:
                url = str(request.url.join(response.headers["Location"]))
                continue
            yield response
            return
        finally:
            response.close()
    raise FetchError(f"{name}: more than {_MAX_REDIRECTS} redirects")


def download(
    url: str,
    destination: Path,
    client: httpx.Client | None = None,
    *,
    size: int | None = None,
    checksum: tuple[str, str] | None = None,
) -> Path:
    """Download ``url`` to ``destination`` and return it.

    A file that is there with the expected size and checksum is not downloaded again.
    The download goes to ``<name>.part``, which a later call resumes after an
    interruption, and gets its name only once it is complete. A ``.part`` file of the
    wrong size or checksum is deleted. ``url`` must be an HTTPS URL.
    """
    checked = size is not None or checksum is not None
    if checked and destination.is_file() and mismatch(destination, size, checksum) is None:
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    part = destination.with_name(f"{destination.name}.part")
    have = part.stat().st_size if part.is_file() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    if size is None:  # only the checksum can tell that nothing is missing
        complete = have > 0 and mismatch(part, None, checksum) is None
    else:
        complete = part.is_file() and have == size
    if not complete:
        if client is None:
            with httpx.Client() as own:
                _download(url, part, have, size, own)
        else:
            _download(url, part, have, size, client)
    problem = mismatch(part, size, checksum)
    if problem is not None:
        part.unlink()
        raise FetchError(f"{destination.name}: {problem}")
    part.replace(destination)
    return destination


def _download(url: str, part: Path, have: int, size: int | None, client: httpx.Client) -> None:
    """Write the file to ``part``, after its first ``have`` bytes if the server can."""
    headers = {"Range": f"bytes={have}-"} if have else {}
    with open_https(url, client, headers, part.stem) as response:
        _write(response, part, have, size)


def _write(response: httpx.Response, part: Path, have: int, size: int | None) -> None:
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
            if size is not None and handle.tell() > size:  # a wrong answer must not fill the disk
                break
