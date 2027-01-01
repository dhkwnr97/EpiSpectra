"""The source list and the downloader. No test touches the network."""

import hashlib
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx
import pytest

from epispectra.bundle_build.sources import FetchError, Source, fetch, load_sources, sources_hash

COLUMNS = (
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
URL = "https://example.org/data/file.bin"
DATA = bytes(range(256)) * 40


def row(**changes: str) -> dict[str, str]:
    base = {
        "component": "genes",
        "source": "GENCODE",
        "accession_or_url": "https://example.org/gencode.gtf.gz",
        "assembly": "GRCh38",
        "file_format": "gtf.gz",
        "bytes": "10",
        "license": "open",
        "redistribution": "yes",
        "citation": 'Frankish et al. "GENCODE"',
    }
    return base | changes


def write_tsv(path: Path, rows: list[dict[str, str]], columns: tuple[str, ...] = COLUMNS) -> Path:
    lines = ["\t".join(columns)] + ["\t".join(r[c] for c in columns) for r in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return path


def source(data: bytes = DATA, url: str = URL, sha256: str | None = None) -> Source:
    return Source("genes", "GENCODE", url, "GRCh38", "bin", len(data), "open", "yes", "c", sha256)


def digest(data: bytes = DATA) -> str:
    return hashlib.sha256(data).hexdigest()


def body(data: bytes, size: int = 1000) -> Iterator[bytes]:
    """A streamed body: ``httpx`` reads a ``bytes`` body at once."""
    for start in range(0, len(data), size):
        yield data[start : start + size]


Handler = Callable[[httpx.Request], httpx.Response]


def client_of(handler: Handler, seen: list[httpx.Request], **kwargs: object) -> httpx.Client:
    def record(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.Client(transport=httpx.MockTransport(record), **kwargs)  # pyright: ignore[reportArgumentType]


def serve(data: bytes) -> Handler:
    def handler(request: httpx.Request) -> httpx.Response:
        wanted = request.headers.get("range")
        if wanted is None:
            return httpx.Response(200, content=body(data))
        start = int(wanted.removeprefix("bytes=").removesuffix("-"))
        content_range = f"bytes {start}-{len(data) - 1}/{len(data)}"
        return httpx.Response(
            206, headers={"Content-Range": content_range}, content=body(data[start:])
        )

    return handler


def always(status: int, data: bytes = b"", headers: dict[str, str] | None = None) -> Handler:
    """The same answer to every request."""

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(status, headers=headers, content=body(data))

    return handler


def test_load_sources_reads_rows_and_optional_sha256(tmp_path: Path) -> None:
    plain = load_sources(write_tsv(tmp_path / "a.tsv", [row()]))
    assert plain == [
        Source(
            "genes",
            "GENCODE",
            "https://example.org/gencode.gtf.gz",
            "GRCh38",
            "gtf.gz",
            10,
            "open",
            "yes",
            'Frankish et al. "GENCODE"',
            None,
        )
    ]
    columns = (*COLUMNS, "sha256")
    rows = [row(sha256="A" * 64), row(component="ccre", sha256="")]
    hashed = load_sources(write_tsv(tmp_path / "b.tsv", rows, columns))
    assert [s.sha256 for s in hashed] == ["a" * 64, None]


def test_load_sources_accepts_crlf_bom_and_blank_lines(tmp_path: Path) -> None:
    path = write_tsv(tmp_path / "a.tsv", [row()])
    text = path.read_text(encoding="utf-8").replace("\n", "\r\n") + "\r\n"
    path.write_bytes(b"\xef\xbb\xbf" + text.encode())
    assert len(load_sources(path)) == 1


@pytest.mark.parametrize(
    ("rows", "message"),
    [
        ([row(), row(component="x", redistribution="maybe")], r"line 3: redistribution 'maybe'"),
        ([row(bytes="-1")], r"line 2: bytes '-1'"),
        ([row(bytes="1.5")], r"line 2: bytes '1.5'"),
        ([row(bytes="")], r"line 2: bytes ''"),
        ([row(), row(component="x"), row(license="other")], r"line 4: same file as line 2"),
        ([row(accession_or_url="")], r"line 2: accession_or_url is empty"),
        ([row(citation="a\tb")], r"line 2: 10 fields, expected 9"),
    ],
)
def test_load_sources_rejects_bad_rows(
    tmp_path: Path, rows: list[dict[str, str]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        load_sources(write_tsv(tmp_path / "s.tsv", rows))


def test_load_sources_rejects_bad_header(tmp_path: Path) -> None:
    without = tuple(c for c in COLUMNS if c != "license")
    with pytest.raises(ValueError, match=r"line 1: missing column license"):
        load_sources(write_tsv(tmp_path / "a.tsv", [row()], without))
    misspelt = (*COLUMNS, "sha-256")
    with pytest.raises(ValueError, match=r"line 1: unknown column 'sha-256'"):
        load_sources(write_tsv(tmp_path / "b.tsv", [row(**{"sha-256": ""})], misspelt))
    with pytest.raises(ValueError, match=r"line 1: repeated column"):
        load_sources(write_tsv(tmp_path / "c.tsv", [row()], (*COLUMNS, "bytes")))


def test_load_sources_rejects_bad_sha256(tmp_path: Path) -> None:
    columns = (*COLUMNS, "sha256")
    with pytest.raises(ValueError, match=r"line 2: sha256"):
        load_sources(write_tsv(tmp_path / "a.tsv", [row(sha256="abc")], columns))


def test_sources_hash_ignores_row_order(tmp_path: Path) -> None:
    rows = [row(), row(component="ccre")]
    a = load_sources(write_tsv(tmp_path / "a.tsv", rows))
    b = load_sources(write_tsv(tmp_path / "b.tsv", rows[::-1]))
    assert sources_hash(a) == sources_hash(b) and len(sources_hash(a)) == 64
    c = load_sources(write_tsv(tmp_path / "c.tsv", [row(), row(component="ccre", bytes="11")]))
    assert sources_hash(c) != sources_hash(a)


def test_fetch_downloads_without_credentials(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []
    client = client_of(serve(DATA), seen, cookies={"session": "x"}, auth=("user", "password"))
    path = fetch(source(sha256=digest()), tmp_path / "new", client)
    assert path == tmp_path / "new" / "file.bin" and path.read_bytes() == DATA
    assert [p.name for p in path.parent.iterdir()] == ["file.bin"]
    headers = seen[0].headers
    assert headers["user-agent"] == "bundle-build-fetch"
    assert headers["accept-encoding"] == "identity"
    assert "cookie" not in headers and "authorization" not in headers and "range" not in headers


def test_fetch_resumes_and_checks(tmp_path: Path) -> None:
    half = len(DATA) // 2
    (tmp_path / "file.bin.part").write_bytes(DATA[:half])
    seen: list[httpx.Request] = []
    path = fetch(source(sha256=digest()), tmp_path, client_of(serve(DATA), seen))
    assert [r.headers["range"] for r in seen] == [f"bytes={half}-"]
    assert path.read_bytes() == DATA and not (tmp_path / "file.bin.part").exists()

    # A complete file is not asked for again.
    seen.clear()
    assert fetch(source(sha256=digest()), tmp_path, client_of(serve(DATA), seen)) == path
    assert seen == []

    bad = tmp_path / "bad"
    with pytest.raises(FetchError, match="sha256"):
        fetch(source(sha256="0" * 64), bad, client_of(serve(DATA), seen))
    assert list(bad.iterdir()) == []


def test_fetch_takes_a_full_answer_to_a_range_request(tmp_path: Path) -> None:
    (tmp_path / "file.bin.part").write_bytes(b"stale" * 10)
    seen: list[httpx.Request] = []
    path = fetch(source(sha256=digest()), tmp_path, client_of(always(200, DATA), seen))
    assert "range" in seen[0].headers and path.read_bytes() == DATA


@pytest.mark.parametrize("sent", [DATA[:-1], DATA + b"x"])
def test_fetch_size_mismatch_leaves_nothing(tmp_path: Path, sent: bytes) -> None:
    with pytest.raises(FetchError, match="bytes"):
        fetch(source(), tmp_path, client_of(always(200, sent), []))
    assert list(tmp_path.iterdir()) == []


def test_fetch_replaces_a_wrong_file(tmp_path: Path) -> None:
    (tmp_path / "file.bin").write_bytes(b"z" * len(DATA))
    seen: list[httpx.Request] = []
    path = fetch(source(sha256=digest()), tmp_path, client_of(serve(DATA), seen))
    assert len(seen) == 1 and path.read_bytes() == DATA


def test_fetch_renames_a_complete_part_file(tmp_path: Path) -> None:
    (tmp_path / "file.bin.part").write_bytes(DATA)
    seen: list[httpx.Request] = []
    path = fetch(source(sha256=digest()), tmp_path, client_of(serve(DATA), seen))
    assert seen == [] and path.read_bytes() == DATA


def test_fetch_keeps_the_part_file_when_the_connection_drops(tmp_path: Path) -> None:
    def broken() -> Iterator[bytes]:
        yield DATA[:1000]
        raise httpx.ReadError("dropped")

    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=broken())

    with pytest.raises(httpx.ReadError):
        fetch(source(), tmp_path, client_of(handler, []))
    assert (tmp_path / "file.bin.part").read_bytes() == DATA[:1000]


@pytest.mark.parametrize(
    ("status", "headers"),
    [(206, {"Content-Range": "bytes 0-9/10"}), (206, {}), (416, {})],
)
def test_fetch_rejects_a_wrong_range_answer(
    tmp_path: Path, status: int, headers: dict[str, str]
) -> None:
    (tmp_path / "file.bin.part").write_bytes(DATA[:100])
    handler = always(status, DATA, headers)
    with pytest.raises(FetchError):
        fetch(source(), tmp_path, client_of(handler, []))
    assert list(tmp_path.iterdir()) == []


def test_fetch_keeps_the_part_file_on_a_server_error(tmp_path: Path) -> None:
    (tmp_path / "file.bin.part").write_bytes(DATA[:100])
    handler = always(503)
    with pytest.raises(FetchError, match="503"):
        fetch(source(), tmp_path, client_of(handler, []))
    assert (tmp_path / "file.bin.part").read_bytes() == DATA[:100]


def test_fetch_follows_https_redirects_without_cookies(tmp_path: Path) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "example.org":
            headers = {"Location": "https://cdn.example.net/blob?sig=1", "Set-Cookie": "a=b"}
            return httpx.Response(302, headers=headers)
        return serve(DATA)(request)

    seen: list[httpx.Request] = []
    path = fetch(source(), tmp_path, client_of(handler, seen))
    # The name comes from the source, not from the redirect.
    assert path.name == "file.bin" and path.read_bytes() == DATA
    assert len(seen) == 2 and "cookie" not in seen[1].headers


@pytest.mark.parametrize("target", ["http://example.org/file.bin", "ftp://example.org/x"])
def test_fetch_refuses_a_redirect_off_https(tmp_path: Path, target: str) -> None:
    handler = always(302, headers={"Location": target})
    seen: list[httpx.Request] = []
    with pytest.raises(FetchError, match="HTTPS"):
        fetch(source(), tmp_path, client_of(handler, seen))
    assert len(seen) == 1


def test_fetch_stops_a_redirect_loop(tmp_path: Path) -> None:
    handler = always(302, headers={"Location": URL})
    seen: list[httpx.Request] = []
    with pytest.raises(FetchError, match="redirects"):
        fetch(source(), tmp_path, client_of(handler, seen))
    assert len(seen) <= 11


@pytest.mark.parametrize(
    "url",
    [
        "ENCFF123ABC",
        "http://example.org/file.bin",
        "https://user:pw@example.org/file.bin",
        "https://example.org/",
        "https://example.org/dir/",
        "https://example.org/dir/..",
        "https://example.org/a%2Fb",
        "https://example.org/a%5Cb",
        "https://example.org/%2e%2e",
        "https://example.org/C:x",
        "https://example.org/x.",
        "https://example.org/NUL.txt",
    ],
)
def test_fetch_refuses_bad_urls_before_any_request(tmp_path: Path, url: str) -> None:
    seen: list[httpx.Request] = []
    with pytest.raises(FetchError):
        fetch(source(url=url), tmp_path / "d", client_of(serve(DATA), seen))
    assert seen == [] and not (tmp_path / "d").exists()


@pytest.mark.parametrize("second", ["b/data.bed", "b/DATA.bed", "b/d%61ta.bed?x=1"])
def test_two_rows_saved_under_one_file_name_are_refused(tmp_path: Path, second: str) -> None:
    columns = (
        "component\tsource\taccession_or_url\tassembly\tfile_format\tbytes\tlicense"
        "\tredistribution\tcitation\n"
    )
    row = "e2g\t{}\thttps://example.org/{}\tGRCh38\tbed\t1\tl\tyes\tc\n"
    path = tmp_path / "sources.tsv"
    path.write_text(columns + row.format("one", "a/data.bed") + row.format("two", second))
    with pytest.raises(ValueError, match=r"line 3: saved under the same file name .* as line 2"):
        load_sources(path)


@pytest.mark.parametrize(
    ("checksums", "lines"),
    [(("a", "b"), (3, 2)), (("", "a", "b"), (4, 3)), (("a", "", "b"), (4, 2))],
)
def test_one_url_with_two_checksums_is_refused(
    tmp_path: Path, checksums: tuple[str, ...], lines: tuple[int, int]
) -> None:
    rows = [row(component=f"c{i}", sha256=value * 64) for i, value in enumerate(checksums)]
    path = write_tsv(tmp_path / "a.tsv", rows, (*COLUMNS, "sha256"))
    message = f"line {lines[0]}: same URL as line {lines[1]} with another sha256"
    with pytest.raises(ValueError, match=message):
        load_sources(path)


def test_one_url_listed_for_two_components_is_allowed(tmp_path: Path) -> None:
    rows = [
        row(sha256="a" * 64),
        row(component="ccre", sha256="A" * 64),
        row(component="x", sha256=""),
    ]
    path = write_tsv(tmp_path / "a.tsv", rows, (*COLUMNS, "sha256"))
    assert len(load_sources(path)) == 3
