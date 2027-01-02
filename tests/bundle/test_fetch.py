"""Packing a bundle into the files of a record, and fetching a record and the reference.

The records and UCSC are served by ``httpx.MockTransport``; nothing goes to a network.
"""

import gzip
import hashlib
import io
import json
import shutil
import tarfile
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import pytest

from epispectra.bundle import fetch as fetch_module
from epispectra.bundle.download import FetchError
from epispectra.bundle.fetch import (
    CHAIN_URL,
    FASTA_URL,
    DestinationError,
    fetch_bundle,
    fetch_reference,
    record_file_name,
    source_bytes,
    unbuilt_components,
)
from epispectra.bundle.manifest import BundleError, verify_bundle
from epispectra.bundle.reader import Bundle
from epispectra.bundle_build import pack
from epispectra.bundle_build.assemble import assemble
from epispectra.bundle_build.pack import pack_bundle
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from tests.fixtures.mini_bundle import MiniBundle

SOURCES = Path(__file__).parents[1] / "fixtures" / "bundle_sources.tsv"
RECORD = "123"
API = f"https://zenodo.org/api/records/{RECORD}"
SIGNALS = ("ccre_signal/access/BS1.u8.zst", "ccre_signal/h3k27ac/BS1.u8.zst")

Handler = Callable[[httpx.Request], httpx.Response]


def tree(root: Path) -> dict[str, bytes]:
    """Every file below ``root`` and its bytes."""
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def make_work(tmp_path: Path, mini: MiniBundle) -> Path:
    work = tmp_path / "work"
    shutil.copytree(mini.root, work, ignore=shutil.ignore_patterns("bundle_manifest.json"))
    for number, name in enumerate(SIGNALS):
        (work / name).parent.mkdir(parents=True, exist_ok=True)
        (work / name).write_bytes(bytes([number]) * 5000)
    return work


@pytest.fixture
def bundle_dir(tmp_path: Path, mini: MiniBundle) -> Path:
    return assemble(make_work(tmp_path, mini), tmp_path / "assembled", "2.0.0", SOURCES)


@pytest.fixture
def packed(tmp_path: Path, bundle_dir: Path) -> dict[str, bytes]:
    """The record files of the assembled bundle, by name."""
    return {p.name: p.read_bytes() for p in pack_bundle(bundle_dir, tmp_path / "record")}


class Record(NamedTuple):
    client: httpx.Client
    seen: list[httpx.Request]

    def downloaded(self) -> list[str]:
        return [r.url.path.split("/")[-2] for r in self.seen if r.url.path.endswith("/content")]


def body(data: bytes) -> Iterator[bytes]:
    """The content as a stream; httpx reads plain bytes at once, which a download cannot."""
    yield data


def ranged(data: bytes, request: httpx.Request) -> httpx.Response:
    wanted = request.headers.get("range")
    if wanted is None:
        return httpx.Response(200, content=body(data))
    start = int(wanted.removeprefix("bytes=").removesuffix("-"))
    headers = {"Content-Range": f"bytes {start}-{len(data) - 1}/{len(data)}"}
    return httpx.Response(206, content=body(data[start:]), headers=headers)


def client_for(handler: Handler, seen: list[httpx.Request]) -> httpx.Client:
    def recorded(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    return httpx.Client(
        transport=httpx.MockTransport(recorded), cookies={"session": "x"}, auth=("user", "pw")
    )


def serve(
    files: Mapping[str, bytes],
    *,
    stated: Mapping[str, bytes] | None = None,
    override: Mapping[str, Handler] | None = None,
) -> Record:
    """A record of ``files``; ``stated`` gives other bytes to take size and md5 from."""
    listing = [
        {
            "id": name,
            "key": name,
            "size": len((stated or {}).get(name, data)),
            "checksum": "md5:" + hashlib.md5((stated or {}).get(name, data)).hexdigest(),
            "links": {"self": f"{API}/files/{name}/content"},
        }
        for name, data in files.items()
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == API:
            return httpx.Response(200, json={"id": int(RECORD), "files": listing})
        name = request.url.path.split("/")[-2]
        if override and name in override:
            return override[name](request)
        return ranged(files[name], request)

    seen: list[httpx.Request] = []
    return Record(client_for(handler, seen), seen)


# --- the record layout and pack -------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "record_file"),
    [
        ("ccre.parquet", "ccre.parquet"),
        ("bundle_manifest.json", "bundle_manifest.json"),
        ("e2g_links/chr1.parquet", "e2g_links.tar"),
        ("motifs/release.json", "motifs.tar"),
        ("ccre_signal/access/BS1.u8.zst", "ccre_signal.access.tar"),
    ],
)
def test_record_file_name(name: str, record_file: str) -> None:
    assert record_file_name(name) == record_file


def test_pack_is_deterministic(tmp_path: Path, bundle_dir: Path) -> None:
    a = pack_bundle(bundle_dir, tmp_path / "a")
    for path in bundle_dir.rglob("*"):
        path.touch()  # times of the files must not reach the archives
    b = pack_bundle(bundle_dir, tmp_path / "b")
    assert [p.name for p in a] == [p.name for p in b] == sorted(tree(tmp_path / "a"))
    assert tree(tmp_path / "a") == tree(tmp_path / "b")
    names = {p.name for p in a}
    assert {"e2g_links.tar", "motifs.tar", "ccre_signal.access.tar", "ccre.parquet"} <= names
    assert {"bundle_manifest.json", "SHA256SUMS", "LICENSES.md", "SOURCES.tsv"} <= names
    with tarfile.open(tmp_path / "a" / "e2g_links.tar") as archive:
        members = archive.getmembers()
    assert [m.name for m in members] == sorted(m.name for m in members)
    assert all(m.isreg() and m.name.startswith("e2g_links/") for m in members)
    assert {(m.mtime, m.uid, m.gid, m.uname, m.gname, m.mode) for m in members} == {
        (0, 0, 0, "", "", 0o644)
    }


@pytest.mark.parametrize(
    "name", ["notes.txt", "e2g_links/extra.parquet", "local_files.json", ".DS_Store"]
)
def test_pack_refuses_a_file_that_is_not_published(
    tmp_path: Path, bundle_dir: Path, name: str
) -> None:
    (bundle_dir / name).write_bytes(b"{}")
    with pytest.raises(BundleError, match=name):
        pack_bundle(bundle_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_pack_refuses_a_bundle_that_does_not_verify(tmp_path: Path, bundle_dir: Path) -> None:
    (bundle_dir / "genes.parquet").write_bytes(b"x")
    with pytest.raises(BundleError, match=r"genes\.parquet"):
        pack_bundle(bundle_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "name", ["m2_tracks.parquet", "validation/m2_run/scores.tsv", "validation/M2_scores.tsv"]
)
def test_pack_refuses_alphagenome_outputs(tmp_path: Path, bundle_dir: Path, name: str) -> None:
    """Also when the manifest lists the file, as in a bundle that was made by hand."""
    path = bundle_dir / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x")
    manifest = json.loads((bundle_dir / "bundle_manifest.json").read_text(encoding="utf-8"))
    manifest["files"][name] = {"sha256": hashlib.sha256(b"x").hexdigest(), "bytes": 1}
    (bundle_dir / "bundle_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(BundleError, match=f"AlphaGenome.*{name}"):
        pack_bundle(bundle_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_pack_refuses_a_listed_optional_file_that_is_gone(tmp_path: Path, bundle_dir: Path) -> None:
    (bundle_dir / SIGNALS[0]).unlink()
    with pytest.raises(BundleError, match=SIGNALS[0]):
        pack_bundle(bundle_dir, tmp_path / "out")


def test_pack_refuses_out_dir_inside_or_taken(tmp_path: Path, bundle_dir: Path) -> None:
    for out in (bundle_dir / "out", bundle_dir, tmp_path):
        with pytest.raises(ValueError, match="inside each other"):
            pack_bundle(bundle_dir, out)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "keep").write_bytes(b"x")
    with pytest.raises(ValueError, match="not an empty directory"):
        pack_bundle(bundle_dir, taken)
    assert tree(taken) == {"keep": b"x"}


def test_pack_refuses_more_than_100_record_files(
    tmp_path: Path, mini: MiniBundle, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = make_work(tmp_path, mini)
    bundle = assemble(work, tmp_path / "assembled", "2.0.0", SOURCES)
    count = len(pack_bundle(bundle, tmp_path / "ok"))
    assert pack.MAX_RECORD_FILES == 100
    monkeypatch.setattr(pack, "MAX_RECORD_FILES", count - 1)
    with pytest.raises(BundleError, match=f"{count} files"):
        pack_bundle(bundle, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def _make_optional(manifest: bytes, entry: str) -> bytes:
    data = json.loads(manifest)
    data["optional"].append(entry)
    return json.dumps(data).encode()


def test_pack_refuses_a_required_file_that_is_optional(tmp_path: Path, bundle_dir: Path) -> None:
    path = bundle_dir / "bundle_manifest.json"
    path.write_bytes(_make_optional(path.read_bytes(), "ccre.parquet"))
    with pytest.raises(BundleError, match="cannot be optional"):
        pack_bundle(bundle_dir, tmp_path / "out")
    assert not (tmp_path / "out").exists()


# --- fetch_bundle ---------------------------------------------------------------------


def test_fetch_bundle_with_mock_record(tmp_path: Path, packed: dict[str, bytes]) -> None:
    around = tmp_path / "around"
    around.mkdir()
    record = serve(packed)
    dest = around / "bundle"
    assert fetch_bundle(RECORD, dest, client=record.client) == dest
    assert verify_bundle(dest) == [] and Bundle(dest).version == "2.0.0"
    assert not (dest / "ccre_signal").exists() and not list(dest.glob("*.tar"))
    assert "ccre_signal.access.tar" not in record.downloaded()
    assert [p.name for p in around.iterdir()] == ["bundle"]  # nothing outside dest
    for request in record.seen:
        assert request.url.scheme == "https"
        assert "cookie" not in request.headers and "authorization" not in request.headers
        assert "epispectra" not in request.headers["user-agent"].lower()

    full = serve(packed)
    fetch_bundle(RECORD, around / "full", include_optional=True, client=full.client)
    assert all((around / "full" / name).is_file() for name in SIGNALS)
    assert {"ccre_signal.access.tar", "ccre_signal.h3k27ac.tar"} <= set(full.downloaded())

    wrong = bytearray(packed["genes.parquet"])
    wrong[0] ^= 1
    bad = serve({**packed, "genes.parquet": bytes(wrong)}, stated=packed)
    with pytest.raises(FetchError, match=r"genes\.parquet: md5 differs"):
        fetch_bundle(RECORD, around / "bad", client=bad.client)
    assert not list((around / "bad").glob("genes.parquet*"))
    assert sorted(p.name for p in around.iterdir()) == ["bad", "bundle", "full"]


def test_pack_then_fetch_gives_the_same_files(tmp_path: Path, bundle_dir: Path) -> None:
    files = {p.name: p.read_bytes() for p in pack_bundle(bundle_dir, tmp_path / "record")}
    dest = tmp_path / "fetched copy 묶음"
    fetch_bundle(RECORD, dest, include_optional=True, client=serve(files).client)
    assert tree(dest) == tree(bundle_dir)


def test_fetch_ignores_other_record_files(tmp_path: Path, packed: dict[str, bytes]) -> None:
    record = serve({**packed, "README.txt": b"hello", "../evil": b"x"})
    fetch_bundle(RECORD, tmp_path / "d", client=record.client)
    assert "README.txt" not in record.downloaded() and not (tmp_path / "d" / "README.txt").exists()
    assert not (tmp_path / "evil").exists()


@pytest.mark.parametrize("name", ["ccre.parquet", "e2g_links.tar"])
def test_fetch_resumes_after_an_interrupted_download(
    tmp_path: Path, packed: dict[str, bytes], name: str
) -> None:
    half = len(packed[name]) // 2

    def dropped(_: httpx.Request) -> httpx.Response:
        def chunks() -> Iterator[bytes]:
            yield packed[name][:half]
            raise httpx.ReadError("dropped")

        return httpx.Response(200, content=chunks())

    dest = tmp_path / "d"
    with pytest.raises(FetchError, match=name):
        fetch_bundle(RECORD, dest, client=serve(packed, override={name: dropped}).client)
    assert (dest / f"{name}.part").stat().st_size == half
    record = serve(packed)
    fetch_bundle(RECORD, dest, client=record.client)
    ranges = {r.url.path.split("/")[-2]: r.headers.get("range") for r in record.seen[1:]}
    assert ranges[name] == f"bytes={half}-" and "bundle_manifest.json" not in ranges
    fetch_bundle(RECORD, tmp_path / "once", client=serve(packed).client)
    assert tree(dest) == tree(tmp_path / "once")


def test_second_fetch_downloads_nothing(tmp_path: Path, packed: dict[str, bytes]) -> None:
    dest = tmp_path / "d"
    fetch_bundle(RECORD, dest, client=serve(packed).client)
    before = tree(dest)
    record = serve(packed)
    assert fetch_bundle(RECORD, dest, client=record.client) == dest
    assert record.downloaded() == [] and tree(dest) == before
    (dest / "e2g_links" / "chr1.parquet").write_bytes(b"broken")
    again = serve(packed)
    fetch_bundle(RECORD, dest, client=again.client)
    assert again.downloaded() == ["e2g_links.tar"] and tree(dest) == before


@pytest.mark.parametrize("other", ["notes.txt", "e2g_links/mine.txt", "mine/empty/"])
def test_fetch_refuses_a_directory_with_anything_else(
    tmp_path: Path, packed: dict[str, bytes], other: str
) -> None:
    dest = tmp_path / "d"
    fetch_bundle(RECORD, dest, client=serve(packed).client)
    if other.endswith("/"):
        (dest / other).mkdir(parents=True)
    else:
        (dest / other).write_bytes(b"mine")
    record = serve(packed)
    with pytest.raises(DestinationError, match=other.split("/", maxsplit=1)[0]):
        fetch_bundle(RECORD, dest, client=record.client)
    assert record.downloaded() == []


def test_fetch_refuses_a_directory_that_is_not_this_record(
    tmp_path: Path, packed: dict[str, bytes]
) -> None:
    for name, content in (("notes.txt", b"x"), ("bundle_manifest.json", b"{}")):
        dest = tmp_path / f"d-{name}"
        dest.mkdir()
        (dest / name).write_bytes(content)
        with pytest.raises(DestinationError):
            fetch_bundle(RECORD, dest, client=serve(packed).client)
        assert tree(dest) == {name: content}
    (tmp_path / "file").write_bytes(b"x")
    with pytest.raises(DestinationError):
        fetch_bundle(RECORD, tmp_path / "file", client=serve(packed).client)


def test_fetch_keeps_files_that_were_built_locally(
    tmp_path: Path, packed: dict[str, bytes]
) -> None:
    dest = tmp_path / "d"
    fetch_bundle(RECORD, dest, client=serve(packed).client)
    (dest / "local_files.json").write_text("{}", encoding="utf-8")
    fetch_bundle(RECORD, dest, client=serve(packed).client)
    assert (dest / "local_files.json").is_file()


@pytest.mark.parametrize("at", ["e2g_links", "ccre.parquet.part", "outside-link"])
def test_fetch_does_not_write_through_a_symlink(
    tmp_path: Path, packed: dict[str, bytes], at: str
) -> None:
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "file").write_bytes(b"keep")
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "bundle_manifest.json").write_bytes(packed["bundle_manifest.json"])
    target = outside if at == "e2g_links" else outside / "file"
    try:
        (dest / at).symlink_to(target, target_is_directory=target.is_dir())
    except OSError:
        pytest.skip("this system does not allow symlinks")
    with pytest.raises(DestinationError, match=at):
        fetch_bundle(RECORD, dest, client=serve(packed).client)
    assert tree(outside) == {"file": b"keep"}


def _member(name: str, kind: bytes = tarfile.REGTYPE, data: bytes = b"", link: str = "") -> Any:
    info = tarfile.TarInfo(name)
    info.type = kind
    info.linkname = link
    info.size = len(data) if kind == tarfile.REGTYPE else 0
    return info, data


def _archive(*members: Any) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w", format=tarfile.PAX_FORMAT) as archive:
        for info, data in members:
            archive.addfile(info, io.BytesIO(data) if info.isreg() else None)
    return buffer.getvalue()


@pytest.mark.parametrize(
    "member",
    [
        _member("e2g_links/link", tarfile.SYMTYPE, link="../../outside"),
        _member("e2g_links/chr1.parquet", tarfile.LNKTYPE, link="ccre.parquet"),
        _member("e2g_links/device", tarfile.CHRTYPE),
        _member("e2g_links/pipe", tarfile.FIFOTYPE),
        _member("e2g_links/dir", tarfile.DIRTYPE),
        _member("/tmp/absolute", data=b"x"),
        _member("e2g_links/../../outside", data=b"x"),
        _member("e2g_links//chr1.parquet", data=b"x"),
        _member("e2g_links/./chr1.parquet", data=b"x"),
        _member("C:/outside", data=b"x"),
        _member("e2g_links\\chr1.parquet", data=b"x"),
        _member("motifs/release.json", data=b"x"),
        _member("ccre.parquet", data=b"x"),
        _member("e2g_links/Chr1.parquet", data=b"x"),
        _member("e2g_links/unlisted.parquet", data=b"x"),
    ],
    ids=lambda member: f"{member[0].type.decode()}:{member[0].name}",
)
def test_fetch_refuses_an_archive_member(
    tmp_path: Path, packed: dict[str, bytes], member: Any
) -> None:
    # A good member after the bad one: nothing further may be extracted.
    later = _member("e2g_links/chr2.parquet", data=b"later")
    around = tmp_path / "around"
    around.mkdir()
    record = serve({**packed, "e2g_links.tar": _archive(member, later)})
    with pytest.raises(BundleError, match=r"e2g_links\.tar"):
        fetch_bundle(RECORD, around / "d", client=record.client)
    assert [p.name for p in around.iterdir()] == ["d"]
    assert not (around / "d" / "e2g_links" / "chr2.parquet").exists()
    assert not (tmp_path / "outside").exists() and not Path("/tmp/absolute").exists()


@pytest.mark.parametrize("content", [b"not a tar" * 200, _archive()], ids=["garbage", "empty"])
def test_fetch_refuses_a_broken_archive(
    tmp_path: Path, packed: dict[str, bytes], content: bytes
) -> None:
    record = serve({**packed, "e2g_links.tar": content})
    with pytest.raises(BundleError, match=r"e2g_links\.tar"):
        fetch_bundle(RECORD, tmp_path / "d", client=record.client)


def test_fetch_names_a_record_file_that_is_missing(
    tmp_path: Path, packed: dict[str, bytes]
) -> None:
    del packed["motifs.tar"]
    record = serve(packed)
    with pytest.raises(BundleError, match=r"motifs\.tar"):
        fetch_bundle(RECORD, tmp_path / "d", client=record.client)
    assert record.downloaded() == ["bundle_manifest.json"]


def test_fetch_stops_at_an_incompatible_schema_major(
    tmp_path: Path, packed: dict[str, bytes]
) -> None:
    manifest = json.loads(packed["bundle_manifest.json"])
    manifest["schema_major"] = 3
    record = serve({**packed, "bundle_manifest.json": json.dumps(manifest).encode()})
    with pytest.raises(BundleError, match="major 3 is not supported"):
        fetch_bundle(RECORD, tmp_path / "d", client=record.client)
    assert record.downloaded() == ["bundle_manifest.json"] and not (tmp_path / "d").exists()


@pytest.mark.parametrize("entry", ["ccre.parquet", "e2g_links/", "motifs/", "theta_frozen.json"])
def test_fetch_refuses_a_required_file_that_is_optional(
    tmp_path: Path, packed: dict[str, bytes], entry: str
) -> None:
    manifest = _make_optional(packed["bundle_manifest.json"], entry)
    record = serve({**packed, "bundle_manifest.json": manifest})
    with pytest.raises(BundleError, match="cannot be optional"):
        fetch_bundle(RECORD, tmp_path / "d", client=record.client)
    assert record.downloaded() == ["bundle_manifest.json"] and not (tmp_path / "d").exists()


def test_fetch_leaves_a_manifest_that_was_there(tmp_path: Path, packed: dict[str, bytes]) -> None:
    manifest = json.loads(packed["bundle_manifest.json"])
    manifest["schema_major"] = 3
    newer = json.dumps(manifest).encode()
    dest = tmp_path / "d"
    dest.mkdir()
    (dest / "bundle_manifest.json").write_bytes(newer)
    with pytest.raises(BundleError, match="major 3"):
        client = serve({**packed, "bundle_manifest.json": newer}).client
        fetch_bundle(RECORD, dest, client=client)
    assert tree(dest) == {"bundle_manifest.json": newer}


def test_fetch_stops_without_disk_space(
    tmp_path: Path, packed: dict[str, bytes], monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(path: object) -> Any:
        return shutil._ntuple_diskusage(10, 9, 1)  # pyright: ignore

    monkeypatch.setattr(fetch_module.shutil, "disk_usage", full)
    record = serve(packed)
    with pytest.raises(BundleError, match=r"needs [0-9,]+ bytes.*1 bytes are free"):
        fetch_bundle(RECORD, tmp_path / "d", client=record.client)
    assert record.downloaded() == ["bundle_manifest.json"]


@pytest.mark.parametrize(
    "answer",
    [
        httpx.Response(404),
        httpx.Response(200, content=b"<html>"),
        httpx.Response(200, json={"id": 123}),
        httpx.Response(302, headers={"Location": "http://zenodo.org/x"}),
    ],
)
def test_fetch_reports_a_bad_record_answer(tmp_path: Path, answer: httpx.Response) -> None:
    client = client_for(lambda _: answer, [])
    with pytest.raises((FetchError, BundleError)):
        fetch_bundle(RECORD, tmp_path / "d", client=client)
    assert not (tmp_path / "d").exists()


def test_fetch_refuses_a_record_id_that_is_not_a_number(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="record id"):
        fetch_bundle("../x", tmp_path / "d")


def test_unbuilt_components(tmp_path: Path, mini: MiniBundle) -> None:
    rows = SOURCES.read_text(encoding="utf-8").splitlines()
    split = [row.split("\t") for row in rows]
    for row in split[1:]:
        if row[0] == "e2g":
            row[7] = "unknown"
    sources = tmp_path / "sources.tsv"
    sources.write_text("".join("\t".join(r) + "\n" for r in split), encoding="utf-8")
    bundle = assemble(make_work(tmp_path, mini), tmp_path / "b", "2.0.0", sources)
    files = {p.name: p.read_bytes() for p in pack_bundle(bundle, tmp_path / "record")}
    dest = fetch_bundle(RECORD, tmp_path / "d", client=serve(files).client)
    assert unbuilt_components(dest) == ["e2g"]
    assert source_bytes(dest, ["e2g"]) == 200 and source_bytes(dest, []) == 0
    (dest / "e2g_links").mkdir()
    (dest / "e2g_links" / "chr1.parquet").write_bytes(b"built")
    assert unbuilt_components(dest) == ["e2g"]  # there, but not recorded
    recorded = {
        "e2g_links/chr1.parquet": {"sha256": hashlib.sha256(b"built").hexdigest(), "bytes": 5}
    }
    (dest / "local_files.json").write_text(json.dumps(recorded), encoding="utf-8")
    assert unbuilt_components(dest) == []
    (dest / "e2g_links" / "chr2.parquet").write_bytes(b"more")
    assert unbuilt_components(dest) == ["e2g"]  # one file is not recorded
    (dest / "e2g_links" / "chr2.parquet").unlink()
    (dest / "e2g_links" / "chr1.parquet").unlink()
    assert unbuilt_components(dest) == ["e2g"]  # recorded, but gone


def test_fetch_accepts_what_an_interrupted_local_build_leaves(
    tmp_path: Path, mini: MiniBundle
) -> None:
    text = SOURCES.read_text(encoding="utf-8")
    sources = tmp_path / "sources.tsv"
    sources.write_text(
        "".join(
            line.replace("\tyes\t", "\tno\t") if line.startswith(("ccre", "signals")) else line
            for line in text.splitlines(keepends=True)
        ),
        encoding="utf-8",
    )
    bundle = assemble(make_work(tmp_path, mini), tmp_path / "b", "2.0.0", sources)
    files = {p.name: p.read_bytes() for p in pack_bundle(bundle, tmp_path / "record")}
    dest = fetch_bundle(RECORD, tmp_path / "d", client=serve(files).client)
    for name in ("ccre.parquet.part", "local_files.json.part"):
        (dest / name).write_bytes(b"half")
    fetch_bundle(RECORD, dest, client=serve(files).client)


# --- fetch_reference ------------------------------------------------------------------

FASTA = b">chr1\nACGTACGTAC\nGTAC\n>chr2\nTTTT\n"
CHAIN = b"chain 1000 chr1 100 + 0 10 chr1 100 + 5 15 1\n10\n\n"


def ucsc(*, fasta_md5: str | None = None) -> Record:
    files = {
        FASTA_URL: gzip.compress(FASTA, mtime=0),
        CHAIN_URL: gzip.compress(CHAIN, mtime=0),
    }
    for url, data in list(files.items()):
        folder, name = url.rsplit("/", 1)
        md5 = fasta_md5 if url == FASTA_URL and fasta_md5 else hashlib.md5(data).hexdigest()
        files[f"{folder}/md5sum.txt"] = f"{'0' * 32}  other.gz\n{md5}  {name}\n".encode()

    def handler(request: httpx.Request) -> httpx.Response:
        return ranged(files[str(request.url)], request)

    seen: list[httpx.Request] = []
    return Record(client_for(handler, seen), seen)


def test_fetch_reference(tmp_path: Path) -> None:
    dest = tmp_path / "ref 참조"
    server = ucsc()
    paths = fetch_reference(dest, client=server.client)
    assert paths == {
        "fasta": dest / "hg38.fa",
        "fai": dest / "hg38.fa.fai",
        "chain": dest / "hg19ToHg38.over.chain.gz",
    }
    assert sorted(tree(dest)) == [
        "hg19ToHg38.over.chain.gz",
        "hg38.fa",
        "hg38.fa.fai",
        "reference.json",
    ]
    assert paths["fasta"].read_bytes() == FASTA
    assert RefGenome(paths["fasta"]).fetch("chr1", 0, 12) == "ACGTACGTACGT"
    assert Lifter(paths["chain"]).lift("chr1", 1) == ("chr1", 6, "+")
    info = json.loads((dest / "reference.json").read_text(encoding="utf-8"))
    packed_fasta = gzip.compress(FASTA, mtime=0)
    assert info["fasta"]["download_bytes"] == len(packed_fasta)
    assert info["fasta"]["download_md5"] == hashlib.md5(packed_fasta).hexdigest()
    assert info["chain"]["download_md5"] == hashlib.md5(paths["chain"].read_bytes()).hexdigest()
    for request in server.seen:
        assert "cookie" not in request.headers and "authorization" not in request.headers

    before, again = tree(dest), ucsc()
    assert fetch_reference(dest, client=again.client) == paths
    assert again.seen == [] and tree(dest) == before

    paths["fai"].unlink()
    assert fetch_reference(dest, client=again.client) == paths
    assert again.seen == [] and tree(dest) == before


def test_fetch_reference_without_chain(tmp_path: Path) -> None:
    server = ucsc()
    paths = fetch_reference(tmp_path, with_chain=False, client=server.client)
    assert sorted(paths) == ["fai", "fasta"]
    assert not any("chain" in str(r.url) or "liftOver" in str(r.url) for r in server.seen)
    later = ucsc()
    assert "chain" in fetch_reference(tmp_path, client=later.client)
    assert not any("bigZips" in str(r.url) for r in later.seen)


def test_fetch_reference_md5_mismatch(tmp_path: Path) -> None:
    with pytest.raises(FetchError, match="md5 differs"):
        fetch_reference(tmp_path / "r", client=ucsc(fasta_md5="1" * 32).client)
    assert tree(tmp_path / "r") == {}


def test_fetch_reference_does_not_overwrite_another_file(tmp_path: Path) -> None:
    (tmp_path / "hg38.fa").write_bytes(b">mine\nA\n")
    with pytest.raises(DestinationError, match=r"hg38\.fa"):
        fetch_reference(tmp_path, client=ucsc().client)
    assert (tmp_path / "hg38.fa").read_bytes() == b">mine\nA\n"


def test_fetch_reference_does_not_write_through_a_symlink(tmp_path: Path) -> None:
    outside = tmp_path / "outside"
    outside.write_bytes(b"keep")
    dest = tmp_path / "r"
    dest.mkdir()
    try:
        (dest / "hg38.download.fa").symlink_to(outside)
    except OSError:
        pytest.skip("this system does not allow symlinks")
    with pytest.raises(DestinationError, match=r"hg38\.download\.fa"):
        fetch_reference(dest, client=ucsc().client)
    assert outside.read_bytes() == b"keep"


USER_FILE = gzip.compress(b">mine\nAAAA\n", mtime=0)


def test_fetch_reference_leaves_another_gz_of_the_same_name(tmp_path: Path) -> None:
    (tmp_path / "hg38.fa.gz").write_bytes(USER_FILE)
    paths = fetch_reference(tmp_path, client=ucsc().client)
    assert paths["fasta"].read_bytes() == FASTA
    assert (tmp_path / "hg38.fa.gz").read_bytes() == USER_FILE

    again = ucsc()
    fetch_reference(tmp_path, client=again.client)
    assert again.seen == [] and (tmp_path / "hg38.fa.gz").read_bytes() == USER_FILE
    assert sorted(tree(tmp_path)) == [
        "hg19ToHg38.over.chain.gz",
        "hg38.fa",
        "hg38.fa.fai",
        "hg38.fa.gz",
        "reference.json",
    ]


def test_fetch_reference_resumes_an_interrupted_decompression(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "hg38.fa.gz").write_bytes(USER_FILE)

    def interrupted(source: Any, target: Any, length: int = 0) -> None:
        target.write(source.read(4))
        raise OSError("disk full")

    with monkeypatch.context() as patch:
        patch.setattr(fetch_module.shutil, "copyfileobj", interrupted)
        with pytest.raises(OSError, match="disk full"):
            fetch_reference(tmp_path, client=ucsc().client)
    assert not (tmp_path / "hg38.fa").exists()
    server = ucsc()
    paths = fetch_reference(tmp_path, with_chain=False, client=server.client)
    assert paths["fasta"].read_bytes() == FASTA
    assert not any(str(r.url) == FASTA_URL for r in server.seen)  # the download was kept
    assert sorted(tree(tmp_path)) == ["hg38.fa", "hg38.fa.fai", "hg38.fa.gz", "reference.json"]
    assert (tmp_path / "hg38.fa.gz").read_bytes() == USER_FILE


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("hg38.fa.gz.part", b"mine"),
        ("hg38.fa.part", b"mine"),
        ("hg38.fa.fai", b"mine"),
        ("reference.json", b'{"genes": {"url": "x"}}'),
        ("reference.json", b'{"fasta": "x"}'),
    ],
)
def test_fetch_reference_leaves_a_file_it_did_not_create(
    tmp_path: Path, name: str, content: bytes
) -> None:
    (tmp_path / name).write_bytes(content)
    try:
        fetch_reference(tmp_path, client=ucsc().client)
    except DestinationError as error:
        assert name in str(error)
    assert (tmp_path / name).read_bytes() == content
