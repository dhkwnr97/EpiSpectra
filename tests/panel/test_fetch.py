"""``epispectra panel fetch``: choosing, downloading and describing the files of the panel.

The server is a mock; the file layout and the headers follow the GWAS Catalog's
documentation, and no real data are used.
"""

import gzip
import hashlib
import os
from collections.abc import Iterator, Mapping, Sequence
from html import escape
from pathlib import Path

import httpx
import polars as pl
import pytest
import yaml
from click.testing import Result
from polars.testing import assert_frame_equal
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.config import InputConfig
from epispectra.m0.harmonize import harmonize, read_sumstats
from epispectra.m0.refseq import RefGenome
from epispectra.panel import fetch as fetch_module
from epispectra.panel.fetch import FetchResult, fetch_panel, match_header
from epispectra.panel.traits import TRAIT_COLUMNS, PanelTrait
from tests.fixtures.sumstats import SynthLocus, synth_sumstats
from tests.panel.conftest import make_trait

ROOT = "https://ftp.ebi.ac.uk/pub/databases/gwas/summary_statistics/GCST000001-GCST001000"
HM = "harmonised/1-GCST1-EFO_1.h.tsv.gz"
SUBMITTED = "GCST1_buildGRCh37.tsv.gz"

SSF_HEADER = (
    "chromosome",
    "base_pair_location",
    "effect_allele",
    "other_allele",
    "beta",
    "standard_error",
    "effect_allele_frequency",
    "p_value",
)
HM_HEADER = (
    "hm_variant_id",
    "hm_rsid",
    "hm_chrom",
    "hm_pos",
    "hm_other_allele",
    "hm_effect_allele",
    "hm_beta",
    "hm_odds_ratio",
    "hm_effect_allele_frequency",
    "hm_code",
    *SSF_HEADER,
    "odds_ratio",
)
NEG_LOG_HEADER = tuple(n if n != "p_value" else "neg_log_10_p_value" for n in SSF_HEADER)

HM_COLUMNS = (  # every harmonised column of HM_HEADER, named in a description
    "columns: {chrom: hm_chrom, pos: hm_pos, ea: hm_effect_allele, nea: hm_other_allele, "
    "beta: hm_beta, odds_ratio: hm_odds_ratio, eaf: hm_effect_allele_frequency}\n"
)


def _file(header: Sequence[str], separator: str = "\t") -> bytes:
    row = separator.join(["1"] * len(header))
    return gzip.compress(f"{separator.join(header)}\n{row}\n".encode(), mtime=0)


def _study(**changes: bytes) -> dict[str, bytes]:
    """A study directory with a harmonised (old columns) and a submitted file."""
    return {
        SUBMITTED: _file(SSF_HEADER),
        f"{SUBMITTED}-meta.yaml": b"genome_assembly: GRCh37\n",
        "README.txt": b"x",
        f"{SUBMITTED}.tbi": b"x",
        HM: _file(HM_HEADER),
        f"{HM}-meta.yaml": b"genome_assembly: GRCh38\n",
        f"{HM}.tbi": b"x",
    } | changes


def _listing(names: Sequence[str]) -> str:
    entries = sorted({n.split("/")[0] + "/" if "/" in n else n for n in names})
    links = "".join(f'<a href="{escape(n)}">{escape(n)}</a>\n' for n in entries)
    return (
        '<html><body><pre><a href="?C=N;O=D">Name</a>\n'
        '<a href="/pub/databases/gwas/">Parent Directory</a>\n'
        f"{links}</pre></body></html>"
    )


class _Broken(httpx.SyncByteStream):
    def __init__(self, data: bytes) -> None:
        self.data = data

    def __iter__(self) -> Iterator[bytes]:
        yield self.data[: len(self.data) // 2]
        raise httpx.ReadError("connection lost")


class Server:
    """Study directories behind a mock transport; records what was asked."""

    def __init__(self, studies: Mapping[str, Mapping[str, bytes]]) -> None:
        self.files = {
            f"{ROOT}/{accession}/{name}": data
            for accession, files in studies.items()
            for name, data in files.items()
        }
        self.asked: list[str] = []
        self.broken: set[str] = set()
        self.client = httpx.Client(transport=httpx.MockTransport(self.answer))

    def answer(self, request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        self.asked.append(url)
        if url.endswith("/"):
            names = [u.removeprefix(url) for u in self.files if u.startswith(url)]
            if not names:
                return httpx.Response(404)
            return httpx.Response(200, text=_listing(names))
        if url not in self.files:
            return httpx.Response(404)
        if url in self.broken:
            return httpx.Response(200, stream=_Broken(self.files[url]))
        return httpx.Response(200, stream=httpx.ByteStream(self.files[url]))

    def downloads(self) -> list[str]:
        return [u for u in self.asked if not u.endswith(("/", "-meta.yaml", "md5sum.txt"))]


def _trait(trait_id: str = "a", accession: str = "GCST1", **changes: object) -> PanelTrait:
    values: dict[str, object] = {
        "accession": accession,
        "url": f"{ROOT.replace('https:', 'http:')}/{accession}",
        "build": "hg19",
    }
    return make_trait(trait_id, **(values | changes))


def _one(
    server: Server, out: Path, trait: PanelTrait | None = None, *, submitted: bool = False
) -> FetchResult:
    trait = trait or _trait()
    wanted = [trait.trait_id] if submitted else []
    [result] = fetch_panel([trait], out, submitted=wanted, client=server.client)
    return result


def _yaml(out: Path, trait_id: str = "a") -> dict[str, object]:
    return yaml.safe_load((out / f"{trait_id}.yaml").read_text(encoding="utf-8"))


def _table(path: Path) -> list[dict[str, str]]:
    header, *rows = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    return [dict(zip(header, row, strict=True)) for row in rows]


def test_the_harmonised_file_is_chosen_and_described(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    result = _one(server, tmp_path)
    assert result.ok, result.message
    data = (tmp_path / "a.tsv.gz").read_bytes()
    assert data == _study()[HM]
    assert server.downloads() == [f"{ROOT}/GCST1/{HM}"]
    assert all(url.startswith("https://") for url in server.asked)
    assert _yaml(tmp_path) == {
        "columns": {
            "chrom": "hm_chrom",
            "pos": "hm_pos",
            "ea": "hm_effect_allele",
            "nea": "hm_other_allele",
            "p": "p_value",
            "beta": "hm_beta",
            "odds_ratio": "hm_odds_ratio",
            "eaf": "hm_effect_allele_frequency",
            "se": "standard_error",
        },
        "build": "GRCh38",
        "source": f"{ROOT}/GCST1/{HM}",
    }
    assert _table(tmp_path / "sumstats_checksums.tsv") == [
        {
            "trait_id": "a",
            "accession": "GCST1",
            "file_url": f"{ROOT}/GCST1/{HM}",
            "file_name": "a.tsv.gz",
            "bytes": str(len(data)),
            "sha256": hashlib.sha256(data).hexdigest(),
            "md5_listed": "no",
            "build": "GRCh38",
            "convention": "harmonised_hm",
        }
    ]
    assert {p.name for p in tmp_path.iterdir()} == {
        "a.tsv.gz",
        "a.yaml",
        "sumstats_checksums.tsv",
    }


def test_submitted_takes_the_file_of_the_study_directory(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(**{"md5sum.txt": b"x"})})
    result = _one(server, tmp_path, submitted=True)
    assert result.ok, result.message
    assert server.downloads() == [f"{ROOT}/GCST1/{SUBMITTED}"]
    described = _yaml(tmp_path)
    assert described["build"] == "GRCh37" and described["source"] == f"{ROOT}/GCST1/{SUBMITTED}"
    assert _table(tmp_path / "sumstats_checksums.tsv")[0]["convention"] == "gwas_ssf"


@pytest.mark.parametrize("harmonised", [[], ["harmonised/1.h.tsv.gz", "harmonised/2.h.tsv.gz"]])
def test_without_exactly_one_harmonised_file_the_submitted_one(
    tmp_path: Path, harmonised: list[str]
) -> None:
    files = {SUBMITTED: _file(SSF_HEADER)} | dict.fromkeys(harmonised, b"x")
    server = Server({"GCST1": files})
    assert _one(server, tmp_path).ok
    assert server.downloads() == [f"{ROOT}/GCST1/{SUBMITTED}"]


@pytest.mark.parametrize(
    ("files", "found"),
    [
        ({"README.txt": b"x", "md5sum.txt": b"x", "a.tsv-meta.yaml": b"x"}, "md5sum.txt"),
        ({"first.tsv.gz": b"x", "second.txt.gz": b"x"}, "first.tsv.gz, second.txt.gz"),
    ],
)
def test_no_or_several_candidates_name_what_was_found(
    tmp_path: Path, files: dict[str, bytes], found: str
) -> None:
    server = Server({"GCST1": files})
    result = _one(server, tmp_path)
    assert not result.ok and found in result.message and "by hand" in result.message
    assert server.downloads() == [] and not list(tmp_path.glob("a.*"))


@pytest.mark.parametrize(
    "url", ["http://example.org/GCST1", "ftp://ftp.ebi.ac.uk/x", "file:///etc", "ftp.ebi.ac.uk/x"]
)
def test_other_schemes_are_refused(tmp_path: Path, url: str) -> None:
    server = Server({"GCST1": _study()})
    result = _one(server, tmp_path, _trait(url=url))
    assert not result.ok and "HTTPS" in result.message and server.asked == []


@pytest.mark.parametrize("where", ["harmonised/md5sum.txt", "md5sum.txt"])
def test_md5_listed_and_matching(tmp_path: Path, where: str) -> None:
    data = _file(HM_HEADER)
    name = HM.removeprefix("harmonised/") if "/" in where else f"./{HM}"
    listed = f"{hashlib.md5(data).hexdigest()}  {name}\n".encode()
    assert _one(Server({"GCST1": _study(**{where: listed})}), tmp_path).ok
    assert _table(tmp_path / "sumstats_checksums.tsv")[0]["md5_listed"] == "yes"


def test_md5_listed_and_wrong_keeps_no_file(tmp_path: Path) -> None:
    listed = f"{'0' * 32}  {HM.removeprefix('harmonised/')}\n".encode()
    result = _one(Server({"GCST1": _study(**{"harmonised/md5sum.txt": listed})}), tmp_path)
    assert not result.ok and "md5" in result.message
    assert list(tmp_path.iterdir()) == []


def test_md5sum_that_does_not_list_the_file(tmp_path: Path) -> None:
    listed = f"{'0' * 32}  other.tsv\n".encode()
    assert _one(Server({"GCST1": _study(**{"md5sum.txt": listed})}), tmp_path).ok
    assert _table(tmp_path / "sumstats_checksums.tsv")[0]["md5_listed"] == "not_listed"


def _without(header: Sequence[str], *names: str) -> list[str]:
    return [name for name in header if name not in names]


def test_conventions() -> None:
    assert match_header(HM_HEADER) == (
        "harmonised_hm",
        {
            "chrom": "hm_chrom",
            "pos": "hm_pos",
            "ea": "hm_effect_allele",
            "nea": "hm_other_allele",
            "p": "p_value",
            "beta": "hm_beta",
            "odds_ratio": "hm_odds_ratio",
            "eaf": "hm_effect_allele_frequency",
            "se": "standard_error",
        },
    )
    ssf = {
        "chrom": "chromosome",
        "pos": "base_pair_location",
        "ea": "effect_allele",
        "nea": "other_allele",
        "p": "p_value",
        "beta": "beta",
        "eaf": "effect_allele_frequency",
        "se": "standard_error",
    }
    assert match_header(SSF_HEADER) == ("gwas_ssf", ssf)
    harmonised = [*SSF_HEADER, "rsid", "info", "zscore", "hm_coordinate_conversion", "hm_code", "n"]
    assert match_header(harmonised) == ("harmonised_gwas_ssf", ssf | {"info": "info", "n": "n"})
    odds = [n if n != "beta" else "odds_ratio" for n in SSF_HEADER]
    del ssf["beta"]
    assert match_header(odds) == ("gwas_ssf", ssf | {"odds_ratio": "odds_ratio"})
    z_only = [n if n != "beta" else "z-score" for n in SSF_HEADER]
    assert match_header(z_only) == ("gwas_ssf", ssf | {"z": "z-score"})


@pytest.mark.parametrize("effect", ["beta", "odds_ratio"])
@pytest.mark.parametrize(
    ("markers", "name"), [([], "gwas_ssf"), (["hm_code"], "harmonised_gwas_ssf")]
)
def test_a_negative_log_p_is_not_needed(effect: str, markers: list[str], name: str) -> None:
    header = [n if n != "beta" else effect for n in NEG_LOG_HEADER] + markers
    matched = match_header(header)
    assert matched is not None and matched[0] == name
    assert "p" not in matched[1] and matched[1][effect] == effect
    assert matched[1]["se"] == "standard_error"


def test_a_negative_log_file_harmonises_like_one_with_p(tmp_path: Path, genome: RefGenome) -> None:
    frame = synth_sumstats(genome, [SynthLocus("chr1", 1_000_000, 8.0)], n_background=200)
    frame = frame.with_columns(
        # One row without a standard error, which only a p-value could have kept.
        standard_error=pl.when(pl.int_range(pl.len()) == 0).then(None).otherwise("standard_error")
    )
    negative = frame.with_columns(neg_log_10_p_value=-pl.col("p_value").log10()).drop("p_value")
    tables, dropped = [], []
    for label, data in (("p", frame), ("neg", negative)):
        path = tmp_path / f"{label}.tsv"
        data.write_csv(path, separator="\t")
        matched = match_header(data.columns)
        assert matched is not None, label
        cfg = InputConfig(
            sumstats=path,
            build="hg38",
            trait_type="quantitative",
            n_total=100_000,
            case_fraction=None,
            ancestry="EAS",
        )
        table, counts = harmonize(read_sumstats(path, matched[1]), cfg, genome, None)
        tables.append(table)
        dropped.append(counts)
    with_p, without_p = tables
    assert without_p.height > 500 and dropped[1]["no_usable_statistic"] == 1
    assert "no_usable_statistic" not in dropped[0]
    assert_frame_equal(with_p.join(without_p.select("variant_id"), on="variant_id"), without_p)


@pytest.mark.parametrize(
    "header",
    [
        ["SNP", "CHR", "BP", "A1", "A2", "BETA", "SE", "P"],
        # Without an effect and its standard error, z would have to come from p.
        _without(NEG_LOG_HEADER, "standard_error"),
        [n if n != "beta" else "z-score" for n in NEG_LOG_HEADER],
        # The old harmonised form is recognised with p_value only.
        [n if n != "p_value" else "neg_log_10_p_value" for n in HM_HEADER],
        [n if n != "beta" else "hazard_ratio" for n in SSF_HEADER],
        # The old harmonised columns without one of them: the submitted columns beside
        # them are on the submitted build and must not be taken instead.
        _without(HM_HEADER, "hm_odds_ratio"),
        _without(HM_HEADER, "hm_pos"),
    ],
)
def test_unknown_headers(header: list[str]) -> None:
    assert match_header(header) is None


@pytest.mark.parametrize("separator", [",", " "])
def test_other_separators(tmp_path: Path, separator: str) -> None:
    server = Server({"GCST1": {"x.csv.gz": _file(SSF_HEADER, separator)}})
    result = _one(server, tmp_path)
    assert result.ok, result.message
    assert (tmp_path / "a.csv.gz").is_file()


def test_unknown_header_is_printed_and_no_yaml_is_left(tmp_path: Path) -> None:
    server = Server({"GCST1": {"x.txt.gz": _file(["SNP", "CHR", "BP"])}})
    result = _one(server, tmp_path)
    assert not result.ok and "SNP, CHR, BP" in result.message and "a.yaml" in result.message
    assert not (tmp_path / "a.yaml").exists() and (tmp_path / "a.txt.gz").is_file()
    # The file is recorded, so that it is not downloaded again.
    assert _table(tmp_path / "sumstats_checksums.tsv")[0]["convention"] == "unknown"
    server.asked.clear()
    assert not _one(server, tmp_path).ok and server.downloads() == []
    # With a yaml of the author's the trait is done.
    written = "columns:\n  chrom: CHR\nbuild: GRCh37\n"
    (tmp_path / "a.yaml").write_text(written, encoding="utf-8")
    assert _one(server, tmp_path).ok and server.downloads() == []
    assert (tmp_path / "a.yaml").read_text(encoding="utf-8") == written


def test_a_first_line_of_numbers_is_not_printed(tmp_path: Path) -> None:
    server = Server({"GCST1": {"x.txt.gz": gzip.compress(b"rs77\t1\t12345\n")}})
    result = _one(server, tmp_path)
    assert not result.ok and "12345" not in result.message and "rs77" not in result.message


def test_an_interrupted_download_leaves_nothing_under_the_final_name(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    server.broken.add(f"{ROOT}/GCST1/{HM}")
    result = _one(server, tmp_path)
    assert not result.ok and "connection lost" in result.message
    assert not list(tmp_path.glob("a.*")) and not (tmp_path / "sumstats_checksums.tsv").exists()
    server.broken.clear()
    assert _one(server, tmp_path).ok
    assert (tmp_path / "a.tsv.gz").read_bytes() == _study()[HM]


def test_a_second_run_downloads_nothing(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    first = _one(server, tmp_path)
    rows = _table(tmp_path / "sumstats_checksums.tsv")
    server.asked.clear()
    second = _one(server, tmp_path)
    assert first.ok and second.ok and server.downloads() == []
    assert "already there" in second.message
    assert _table(tmp_path / "sumstats_checksums.tsv") == rows


def test_switching_the_file_removes_the_earlier_download(tmp_path: Path) -> None:
    files = _study()
    files["x.txt.gz"] = files.pop(SUBMITTED)
    server = Server({"GCST1": files})
    assert _one(server, tmp_path).ok
    assert _one(server, tmp_path, submitted=True).ok
    assert [p.name for p in tmp_path.glob("a.*") if p.suffix != ".yaml"] == ["a.txt.gz"]


def test_a_recorded_submitted_file_is_kept(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    assert _one(server, tmp_path, submitted=True).ok
    rows, described = _table(tmp_path / "sumstats_checksums.tsv"), _yaml(tmp_path)
    server.asked.clear()
    # Without --submitted the harmonised file is not taken instead.
    result = _one(server, tmp_path)
    assert result.ok and "already there" in result.message and server.downloads() == []
    assert _table(tmp_path / "sumstats_checksums.tsv") == rows and _yaml(tmp_path) == described
    # Nor when the file has to be downloaded again.
    (tmp_path / "a.tsv.gz").unlink()
    assert _one(server, tmp_path).ok
    assert server.downloads() == [f"{ROOT}/GCST1/{SUBMITTED}"]
    assert _table(tmp_path / "sumstats_checksums.tsv") == rows


def test_the_build_of_a_kept_submitted_file_follows_the_table(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    assert _one(server, tmp_path, submitted=True).ok
    server.asked.clear()
    assert _one(server, tmp_path, _trait(build="hg38")).ok and server.downloads() == []
    assert _yaml(tmp_path)["build"] == "GRCh38"
    assert _table(tmp_path / "sumstats_checksums.tsv")[0]["build"] == "GRCh38"


@pytest.mark.parametrize("name", ["a.txt", "a.tsv.gz"])
@pytest.mark.parametrize("description", [None, "columns: {}\n"])
def test_a_file_placed_by_hand_is_not_touched(
    tmp_path: Path, name: str, description: str | None
) -> None:
    server = Server({"GCST1": _study()})
    (tmp_path / name).write_bytes(b"mine")
    if description:
        (tmp_path / "a.yaml").write_text(description, encoding="utf-8")
    result = _one(server, tmp_path)
    assert not result.ok and name in result.message and "not recorded" in result.message
    assert server.downloads() == [] and (tmp_path / name).read_bytes() == b"mine"


@pytest.mark.parametrize("submitted", [False, True])
def test_a_recorded_file_that_the_author_replaced_is_not_touched(
    tmp_path: Path, submitted: bool
) -> None:
    server = Server({"GCST1": _study()})
    assert _one(server, tmp_path).ok
    rows, described = _table(tmp_path / "sumstats_checksums.tsv"), _yaml(tmp_path)
    (tmp_path / "a.tsv.gz").write_bytes(b"mine")
    server.asked.clear()
    result = _one(server, tmp_path, submitted=submitted)
    assert not result.ok and "a.tsv.gz" in result.message and "sha256" in result.message
    assert server.downloads() == [] and (tmp_path / "a.tsv.gz").read_bytes() == b"mine"
    assert _table(tmp_path / "sumstats_checksums.tsv") == rows and _yaml(tmp_path) == described


def _interrupt_at(monkeypatch: pytest.MonkeyPatch, point: str) -> None:
    """Raise ``KeyboardInterrupt`` once the run reaches ``point``."""

    def stop(*_: object, **__: object) -> None:
        raise KeyboardInterrupt

    if point in ("file_digest", "_header", "match_header"):
        monkeypatch.setattr(fetch_module, point, stop)
        return
    real = os.replace

    def replace(source: str | Path, destination: str | Path) -> None:
        if Path(destination).name == point:
            raise KeyboardInterrupt
        real(source, destination)

    monkeypatch.setattr(os, "replace", replace)


@pytest.mark.parametrize("replacing", [False, True])
@pytest.mark.parametrize(
    "point",
    ["file_digest", "_header", "match_header", "sumstats_checksums.tsv", "a.tsv.gz", "a.yaml"],
)
def test_a_run_after_an_interruption_heals(tmp_path: Path, point: str, replacing: bool) -> None:
    server = Server({"GCST1": _study()})
    if replacing:  # another file takes the place of one with the same name
        assert _one(server, tmp_path).ok
    with pytest.MonkeyPatch.context() as patch:
        _interrupt_at(patch, point)
        with pytest.raises(KeyboardInterrupt):
            _one(server, tmp_path, submitted=replacing)
    data = tmp_path / "a.tsv.gz"
    if data.exists():  # then the record already speaks of it
        [row] = _table(tmp_path / "sumstats_checksums.tsv")
        assert row["sha256"] == hashlib.sha256(data.read_bytes()).hexdigest()
    result = _one(server, tmp_path, submitted=replacing)
    assert result.ok, result.message
    wanted = SUBMITTED if replacing else HM
    assert data.read_bytes() == _study()[wanted]
    assert _yaml(tmp_path)["source"] == f"{ROOT}/GCST1/{wanted}"
    [row] = _table(tmp_path / "sumstats_checksums.tsv")
    assert row["file_url"] == f"{ROOT}/GCST1/{wanted}"
    assert {p.name for p in tmp_path.iterdir() if not p.name.startswith(".")} == {
        "a.tsv.gz",
        "a.yaml",
        "sumstats_checksums.tsv",
    }


_GOOD = _file(HM_HEADER)
_CORRUPT = {
    "not_gzip": b"<html>busy</html>",
    "truncated": _GOOD[:-12],
    "damaged": _GOOD[:10] + b"\xff" * 20 + _GOOD[30:],
}


@pytest.mark.parametrize("kind", _CORRUPT)
def test_a_download_that_is_no_gzip_file_leaves_nothing(tmp_path: Path, kind: str) -> None:
    result = _one(Server({"GCST1": _study(**{HM: _CORRUPT[kind]})}), tmp_path)
    assert not result.ok and "gzip" in result.message
    assert list(tmp_path.iterdir()) == []


def test_a_corrupt_download_does_not_replace_the_file(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(**{SUBMITTED: _CORRUPT["damaged"]})})
    assert _one(server, tmp_path).ok
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert not _one(server, tmp_path, submitted=True).ok
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_a_hand_written_yaml_is_kept(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    written = f"{HM_COLUMNS}build: GRCh38\n"
    (tmp_path / "a.yaml").write_text(written, encoding="utf-8")
    result = _one(server, tmp_path)
    assert result.ok and "kept" in result.message and "refuse" not in result.message
    assert (tmp_path / "a.yaml").read_text(encoding="utf-8") == written


def test_a_hand_written_yaml_without_the_build_of_a_harmonised_file(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text("columns: {}\n", encoding="utf-8")
    result = _one(Server({"GCST1": _study()}), tmp_path)
    assert not result.ok and "build: GRCh38" in result.message
    assert (tmp_path / "a.yaml").read_text(encoding="utf-8") == "columns: {}\n"


def test_a_hand_written_build_that_is_not_the_recorded_one(tmp_path: Path) -> None:
    (tmp_path / "a.yaml").write_text(f"{HM_COLUMNS}build: GRCh37\n", encoding="utf-8")
    result = _one(Server({"GCST1": _study()}), tmp_path)
    assert result.ok and "`panel fit` will refuse" in result.message and "GRCh38" in result.message


@pytest.mark.parametrize("assembly", ["GRCh37", "NCBI36"])
def test_a_harmonised_file_on_another_assembly_is_an_error(tmp_path: Path, assembly: str) -> None:
    meta = f"genome_assembly: {assembly}\n".encode()
    server = Server({"GCST1": _study(**{f"{HM}-meta.yaml": meta})})
    result = _one(server, tmp_path)
    assert not result.ok and assembly in result.message
    assert server.downloads() == [] and list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("meta", [b"sample_size: 3\n", b"genome_assembly: GRCh38.p14\n", None])
def test_a_meta_file_that_does_not_contradict(tmp_path: Path, meta: bytes | None) -> None:
    files = _study(**({f"{HM}-meta.yaml": meta} if meta else {}))
    if meta is None:
        del files[f"{HM}-meta.yaml"]
    assert _one(Server({"GCST1": files}), tmp_path).ok


def test_rows_are_sorted_and_those_of_other_traits_stay(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(), "GCST2": _study()})
    table = tmp_path / "kept" / "checksums.tsv"
    for trait in (_trait("b", "GCST2"), _trait("a")):
        [result] = fetch_panel([trait], tmp_path / "out", table, client=server.client)
        assert result.ok
    assert [row["trait_id"] for row in _table(table)] == ["a", "b"]
    assert _table(tmp_path / "out" / "sumstats_checksums.tsv") == _table(table)


def test_the_copy_keeps_the_rows_that_only_it_has(tmp_path: Path) -> None:
    server = Server({"GCST1": _study()})
    copy = tmp_path / "checksums.tsv"
    assert fetch_panel([_trait("a")], tmp_path / "first", copy, client=server.client)[0].ok
    assert fetch_panel([_trait("b")], tmp_path / "second", copy, client=server.client)[0].ok
    assert [row["trait_id"] for row in _table(copy)] == ["a", "b"]
    own = tmp_path / "second" / "sumstats_checksums.tsv"
    assert [row["trait_id"] for row in _table(own)] == ["b"]


# The command.


def _traits_file(path: Path, *ids: str) -> Path:
    lines = ["\t".join(TRAIT_COLUMNS)]
    for number, trait_id in enumerate(ids, 1):
        row = dict.fromkeys(TRAIT_COLUMNS, "x") | {
            "trait_id": trait_id,
            "accession": f"GCST{number}",
            "url": f"{ROOT}/GCST{number}",
            "trait_type": "quantitative",
            "n_total": "1000",
            "case_fraction": "",
            "build": "GRCh37",
        }
        lines.append("\t".join(row.values()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Server:
    """Traits a and b; the directory of c does not exist."""
    mock = Server({"GCST1": _study(), "GCST2": _study()})
    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda: real(transport=httpx.MockTransport(mock.answer)))
    return mock


def _cli(tmp_path: Path, *extra: str) -> Result:
    words = ["panel", "fetch", "--traits", str(tmp_path / "t.tsv"), "--out", str(tmp_path / "o")]
    return CliRunner().invoke(app, [*words, *extra])


def test_one_failing_trait_does_not_stop_the_others(tmp_path: Path, server: Server) -> None:
    _traits_file(tmp_path / "t.tsv", "c_first", "b")  # accessions GCST1, GCST2
    text = (tmp_path / "t.tsv").read_text(encoding="utf-8")
    (tmp_path / "t.tsv").write_text(text.replace("GCST1", "GCST9"), encoding="utf-8")
    result = _cli(tmp_path)
    assert result.exit_code == 1, result.output
    assert "c_first: failed" in result.stderr and "404" in result.stderr
    assert result.stdout.startswith("b: ") and (tmp_path / "o" / "b.tsv.gz").is_file()


def test_the_command_with_only_submitted_and_checksums(tmp_path: Path, server: Server) -> None:
    _traits_file(tmp_path / "t.tsv", "a", "b")
    table = tmp_path / "sums.tsv"
    result = _cli(tmp_path, "--only", "b", "--submitted", "b", "--checksums", str(table))
    assert result.exit_code == 0, result.output
    assert server.downloads() == [f"{ROOT}/GCST2/{SUBMITTED}"]
    assert [row["trait_id"] for row in _table(table)] == ["b"]
    assert _table(tmp_path / "o" / "sumstats_checksums.tsv") == _table(table)
    assert len(result.stdout.strip().splitlines()) == 1


@pytest.mark.parametrize("extra", [("--only", "z"), ("--submitted", "a,z"), ("--only", "")])
def test_usage_errors_exit_2(tmp_path: Path, server: Server, extra: tuple[str, str]) -> None:
    _traits_file(tmp_path / "t.tsv", "a")
    assert _cli(tmp_path, *extra).exit_code == 2 and server.asked == []


def test_unreadable_inputs_exit_2(tmp_path: Path, server: Server) -> None:
    assert _cli(tmp_path).exit_code == 2  # no traits file
    _traits_file(tmp_path / "t.tsv", "a")
    (tmp_path / "sums.tsv").write_text("foo\n", encoding="utf-8")
    assert _cli(tmp_path, "--checksums", str(tmp_path / "sums.tsv")).exit_code == 2
    assert server.asked == []


@pytest.mark.parametrize("swapped", ["both", "accession", "url"])
def test_another_study_is_fetched_again(tmp_path: Path, swapped: str) -> None:
    other = _file(SSF_HEADER, ",")
    second = {HM: _file(HM_HEADER, ","), f"{HM}-meta.yaml": b"genome_assembly: GRCh38\n"}
    server = Server({"GCST1": _study(), "GCST2": second | {SUBMITTED: other}})
    assert _one(server, tmp_path).ok
    asked = len(server.asked)
    trait = _trait(accession="GCST2")
    if swapped == "accession":  # the url was not corrected with it
        trait = _trait(accession="GCST9", url=f"{ROOT}/GCST2")
    elif swapped == "url":
        trait = _trait(url=f"{ROOT}/GCST2")
    result = _one(server, tmp_path, trait)
    assert result.ok, result.message
    assert "the study changed" in result.message
    assert len(server.asked) > asked
    assert (tmp_path / "a.tsv.gz").read_bytes() == second[HM]
    [row] = _table(tmp_path / "sumstats_checksums.tsv")
    assert row["accession"] == trait.accession
    assert row["file_url"] == f"{ROOT}/GCST2/{HM}"
    assert _yaml(tmp_path)["source"] == f"{ROOT}/GCST2/{HM}"
    assert _one(server, tmp_path, trait).message.startswith("already there")


def test_the_choice_of_the_submitted_file_is_not_carried_to_another_study(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(), "GCST2": _study()})
    assert _one(server, tmp_path, submitted=True).ok
    result = _one(server, tmp_path, _trait(accession="GCST2"))
    assert result.ok, result.message
    assert server.downloads()[-1] == f"{ROOT}/GCST2/{HM}"


def test_another_study_with_a_description_written_by_hand(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(), "GCST2": _study()})
    assert _one(server, tmp_path).ok
    (tmp_path / "a.yaml").write_text(HM_COLUMNS, encoding="utf-8")
    result = _one(server, tmp_path, _trait(accession="GCST2", build="hg38"))
    assert "written for the earlier study" in result.message
    assert (tmp_path / "a.yaml").read_text(encoding="utf-8") == HM_COLUMNS


def test_another_study_that_cannot_be_fetched_leaves_the_old_one(tmp_path: Path) -> None:
    server = Server({"GCST1": _study(), "GCST2": {"README.txt": b"x"}})
    assert _one(server, tmp_path).ok
    record = (tmp_path / "sumstats_checksums.tsv").read_bytes()
    result = _one(server, tmp_path, _trait(accession="GCST2"))
    assert not result.ok
    assert (tmp_path / "a.tsv.gz").read_bytes() == _study()[HM]
    assert (tmp_path / "sumstats_checksums.tsv").read_bytes() == record


# A header of before the GWAS-SSF standard that no convention takes: no hm_odds_ratio.
_OLD_HEADER = tuple(name for name in HM_HEADER if name != "hm_odds_ratio")
_HM_MAPPING = {
    "chrom": "hm_chrom",
    "pos": "hm_pos",
    "ea": "hm_effect_allele",
    "nea": "hm_other_allele",
    "beta": "hm_beta",
    "eaf": "hm_effect_allele_frequency",
}


def _hand_written(out: Path, columns: dict[str, str]) -> None:
    text = yaml.safe_dump({"columns": columns, "build": "GRCh38"})
    (out / "a.yaml").write_text(text, encoding="utf-8")


def _old_study(out: Path) -> Server:
    server = Server({"GCST1": _study(**{HM: _file(_OLD_HEADER)})})
    assert "no known convention" in _one(server, out).message
    return server


def test_a_description_that_reads_the_submitted_positions_is_refused(tmp_path: Path) -> None:
    server = _old_study(tmp_path)
    # What the guide used to ask for: the effect and the frequency only.
    _hand_written(tmp_path, {k: _HM_MAPPING[k] for k in ("beta", "eaf")})
    result = _one(server, tmp_path)
    assert not result.ok
    for key in ("chrom", "pos", "ea", "nea"):
        assert f"{key}: {_HM_MAPPING[key]}" in result.message
    assert "beta: hm_beta" not in result.message and "odds_ratio" not in result.message
    _hand_written(tmp_path, _HM_MAPPING)
    result = _one(server, tmp_path)
    assert result.ok, result.message


@pytest.mark.parametrize("key", list(_HM_MAPPING))
def test_every_harmonised_column_has_to_be_named(tmp_path: Path, key: str) -> None:
    server = _old_study(tmp_path)
    _hand_written(tmp_path, {k: v for k, v in _HM_MAPPING.items() if k != key})
    result = _one(server, tmp_path)
    assert not result.ok
    assert f"{key}: {_HM_MAPPING[key]}" in result.message
