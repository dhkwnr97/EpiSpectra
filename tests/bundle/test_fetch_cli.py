"""The commands ``bundle fetch`` and ``bundle pack``: output and exit codes."""

import shutil
from collections.abc import Sequence
from pathlib import Path

import pytest
import typer
from click.testing import Result
from typer.testing import CliRunner

from epispectra.bundle import fetch as fetch_module
from epispectra.bundle.download import FetchError
from epispectra.bundle.fetch import DestinationError
from epispectra.bundle.manifest import BundleError
from epispectra.bundle_build import build as build_module
from epispectra.bundle_build.assemble import assemble
from epispectra.cli import app
from epispectra.config import load_config
from tests.fixtures.mini_bundle import MiniBundle

SOURCES = Path(__file__).parents[1] / "fixtures" / "bundle_sources.tsv"


def cli(args: Sequence[str]) -> Result:
    return CliRunner().invoke(app, list(args))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[tuple[object, ...]]:
    """Replace the downloads and record what the command asks for."""
    monkeypatch.chdir(tmp_path)
    seen: list[tuple[object, ...]] = []

    def bundle(record: str, dest: Path, include_optional: bool = False) -> Path:
        seen.append(("bundle", record, dest, include_optional))
        return dest

    def reference(dest: Path, with_chain: bool = True) -> dict[str, Path]:
        seen.append(("reference", dest, with_chain))
        return {"fasta": dest / "hg38.fa", "fai": dest / "hg38.fa.fai"}

    monkeypatch.setattr(fetch_module, "fetch_bundle", bundle)
    monkeypatch.setattr(fetch_module, "fetch_reference", reference)

    def nothing_missing(dest: Path) -> tuple[list[str], list[str]]:
        return [], []

    monkeypatch.setattr(build_module, "missing_components", nothing_missing)
    return seen


def test_without_a_record(calls: list[tuple[object, ...]]) -> None:
    assert fetch_module.DEFAULT_RECORD is None
    result = cli(["bundle", "fetch"])
    assert result.exit_code == 2 and "no record is published yet" in result.stderr
    assert calls == []


def test_reference_only_prints_the_chain_terms(calls: list[tuple[object, ...]]) -> None:
    result = cli(["bundle", "fetch", "--reference"])
    assert result.exit_code == 0
    assert calls == [("reference", Path("reference"), False)]
    assert "https://genome.ucsc.edu/license/EULA.pdf" in result.stdout
    assert "--accept-chain-terms" in result.stdout and "non-commercial" in result.stdout


def test_accepted_chain_terms(calls: list[tuple[object, ...]]) -> None:
    result = cli(
        ["bundle", "fetch", "--reference", "--accept-chain-terms", "--reference-dest", "a b"]
    )
    assert result.exit_code == 0 and calls == [("reference", Path("a b"), True)]
    assert "--accept-chain-terms" not in result.stdout


def test_bundle_and_reference(calls: list[tuple[object, ...]]) -> None:
    result = cli(
        ["bundle", "fetch", "--record", "7", "--dest", "묶음 dir", "--optional", "--reference"]
    )
    assert result.exit_code == 0
    assert calls == [
        ("bundle", "7", Path("묶음 dir"), True),
        ("reference", Path("reference"), False),
    ]
    assert "not complete" not in result.stdout


def test_default_record_and_unbuilt_components(
    calls: list[tuple[object, ...]], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(fetch_module, "DEFAULT_RECORD", "9")

    def two_missing(dest: Path) -> tuple[list[str], list[str]]:
        return ["e2g", "motifs"], []

    def size(dest: Path, components: Sequence[str]) -> int:
        assert components == ["e2g", "motifs"]
        return 1234567

    monkeypatch.setattr(build_module, "missing_components", two_missing)
    monkeypatch.setattr(build_module, "download_bytes", size)
    result = cli(["bundle", "fetch"])
    assert result.exit_code == 0 and calls == [("bundle", "9", Path("bundle"), False)]
    assert "e2g, motifs" in result.stdout and "not complete yet" in result.stdout
    assert "1,234,567 bytes" in result.stdout and "--build-from-source" in result.stdout


def test_defaults_are_what_init_writes(calls: list[tuple[object, ...]]) -> None:
    assert cli(["init"]).exit_code == 0
    config = load_config(Path("config.yaml"))
    result = cli(["bundle", "fetch", "--record", "7", "--reference"])
    assert result.exit_code == 0
    assert calls[0][2] == config.reference.bundle
    assert config.reference.genome == Path("reference") / "hg38.fa"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (FetchError("x.tar: md5 differs"), 1),
        (BundleError("x.tar: refused member"), 1),
        (OSError("disk"), 1),
        (DestinationError("d holds notes.txt"), 2),
    ],
)
def test_failures(
    calls: list[tuple[object, ...]],
    monkeypatch: pytest.MonkeyPatch,
    error: Exception,
    code: int,
) -> None:
    def fail(*args: object, **kwargs: object) -> Path:
        raise error

    for name in ("fetch_bundle", "fetch_reference"):
        monkeypatch.setattr(fetch_module, name, fail)
    for args in (["--record", "7"], ["--reference"]):
        result = cli(["bundle", "fetch", *args])
        assert result.exit_code == code and result.stderr.startswith("Error: ")
        assert "Traceback" not in result.output
        assert isinstance(result.exception, SystemExit)


def test_bad_record_id_is_a_usage_error(calls: list[tuple[object, ...]]) -> None:
    result = cli(["bundle", "fetch", "--record", "latest"])
    assert result.exit_code == 2 and calls == []


def test_pack(tmp_path: Path, mini: MiniBundle) -> None:
    work = tmp_path / "work"
    shutil.copytree(mini.root, work, ignore=shutil.ignore_patterns("bundle_manifest.json"))
    bundle = assemble(work, tmp_path / "assembled", "2.0.0", SOURCES)
    out = tmp_path / "record 묶음"
    result = cli(["bundle", "pack", str(bundle), str(out)])
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    total = sum(p.stat().st_size for p in out.iterdir())
    assert len(lines) == len(list(out.iterdir())) + 1
    assert lines[-1].startswith("total") and f"{total:,}" in lines[-1]
    assert cli(["bundle", "pack", str(bundle), str(out)]).exit_code == 2
    assert cli(["bundle", "pack", str(tmp_path / "none"), str(tmp_path / "o")]).exit_code == 2
    (bundle / "local_files.json").write_text("{}", encoding="utf-8")
    refused = cli(["bundle", "pack", str(bundle), str(tmp_path / "o2")])
    assert refused.exit_code == 1 and "local_files.json" in refused.stderr


def test_the_help_names_the_file_names_that_the_command_takes_for_its_own() -> None:
    fetch = typer.main.get_command(app).commands["bundle"].commands["fetch"]  # pyright: ignore
    (option,) = [p for p in fetch.params if "--build-from-source" in p.opts]
    text = " ".join(option.help.split())
    for part in (
        "<name>.part",
        "--dest",
        "hg38.download.gz",
        "hg38.download.fa",
        "--reference-dest",
    ):
        assert part in text, part
    assert "deletes" in text
