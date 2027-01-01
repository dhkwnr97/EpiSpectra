"""``epispectra panel fit``: input files and exit codes."""

import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest
from click.testing import Result
from typer.testing import CliRunner

import epispectra.cli as cli_module
from epispectra.cli import app
from epispectra.m0.refseq import RefGenome
from epispectra.panel import traits as traits_module
from epispectra.panel.traits import TRAIT_COLUMNS
from tests.fixtures.mini_bundle import MiniBundle
from tests.panel.conftest import write_sumstats

_ROWS = {
    "a": {"ancestry": "EAS", "context_groups": "b_cell"},
    "b": {"ancestry": "EUR", "context_groups": "hepatocyte;t_cell"},
}


def _write_traits(path: Path, **changes: str) -> None:
    lines = ["\t".join(TRAIT_COLUMNS)]
    for trait_id, values in _ROWS.items():
        row = dict.fromkeys(TRAIT_COLUMNS, "x") | {
            "trait_id": trait_id,
            "trait_type": "quantitative",
            "n_total": "100000",
            "case_fraction": "",
            "build": "GRCh38",
        }
        lines.append("\t".join((row | values | changes).values()))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture
def args(tmp_path: Path, genome: RefGenome, mini: MiniBundle) -> dict[str, Path | str]:
    """The options of a panel of two traits; the second one names its own columns."""
    sumstats = tmp_path / "sumstats"
    sumstats.mkdir()
    write_sumstats(genome, sumstats / "a.tsv", seed=1)
    path = write_sumstats(genome, sumstats / "b.tsv", seed=2)
    pl.read_csv(path, separator="\t").rename({"beta": "effect"}).write_csv(path, separator="\t")
    (sumstats / "b.yaml").write_text("columns:\n  beta: effect\n", encoding="utf-8")
    _write_traits(tmp_path / "traits.tsv")
    (tmp_path / "controls.tsv").write_text(
        "chrom\tstart\tend\tname\nchr1\t900000\t1100000\tcontrol\n", encoding="utf-8"
    )
    return {
        "--traits": tmp_path / "traits.tsv",
        "--sumstats-dir": sumstats,
        "--bundle": mini.root,
        "--genome": tmp_path / "genome_copy.fa",
        "--controls": tmp_path / "controls.tsv",
        "--reference-trait": "sle",
        "--out": tmp_path / "out",
    }


@pytest.fixture(autouse=True)
def _genome_file(tmp_path: Path, genome: RefGenome) -> None:  # pyright: ignore[reportUnusedFunction]
    lengths = genome.lengths()
    with (tmp_path / "genome_copy.fa").open("w", encoding="ascii", newline="\n") as handle:
        for name, length in lengths.items():
            handle.write(f">{name}\n{genome.fetch(name, 0, length)}\n")


def _run(args: dict[str, Path | str], extra: Sequence[str] = ()) -> Result:
    words = [word for key, value in args.items() for word in (key, str(value))]
    return CliRunner().invoke(app, ["panel", "fit", *words, *extra])


def test_violated_conditions_exit_1_and_nothing_is_estimated(args: dict[str, Path | str]) -> None:
    result = _run(args)
    assert result.exit_code == 1, result.output
    assert "the panel has 2 traits" in result.stderr and "estimation loci" in result.stderr
    assert not list(Path(args["--out"]).iterdir())


def test_a_run_writes_the_outputs(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    # The real conditions need a panel far larger than a synthetic genome holds.
    def no_violation(*_: object) -> list[str]:
        return []

    monkeypatch.setattr(traits_module, "check_panel_conditions", no_violation)
    result = _run(args)
    assert result.exit_code == 0, result.output
    out = Path(args["--out"])
    assert result.stdout.strip().splitlines()[-1] == str(out)
    data = json.loads((out / "theta_frozen.json").read_text(encoding="utf-8"))
    # chr1 without the control window: two loci per trait. chr8 and chr22 never count.
    assert data["estimation"]["n_loci"] == 4 and data["estimation"]["n_boot"] == 200
    assert "a: 2 estimation loci" in result.stdout and "b: 2 validation loci" in result.stdout
    assert {path.name for path in out.iterdir()} == {
        "theta_frozen.json",
        "panel_report.md",
        "panel_traits.tsv",
        "per_trait.tsv",
    }


@pytest.mark.parametrize("case", ["none", "several"])
def test_one_file_per_trait(args: dict[str, Path | str], case: str) -> None:
    directory = Path(args["--sumstats-dir"])
    if case == "none":
        (directory / "a.tsv").unlink()
    else:
        (directory / "a.txt").write_text("x", encoding="utf-8")
    result = _run(args)
    assert result.exit_code == 2 and "trait a" in result.stderr


@pytest.mark.parametrize(
    ("option", "value"),
    [
        ("--traits", "missing.tsv"),
        ("--controls", "missing.tsv"),
        ("--bundle", "missing"),
        ("--genome", "missing.fa"),
        ("--sumstats-dir", "missing"),
    ],
)
def test_unreadable_input_exits_2(
    args: dict[str, Path | str], tmp_path: Path, option: str, value: str
) -> None:
    result = _run(args | {option: tmp_path / value})
    assert result.exit_code == 2, result.output


def test_bad_table_unknown_group_and_missing_chain_exit_2(args: dict[str, Path | str]) -> None:
    table = Path(args["--traits"])
    for changes, message in (
        ({"trait_type": "binary"}, "trait_type"),
        ({"context_groups": "auto"}, "unknown group"),
        ({"build": "GRCh37"}, "--chain"),
    ):
        _write_traits(table, **changes)
        result = _run(args)
        assert result.exit_code == 2 and message in result.stderr, result.output


def test_a_file_that_cannot_be_harmonized_exits_2(args: dict[str, Path | str]) -> None:
    (Path(args["--sumstats-dir"]) / "b.yaml").unlink()
    (Path(args["--sumstats-dir"]) / "a.tsv").write_text("foo\tbar\n1\t2\n", encoding="utf-8")
    result = _run(args)
    assert result.exit_code == 2 and "trait a" in result.stderr


def test_a_failing_run_exits_1(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    def broken(*_: object) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(traits_module, "check_panel_conditions", broken)
    result = _run(args)
    assert result.exit_code == 1 and "boom" in result.stderr


def test_help_lists_the_group() -> None:
    assert "panel" in CliRunner().invoke(cli_module.app, ["--help"]).stdout
