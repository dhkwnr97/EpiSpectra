"""``epispectra panel fit``: input files and exit codes."""

import dataclasses
import gzip
import json
from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest
import typer
import yaml
from click.testing import Result
from typer.core import TyperGroup
from typer.testing import CliRunner

import epispectra.cli as cli_module
from epispectra.cli import app
from epispectra.m0.refseq import RefGenome
from epispectra.panel import traits as traits_module
from epispectra.panel.fetch import fetch_panel
from epispectra.panel.traits import TRAIT_COLUMNS, load_panel_traits
from tests.fixtures.genome import make_chain
from tests.fixtures.mini_bundle import MiniBundle
from tests.panel.conftest import write_sumstats
from tests.panel.test_fetch import ROOT, Server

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
    # Rewritten in place, so polars gets the bytes: Windows cannot write a file it has mapped.
    table = pl.read_csv(path.read_bytes(), separator="\t")
    table.rename({"beta": "effect"}).write_csv(path, separator="\t")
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
    assert CliRunner().invoke(cli_module.app, ["--help"]).exit_code == 0
    # The help text is rendered by Typer, differently under CI; ask what it lists instead.
    group = typer.main.get_command(cli_module.app)
    assert isinstance(group, TyperGroup)
    panel = group.commands["panel"]
    assert isinstance(panel, TyperGroup) and not panel.hidden and "fit" in panel.commands


def _describe(args: dict[str, Path | str], trait_id: str, **extra: object) -> None:
    columns = {"beta": "effect"} if trait_id == "b" else {}
    text = yaml.safe_dump({"columns": columns} | extra)
    (Path(args["--sumstats-dir"]) / f"{trait_id}.yaml").write_text(text, encoding="utf-8")


def _no_violations(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_violation(*_: object) -> list[str]:
        return []

    monkeypatch.setattr(traits_module, "check_panel_conditions", no_violation)


def _per_trait(args: dict[str, Path | str]) -> pl.DataFrame:
    return pl.read_csv(Path(args["--out"]) / "per_trait.tsv", separator="\t")


def test_the_build_of_the_description_replaces_that_of_the_table(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str], tmp_path: Path
) -> None:
    _no_violations(monkeypatch)
    _write_traits(Path(args["--traits"]), build="GRCh37")
    _describe(args, "a", build="GRCh38")  # b says nothing, so the table decides
    # Lifting would move chr1 by 1000 bases and drop chr2.
    chain = make_chain(tmp_path, [("chr1", 0, 200_000_000, "chr1", 1000, "+")])
    # b is read wrongly on purpose, so the stop on flipped rows is turned off.
    result = _run(args, ["--chain", str(chain), "--max-strand-flipped", "1"])
    assert result.exit_code == 0, result.output
    assert "a: 2 estimation loci" in result.stdout and "a: 2 validation loci" in result.stdout
    assert "b: 0 validation loci" in result.stdout
    table = _per_trait(args)
    assert table.columns[:6] == [
        "trait_id",
        "weight",
        "estimate",
        "n_loci",
        "build",
        "build_source",
    ]
    # b was lifted on a chain that moves chr1 and lacks chr2: the counts show it.
    rows = {row["trait_id"]: row for row in table.to_dicts()}
    assert rows["a"]["liftover_failed"] == 0 and rows["b"]["liftover_failed"] > 0
    assert rows["b"]["ref_mismatch"] > 0 and rows["b"]["rows_kept"] < rows["a"]["rows_kept"]
    assert rows["a"]["rows_read"] >= rows["a"]["rows_kept"] > 0
    assert set(table.select("trait_id", "build", "build_source").unique().rows()) == {
        ("a", "GRCh38", "a.yaml"),
        ("b", "GRCh37", "traits table"),
    }
    report = (Path(args["--out"]) / "panel_report.md").read_text(encoding="utf-8")
    assert "| a | GRCh38 | a.yaml |" in report and "| b | GRCh37 | traits table |" in report
    # The table of the panel still describes the studies.
    assert load_panel_traits(Path(args["--out"]) / "panel_traits.tsv")[0].build == "hg19"


def test_no_chain_is_needed_when_nothing_is_lifted(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    _no_violations(monkeypatch)
    _write_traits(Path(args["--traits"]), build="GRCh37")
    for trait_id, build in (("a", "hg38"), ("b", "GRCh38")):
        _describe(args, trait_id, build=build)
    result = _run(args)
    assert result.exit_code == 0, result.output
    assert "b: 2 validation loci" in result.stdout


@pytest.mark.parametrize("build", ["GRCh37", "hg19"])
def test_a_description_on_hg19_needs_a_chain(args: dict[str, Path | str], build: str) -> None:
    _describe(args, "b", build=build)
    result = _run(args)
    assert result.exit_code == 2 and "--chain" in result.stderr, result.output


@pytest.mark.parametrize("build", ["GRCh36", None])
def test_an_unknown_build_names_the_file(args: dict[str, Path | str], build: str | None) -> None:
    _describe(args, "b", build=build)
    result = _run(args)
    assert result.exit_code == 2 and "b.yaml" in result.stderr and "build" in result.stderr


def _served(frame: pl.DataFrame) -> bytes:
    text = frame.write_csv(separator="\t", null_value="NA")
    return gzip.compress(text.encode(), mtime=0)


def _fetch(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path, **studies: bytes
) -> Path:
    """Fetch the two traits: a from old harmonised columns, b from a submitted file.

    ``studies`` replaces the submitted file of b. The traits table that is left says
    GRCh37 for a, which is the study's build, and GRCh38 for b.
    """
    ssf = {
        seed: pl.read_csv(write_sumstats(genome, tmp_path / f"{seed}.tsv", seed), separator="\t")
        for seed in (1, 2)
    }
    # The submitted columns beside the harmonised ones are on other positions.
    harmonised = (
        ssf[1]
        .rename(
            {
                "chromosome": "hm_chrom",
                "base_pair_location": "hm_pos",
                "effect_allele": "hm_effect_allele",
                "other_allele": "hm_other_allele",
                "beta": "hm_beta",
                "odds_ratio": "hm_odds_ratio",
                "effect_allele_frequency": "hm_effect_allele_frequency",
            }
        )
        .with_columns(chromosome=pl.col("hm_chrom"), base_pair_location=pl.lit(1))
    )
    server = Server(
        {
            "GCST1": {"harmonised/x.h.tsv.gz": _served(harmonised)},
            "GCST2": {"y.tsv.gz": studies.get("b", _served(ssf[2]))},
        }
    )
    _write_traits(Path(args["--traits"]), build="GRCh38")
    panel = [
        dataclasses.replace(trait, accession=f"GCST{i}", url=f"{ROOT}/GCST{i}")
        for i, trait in enumerate(load_panel_traits(Path(args["--traits"])), 1)
    ]
    panel[0] = dataclasses.replace(panel[0], build="hg19")  # the study's, not the file's
    fetched = tmp_path / "fetched"
    assert [r.ok for r in fetch_panel(panel, fetched, client=server.client)] == [
        True,
        "b" not in studies,
    ]
    _write_traits(Path(args["--traits"]), build="GRCh37")
    text = Path(args["--traits"]).read_text(encoding="utf-8").splitlines()
    text[2] = text[2].replace("GRCh37", "GRCh38")  # b's submitted file is on hg38
    Path(args["--traits"]).write_text("\n".join(text) + "\n", encoding="utf-8")
    for row, trait in enumerate(panel, 1):
        _edit_trait(args, row, accession=trait.accession, url=trait.url)
    return fetched


def _edit_trait(args: dict[str, Path | str], row: int, **values: str) -> None:
    """Change cells of one row, 1 or 2, of the traits table."""
    path = Path(args["--traits"])
    lines = [line.split("\t") for line in path.read_text(encoding="utf-8").splitlines()]
    for column, value in values.items():
        lines[row][TRAIT_COLUMNS.index(column)] = value
    path.write_text("".join("\t".join(line) + "\n" for line in lines), encoding="utf-8")


def test_fit_reads_what_fetch_leaves(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    _no_violations(monkeypatch)
    fetched = _fetch(args, genome, tmp_path)
    result = _run(args | {"--sumstats-dir": fetched})
    assert result.exit_code == 0, result.output
    for line in ("a: 2 estimation", "b: 2 estimation", "a: 2 validation", "b: 2 validation"):
        assert line in result.stdout


def _refused(args: dict[str, Path | str], fetched: Path, *parts: str) -> None:
    # Whatever a holds, the record is checked before any file is read.
    result = _run(args | {"--sumstats-dir": fetched})
    assert result.exit_code == 2, result.output
    assert "loci" not in result.stdout
    for part in parts:
        assert part in result.stderr, result.stderr


@pytest.mark.parametrize(
    ("description", "parts"),
    [
        (None, ("trait b", "b.yaml", "`columns:`", "`build: GRCh38`")),
        ("columns: {}\nbuild: GRCh37\n", ("trait b", "GRCh37", "GRCh38")),
    ],
)
def test_the_description_of_a_fetched_file_is_checked(
    args: dict[str, Path | str],
    genome: RefGenome,
    tmp_path: Path,
    description: str | None,
    parts: tuple[str, ...],
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    (fetched / "a.tsv.gz").write_bytes(b"not a table")
    if description is None:
        (fetched / "b.yaml").unlink()
    else:
        (fetched / "b.yaml").write_text(description, encoding="utf-8")
    _refused(args, fetched, *parts)


def test_a_harmonised_file_is_not_read_on_the_build_of_the_table(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    (fetched / "a.yaml").write_text("columns: {}\n", encoding="utf-8")
    _refused(args, fetched, "trait a", "GRCh37", "GRCh38")


def test_a_fetched_file_without_a_known_header_needs_a_description(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    fetched = _fetch(args, genome, tmp_path, b=gzip.compress(b"SNP\tBP\nx\ty\n"))
    _refused(args, fetched, "trait b", "`columns:`", "`build: GRCh38`")


def test_another_file_than_the_recorded_one(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    (fetched / "b.tsv.gz").rename(fetched / "b.txt.gz")
    _refused(args, fetched, "trait b", "b.txt.gz", "b.tsv.gz")


@pytest.mark.parametrize(
    "changes",
    [
        {"accession": "GCST3"},
        {"url": f"{ROOT}/GCST3"},
        {"accession": "GCST3", "url": f"{ROOT}/GCST3"},
    ],
)
def test_another_study_than_the_fetched_one(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path, changes: dict[str, str]
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    _edit_trait(args, 1, **changes)  # the table is edited after the fetch
    _refused(args, fetched, "trait a", "GCST1", "GCST3", "`panel fetch`")


def test_a_fetched_harmonised_file_is_read_from_its_hm_columns(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    (fetched / "a.yaml").write_text("columns: {}\nbuild: GRCh38\n", encoding="utf-8")
    _refused(args, fetched, "trait a", "a.yaml", "chrom: hm_chrom", "beta: hm_beta")


def test_a_file_with_hm_columns_and_no_description_is_refused(
    args: dict[str, Path | str],
) -> None:
    # Placed by hand, so there is no record and no yaml. Only the header is read.
    header = "hm_chrom\thm_pos\thm_effect_allele\thm_other_allele\thm_beta"
    path = Path(args["--sumstats-dir"]) / "a.tsv"
    path.write_text(f"{header}\nnot a row\n", encoding="utf-8")
    result = _run(args)
    assert result.exit_code == 2, result.output
    assert "loci" not in result.stdout
    for part in ("trait a", "a.yaml", "pos: hm_pos"):
        assert part in result.stderr, result.stderr


def test_a_trait_without_a_row_is_taken_as_it_is(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    _no_violations(monkeypatch)
    fetched = _fetch(args, genome, tmp_path)
    table = fetched / "sumstats_checksums.tsv"
    lines = table.read_text(encoding="utf-8").splitlines()
    table.write_text("\n".join(lines[:2]) + "\n", encoding="utf-8")  # the row of a only
    (fetched / "b.yaml").unlink()
    result = _run(args | {"--sumstats-dir": fetched})
    assert result.exit_code == 0, result.output


def test_an_unreadable_record_exits_2(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    (fetched / "sumstats_checksums.tsv").write_text("foo\n", encoding="utf-8")
    _refused(args, fetched, "sumstats_checksums.tsv")


def test_the_traits_table_is_not_overwritten(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    _no_violations(monkeypatch)
    out = Path(args["--out"])
    out.mkdir()
    table = out / "panel_traits.tsv"
    _write_traits(table)
    # Another spelling of the same file; a column that the copy would leave out.
    header, *rows = table.read_text(encoding="utf-8").splitlines()
    text = "\n".join([f"{header}\tmeets_conditions", *(f"{row}\tyes" for row in rows)]) + "\n"
    table.write_text(text, encoding="utf-8")
    result = _run(args | {"--traits": out / ".." / out.name / "panel_traits.tsv"})
    assert result.exit_code == 0, result.output
    assert table.read_text(encoding="utf-8") == text and (out / "per_trait.tsv").is_file()
    # Any other table is copied as before.
    other = out.parent / "traits.tsv"
    other.write_text(text, encoding="utf-8")
    assert _run(args | {"--traits": other}).exit_code == 0
    assert "meets_conditions" not in table.read_text(encoding="utf-8")


def _edit_sumstats(args: dict[str, Path | str], *edits: pl.Expr) -> int:
    """Change columns of the file of trait a; returns its number of rows."""
    path = Path(args["--sumstats-dir"]) / "a.tsv"
    table = pl.read_csv(path.read_bytes(), separator="\t").with_columns(*edits)  # see ``args``
    table.write_csv(path, separator="\t")
    return table.height


def _complemented(args: dict[str, Path | str], share: float) -> int:
    """Report this share of the rows of a on the other strand; returns how many."""
    path = Path(args["--sumstats-dir"]) / "a.tsv"
    table = pl.read_csv(path.read_bytes(), separator="\t")  # rewritten below
    pair = pl.concat_str("effect_allele", "other_allele")
    usable = ~pair.is_in(["AT", "TA", "CG", "GC"])  # these cannot tell the strands apart
    count = int(share * table.height)
    chosen = usable & (usable.cum_sum() <= count)
    complement = {"A": "T", "C": "G", "G": "C", "T": "A"}
    _edit_sumstats(
        args,
        *(
            pl.when(chosen).then(pl.col(name).replace(complement)).otherwise(name).alias(name)
            for name in ("effect_allele", "other_allele")
        ),
    )
    return count


def test_a_file_on_the_right_build_has_no_flipped_rows(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    _no_violations(monkeypatch)
    rows = _edit_sumstats(args)
    result = _run(args)
    assert result.exit_code == 0, result.output
    line = (
        f"a: {rows} rows read, {rows} kept, 0 ref_mismatch (0.0% of read), "
        "0 strand_flipped (0.0% of kept)"
    )
    assert result.stdout.count(line) == 1  # once, not again for the validation chromosomes
    assert "b: " in result.stdout
    assert _per_trait(args)["strand_flipped"].to_list() == [0] * 6


def test_a_file_read_on_the_wrong_build_stops_the_run(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str]
) -> None:
    _no_violations(monkeypatch)
    # Every position of a is one base off, so the reference there is another one.
    _edit_sumstats(args, pl.col("base_pair_location") + 1)
    result = _run(args)
    assert result.exit_code == 1, result.output
    assert not (Path(args["--out"]) / "theta_frozen.json").exists()
    assert "validation" not in result.stdout
    [named] = [line for line in result.stderr.splitlines() if line.startswith("a: ")]
    share = float(named.split()[1].removesuffix("%"))
    # A third of the fixture's SNVs are complementary pairs; of the others half flip.
    assert 35 < share < 45, named
    assert f"({share}% of kept)" in result.stdout
    for part in ("another genome build", "--max-strand-flipped"):
        assert part in result.stderr
    assert "b: " not in result.stderr
    result = _run(args, ["--max-strand-flipped", "1"])
    assert result.exit_code == 0, result.output
    assert (_per_trait(args)["strand_flipped"] > 1000).any()


@pytest.mark.parametrize(("share", "code"), [(0.04, 0), (0.06, 1)])
def test_the_default_limit_of_flipped_rows(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str], share: float, code: int
) -> None:
    _no_violations(monkeypatch)
    count = _complemented(args, share)
    result = _run(args)
    assert result.exit_code == code, result.output
    assert f"{count} strand_flipped" in result.stdout


@pytest.mark.parametrize(("count", "code"), [(19, 0), (20, 1)])
def test_fewer_than_20_flipped_rows_do_not_stop_the_run(
    monkeypatch: pytest.MonkeyPatch, args: dict[str, Path | str], count: int, code: int
) -> None:
    _no_violations(monkeypatch)
    rows = _edit_sumstats(args)
    assert _complemented(args, (count + 0.5) / rows) == count
    result = _run(args, ["--max-strand-flipped", "0"])  # any share is above this limit
    assert result.exit_code == code, result.output
    assert f"{count} strand_flipped" in result.stdout


@pytest.mark.parametrize("value", ["-0.1", "1.5", "nan"])
def test_a_limit_outside_0_to_1_is_a_usage_error(args: dict[str, Path | str], value: str) -> None:
    result = _run(args, ["--max-strand-flipped", value])
    assert result.exit_code == 2, result.output
    message = f"--max-strand-flipped: a number from 0 to 1 is needed, not {float(value):g}"
    assert result.stderr == f"Error: {message}\n" and result.stdout == ""
    assert not Path(args["--out"]).exists()  # refused before anything was read or fitted


def test_the_rows_are_printed_also_when_a_panel_condition_stops_the_run(
    args: dict[str, Path | str],
) -> None:
    result = _run(args)
    assert result.exit_code == 1, result.output
    assert "panel conditions" in result.stderr
    for name in ("a", "b"):
        assert f"{name}: " in result.stdout and "strand_flipped" in result.stdout


@pytest.mark.parametrize("trait_id", ["a", "b"])
def test_a_file_that_changed_after_the_fetch_is_refused(
    args: dict[str, Path | str], genome: RefGenome, tmp_path: Path, trait_id: str
) -> None:
    fetched = _fetch(args, genome, tmp_path)
    name = f"{trait_id}.tsv.gz"
    text = gzip.decompress((fetched / name).read_bytes())
    (fetched / name).write_bytes(gzip.compress(text + text.splitlines(keepends=True)[-1]))
    if trait_id == "a":  # a harmonised file, whose description names its columns
        (fetched / "a.yaml").unlink(missing_ok=True)
        (fetched / "a.yaml").write_text("columns: {}\nbuild: GRCh38\n", encoding="utf-8")
    result = _run(args | {"--sumstats-dir": fetched})
    assert result.exit_code == 2, result.output
    assert f"trait {trait_id}: {name}" in result.stderr and "sha256" in result.stderr
    assert str(fetched) not in result.stderr and "loci" not in result.stdout
