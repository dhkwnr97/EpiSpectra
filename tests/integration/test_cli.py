# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""The commands ``epispectra run`` and ``epispectra init``: output and exit codes."""

import json
import re
from collections.abc import Callable, Sequence
from importlib import resources
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml
from click.testing import Result

import epispectra.cli as cli_module
from epispectra.config import Config, load_config
from epispectra.pipeline import STAGE_FUNCS, RunContext
from epispectra.schemas import M5_POSTERIOR
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.runs import last_run, raising_stage, with_patch, write_yaml

Cli = Callable[[Sequence[str]], Result]


def test_no_significant_locus_exits_cleanly(offline_cfg_null, cli, tmp_path):         # Review Focus 2
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg_null))])
    rd = Path(res.stdout.strip().splitlines()[-1])
    assert res.exit_code == 0
    assert pl.read_parquet(rd / "m1_loci.parquet").height == 0 and pl.read_parquet(rd / "m5_posterior.parquet").height == 0
    assert pl.read_parquet(rd / "m5_posterior.parquet").columns[: len(M5_POSTERIOR)] == list(M5_POSTERIOR)
    m = json.loads((rd / "manifest.json").read_text())
    assert m["n_loci"] == 0 and m["backend"]["lookups"] == 0


def test_all_loci_in_excluded_region_exits_cleanly(offline_cfg, cli, tmp_path):   # Review Focus 2
    cfg = with_patch(offline_cfg, loci={"exclude_regions": ["chr1:1-4000000", "chr2:1-4000000"]})
    res = cli(["run", str(write_yaml(tmp_path, cfg))])
    assert res.exit_code == 0 and json.loads((last_run(res) / "manifest.json").read_text())["n_loci"] == 0


def test_dry_run_stops_after_pass1_and_reports(offline_cfg, cli, tmp_path):
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg)), "--dry-run"])
    assert res.exit_code == 0 and "expected_lookups" in res.stdout and not (last_run(res) / "m5_posterior.parquet").exists()


def test_config_error_exit_code(cli, tmp_path):
    bad = tmp_path / "c.yaml"; bad.write_text("input: {sumstats: x}\nunknown: 1\n")  # noqa: E702
    assert cli(["run", str(bad)]).exit_code == 2


def test_init_writes_loadable_template(cli, tmp_path):
    p = tmp_path / "config.yaml"
    assert cli(["init", str(p)]).exit_code == 0 and cli(["init", str(p)]).exit_code == 2
    assert set(yaml.safe_load(p.read_text())) == {"input", "reference", "loci", "finemap", "prior", "context", "sequence", "cards", "runtime"}


# --- run -------------------------------------------------------------------------


def test_run_prints_only_the_run_directory_and_resumes(cli: Cli, offline_cfg_path: Path) -> None:
    first = cli(["run", str(offline_cfg_path)])
    assert first.exit_code == 0 and first.stdout.strip().splitlines() == [str(last_run(first))]
    again = cli(["run", str(offline_cfg_path), "--resume"])
    assert again.exit_code == 0 and last_run(again) == last_run(first)


def test_dry_run_prints_json_before_the_directory(cli: Cli, offline_cfg_path: Path) -> None:
    res = cli(["run", str(offline_cfg_path), "--dry-run"])
    report = json.loads("\n".join(res.stdout.strip().splitlines()[:-1]))
    assert report["n_loci"] == 5 and report["expected_lookups"] == 0
    assert "24 hours" not in res.stderr


def test_dry_run_warns_about_a_run_of_more_than_a_day(
    cli: Cli, offline_cfg_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def long_run(ctx: RunContext) -> dict[str, float]:
        return {"hours_high": 24.5}

    monkeypatch.setattr(cli_module, "dry_run_report", long_run)
    res = cli(["run", str(offline_cfg_path), "--dry-run"])
    assert res.exit_code == 0 and "24 hours" in res.stderr and "24 hours" not in res.stdout


def test_stage_option_restricts_the_run(cli: Cli, offline_cfg_path: Path) -> None:
    res = cli(["run", str(offline_cfg_path), "--stage", "m1_bf", "--stage", "m0"])
    assert res.exit_code == 0
    assert {p.stem for p in (last_run(res) / "stages").iterdir()} == {"m0", "m1_bf"}


@pytest.mark.parametrize(
    ("given", "named"),
    [
        (["m0"], "m1_bf, m3, m4, m1_pass1"),
        (["m0", "m1_bf", "m1_pass1"], "m3, m4"),
        (["m6"], "m0, m1_bf, m3, m4, m1_pass1"),
    ],
)
def test_a_dry_run_without_the_stages_of_its_report_is_a_usage_error(
    cli: Cli, offline_cfg: Config, tmp_path: Path, given: list[str], named: str
) -> None:
    path = str(write_yaml(tmp_path, offline_cfg))
    options = [word for name in given for word in ("--stage", name)]
    res = cli(["run", path, "--dry-run", *options])
    assert res.exit_code == 2 and res.stdout == "", res.output
    assert f"also needs {named}:" in " ".join(res.stderr.split())
    assert "Traceback" not in res.stderr and str(tmp_path) not in res.stderr
    assert not offline_cfg.runtime.out_dir.exists()


def test_a_resumed_dry_run_may_name_the_stages_that_are_left(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    path = str(write_yaml(tmp_path, offline_cfg))
    first = ["--stage", "m0", "--stage", "m1_bf"]
    rd = last_run(cli(["run", path, *first]))
    res = cli(["run", path, "--dry-run", "--resume", "--stage", "m3"])
    assert res.exit_code == 2 and "also needs m4, m1_pass1" in " ".join(res.stderr.split())
    rest = ["--stage", "m3", "--stage", "m4", "--stage", "m1_pass1"]
    res = cli(["run", path, "--dry-run", "--resume", *rest])
    assert res.exit_code == 0 and "expected_lookups" in res.stdout and last_run(res) == rd
    # The report can now be made from what is there, whatever is run again.
    assert cli(["run", path, "--dry-run", "--resume", "--stage", "m0"]).exit_code == 0
    (rd / "m1_variants.parquet").unlink()
    assert cli(["run", path, "--dry-run", "--resume", "--stage", "m0"]).exit_code == 2


def test_an_input_without_a_usable_row_fails(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    sumstats = offline_cfg.input.sumstats
    lines = sumstats.read_text(encoding="utf-8").splitlines()
    path = str(write_yaml(tmp_path, offline_cfg))
    for text, message in (
        (lines[0] + "\n", "no data row"),
        ("\r".join(lines[:50]) + "\r", "carriage return"),
        ("", "is empty"),
    ):
        sumstats.write_bytes(text.encode("utf-8"))
        res = cli(["run", path])
        assert res.exit_code == 1 and res.stdout == "", res.output
        assert message in " ".join(res.stderr.split())


def test_usage_errors_exit_with_2(cli: Cli, offline_cfg: Config, tmp_path: Path) -> None:
    path = str(write_yaml(tmp_path, offline_cfg))
    unknown = cli(["run", path, "--stage", "m9"])
    assert unknown.exit_code == 2 and "m9" in unknown.stderr and "m1_pass1" in unknown.stderr
    assert cli(["run", str(tmp_path / "absent.yaml")]).exit_code == 2
    (tmp_path / "broken.yaml").write_text("a: [", encoding="utf-8")
    assert cli(["run", str(tmp_path / "broken.yaml")]).exit_code == 2
    absent = tmp_path / "absent"
    for patch in (
        {"input": {"sumstats": absent}},
        {"reference": {"genome": absent}},
        {"reference": {"bundle": absent}},
    ):
        res = cli(["run", str(write_yaml(tmp_path, with_patch(offline_cfg, **patch)))])
        assert res.exit_code == 2 and res.stdout == "" and res.stderr
    manifest = offline_cfg.reference.bundle / "bundle_manifest.json"
    text = manifest.read_text(encoding="utf-8").replace('"schema_major": 2', '"schema_major": 3')
    manifest.write_text(text, encoding="utf-8")
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg))])
    assert res.exit_code == 2 and "bundle major 3" in res.stderr
    assert not offline_cfg.runtime.out_dir.exists()


def test_failures_while_running_exit_with_1(
    cli: Cli, offline_cfg: Config, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lookup = with_patch(offline_cfg, sequence={"backend": "atlas"})
    res = cli(["run", str(write_yaml(tmp_path, lookup))])
    assert res.exit_code == 2 and "ALPHAGENOME_API_KEY" in res.stderr
    path = str(write_yaml(tmp_path, offline_cfg))
    res = cli(["run", path, "--resume"])
    assert res.exit_code == 1 and "no earlier run" in res.stderr
    monkeypatch.setitem(STAGE_FUNCS, "m0", raising_stage)
    res = cli(["run", path])
    assert res.exit_code == 1 and res.stdout == "" and "the stage failed" in res.stderr


def test_error_message_holds_no_api_key(
    cli: Cli, offline_cfg_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    key = "FAKE-KEY-9d1c"
    monkeypatch.setenv("ALPHAGENOME_API_KEY", key)

    def fail(ctx: RunContext) -> None:
        raise RuntimeError(f"refused {key}")

    monkeypatch.setitem(STAGE_FUNCS, "m0", fail)
    res = cli(["run", str(offline_cfg_path)])
    assert res.exit_code == 1 and key not in res.output and "refused [REDACTED]" in res.stderr


# --- a file that is read on the wrong genome build ---------------------------------


def _shift_positions(cfg: Config) -> None:
    """Move every variant one base on, where the reference has another base."""
    path = cfg.input.sumstats
    # Rewritten in place, so polars gets the bytes: Windows cannot write a file it has mapped.
    table = pl.read_csv(path.read_bytes(), separator="\t", infer_schema=False)
    moved = table.with_columns(pl.col("base_pair_location").cast(pl.Int64) + 1)
    moved.write_csv(path, separator="\t")


def _m0_record(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "stages" / "m0.json").read_text(encoding="utf-8"))


def test_a_file_on_the_right_build_records_no_flipped_rows(
    cli: Cli, offline_cfg_path: Path
) -> None:
    res = cli(["run", str(offline_cfg_path), "--stage", "m0"])
    assert res.exit_code == 0, res.output
    assert _m0_record(last_run(res))["counts"] == {"strand_flipped": 0}
    manifest = json.loads((last_run(res) / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["m0"]["counts"] == {"strand_flipped": 0}


def test_a_file_on_the_wrong_build_stops_at_m0(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    _shift_positions(offline_cfg)
    res = cli(["run", str(write_yaml(tmp_path, offline_cfg))])
    assert res.exit_code == 1 and res.stdout == "", res.output
    [message] = [line for line in res.stderr.splitlines() if line.startswith("Error: ")]
    [run_dir] = offline_cfg.runtime.out_dir.iterdir()
    assert not (run_dir / "m0_variants.parquet").exists()
    assert {path.stem for path in (run_dir / "stages").iterdir()} == {"m0"}
    assert _m0_record(run_dir)["status"] == "failed"
    off = with_patch(offline_cfg, input={"max_strand_flipped": 1})
    passed = cli(["run", str(write_yaml(tmp_path, off)), "--stage", "m0"])
    assert passed.exit_code == 0, passed.output
    flipped = _m0_record(last_run(passed))["counts"]["strand_flipped"]
    kept = pl.read_parquet(last_run(passed) / "m0_variants.parquet").height
    assert flipped > 0.3 * kept
    assert f"{flipped} of {kept} kept rows ({flipped / kept:.1%})" in message
    assert "input.max_strand_flipped" in message and str(tmp_path) not in message


@pytest.mark.parametrize("value", [-0.1, 1.5, float("nan"), "many"])
def test_a_limit_of_flipped_rows_outside_0_to_1_is_a_config_error(
    cli: Cli, offline_cfg: Config, tmp_path: Path, value: object
) -> None:
    data = offline_cfg.model_dump(mode="json")
    data["input"]["max_strand_flipped"] = value
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    res = cli(["run", str(path)])
    assert res.exit_code == 2 and "max_strand_flipped" in res.stderr, res.output
    assert not offline_cfg.runtime.out_dir.exists()


def test_a_negative_card_limit_is_a_config_error(cli: Cli, offline_cfg: Config, tmp_path: Path):
    data = offline_cfg.model_dump(mode="json")
    data["cards"]["max_cards"] = -1
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    res = cli(["run", str(path)])
    assert res.exit_code == 2 and "max_cards" in res.stderr, res.output
    assert not offline_cfg.runtime.out_dir.exists()


# --- init ------------------------------------------------------------------------


def test_init_defaults_to_config_yaml_and_never_overwrites(
    cli: Cli, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    assert cli(["init"]).exit_code == 0
    path = tmp_path / "config.yaml"
    assert b"\r" not in path.read_bytes()
    path.write_text("mine", encoding="utf-8")
    res = cli(["init"])
    assert res.exit_code == 2 and "exists" in res.stderr
    assert path.read_text(encoding="utf-8") == "mine"


def test_template_holds_every_key_with_its_default_and_a_comment() -> None:
    template = resources.files("epispectra") / "templates" / "config.template.yaml"
    with resources.as_file(template) as path:
        cfg = load_config(path)
        lines = path.read_text(encoding="utf-8").splitlines()
    data = yaml.safe_load("\n".join(lines))
    for name, section in cfg:
        model = type(section)
        assert set(data[name]) == set(model.model_fields), name
        for key, field in model.model_fields.items():
            if not field.is_required():
                assert getattr(section, key) == field.default, f"{name}.{key}"
    keys = [line for line in lines if re.match(r"\s+\w+:", line)]
    assert all(" # " in line for line in keys)
    assert "current working directory" in "\n".join(lines)
    assert data["input"]["max_strand_flipped"] == 0.05


def test_template_runs_after_the_paths_are_filled(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    path = tmp_path / "filled.yaml"
    assert cli(["init", str(path)]).exit_code == 0
    assert cli(["run", str(path)]).exit_code == 2  # the placeholders name no files
    text = path.read_text(encoding="utf-8")
    for old, new in (
        ("path/to/sumstats.tsv.gz", offline_cfg.input.sumstats),
        ("reference/hg38.fa", offline_cfg.reference.genome),
        ("bundle: bundle", f"bundle: {offline_cfg.reference.bundle.as_posix()}"),
        ("out_dir: runs", f"out_dir: {(tmp_path / 'runs').as_posix()}"),
    ):
        assert text.count(old) == 1
        text = text.replace(old, new.as_posix() if isinstance(new, Path) else new)
    path.write_text(text, encoding="utf-8")
    assert cli(["run", str(path), "--dry-run"]).exit_code == 0


def test_bundle_verify_cli_exit_code(mini, cli):
    assert cli(["bundle", "verify", str(mini.root)]).exit_code == 0
    (mini.root / "ccre.parquet").unlink()
    assert cli(["bundle", "verify", str(mini.root)]).exit_code == 1


def test_bundle_verify_prints_one_line_per_problem(
    mini: MiniBundle, cli: Callable[[Sequence[str]], Result], tmp_path: Path
) -> None:
    moved = mini.root.rename(tmp_path / "my bundle 묶음")
    ok = cli(["bundle", "verify", str(moved)])
    assert ok.exit_code == 0 and len(ok.stdout.splitlines()) == 1
    (moved / "ccre.parquet").unlink()
    (moved / "tss.parquet").unlink()
    result = cli(["bundle", "verify", str(moved)])
    assert result.stdout.splitlines() == ["ccre.parquet: missing", "tss.parquet: missing"]


def test_bundle_verify_without_a_manifest(
    cli: Callable[[Sequence[str]], Result], tmp_path: Path
) -> None:
    for directory in (tmp_path, tmp_path / "absent"):
        result = cli(["bundle", "verify", str(directory)])
        assert result.exit_code == 1 and result.stdout.startswith("bundle_manifest.json: ")


def test_a_stopped_run_goes_on_as_a_new_run_with_the_limit_raised(
    cli: Cli, offline_cfg: Config, tmp_path: Path
) -> None:
    _shift_positions(offline_cfg)
    stopped = cli(["run", str(write_yaml(tmp_path, offline_cfg)), "--stage", "m0"])
    assert stopped.exit_code == 1 and "raise input.max_strand_flipped and run again" in stopped.stderr
    [first] = offline_cfg.runtime.out_dir.iterdir()
    path = str(write_yaml(tmp_path, with_patch(offline_cfg, input={"max_strand_flipped": 1})))
    resumed = cli(["run", path, "--resume", "--stage", "m0"])
    assert resumed.exit_code == 1 and "no earlier run" in resumed.stderr, resumed.output
    again = cli(["run", path, "--stage", "m0"])
    assert again.exit_code == 0, again.output
    assert last_run(again) != first and _m0_record(last_run(again))["status"] == "ok"

