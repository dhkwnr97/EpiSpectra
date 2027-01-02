"""``epispectra validate``: exit codes, the pre-registration record and the report."""
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownLambdaType=false

import hashlib
import importlib
import shutil
import subprocess
from pathlib import Path

import numpy as np
import polars as pl
import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.core.theta import prespecified_theta, save_theta_frozen
from epispectra.validate import ValidationSpec, check_pre_registration
from tests.fixtures.genotypes import synthetic_genotypes
from tests.validate.test_replication import V, fake_run

LOG = Path("design/v2/measurements/holdout_log.tsv")


@pytest.fixture(scope="module")
def window_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Enough loci for more than 200 confident variants in S1; one window is on chr8."""
    directory = tmp_path_factory.mktemp("windows")
    for i in range(121):
        g = synthetic_genotypes(200, 30, seed=i)
        frequency = g.mean(axis=0) / 2
        chrom = "chr8" if i == 120 else "chr2"
        np.savez(directory / f"w{i:03d}.npz", g=g, maf=np.minimum(frequency, 1 - frequency), chrom=np.array(chrom))
    return directory


@pytest.fixture
def work(tmp_path: Path, window_dir: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory with a spec, the two frozen files and no record."""
    monkeypatch.chdir(tmp_path)
    shutil.copytree(window_dir, "windows")
    LOG.parent.mkdir(parents=True)
    save_theta_frozen(prespecified_theta(), Path("theta_frozen.json"), estimation=None)
    Path("ag_transform.json").write_bytes(b'{"schema": 1}\n')
    _spec()
    return tmp_path


def _spec(**extra: object) -> None:
    spec: dict[str, object] = {
        "pre_registration": {"record": "decisions.md", "theta_frozen": "theta_frozen.json", "ag_transform": "ag_transform.json"},
        "v2": {"windows": "windows"},
    }
    spec.update(extra)
    Path("spec.yaml").write_text(yaml.safe_dump({k: v for k, v in spec.items() if v is not None}), encoding="utf-8")


BOTH = "v2,v4"  # V2 alone reads no hold-out, and --holdout is refused for it


def _with_v4() -> None:
    """Add V4 to the spec, which reads the hold-out, on a made-up run and MPRA table."""
    fake_run(Path("run"), [V("chr2:100:A:G", "chr2_100", 0.95, 0.95), V("chr8:100:A:G", "chr8_100", 0.95, 0.95, "chr8")])
    Path("mpra.tsv").write_text("variant_id\temvar\tcell_type\nchr2:100:A:G\t1\tK\nchr8:100:A:G\t1\tK\n", encoding="utf-8")
    _spec(v4={"mpra": "mpra.tsv", "runs": ["run"]})


def _sha(name: str) -> str:
    return hashlib.sha256(Path(name).read_bytes()).hexdigest()


def _record(**hashes: str) -> None:
    names = {"theta": "theta_frozen.json", "transform": "ag_transform.json"}
    lines = [f"| `{names[key]}` SHA-256 | `{value}` |" for key, value in hashes.items()]
    Path("decisions.md").write_text("\n".join(["# Decisions", *lines, ""]), encoding="utf-8")


def _validate(*extra: str, which: str = "v2", spec: str = "spec.yaml", out: str = "out") -> Result:
    return CliRunner().invoke(app, ["validate", "--which", which, "--spec", spec, "--out", out, *extra])


def _report() -> str:
    return Path("out/validation_report.md").read_text(encoding="utf-8")


def test_provisional_run_writes_the_report_and_the_tables(work):
    result = _validate()
    assert result.exit_code == 0, result.stderr
    text = _report()
    assert "- pre-registered values: not recorded yet (provisional run)" in text
    assert f"- theta_frozen.json SHA-256: {_sha('theta_frozen.json')}" in text
    assert f"- ag_transform.json SHA-256: {_sha('ag_transform.json')}" in text
    assert "- git commit: " in text and str(work) not in text
    acceptance = pl.read_csv("out/acceptance.tsv", separator="\t", infer_schema_length=0)
    verdicts = dict(acceptance.filter(pl.col("key") == "verdict").select("criterion", "value").rows())
    assert set(verdicts) == {"A5", "A6"} and set(verdicts.values()) <= {"pass", "fail", "not evaluable"}
    for name in ("S1", "S2", "S3"):
        table = pl.read_csv(f"out/v2_{name}_calibration.tsv", separator="\t")
        assert table.height == 20 and set(table["loci"]) == {"all", "significant"} and set(table["method"]) == {"prior", "uniform"}
        # the window on chr8 is not among the loci
        assert table.filter((pl.col("loci") == "all") & (pl.col("method") == "prior"))["n"].sum() == 120 * 5 * 30
    search = pl.read_csv("out/v2_n_search.tsv", separator="\t")
    chosen = search.filter(pl.col("chosen"))
    assert chosen.height == 1 and chosen["n_confident"][0] > 200
    assert (search.filter(~pl.col("chosen"))["n_confident"] <= 200).all()
    assert not LOG.exists()


def test_matching_record(work):
    _record(theta=_sha("theta_frozen.json"), transform=_sha("ag_transform.json"))
    assert _validate().exit_code == 0
    assert "- pre-registered values: match the record" in _report()


def test_a_changed_file_violates_the_pre_registration(work):
    _record(theta=_sha("theta_frozen.json"), transform="0" * 64)
    result = _validate()
    assert result.exit_code == 1 and "pre-registration violated" in result.stderr
    text = _report()
    assert "- pre-registered values: pre-registration violated" in text and "ag_transform.json" in text
    assert Path("out/v2_S1_calibration.tsv").exists()


def test_record_rules(work):
    spec = ValidationSpec.model_validate(yaml.safe_load(Path("spec.yaml").read_text()))
    assert check_pre_registration(spec).status == "not_recorded"
    _record(theta=_sha("theta_frozen.json"))
    assert check_pre_registration(spec).status == "not_recorded"  # one of the two values
    _record(theta="1" * 64)
    assert check_pre_registration(spec).status == "violated"  # a recorded value that differs
    _record(theta=_sha("theta_frozen.json").upper(), transform=_sha("ag_transform.json"))
    assert check_pre_registration(spec).status == "matches"
    Path("ag_transform.json").unlink()
    assert check_pre_registration(spec).status == "violated"
    Path("decisions.md").write_text(f"theta_frozen.json {'1' * 64}\ntheta_frozen.json {'2' * 64}\n", encoding="utf-8")
    result = _validate()
    assert result.exit_code == 2 and "two different SHA-256" in result.stderr


def test_holdout_is_refused_when_no_item_reads_it(work):
    _record(theta=_sha("theta_frozen.json"), transform=_sha("ag_transform.json"))
    result = _validate("--holdout")
    assert result.exit_code == 2 and "--holdout is refused" in result.stderr
    assert "v1, v3, v4, v6" in " ".join(result.stderr.split())
    assert not LOG.exists() and not Path("out").exists()


@pytest.mark.parametrize("state", ["absent", "half"])
def test_holdout_is_refused_without_a_record_before_anything_is_read(work, state, monkeypatch):
    _with_v4()
    if state == "half":
        _record(theta=_sha("theta_frozen.json"))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("an input was read"))
    result = _validate("--holdout", which=BOTH)
    assert result.exit_code == 2 and "not recorded" in result.stderr
    assert not LOG.exists() and not Path("out/validation_report.md").exists()


def test_holdout_with_a_violated_record_reads_and_records_nothing(work, monkeypatch):
    _with_v4()
    _record(theta="0" * 64, transform=_sha("ag_transform.json"))
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("an input was read"))
    Path("out").mkdir()
    Path("out/acceptance.tsv").write_text("verdicts of an earlier run\n", encoding="utf-8")
    result = _validate("--holdout", which=BOTH)
    assert result.exit_code == 1 and not LOG.exists()
    assert "pre-registration violated" in _report()
    assert not Path("out/acceptance.tsv").exists()


def test_holdout_is_recorded_and_the_second_use_needs_a_reason(work):
    _with_v4()
    _record(theta=_sha("theta_frozen.json"), transform=_sha("ag_transform.json"))
    assert _validate("--holdout", which=BOTH).exit_code == 0
    assert "hold-out: chr8 and chr22 were read; use number 1" in _report()
    # V2 estimates from its windows, so the one on chr8 stays out also with the hold-out open.
    table = pl.read_csv("out/v2_S1_calibration.tsv", separator="\t")
    assert table.filter((pl.col("loci") == "all") & (pl.col("method") == "prior"))["n"].sum() == 120 * 5 * 30
    assert pl.read_csv("out/v2_S2_eb_local.tsv", separator="\t")["n_loci"].to_list() == [600] * 3
    assert _settings()["windows left out on chr8 or chr22"] == "1"
    assert LOG.read_text().splitlines()[1].split("\t")[1:] == [BOTH, _sha("theta_frozen.json"), ""]
    result = _validate("--holdout", which=BOTH)
    assert result.exit_code == 2 and "--reason" in result.stderr
    assert _validate("--holdout", "--reason", "a second look", which=BOTH).exit_code == 0
    assert len(LOG.read_text().splitlines()) == 3


def test_holdout_log_is_not_started_outside_the_repository_root(work):
    _with_v4()
    _record(theta=_sha("theta_frozen.json"), transform=_sha("ag_transform.json"))
    shutil.rmtree("design")
    result = _validate("--holdout", which=BOTH)
    assert result.exit_code == 2 and "repository root" in result.stderr and not Path("design").exists()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"which": "v3"}, "v3: the spec file has no section v3"),
        ({"which": "v2,v4"}, "v4: the spec file has no section v4"),
        ({"which": "v7"}, "unknown"),
        ({"which": ""}, "--which"),
        ({"spec": "none.yaml"}, "none.yaml"),
    ],
)
def test_usage_errors(work, arguments, message):
    result = _validate(**arguments)
    assert result.exit_code == 2 and message in result.stderr
    assert not Path("out/validation_report.md").exists()


@pytest.mark.parametrize(
    "text",
    [
        "v2: [",
        "- a list",
        "v2: {windows: windows}",
        "pre_registration: {record: a, theta_frozen: b, ag_transform: c}\nunknown: 1",
        "pre_registration: {record: a, theta_frozen: b, ag_transform: c}\nv2: {windows: windows, seed: 1}",
    ],
)
def test_a_malformed_spec_is_a_usage_error(work, text):
    Path("spec.yaml").write_text(text, encoding="utf-8")
    result = _validate()
    assert result.exit_code == 2 and "spec.yaml" in result.stderr


@pytest.mark.parametrize("v2", [None, {"windows": "nowhere"}])
def test_missing_inputs_of_an_item_are_usage_errors(work, v2):
    _spec(v2=v2)
    result = _validate()
    assert result.exit_code == 2 and "v2" in result.stderr


def test_reason_without_holdout_is_a_usage_error(work):
    result = _validate("--reason", "x")
    assert result.exit_code == 2 and "--holdout" in result.stderr


def test_missing_dev_extra(work, monkeypatch):
    real = importlib.import_module

    def without_sklearn(name: str, package: str | None = None):
        if name.startswith("sklearn"):
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real(name, package)

    monkeypatch.setattr(importlib, "import_module", without_sklearn)
    result = _validate()
    assert result.exit_code == 2 and "epispectra[dev]" in result.stderr


def test_the_committed_spec_template_is_valid_and_commented():
    path = Path(__file__).resolve().parents[2] / "design" / "v2" / "validation" / "validate.yaml"
    text = path.read_text(encoding="utf-8")
    ValidationSpec.model_validate(yaml.safe_load(text))
    for line in text.splitlines():
        if ":" in line and not line.lstrip().startswith("#"):
            assert "#" in line, line


def _header(key: str) -> str:
    (line,) = [line for line in _report().splitlines() if line.startswith(f"- {key}: ")]
    return line.removeprefix(f"- {key}: ")


def test_line_endings_do_not_change_the_hash(work):
    content = Path("theta_frozen.json").read_bytes()
    assert b"\r" not in content and content.count(b"\n") > 1
    lf = _sha("theta_frozen.json")
    _record(theta=lf, transform=_sha("ag_transform.json"))
    spec = ValidationSpec.model_validate(yaml.safe_load(Path("spec.yaml").read_text()))
    Path("theta_frozen.json").write_bytes(content.replace(b"\n", b"\r\n"))
    Path("ag_transform.json").write_bytes(Path("ag_transform.json").read_bytes().replace(b"\n", b"\r\n"))
    checked = check_pre_registration(spec)
    assert (checked.status, checked.theta_sha256) == ("matches", lf)
    assert _validate().exit_code == 0
    assert _header("hash rule") == "SHA-256 of the file with line endings normalised to LF"
    assert _header("theta_frozen.json SHA-256") == lf


def _git(*arguments: str) -> str:
    identity = ["-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false"]
    done = subprocess.run(["git", *identity, *arguments], capture_output=True, text=True, check=True)
    return done.stdout.strip()


def test_header_without_a_repository(work, monkeypatch):
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(work.parent))
    assert _validate().exit_code == 0
    assert _header("git commit") == "not available"


def test_header_without_git(work, monkeypatch):
    def no_git(*a, **k):
        raise FileNotFoundError("git")

    monkeypatch.setattr(subprocess, "run", no_git)
    assert _validate().exit_code == 0
    assert _header("git commit") == "not available"


def test_header_says_whether_the_tree_is_dirty(work):
    _with_v4()
    _record(theta=_sha("theta_frozen.json"), transform=_sha("ag_transform.json"))
    Path(".gitignore").write_text("out/\nwindows/\n", encoding="utf-8")
    Path("design/v2/measurements/keep").write_text("", encoding="utf-8")
    _git("init", "-q")
    _git("add", "-A")
    _git("commit", "-qm", "inputs")
    commit = _git("rev-parse", "HEAD")
    assert _validate().exit_code == 0
    assert _header("git commit") == commit
    # The log that this run writes does not make the code that ran dirty.
    assert _validate("--holdout", which=BOTH).exit_code == 0
    assert _header("git commit") == commit
    # Nor does a file that git does not track.
    Path("notes.txt").write_text("x", encoding="utf-8")
    assert _validate().exit_code == 0
    assert _header("git commit") == commit
    Path("spec.yaml").write_text(Path("spec.yaml").read_text() + "\n", encoding="utf-8")
    assert _validate().exit_code == 0
    assert _header("git commit") == f"{commit} (uncommitted changes)"


def test_s2_local_weights_are_reported(work):
    assert _validate().exit_code == 0
    table = pl.read_csv("out/v2_S2_eb_local.tsv", separator="\t")
    assert table["annotation"].to_list() == ["ctx_active", "e2g_linked", "coding_splice"]
    assert table["n_loci"].to_list() == [600] * 3 and table["n_boot"].to_list() == [200] * 3
    for row in table.iter_rows(named=True):
        assert row["ci_low"] <= row["estimate"] <= row["ci_high"]
        assert row["interval_contains_zero"] == (row["ci_low"] <= 0 <= row["ci_high"])
    text = _report()
    assert text.index("## v2_S2_calibration") < text.index("## v2_S2_eb_local") < text.index("## v2_S3_calibration")
    acceptance = pl.read_csv("out/acceptance.tsv", separator="\t", infer_schema_length=0)
    assert set(acceptance["criterion"]) == {"A5", "A6"}  # no verdict on the weights


def _settings() -> dict[str, str]:
    table = pl.read_csv("out/v2_settings.tsv", separator="\t", infer_schema_length=0)
    return dict(table.rows())  # type: ignore[arg-type]


def test_the_report_says_how_many_windows_were_left_out(work):
    assert _validate().exit_code == 0
    assert _settings()["windows left out on chr8 or chr22"] == "1"
    assert _settings()["windows left out for an unrecognised chromosome"] == "0"
    Path("windows/w120.npz").unlink()  # the window on chr8
    with np.load("windows/w000.npz") as data:
        np.savez("windows/w121.npz", g=data["g"], maf=data["maf"], chrom=np.array("chr8_KI270810v1_alt"))
    assert _validate().exit_code == 0
    assert _settings()["windows left out on chr8 or chr22"] == "0"
    assert _settings()["windows left out for an unrecognised chromosome"] == "1"
