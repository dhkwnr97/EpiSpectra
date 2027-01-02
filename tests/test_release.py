"""What a release has to hold: the wheel, the README, the metadata files and the CI job."""

import importlib.util
import json
import re
import shlex
import subprocess
import tarfile
import tomllib
import zipfile
from collections.abc import Callable, Sequence
from email.parser import Parser
from pathlib import Path
from typing import Any, cast

import pytest
import typer
import yaml
from click.testing import Result
from pydantic import BaseModel
from typer.testing import CliRunner

import epispectra
from epispectra.bundle_build import assemble
from epispectra.cli import app
from epispectra.config import Config
from epispectra.m6 import mechanism, notice

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "README.md"
HEADINGS = (
    "## Install",
    "## Quick start",
    "## Bundle",
    "## Config",
    "## Reading a mechanism card",
    "## What the numbers do not say",
    "## AlphaGenome terms",
    "## Limits",
    "## Citation",
    "## Optional: several-signal fine-mapping",
    "## Running notes",
    "## License",
)
ENTITY = "EpiSpectra contributors"  # the authors entry that pyproject.toml states
REPOSITORY = "https://github.com/dhkwnr97/EpiSpectra"


@pytest.fixture
def cli() -> Callable[[Sequence[str]], Result]:
    """Run the command line app in this process."""
    return lambda args: CliRunner().invoke(app, list(args))


@pytest.fixture(scope="session")
def built_wheel(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The wheel built from the sdist of the checkout, as ``uv build`` does, once per session."""
    out = tmp_path_factory.mktemp("wheel")
    subprocess.run(["uv", "build", "--out-dir", str(out)], cwd=ROOT, check=True)
    (wheel,) = out.glob("*.whl")
    return wheel


def _root_command() -> Any:
    return typer.main.get_command(app)


def command_names() -> list[str]:
    return list(_root_command().commands)


def _readme() -> str:
    return README.read_text(encoding="utf-8")


def _section(heading: str) -> str:
    """The text of one ``##`` section of the README, without its heading."""
    found = re.search(rf"^{re.escape(heading)}\n(.*?)(?=^## |\Z)", _readme(), re.M | re.S)
    assert found, f"{heading} is missing"
    return found[1]


def _wheel_metadata(wheel: Path) -> Any:
    with zipfile.ZipFile(wheel) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/METADATA")]
        return Parser().parsestr(archive.read(name).decode("utf-8"))


# --- the package -----------------------------------------------------------------


def test_version_and_entry_point(cli: Callable[..., Result]) -> None:
    assert epispectra.__version__ == "2.0.0" and cli(["--help"]).exit_code == 0
    assert {"init", "doctor", "bundle", "run", "report", "validate", "panel"} <= set(
        command_names()
    )


def test_wheel_contains_package_data(built_wheel: Path) -> None:
    names = set(zipfile.ZipFile(built_wheel).namelist())
    assert {
        "epispectra/m6/templates/card.md.j2",
        "epispectra/m6/templates/locus_report.md.j2",
        "epispectra/m6/templates/summary.md.j2",
        "epispectra/templates/config.template.yaml",
        "epispectra/susie/fit_susie_rss.R",
    } <= names
    assert not any(
        n.startswith(("tests/", "design/", "docs/")) or n.endswith((".env", ".sqlite", ".parquet"))
        for n in names
    )


def test_wheel_is_apache_2_and_carries_the_licence(built_wheel: Path) -> None:
    metadata = _wheel_metadata(built_wheel)
    assert metadata["License-Expression"] == "Apache-2.0"
    assert metadata.get_all("License-File") == ["LICENSE"]
    # A licence classifier may not stand beside a licence expression.
    assert not [c for c in metadata.get_all("Classifier") if c.startswith("License ::")]
    with zipfile.ZipFile(built_wheel) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dist-info/licenses/LICENSE")]
        assert "Apache License" in archive.read(name).decode("utf-8")


# --- the README ------------------------------------------------------------------


def test_readme_sections():
    text = Path("README.md").read_text(encoding="utf-8")
    for heading in (
        "## Install",
        "## Quick start",
        "## Bundle",
        "## Config",
        "## Reading a mechanism card",
        "## What the numbers do not say",
        "## AlphaGenome terms",
        "## Limits",
        "## Citation",
    ):
        assert heading in text
    assert "ALPHAGENOME_API_KEY" in text and "pip install" not in text


def test_readme_headings_are_in_order_and_the_file_is_short() -> None:
    lines = _readme().splitlines()
    assert [line for line in lines if line.startswith("## ")] == list(HEADINGS)
    assert len(lines) <= 320
    assert "v1-final" in _readme() and "08f8a6d" in _readme()


def _fenced_commands(text: str) -> list[list[str]]:
    """The arguments of every ``epispectra`` line in the fenced blocks of a Markdown text."""
    found: list[list[str]] = []
    for block in re.findall(r"^ *```[a-z]*\n(.*?)^ *```", text, re.M | re.S):
        for line in block.replace("\\\n", " ").splitlines():
            match = re.match(r"(?:uv run (?:--extra \S+ )*)?epispectra(?:\s|$)(.*)", line.strip())
            if match:
                found.append(shlex.split(match[1], comments=True))
    return found


def _check_command(args: list[str]) -> None:
    """The command path is registered and every ``--flag`` is an option of the command."""
    command, rest = _root_command(), list(args)
    while rest and rest[0] in getattr(command, "commands", {}):
        command = command.commands[rest.pop(0)]
    assert not hasattr(command, "commands") or not rest or rest[0].startswith("--"), args
    assert command is not _root_command() or all(a.startswith("--") for a in rest), args
    options = {o for p in command.params for o in (*p.opts, *p.secondary_opts)}
    for arg in rest:
        if arg.startswith("--"):
            assert arg.split("=")[0] in options | {"--help"}, args


def test_readme_commands_exist() -> None:
    commands = _fenced_commands(_readme())
    assert len(commands) >= 5
    for args in commands:
        _check_command(args)


def test_susie_guide_commands_run_as_written() -> None:
    guide = (ROOT / "design/v2/susie_rss.md").read_text(encoding="utf-8")
    section = _section("## Optional: several-signal fine-mapping")
    fenced = _fenced_commands(guide)
    assert len(fenced) >= 3  # the dry run, the run and the resumed run
    inline = [
        shlex.split(found)
        for text in (guide, section)
        for found in re.findall(r"`epispectra ([^`\n]+)`", text)
    ]
    for args in (*fenced, *inline, *_fenced_commands(section)):
        _check_command(args)
        if args[0] == "run":  # CONFIG is a positional argument
            assert args[1] == "config.yaml", args


def _plain(value: object) -> object:
    if isinstance(value, BaseModel):
        return value.model_dump(mode="json")
    return value.as_posix() if isinstance(value, Path) else value


def test_readme_config_table_matches_the_model() -> None:
    rows = re.findall(r"^\| `([a-z0-9_.]+)` \| (.*?) \|", _section("## Config"), re.M)
    assert len(rows) >= 10
    for key, shown in rows:
        section, name = key.split(".")
        model = cast(type[BaseModel], Config.model_fields[section].annotation)
        field = model.model_fields[name]
        if shown == "required":
            assert field.is_required(), key
            continue
        assert shown.startswith("`") and shown.endswith("`"), key
        default = field.get_default(call_default_factory=True)
        assert yaml.safe_load(shown.strip("`")) == _plain(default), key


def test_readme_names_every_mechanism_class_and_flag() -> None:
    text = _section("## Reading a mechanism card")
    for name in (*mechanism.CLASSES, *mechanism.FLAGS, *mechanism.PATH_FLAGS):
        assert f"`{name}`" in text, name


def test_readme_quotes_the_notice_of_the_code() -> None:
    assert notice.AG_OUTPUT_NOTICE in _section("## AlphaGenome terms")


def test_readme_and_template_say_when_lookup_weights_may_be_estimated() -> None:
    template = (ROOT / "src/epispectra/templates/config.template.yaml").read_text(encoding="utf-8")
    before, _, _ = template.partition("  eb_include_lookup:")
    comment = re.sub(r"\n\s*# ", " ", before[before.rindex("# Set eb_include_lookup") :])
    sentence = " ".join(_section("## AlphaGenome terms").split())
    assert "`prior.eb_include_lookup: true` only after" in sentence
    for text in (comment, sentence):
        assert "only after you have confirmed that the terms that apply to your use allow" in text
        assert "estimating weights from AlphaGenome output" in text


def _project() -> dict[str, Any]:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]


def test_project_urls_are_those_of_the_repository() -> None:
    assert _project()["urls"] == {
        "Homepage": REPOSITORY,
        "Repository": REPOSITORY,
        "Issues": f"{REPOSITORY}/issues",
    }
    assert _citation()["repository-code"] == REPOSITORY


def test_keywords_describe_version_2() -> None:
    keywords = set(_project()["keywords"])
    assert {"gwas", "fine-mapping", "functional-prior", "alphagenome"} <= keywords
    assert not keywords & {"conformal-prediction", "spectral", "variant-interpretation"}


# --- citation and record metadata ------------------------------------------------


def _citation() -> dict[str, Any]:
    return yaml.safe_load((ROOT / "CITATION.cff").read_text(encoding="utf-8"))


def test_citation_file_matches_the_package(built_wheel: Path) -> None:
    citation = _citation()
    assert citation["cff-version"] == "1.2.0" and citation["title"] and citation["message"]
    assert citation["version"] == epispectra.__version__
    assert citation["license"] == _wheel_metadata(built_wheel)["License-Expression"]
    assert citation["authors"] == [{"name": ENTITY}]
    assert "date-released" not in citation and "doi" not in citation
    assert citation["repository-code"] in (ROOT / "pyproject.toml").read_text(encoding="utf-8")


def test_zenodo_metadata_follows_the_sources() -> None:
    path = ROOT / "design/v2/bundle/zenodo_metadata.json"
    metadata = json.loads(path.read_text(encoding="utf-8"))["metadata"]
    assert metadata["upload_type"] == "dataset" and metadata["version"] == epispectra.__version__
    assert metadata["creators"] == [{"name": ENTITY}]
    assert "doi" not in metadata and "publication_date" not in metadata
    description = " ".join(metadata["description"].split())
    for note in assemble._NOTES:  # pyright: ignore[reportPrivateUsage]
        assert note in description
    table = (ROOT / "design/v2/bundle/SOURCES.draft.tsv").read_text(encoding="utf-8")
    header, *rows = [line.split("\t") for line in table.splitlines()]
    sources = [dict(zip(header, row, strict=False)) for row in rows]
    shipped = [s for s in sources if s["component"] != assemble.NEVER_SHIPPED]
    for source in shipped:
        assert source["license"] in description, source["license"]
    citations = " ".join(s["citation"] for s in shipped)
    cited = set(re.findall(r"doi:(10\.[^\s;,)]+)", citations))
    for listed in re.findall(r"PMID ([0-9, ]+)", citations):
        cited |= {f"pmid:{number.strip()}" for number in listed.split(",")}
    assert {r["identifier"] for r in metadata["related_identifiers"]} == cited
    assert {r["relation"] for r in metadata["related_identifiers"]} == {"cites"}


# --- change log, acceptance record and CI ------------------------------------------


def test_changelog_has_the_unreleased_entry() -> None:
    text = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    assert "## [2.0.0] - unreleased" in text
    assert not re.search(r"## \[2\.0\.0\].*\d{4}-\d{2}-\d{2}", text)


def test_acceptance_record_is_open() -> None:
    text = (ROOT / "design/v2/measurements/acceptance.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (A\d+) \|(.*)\|$", text, re.M)
    assert [name for name, _ in rows] == [f"A{i}" for i in range(1, 14)]
    for name, rest in rows:
        cells = [cell.strip() for cell in rest.split("|")]
        assert cells[-2:] == ["open", ""], name
    assert "## Release checklist" in text


def test_ci_has_the_package_job() -> None:
    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8"))
    job = workflow["jobs"]["package"]
    assert job["strategy"]["matrix"]["os"] == ["ubuntu-latest", "windows-latest"]
    assert job["defaults"]["run"]["shell"] == "bash"
    script = "\n".join(step.get("run", "") for step in job["steps"])
    for part in (
        "uv build",
        "--isolated --no-project",
        "epispectra --help",
        "epispectra init",
        "scripts/v2/wheel_smoke.py",
    ):
        assert part in script, part


def test_sdist_holds_the_package_and_its_documents_only(built_wheel: Path) -> None:
    (archive,) = built_wheel.parent.glob("*.tar.gz")
    with tarfile.open(archive) as handle:
        tops = {name.split("/")[1] for name in handle.getnames()}
        package = {name.split("/", 3)[2] for name in handle.getnames() if "/src/" in name}
    # pyproject.toml, .gitignore, the readme and the licence are always added; PKG-INFO too.
    assert tops == {
        "src",
        "README.md",
        "LICENSE",
        "CHANGELOG.md",
        "CITATION.cff",
        "pyproject.toml",
        ".gitignore",
        "PKG-INFO",
    }
    assert package == {"epispectra"}


def _record() -> str:
    text = (ROOT / "design/v2/measurements/acceptance.md").read_text(encoding="utf-8")
    return " ".join(text.split())


def test_release_checklist_has_the_open_decisions() -> None:
    checklist = _record().split("## Release checklist")[1]
    items = [item for item in checklist.split("- [ ]")[1:]]
    assert any("`INSTALL.md`" in i and "`configs/`" in i and "move or delete" in i for i in items)
    assert any("copyright line" in i and "Authors" in i for i in items)
    assert any("licence of the Zenodo record" in i for i in items)
    assert any("sandbox" in i for i in items)


def test_acceptance_rows_follow_the_spec() -> None:
    record = _record()
    assert "95% locus bootstrap interval" in record.split("| A7 |")[1].split("| A8 |")[0]
    assert (
        "A change of the annotations or of the weights after a failed A4 follows the "
        "procedure of A12."
    ) in record


def test_report_command_and_rows_say_that_the_measurement_report_comes_first() -> None:
    help_text = " ".join((_root_command().commands["report"].help or "").split())
    assert "reference_run_report.py" in help_text and "before this command" in help_text
    for row, following in (("A3", "A4"), ("A10", "A11")):
        cells = _record().split(f"| {row} |")[1].split(f"| {following} |")[0]
        assert "before `epispectra report` is run" in cells, row


def test_readme_gives_the_powershell_form() -> None:
    assert '$env:ALPHAGENOME_API_KEY = "your-key"' in _section("## Quick start")


def test_readme_states_no_figure_without_evidence_in_the_repository() -> None:
    limits = " ".join(_section("## Limits").split())
    assert "simulations" not in limits and "10 to 15" not in limits
    # The rule of prior.mode eb stays.
    assert "significantly worse there than the uniform prior" in limits


def _wheel_smoke() -> Any:
    path = ROOT / "scripts/v2/wheel_smoke.py"
    spec = importlib.util.spec_from_file_location("wheel_smoke", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_wheel_run_needs_a_locus_a_card_and_a_locus_report(tmp_path: Path) -> None:
    missing = _wheel_smoke().missing_outputs
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "summary.md").write_text("", encoding="utf-8")
    (tmp_path / "manifest.json").write_text('{"n_loci": 0}', encoding="utf-8")
    assert missing(tmp_path) == ["a locus", "a mechanism card", "a locus report"]
    (tmp_path / "manifest.json").write_text('{"n_loci": 1}', encoding="utf-8")
    (tmp_path / "cards" / "L1").mkdir(parents=True)
    (tmp_path / "cards" / "L1" / "v.json").write_text("{}", encoding="utf-8")
    assert missing(tmp_path) == ["a locus report"]
    (tmp_path / "reports" / "L1.md").write_text("", encoding="utf-8")
    assert missing(tmp_path) == []
