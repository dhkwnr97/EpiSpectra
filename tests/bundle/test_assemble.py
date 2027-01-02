# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the assembly of a bundle directory and of the checks on its manifest."""

import dataclasses
import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from epispectra.bundle.manifest import REQUIRED_FILES, load_manifest, verify_bundle
from epispectra.bundle.reader import Bundle
from epispectra.bundle_build import assemble as assemble_module
from epispectra.bundle_build.assemble import assemble, write_prespecified_theta
from epispectra.bundle_build.sources import load_sources
from epispectra.core.theta import PRESPECIFIED, prespecified_theta, save_theta_frozen
from epispectra.provenance import sha256_file
from tests.fixtures.mini_bundle import MiniBundle

SOURCES = Path(__file__).parents[1] / "fixtures" / "bundle_sources.tsv"
DRAFT = Path(__file__).parents[2] / "design" / "v2" / "bundle" / "SOURCES.draft.tsv"


@pytest.fixture
def work_dir(tmp_path: Path, mini: MiniBundle) -> Path:
    """The built components of the mini bundle, without its manifest."""
    work = tmp_path / "work"
    shutil.copytree(mini.root, work, ignore=shutil.ignore_patterns("bundle_manifest.json"))
    return work


def _sources(tmp_path: Path, change: Callable[[list[str]], object]) -> Path:
    """A copy of the source list with every row changed in place."""
    lines = SOURCES.read_text(encoding="utf-8").splitlines()
    rows = [line.split("\t") for line in lines[1:]]
    for row in rows:
        change(row)
    path = tmp_path / "sources.tsv"
    path.write_text(
        "\n".join([lines[0], *("\t".join(row) for row in rows)]) + "\n", encoding="utf-8"
    )
    return path


def _not_redistributable(tmp_path: Path, *components: str) -> Path:
    def change(row: list[str]) -> None:
        if row[0] in components:
            row[7] = "unknown"

    return _sources(tmp_path, change)


def _draft_sources(tmp_path: Path) -> Path:
    """The source list of the repository, with a size in the rows that still lack one."""
    lines = DRAFT.read_text(encoding="utf-8").splitlines()
    rows = [line.split("\t") for line in lines[1:]]
    column = lines[0].split("\t").index("bytes")
    for row in rows:
        row[column] = row[column] or "1"
    path = tmp_path / "SOURCES.draft.tsv"
    path.write_text(
        "\n".join([lines[0], *("\t".join(row) for row in rows)]) + "\n", encoding="utf-8"
    )
    return path


def _no_bundle_left(parent: Path, out: Path) -> bool:
    return not out.exists() and not list(parent.glob(".*partial*"))


# --- assemble -------------------------------------------------------------------------


def test_assemble_is_verifiable_and_deterministic(tmp_path, work_dir):
    a = assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES); b = assemble(work_dir, tmp_path / "b", "2.0.0", SOURCES)  # noqa: E702
    assert verify_bundle(a) == [] and (a / "SHA256SUMS").read_text() == (b / "SHA256SUMS").read_text()
    m = json.loads((a / "bundle_manifest.json").read_text())
    assert m["bundle_version"] == "2.0.0" and m["schema_major"] == 2 and Bundle(a).version == "2.0.0"
    assert {"LICENSES.md", "SOURCES.tsv", "SHA256SUMS"} <= {p.name for p in a.iterdir()}


def test_assemble_refuses_alphagenome_outputs(tmp_path, work_dir):
    (work_dir / "m2_tracks.parquet").write_bytes(b"x")
    with pytest.raises(ValueError, match="AlphaGenome"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)


def test_non_redistributable_component_is_left_out(tmp_path, work_dir):
    assert (work_dir / "e2g_links" / "chr1.parquet").is_file()
    sources = _not_redistributable(tmp_path, "e2g")
    out = assemble(work_dir, tmp_path / "a", "2.0.0", sources)
    assert not (out / "e2g_links").exists()
    manifest = load_manifest(out)
    assert not [name for name in manifest.files if name.startswith("e2g_links/")]
    (entry,) = manifest.fetch_from_source
    assert entry.component == "e2g" and entry.paths == ["e2g_links/"]
    assert [s.url for s in entry.sources] == [
        "https://example.org/links_b.bed.gz",
        "https://example.org/links_t.bed.gz",
    ]
    assert entry.sources[0].bytes == 100 and entry.sources[0].sha256 is None
    assert verify_bundle(out, complete=False) == []
    (problem,) = verify_bundle(out)
    assert problem.startswith("e2g_links/: ") and "epispectra bundle fetch" in problem
    licences = (out / "LICENSES.md").read_text(encoding="utf-8")
    assert licences.count("| fetched from the source |") == 3  # two link files and the genome


def test_draft_ships_the_encode_tables_and_says_to_cite_them(
    tmp_path: Path, work_dir: Path
) -> None:
    """Owner decision of 2027-01-02: ENCODE-derived tables are published, with citation."""
    sources = _draft_sources(tmp_path)
    out = assemble(work_dir, tmp_path / "a", "2.0.0", sources)
    manifest = load_manifest(out)
    assert manifest.fetch_from_source == []
    assert {"ccre.parquet", "ccre_group_signal.parquet", "e2g_links/chr1.parquet"} <= set(
        manifest.files
    )
    licences = (out / "LICENSES.md").read_text(encoding="utf-8")
    table = {line.split(" | ")[1]: line for line in licences.splitlines() if " | https://" in line}
    encode = [r for r in load_sources(sources) if r.component in ("ccre", "signals", "e2g")]
    assert len(encode) == 1 + 4 + 1460
    for row in encode:
        assert row.citation
        assert table[row.accession_or_url].endswith(f"| redistributed here | {row.citation} |")
    text = " ".join(licences.split())
    assert "When you publish results made with this bundle, cite the sources" in text
    assert any("cite them when you publish results" in note for note in manifest.notes)


def test_left_out_component_needs_no_file_in_work_dir(tmp_path: Path, work_dir: Path) -> None:
    (work_dir / "ccre_group_signal.parquet").unlink()
    (work_dir / "ccre_top_biosamples.parquet").unlink()
    out = assemble(work_dir, tmp_path / "a", "2.0.0", _not_redistributable(tmp_path, "signals"))
    assert [c.component for c in load_manifest(out).fetch_from_source] == ["signals"]


def test_one_restricted_row_keeps_the_whole_component_out(tmp_path: Path, work_dir: Path) -> None:
    def change(row: list[str]) -> None:
        if row[1] == "Synthetic H3K27ac matrix":
            row[7] = "no"

    (work_dir / "ccre_signal" / "access").mkdir(parents=True)
    (work_dir / "ccre_signal" / "access" / "x.u8.zst").write_bytes(b"x")
    out = assemble(work_dir, tmp_path / "a", "2.0.0", _sources(tmp_path, change))
    assert not (out / "ccre_signal").exists() and not (out / "ccre_group_signal.parquet").exists()


def test_optional_and_extra_files_are_copied(tmp_path: Path, work_dir: Path) -> None:
    for name in ("ccre_signal/access/BS1.u8.zst", "panel/weights.json", "validation/report.md"):
        (work_dir / name).parent.mkdir(parents=True, exist_ok=True)
        (work_dir / name).write_bytes(b"x")
    out = assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert "ccre_signal/access/BS1.u8.zst" in load_manifest(out).files
    assert (out / "panel" / "weights.json").is_file() and verify_bundle(out) == []


@pytest.mark.parametrize(
    "name",
    [
        "notes.txt",
        "motifs/extra.npz",
        "e2g_links/scratch/chr1.parquet",
        "scratch/x",
        "ccre_signal/access/BS1.u8.zst.tmp",
        "validation/.DS_Store",
        "panel/.env_x",
        "validation/.cache/report.md",
        "panel/weights.json.part",
        "validation/report.TMP",
        "ccre_signal/BS1.u8.zst",
        "ccre_signal/access/deep/BS1.u8.zst",
        "ccre_signal/access/BS1.txt",
        "ccre_signal/access/.u8.zst",
        "ccre_signal/h3k9me3/BS1.u8.zst",
        "ccre_signal/h3k4me1/BS1.u8.zst",
        "e2g_links/chr1_old.parquet",
        "e2g_links/links.parquet",
        "e2g_links/chrUn.parquet",
    ],
)
def test_stray_file_is_refused_and_named(tmp_path: Path, work_dir: Path, name: str) -> None:
    (work_dir / name).parent.mkdir(parents=True, exist_ok=True)
    (work_dir / name).write_bytes(b"x")
    with pytest.raises(ValueError, match=name):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert _no_bundle_left(tmp_path, tmp_path / "a")


def test_nested_alphagenome_output_is_refused(tmp_path: Path, work_dir: Path) -> None:
    (work_dir / "validation" / "deep").mkdir(parents=True)
    (work_dir / "validation" / "deep" / "m2_scores.parquet").write_bytes(b"x")
    with pytest.raises(ValueError, match=r"AlphaGenome.*validation/deep/m2_scores\.parquet"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)


@pytest.mark.parametrize("name", ["validation/m2_run/scores.tsv", "validation/M2_x/a/b.parquet"])
def test_alphagenome_output_in_a_directory_of_its_name_is_refused(
    tmp_path: Path, work_dir: Path, name: str
) -> None:
    (work_dir / name).parent.mkdir(parents=True)
    (work_dir / name).write_bytes(b"x")
    with pytest.raises(ValueError, match=f"AlphaGenome.*{name}"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert _no_bundle_left(tmp_path, tmp_path / "a")


def test_missing_required_file_of_a_shipped_component(tmp_path: Path, work_dir: Path) -> None:
    (work_dir / "tss.parquet").unlink()
    with pytest.raises(ValueError, match=r"tss\.parquet: missing"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert _no_bundle_left(tmp_path, tmp_path / "a")


def test_component_without_a_source_row_is_refused(tmp_path: Path, work_dir: Path) -> None:
    (work_dir / "compartments.parquet").write_bytes(b"x")
    with pytest.raises(ValueError, match="compartments"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)


def test_unknown_component_is_refused(tmp_path: Path, work_dir: Path) -> None:
    def change(row: list[str]) -> None:
        if row[0] == "motifs":
            row[0] = "motif"

    with pytest.raises(ValueError, match="motif"):
        assemble(work_dir, tmp_path / "a", "2.0.0", _sources(tmp_path, change))


def test_required_file_cannot_be_optional(tmp_path: Path, work_dir: Path) -> None:
    with pytest.raises(ValueError, match="cannot be optional"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES, optional=("motifs/",))


def test_out_dir_must_be_absent_or_empty_and_apart(tmp_path: Path, work_dir: Path) -> None:
    for out in (work_dir / "out", work_dir, tmp_path):
        with pytest.raises(ValueError, match="inside each other"):
            assemble(work_dir, out, "2.0.0", SOURCES)
    taken = tmp_path / "taken"
    taken.mkdir()
    (taken / "keep").write_bytes(b"x")
    with pytest.raises(ValueError, match="not an empty directory"):
        assemble(work_dir, taken, "2.0.0", SOURCES)
    assert (taken / "keep").read_bytes() == b"x"
    empty = tmp_path / "empty bundle 묶음"
    empty.mkdir()
    assert verify_bundle(assemble(work_dir, empty, "2.0.0", SOURCES)) == []


def test_text_files_are_deterministic_and_complete(tmp_path: Path, work_dir: Path) -> None:
    sources = _not_redistributable(tmp_path, "e2g")
    a = assemble(work_dir, tmp_path / "a", "2.0.0", sources)
    b = assemble(work_dir, tmp_path / "b", "2.0.0", sources)
    for name in ("SHA256SUMS", "LICENSES.md", "SOURCES.tsv"):
        assert (a / name).read_bytes() == (b / name).read_bytes()
    assert (a / "SOURCES.tsv").read_bytes() == sources.read_bytes()
    lines = (a / "SHA256SUMS").read_bytes().decode().split("\n")[:-1]
    on_disk = sorted(p.relative_to(a).as_posix() for p in a.rglob("*") if p.is_file())
    listed = [name for name in on_disk if name not in ("SHA256SUMS", "bundle_manifest.json")]
    assert lines == [f"{sha256_file(a / name)}  {name}" for name in listed]
    assert set(load_manifest(a).files) == set(on_disk) - {"bundle_manifest.json"}


def test_failed_verification_leaves_no_bundle(
    tmp_path: Path, work_dir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(root: Path, complete: bool) -> list[str]:
        return ["genes.parquet: broken"]

    monkeypatch.setattr(assemble_module, "verify_bundle", broken)
    with pytest.raises(ValueError, match=r"genes\.parquet: broken"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert _no_bundle_left(tmp_path, tmp_path / "a")


def test_write_prespecified_theta(tmp_path: Path, mini: MiniBundle) -> None:
    path = write_prespecified_theta(tmp_path / "new")
    assert path.read_bytes() == (mini.root / "theta_frozen.json").read_bytes()
    assert json.loads(path.read_text(encoding="utf-8"))["theta"] == PRESPECIFIED


# --- manifest checks ------------------------------------------------------------------


def _edit(root: Path, change: Callable[[dict[str, Any]], object]) -> None:
    path = root / "bundle_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def _declare(root: Path, *paths: str) -> None:
    """Move the files below ``paths`` from ``files`` to ``fetch_from_source``."""

    def change(data: dict[str, Any]) -> None:
        for name in list(data["files"]):
            if any(name == p or (p.endswith("/") and name.startswith(p)) for p in paths):
                del data["files"][name]
        data["fetch_from_source"] = [{"component": "x", "paths": list(paths), "sources": []}]

    _edit(root, change)


def _local(root: Path, *names: str) -> None:
    files = {
        name: {
            "sha256": hashlib.sha256((root / name).read_bytes()).hexdigest(),
            "bytes": (root / name).stat().st_size,
        }
        for name in names
    }
    (root / "local_files.json").write_text(json.dumps(files), encoding="utf-8")


def test_mini_bundle_holds_every_required_file(mini: MiniBundle) -> None:
    assert verify_bundle(mini.root) == []
    assert load_manifest(mini.root).fetch_from_source == []
    for name in REQUIRED_FILES:
        assert (mini.root / name).exists(), name


@pytest.mark.parametrize("required", REQUIRED_FILES)
def test_required_name_that_is_not_listed(mini: MiniBundle, required: str) -> None:
    def change(data: dict[str, Any]) -> None:
        for name in list(data["files"]):
            if name == required or (required.endswith("/") and name.startswith(required)):
                del data["files"][name]

    _edit(mini.root, change)
    for complete in (True, False):
        assert verify_bundle(mini.root, complete=complete) == [
            f"{required}: not listed in the manifest"
        ]


def test_declared_component_is_required_only_when_complete(mini: MiniBundle) -> None:
    _declare(mini.root, "ccre.parquet", "e2g_links/")
    assert verify_bundle(mini.root) == []  # the files are still there
    (mini.root / "ccre.parquet").unlink()
    shutil.rmtree(mini.root / "e2g_links")
    assert verify_bundle(mini.root, complete=False) == []
    problems = verify_bundle(mini.root)
    assert [p.split(":")[0] for p in problems] == ["ccre.parquet", "e2g_links/"]
    assert all("build it from its source with `epispectra bundle fetch`" in p for p in problems)
    assert str(mini.root) not in " ".join(problems)


def test_recipe_is_required_with_components_to_build(mini: MiniBundle) -> None:
    (mini.root / "build_recipe.json").unlink()
    assert verify_bundle(mini.root) == ["build_recipe.json: missing"]  # listed
    _edit(mini.root, lambda data: data["files"].pop("build_recipe.json"))
    assert verify_bundle(mini.root) == []  # nothing has to be built
    _declare(mini.root, "e2g_links/")
    for complete in (True, False):
        (problem,) = verify_bundle(mini.root, complete=complete)
        assert problem.startswith("build_recipe.json: not listed in the manifest")


def test_optional_recipe_is_still_required(mini: MiniBundle) -> None:
    _declare(mini.root, "e2g_links/")
    _edit(mini.root, lambda data: data["optional"].append("build_recipe.json"))
    (mini.root / "build_recipe.json").unlink()
    assert verify_bundle(mini.root) == ["build_recipe.json: missing"]


def test_assemble_without_recipe(tmp_path: Path, work_dir: Path) -> None:
    (work_dir / "build_recipe.json").unlink()
    assert verify_bundle(assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)) == []
    with pytest.raises(ValueError, match=r"build_recipe\.json: not listed"):
        assemble(work_dir, tmp_path / "b", "2.0.0", _not_redistributable(tmp_path, "e2g"))
    assert _no_bundle_left(tmp_path, tmp_path / "b")


def test_local_files_are_checked(mini: MiniBundle) -> None:
    _declare(mini.root, "e2g_links/")
    _local(mini.root, "e2g_links/chr1.parquet", "e2g_links/chr2.parquet")
    assert verify_bundle(mini.root) == []
    (mini.root / "e2g_links" / "chr1.parquet").write_bytes(b"broken")
    (problem,) = verify_bundle(mini.root, complete=False)
    assert problem.startswith("e2g_links/chr1.parquet: size differs")
    (mini.root / "e2g_links" / "chr1.parquet").unlink()
    assert verify_bundle(mini.root) == ["e2g_links/chr1.parquet: missing"]


def test_name_in_manifest_and_local_files(mini: MiniBundle) -> None:
    _local(mini.root, "genes.parquet")
    assert verify_bundle(mini.root) == [
        "genes.parquet: listed in both bundle_manifest.json and local_files.json"
    ]


@pytest.mark.parametrize(
    "content",
    [
        "{",
        "[]",
        '{"a": {"sha256": 1, "bytes": 2}}',
        '{"../out": {"sha256": "0", "bytes": 2}}',
    ],
)
def test_bad_local_files_is_a_problem(mini: MiniBundle, content: str) -> None:
    (mini.root / "local_files.json").write_text(content, encoding="utf-8")
    (problem,) = verify_bundle(mini.root)
    assert problem.startswith("local_files.json: ") and str(mini.root) not in problem


def test_unsafe_path_of_a_fetched_component_is_refused(mini: MiniBundle) -> None:
    _edit(
        mini.root,
        lambda data: data.update(
            fetch_from_source=[{"component": "x", "paths": ["../x/"], "sources": []}]
        ),
    )
    (problem,) = verify_bundle(mini.root)
    assert problem.startswith("bundle_manifest.json: fetch_from_source")


# --- weights from a panel -------------------------------------------------------------

PANEL_FILES = ("panel/panel_report.md", "panel/panel_traits.tsv", "panel/per_trait.tsv")


def _panel_weights(work: Path, *files: str) -> None:
    """``theta_frozen.json`` with local weights from a panel, and the ``files`` of it."""
    theta = dataclasses.replace(
        prespecified_theta(), source={"local": "panel", "lookup": "prespecified"}
    )
    save_theta_frozen(theta, work / "theta_frozen.json", estimation=None)
    for name in files:
        (work / name).parent.mkdir(exist_ok=True)
        (work / name).write_text("x\n", encoding="utf-8")


@pytest.mark.parametrize("missing", PANEL_FILES)
def test_assemble_refuses_panel_weights_without_the_panel_files(
    tmp_path: Path, work_dir: Path, missing: str
) -> None:
    _panel_weights(work_dir, *(name for name in PANEL_FILES if name != missing))
    with pytest.raises(ValueError, match=f"{missing}: not listed in the manifest"):
        assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert _no_bundle_left(tmp_path, tmp_path / "a")


def test_a_panel_bundle_lists_and_holds_the_panel_files(tmp_path: Path, work_dir: Path) -> None:
    _panel_weights(work_dir, *PANEL_FILES)
    out = assemble(work_dir, tmp_path / "a", "2.0.0", SOURCES)
    assert verify_bundle(out) == [] and set(PANEL_FILES) <= set(load_manifest(out).files)
    (out / "panel" / "per_trait.tsv").unlink()
    assert verify_bundle(out) == ["panel/per_trait.tsv: missing"]
    # An optional entry does not excuse the file.
    _edit(out, lambda data: data["optional"].append("panel/"))
    assert verify_bundle(out) == ["panel/per_trait.tsv: missing"]
    _edit(out, lambda data: data["files"].pop("panel/panel_report.md"))
    assert verify_bundle(out, complete=False) == [
        "panel/panel_report.md: not listed in the manifest",
        "panel/per_trait.tsv: missing",
    ]


def test_prespecified_weights_need_no_panel(mini: MiniBundle) -> None:
    assert not (mini.root / "panel").exists() and verify_bundle(mini.root) == []


def test_licences_say_that_the_biosample_tables_come_from_encode_metadata(
    tmp_path: Path, work_dir: Path
) -> None:
    out = assemble(work_dir, tmp_path / "a", "2.0.0", _draft_sources(tmp_path))
    text = " ".join((out / "LICENSES.md").read_text(encoding="utf-8").split())
    assert (
        "Files that no source is listed for were made by the EpiSpectra authors; "
        "biosamples.parquet and groups.parquet among them are drafted from ENCODE "
        "biosample metadata."
    ) in text
