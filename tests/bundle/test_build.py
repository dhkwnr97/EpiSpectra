"""The bundle build, run on small synthetic sources that a mock transport serves."""

import csv
import dataclasses
import gzip
import hashlib
import json
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import polars as pl
import pytest
import yaml
import zstandard
from click.testing import Result
from typer.testing import CliRunner

from epispectra.bundle import fetch as fetch_module
from epispectra.bundle.download import FetchError
from epispectra.bundle.fetch import fetch_bundle, unbuilt_components
from epispectra.bundle.manifest import (
    BundleError,
    load_manifest,
    verify_bundle,
)
from epispectra.bundle.reader import Bundle
from epispectra.bundle_build import build as build_module
from epispectra.bundle_build.build import STEPS, BuildError, build_bundle, build_from_source
from epispectra.bundle_build.config import ConfigError, load_recipe, read_config
from epispectra.bundle_build.pack import pack_bundle
from epispectra.bundle_build.sources import Source, load_sources
from epispectra.cli import app
from tests.bundle.test_fetch import API, RECORD, client_for, ranged, serve, tree
from tests.bundle.test_gencode import tiny_lines, write_gtf

REPO = Path(__file__).parents[2]
URL = "https://example.org/"
N_CCRE = 40
HEADER = [
    "component",
    "source",
    "accession_or_url",
    "assembly",
    "file_format",
    "bytes",
    "license",
    "redistribution",
    "citation",
]
RULES = {
    "groups": [
        {
            "group": "b_cell",
            "family": "blood",
            "curated": True,
            "description": "B cells",
            "terms": ["CL:1"],
        }
    ]
}
SAMPLES = ("BS_A", "BS_B", "BS_C", "BS_D")  # A, B: both; C: signals only; D: links only


def _bed() -> str:
    rows = [
        (f"chr{1 + i % 2}", 1000 + 500 * i, 1200 + 500 * i, f"RD{i}", f"CC{i}", "pELS")
        for i in range(N_CCRE)
    ]
    rows.append(("chrX", 10, 20, "RDX", "CCX", "PLS"))
    return "".join("\t".join(map(str, row)) + "\n" for row in rows)


def _values(seed: int, columns: int) -> list[list[str]]:
    rows = [[f"{(i * 7 + j * 11 + seed) % 23 / 2}" for j in range(columns)] for i in range(N_CCRE)]
    rows[3][0] = "NA"
    return rows


def _matrix(seed: int, labels: list[str], key: str) -> str:
    lines = ["\t".join(["key", *labels])]
    lines += ["\t".join([f"{key}{i}", *row]) for i, row in enumerate(_values(seed, len(labels)))]
    lines.append("\t".join(["absent", *["1"] * len(labels)]))
    return "\n".join(lines) + "\n"


def _links(rows: list[tuple[str, int, str, float]]) -> str:
    lines = ["#chr\tstart\tend\tTargetGeneEnsemblID\tScore"]
    lines += [f"{c}\t{s}\t{s + 200}\t{gene}\t{score}" for c, s, gene, score in rows]
    return "\n".join(lines) + "\n"


def _jaspar() -> str:
    text = ""
    for number, (name, motif) in enumerate([("Arnt", "CACGTG"), ("MYC", "ACGTACGTAC")]):
        text += f">MA000{number}.1\t{name}\n"
        for base in "ACGT":
            text += f"{base}  [ {' '.join('20' if c == base else '0' for c in motif)} ]\n"
    return text


class World:
    """Sources, their list, the configuration and its side tables, all in ``root``."""

    def __init__(self, root: Path, restricted: tuple[str, ...] = ()) -> None:
        self.root = root
        root.mkdir(parents=True)
        write_gtf(root / "genes.gtf", tiny_lines())
        labels = ["L_A", "L_B", "L_C", "L_other"]
        # File name -> component and content.
        self.files: dict[str, tuple[str, bytes]] = {
            "ccre.bed": ("ccre", _bed().encode()),
            "dnase.txt.gz": ("signals", _gz(_matrix(1, labels, "CC"))),
            "h3k27ac.txt.gz": ("signals", _gz(_matrix(2, labels[:2], "RD"))),
            "h3k4me3.txt.gz": ("signals", _gz(_bare(3, 2))),
            "h3k4me3.keys.txt": ("signals", _text([f"CC{i}" for i in range(N_CCRE)])),
            "h3k4me3.labels.txt": ("signals", _text(["L_A", "L_C"])),
            "ctcf.txt.gz": ("signals", _gz(_matrix(4, labels[:1], "CC"))),
            "links_a.bed.gz": (
                "e2g",
                _gz(_links([("chr1", 1000, "ENSG_A", 0.9), ("chr1", 2000, "ENSG_A", 0.1)])),
            ),
            "links_b.bed.gz": (
                "e2g",
                _gz(_links([("chr2", 1500, "ENSG_A", 0.7), ("chr1", 900, "ENSG_none", 0.9)])),
            ),
            "links_d.bed.gz": ("e2g", _gz(_links([("chr1", 1000, "ENSG_A", 0.8)]))),
            "genes.gtf": ("genes", (root / "genes.gtf").read_bytes()),
            "motifs.txt": ("motifs", _jaspar().encode()),
        }
        self.restricted = restricted
        self.licence = "test licence"
        self.stated: dict[str, str] = {}  # file name -> sha256 in the source list
        self.sources = root / "SOURCES.tsv"
        self.config = root / "build.yaml"
        self.data: dict[str, Any] = {
            "version": "2.0.0-test",
            "motifs": {"release": "2026"},
            "biosamples": {"metadata": "biosamples.tsv", "rules": "rules.yaml"},
            "signals": {
                "matrices": {
                    "access": _matrix_config("dnase.txt.gz", "access.tsv"),
                    "h3k27ac": _matrix_config("h3k27ac.txt.gz", "h3k27ac.tsv", key_kind="rdhs"),
                    "h3k4me3": {
                        "source": f"{URL}h3k4me3.txt.gz",
                        "keys_file": f"{URL}h3k4me3.keys.txt",
                        "labels_file": f"{URL}h3k4me3.labels.txt",
                        "layout": {"key_kind": "ccre"},
                        "columns": "h3k4me3.tsv",
                    },
                    "ctcf": _matrix_config("ctcf.txt.gz", "ctcf.tsv"),
                }
            },
            "e2g": {"threshold": 0.5, "files": "e2g_files.tsv"},
        }
        self.tables: dict[str, list[list[str]]] = {
            "biosamples.tsv": [
                ["biosample_id", "name", "ontology_id", "organ"],
                ["BS_A", "B cell", "CL:1", "blood"],
                ["BS_B", "liver", "UBERON:1", "liver"],
                ["BS_C", "liver 2", "UBERON:1", "liver"],
                ["BS_D", "unknown", "EFO:1", ""],
            ],
            "access.tsv": _columns(("L_A", "BS_A"), ("L_B", "BS_B"), ("L_C", "BS_C")),
            "h3k27ac.tsv": _columns(("L_A", "BS_A"), ("L_B", "BS_B")),
            "h3k4me3.tsv": _columns(("L_A", "BS_A"), ("L_C", "BS_C")),
            "ctcf.tsv": _columns(("L_A", "BS_A")),
            "e2g_files.tsv": [
                ["accession_or_url", "biosample_id"],
                [f"{URL}links_a.bed.gz", "BS_A"],
                [f"{URL}links_b.bed.gz", "BS_B"],
                [f"{URL}links_d.bed.gz", "BS_D"],
            ],
        }
        self.write()

    def write(self) -> None:
        """Write the source list, the configuration and the tables as they are now."""
        rows = [
            [
                component,
                name,
                f"{URL}{name}",
                "GRCh38",
                "txt",
                str(len(data)),
                self.licence if component == "ccre" else "test licence",
                "unknown" if component in self.restricted else "yes",
                "citation",
            ]
            for name, (component, data) in self.files.items()
        ]
        header = HEADER
        if self.stated:
            header = [*HEADER, "sha256"]
            rows = [[*row, self.stated.get(row[1], "")] for row in rows]
        tables = {**self.tables, "SOURCES.tsv": [header, *rows]}
        for name, content in tables.items():
            with (self.root / name).open("w", encoding="utf-8", newline="") as handle:
                csv.writer(handle, delimiter="\t", lineterminator="\n").writerows(content)
        self.config.write_text(yaml.safe_dump(self.data), encoding="utf-8")
        (self.root / "rules.yaml").write_text(yaml.safe_dump(RULES), encoding="utf-8")

    def answer(self, request: httpx.Request) -> httpx.Response:
        return ranged(self.files[request.url.path.removeprefix("/")][1], request)

    def client(self, seen: list[httpx.Request] | None = None) -> httpx.Client:
        return client_for(self.answer, [] if seen is None else seen)

    def build(self, work: Path, **options: Any) -> list[str]:
        return build_bundle(self.sources, work, client=self.client(), **options)


def _gz(text: str) -> bytes:
    return gzip.compress(text.encode(), mtime=0)


def _text(lines: list[str]) -> bytes:
    return ("\n".join(lines) + "\n").encode()


def _bare(seed: int, columns: int) -> str:
    return "".join("\t".join(row) + "\n" for row in _values(seed, columns))


def _columns(*rows: tuple[str, str]) -> list[list[str]]:
    return [["label", "biosample_id"], *map(list, rows)]


def _matrix_config(name: str, columns: str, key_kind: str = "ccre") -> dict[str, Any]:
    layout = {"key_kind": key_kind, "key_column": 0}
    return {"source": f"{URL}{name}", "layout": layout, "columns": columns}


@pytest.fixture
def world(tmp_path: Path) -> World:
    return World(tmp_path / "input 입력")


def in_stage(work: Path) -> set[str]:
    return set(tree(work / "stage"))


# --- the configuration ----------------------------------------------------------------


def _set(path: str, value: object) -> Callable[[World], None]:
    def change(world: World) -> None:
        *parents, last = path.split(".")
        section = world.data
        for name in parents:
            section = section[name]
        section[last] = value

    return change


def _table(name: str, row: int, column: int, value: str) -> Callable[[World], None]:
    def change(world: World) -> None:
        world.tables[name][row][column] = value

    return change


def _drop(name: str, row: int) -> Callable[[World], None]:
    def change(world: World) -> None:
        del world.tables[name][row]

    return change


def _append(name: str, *row: str) -> Callable[[World], None]:
    def change(world: World) -> None:
        world.tables[name].append(list(row))

    return change


def _stated_mark(world: World) -> None:
    rows = world.tables["biosamples.tsv"]
    rows[0].append("has_ctcf")
    for row in rows[1:]:
        row.append("true")


def _two_ccre_rows(world: World) -> None:
    world.files["more.bed"] = ("ccre", b"x")


def _compartments(world: World) -> None:
    for name in ("a.bigWig", "b.bigWig"):
        world.files[name] = ("compartments", b"x")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set("surprise", 1), "surprise"),
        (_set("signals.matrices.access.layout.key_columm", 1), "key_columm"),
        (_set("signals.matrices.access.layout.key_column", None), "exactly one of key_column"),
        (_set("signals.matrices.h3k4me1", _matrix_config("x", "access.tsv")), "h3k4me1"),
        (_set("signals.matrices.access.source", f"{URL}none.gz"), r"none\.gz is not in the source"),
        (_set("signals.matrices.access.source", f"{URL}ccre.bed"), "component 'ccre'"),
        (_set("signals.matrices.access.source", f"{URL}ctcf.txt.gz"), "named twice"),
        (_set("signals.top_k", 0), "top_k"),
        (_set("optional", ["motifs/"]), "required files cannot be optional"),
        (_set("e2g.threshold", float("nan")), "threshold"),
        (_set("biosamples.rules", "absent.yaml"), r"absent\.yaml"),
        (_table("access.tsv", 1, 1, "BS_X"), r"access\.tsv: line 2: biosample_id 'BS_X'"),
        (_table("e2g_files.tsv", 1, 1, "BS_Y"), r"e2g_files\.tsv: line 2: biosample_id 'BS_Y'"),
        (_table("access.tsv", 2, 1, "BS_A"), "both map to 'BS_A'"),
        (_table("access.tsv", 2, 0, "L_A"), "'L_A' is listed twice"),
        (_table("access.tsv", 0, 0, "column"), "header"),
        (_drop("e2g_files.tsv", 3), r"no line for 1 e2g source rows: .*links_d"),
        (_append("e2g_files.tsv", f"{URL}gone.gz", "BS_A"), r"name no e2g source row: .*gone"),
        (_append("e2g_files.tsv", f"{URL}links_a.bed.gz", "BS_B"), "listed twice"),
        (_append("biosamples.tsv", "BS_A", "again", "CL:1", ""), "'BS_A' is listed twice"),
        (_append("biosamples.tsv", "a/b", "bad", "CL:1", ""), "a/b"),
        (_stated_mark, "BS_B: has_ctcf is 'true'"),
        (_two_ccre_rows, "2 rows of component 'ccre'"),
        (_compartments, r"2 rows of component 'compartments'.*take them out"),
    ],
)
def test_wrong_configuration_is_refused_before_any_download(
    tmp_path: Path, world: World, change: Callable[[World], None], message: str
) -> None:
    change(world)
    world.write()
    seen: list[httpx.Request] = []
    with pytest.raises(ConfigError, match=message):
        build_bundle(world.sources, tmp_path / "w", client=world.client(seen))
    assert seen == [] and not (tmp_path / "w" / "stage").exists()


def test_metadata_that_states_the_right_marks(tmp_path: Path, world: World) -> None:
    rows = world.tables["biosamples.tsv"]
    rows[0].append("has_ctcf")
    for row in rows[1:]:
        row.append(str(row[0] == "BS_A"))
    world.write()
    assert world.build(tmp_path / "w", only=["biosamples"]) == ["biosamples"]


def test_unknown_step_and_missing_files(tmp_path: Path, world: World) -> None:
    with pytest.raises(ConfigError, match=r"'e3g'; the steps are ccre, genes"):
        world.build(tmp_path / "w", only=["e3g"])
    assert not (tmp_path / "w").exists()
    world.config.unlink()
    with pytest.raises(ConfigError, match=r"build\.yaml: cannot read"):
        world.build(tmp_path / "w")


def test_template_of_the_repository_parses() -> None:
    directory = REPO / "design" / "v2" / "bundle"
    config = read_config(directory / "build.yaml")
    named = [config.biosamples.metadata, config.biosamples.rules, config.e2g.files]
    named += [matrix.columns for matrix in config.signals.matrices.values()]
    assert all((directory / path).is_file() for path in named)
    listed = (directory / "SOURCES.draft.tsv").read_text(encoding="utf-8")
    assert all(m.source in listed for m in config.signals.matrices.values())


def test_source_lists_of_the_repository_hold_the_compartments_apart() -> None:
    directory = REPO / "design" / "v2" / "bundle"
    names = ("SOURCES.draft.tsv", "SOURCES.compartments.tsv")
    draft, apart = ((directory / name).read_text(encoding="utf-8").splitlines() for name in names)
    assert draft[0] == apart[0] and len(draft) == 1 + 1469 and len(apart) == 1 + 97
    assert {line.split("\t")[0] for line in apart[1:]} == {"compartments"}
    assert "compartments" not in {line.split("\t")[0] for line in draft}
    assert len(load_sources(directory / names[1])) == 97


# --- the build ------------------------------------------------------------------------


def test_full_build(tmp_path: Path, world: World, capsys: pytest.CaptureFixture[str]) -> None:
    work = tmp_path / "work 작업"
    assert world.build(work) == list(STEPS)
    assert verify_bundle(work / "bundle") == []
    bundle = Bundle(work / "bundle")
    assert bundle.version == "2.0.0-test"
    for table in (
        bundle.ccre(),
        bundle.groups(),
        bundle.biosamples(),
        bundle.group_signal(["all"]),
        bundle.top_biosamples(),
        bundle.genes(),
        bundle.tss(),
        bundle.exons(),
        bundle.splice_sites(),
        bundle.e2g("chr1", 0, 10_000),
        bundle.e2g("chr2", 0, 10_000),
    ):
        assert table.height
    assert bundle.theta_frozen().version == "prespecified"
    assert bundle.ccre().height == N_CCRE
    flags = {row["biosample_id"]: row["has_ctcf"] for row in bundle.biosamples().to_dicts()}
    assert flags == {"BS_A": True, "BS_B": False, "BS_C": False, "BS_D": False}
    assert len(list((work / "bundle" / "ccre_signal").rglob("*.zst"))) == 8
    assert sorted(p.name for p in work.iterdir()) == [
        "build.log",
        "bundle",
        "downloads",
        "scratch",
        "stage",
        "state",
    ]
    assert list((work / "scratch").iterdir()) == []

    log = (work / "build.log").read_text(encoding="utf-8")
    for text in (
        "4 biosamples: 1 with signals only, 1 with links only, 2 with both, 0 with neither",
        "ccre: 1 rows dropped",
        "access: 3 matrix columns matched, 1 unmatched",
        "1 rows dropped (not in the cCRE table)",
        "BS_A access: 1 missing values",
        "below_threshold 1, other_chromosome 0, unknown_gene 1",
        "genes.parquet: ",
        "theta: wrote the pre-specified weights",
    ):
        assert text in log, text
    assert str(tmp_path) not in log
    assert "e2g: 3 rows written" in capsys.readouterr().err


def test_build_is_deterministic(tmp_path: Path, world: World) -> None:
    other = World(tmp_path / "elsewhere")
    world.build(tmp_path / "a")
    other.build(tmp_path / "b")
    a, b = tree(tmp_path / "a" / "bundle"), tree(tmp_path / "b" / "bundle")
    for files in (a, b):
        del files["bundle_manifest.json"]  # holds the time of the build
    assert a == b and {"SHA256SUMS", "build_recipe.json"} <= set(a)


def test_recipe(tmp_path: Path, world: World) -> None:
    world.build(tmp_path / "w")
    text = (tmp_path / "w" / "bundle" / "build_recipe.json").read_text(encoding="utf-8")
    data = json.loads(text)
    assert set(data) == {
        "schema",
        "epispectra_version",
        "built_with",
        "motifs",
        "signals",
        "e2g",
    }
    assert data["built_with"] == {
        "numpy": np.__version__,
        "polars": pl.__version__,
        "zstd": ".".join(map(str, zstandard.ZSTD_VERSION)),
    }
    assert data["schema"] == 1 and data["motifs"] == {"release": "2026"}
    assert data["signals"]["top_k"] == 3
    access = data["signals"]["matrices"]["access"]
    assert access["source"] == f"{URL}dnase.txt.gz"
    assert access["columns"] == {"L_A": "BS_A", "L_B": "BS_B", "L_C": "BS_C"}
    assert access["layout"]["key_kind"] == "ccre" and access["layout"]["key_column"] == 0
    assert data["e2g"]["threshold"] == 0.5
    assert data["e2g"]["files"][f"{URL}links_d.bed.gz"] == "BS_D"
    assert str(tmp_path) not in text and "input" not in text and ".tsv" not in text
    assert text == json.dumps(data, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    assert load_recipe(tmp_path / "w" / "bundle").text() == text


@pytest.mark.parametrize("content", ["{", "[]", '{"schema": 2}', '{"schema": 1}'])
def test_unusable_recipe(tmp_path: Path, content: str) -> None:
    (tmp_path / "build_recipe.json").write_text(content, encoding="utf-8")
    with pytest.raises(BundleError, match=r"^build_recipe\.json: "):
        load_recipe(tmp_path)


def test_only_a_subset_and_missing_prerequisites(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    with pytest.raises(BuildError, match="run the step genes first"):
        world.build(work, only=["e2g"])
    with pytest.raises(BuildError, match="run the step ccre first"):
        world.build(work, only=["assemble"])
    assert world.build(work, only=["motifs", "genes"]) == ["genes", "motifs"]
    assert in_stage(work) == {
        *(f"{name}.parquet" for name in ("genes", "tss", "exons", "splice_sites")),
        *(f"motifs/{name}" for name in ("motifs.parquet", "pwms.npz", "release.json")),
    }
    with pytest.raises(BuildError, match="run the step biosamples first"):
        world.build(work, only=["e2g"])
    assert world.build(work, only=["biosamples", "e2g"]) == ["biosamples", "e2g"]


def test_second_run_skips_and_force_repeats(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    before = tree(work / "bundle")
    seen: list[httpx.Request] = []
    assert build_bundle(world.sources, work, client=world.client(seen)) == []
    assert seen == [] and tree(work / "bundle") == before
    assert world.build(work, only=["genes"], force=True) == ["genes"]
    assert world.build(work) == []  # the same files were made again
    assert world.build(work, force=True) == [step for step in STEPS if step != "theta"]
    (work / "stage" / "tss.parquet").unlink()
    assert world.build(work, only=["genes"]) == ["genes"]


def _other_licence(world: World) -> None:
    world.licence = "another licence"


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (_other_licence, ["ccre", "signals"]),  # the BED also gives the rDHS keys
        (_set("motifs.release", "2027"), ["motifs"]),
        (_set("e2g.threshold", 0.85), ["e2g"]),
        (_set("signals.top_k", 2), ["signals"]),
        (_set("signals.delete_matrices", True), []),
        (_table("e2g_files.tsv", 3, 1, "BS_C"), ["e2g"]),
        (_table("biosamples.tsv", 4, 1, "renamed"), ["biosamples", "signals", "e2g"]),
        (_table("h3k27ac.tsv", 2, 0, "L_B"), []),
    ],
)
def test_a_change_reruns_what_depends_on_it(
    tmp_path: Path, world: World, change: Callable[[World], None], expected: list[str]
) -> None:
    steps = [step for step in STEPS if step != "assemble"]
    work = tmp_path / "w"
    world.build(work, only=steps)
    change(world)
    world.write()
    assert world.build(work, only=steps) == expected


def test_stale_prerequisite_is_refused(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    _set("e2g.threshold", 0.85)(world)
    world.write()
    with pytest.raises(BuildError, match=r"assemble: .* run the step e2g first"):
        world.build(work, only=["assemble"], force=True)


def test_existing_bundle_is_replaced_only_with_force(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    before = tree(work / "bundle")
    with pytest.raises(BuildError, match="--force"):
        world.build(work, version="2.0.0-rc1")
    assert tree(work / "bundle") == before
    only = ["assemble"]
    assert world.build(work, only=only, version="2.0.0-rc1", force=True) == only
    assert Bundle(work / "bundle").version == "2.0.0-rc1"
    (work / "bundle" / "bundle_manifest.json").unlink()
    with pytest.raises(BuildError, match="not removed"):
        world.build(work, only=only, force=True)
    assert (work / "bundle" / "genes.parquet").is_file()


def test_failed_assembly_keeps_the_old_bundle(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    before = tree(work / "bundle")
    (work / "stage" / "notes.txt").write_bytes(b"x")
    with pytest.raises(ValueError, match=r"notes\.txt"):
        world.build(work, only=["assemble"], force=True)
    assert tree(work / "bundle") == before


@pytest.mark.parametrize("step", ["signals", "e2g", "genes"])
def test_interrupted_step_leaves_nothing_in_stage(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch, step: str
) -> None:
    work = tmp_path / "w"
    moved: list[str] = []
    original = Path.replace

    def replace(self: Path, target: Path) -> Path:
        if f"{work.name}/stage/" in Path(target).as_posix() and f"/{step}/out-" in self.as_posix():
            if moved:
                raise KeyboardInterrupt
            moved.append(str(target))
        return original(self, target)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "replace", replace)
        with pytest.raises(KeyboardInterrupt):
            world.build(work)
    assert moved
    own = build_module._STEP_PATHS[step]  # pyright: ignore[reportPrivateUsage]
    assert not fetch_module.files_below(work / "stage", own)
    assert not (work / "state" / f"{step}.json").exists()
    with pytest.raises(BuildError, match=f"run the step {step} first"):
        world.build(work, only=["assemble"])
    world.build(work)
    world.build(tmp_path / "clean")
    a, b = (tree(tmp_path / name / "bundle") for name in ("w", "clean"))
    assert a["SHA256SUMS"] == b["SHA256SUMS"]


def test_signal_files_of_an_interrupted_run_are_used_only_for_the_same_inputs(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "w"
    _set("signals.delete_matrices", True)(world)
    world.write()

    def stop(*_: object) -> pl.DataFrame:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(build_module, "build_group_signal", stop)
        with pytest.raises(KeyboardInterrupt):
            world.build(work)
    # Nothing that the next run needs is gone: the pass, the signals and the matrices.
    scratch = work / "scratch" / "signals"
    assert (scratch / "pass" / "access.values.f32").is_file()
    assert len(list(scratch.glob("out-*/ccre_signal/*/*.zst"))) == 8
    matrix = work / "downloads" / "signals" / "dnase.txt.gz"
    assert matrix.is_file()
    world.tables["access.tsv"][1][1], world.tables["access.tsv"][2][1] = "BS_B", "BS_A"
    world.write()
    world.build(work)
    assert not matrix.exists() and not scratch.exists()
    assert (work / "downloads" / "signals" / "h3k4me3.keys.txt").is_file()
    fresh = tmp_path / "fresh"
    world.build(fresh)
    for name in ("SHA256SUMS", "build_recipe.json"):
        assert (work / "bundle" / name).read_bytes() == (fresh / "bundle" / name).read_bytes()
    seen: list[httpx.Request] = []
    assert build_bundle(world.sources, work, client=world.client(seen)) == [] and seen == []


@pytest.mark.parametrize(
    ("name", "content", "message"),
    [
        ("ccre.bed", b"chrX\t1\t2\tRD\tCC\tPLS\n", r"ccre\.parquet: no row"),
        ("genes.gtf", b'# no gene\nchr1\tx\tother\t1\t2\t.\t+\t.\tgene_id "A";\n', "no row"),
        ("links_a.bed.gz", None, "no link is left"),
    ],
)
def test_empty_output_is_an_error(
    tmp_path: Path, world: World, name: str, content: bytes | None, message: str
) -> None:
    if content is None:
        for other, (component, _) in list(world.files.items()):
            if component == "e2g":
                world.files[other] = ("e2g", _gz(_links([])))
    else:
        world.files[name] = (world.files[name][0], content)
    world.write()
    with pytest.raises(ValueError, match=message):
        world.build(tmp_path / "w")
    owner = world.files[name][0]
    assert not (tmp_path / "w" / "state" / f"{owner}.json").exists()


def test_label_that_the_matrix_lacks(tmp_path: Path, world: World) -> None:
    _table("access.tsv", 1, 0, "L_typo")(world)
    world.write()
    with pytest.raises(BuildError, match="'access' are not in the matrix: 'L_typo'"):
        world.build(tmp_path / "w")


def test_theta_is_not_overwritten(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    path = work / "stage" / "theta_frozen.json"
    data = json.loads(path.read_text(encoding="utf-8")) | {"version": "panel-1"}
    path.write_text(json.dumps(data), encoding="utf-8")
    content = path.read_bytes()
    assert world.build(work, only=["theta", "assemble"], force=True) == ["assemble"]
    assert path.read_bytes() == content
    assert Bundle(work / "bundle").theta_frozen().version == "panel-1"
    log = (work / "build.log").read_text(encoding="utf-8")
    assert "kept the existing theta_frozen.json, which holds other weights ('panel-1')" in log


def test_new_weights_need_only_the_assembly(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work, only=[step for step in STEPS if step not in ("theta", "assemble")])
    world.build(tmp_path / "other", only=["theta"])
    shutil.copy(tmp_path / "other" / "stage" / "theta_frozen.json", work / "stage")
    assert world.build(work, only=["assemble"]) == ["assemble"]


# --- the checksums of the sources -----------------------------------------------------


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _listed(bundle: Path) -> dict[str, Source]:
    return {row.source: row for row in load_sources(bundle / "SOURCES.tsv")}


@pytest.mark.parametrize("delete", [False, True])
def test_assembled_bundle_states_the_checksum_of_every_download(
    tmp_path: Path, world: World, delete: bool
) -> None:
    world.restricted = ("signals", "e2g")
    world.files["hg38.fa.gz"] = ("reference", b"never downloaded")
    world.files["spare.txt.gz"] = ("signals", b"named by no matrix")
    _set("signals.delete_matrices", delete)(world)
    world.write()
    work = tmp_path / "w"
    world.build(work)
    assert (work / "downloads" / "signals" / "dnase.txt.gz").exists() is not delete
    expected = {
        name: None if name in ("hg38.fa.gz", "spare.txt.gz") else _sha(data)
        for name, (_, data) in world.files.items()
    }
    listed = _listed(work / "bundle")
    assert {name: row.sha256 for name, row in listed.items()} == expected
    written = {row.source: row for row in load_sources(world.sources)}
    for name, row in listed.items():  # nothing else is different from the author's list
        assert dataclasses.replace(row, sha256=None) == written[name]
    fetched = load_manifest(work / "bundle").fetch_from_source
    assert {c.component for c in fetched} == {"signals", "e2g"}
    assert all(row.sha256 == expected[row.source] for c in fetched for row in c.sources)
    assert world.build(work) == []  # what was filled in makes no step run again


def test_stated_checksum_is_checked(tmp_path: Path, world: World) -> None:
    world.stated = {"motifs.txt": "0" * 64}
    world.write()
    with pytest.raises(FetchError, match=r"motifs\.txt: sha256 differs"):
        world.build(tmp_path / "w", only=["motifs"])
    assert not (tmp_path / "w" / "state" / "motifs.json").exists()
    world.stated = {"motifs.txt": _sha(world.files["motifs.txt"][1])}
    world.write()
    world.build(tmp_path / "w")
    listed = _listed(tmp_path / "w" / "bundle")
    assert all(row.sha256 == _sha(world.files[name][1]) for name, row in listed.items())


def test_work_directory_without_a_record_of_its_downloads(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    before = (work / "bundle" / "SOURCES.tsv").read_bytes()
    record = work / "state" / "downloads.json"
    record.unlink()
    again = {"only": ["assemble"], "force": True}
    world.build(work, **again)
    assert (work / "bundle" / "SOURCES.tsv").read_bytes() == before
    bundle = tree(work / "bundle")
    record.unlink()
    (work / "downloads" / "signals" / "dnase.txt.gz").unlink()
    with pytest.raises(BuildError, match=r"dnase\.txt\.gz.*run the step signals again"):
        world.build(work, **again)
    assert tree(work / "bundle") == bundle
    world.build(work, only=["signals"], force=True)
    world.build(work, **again)
    assert (work / "bundle" / "SOURCES.tsv").read_bytes() == before


def test_signals_take_the_bed_that_the_ccre_table_was_made_from(
    tmp_path: Path, world: World
) -> None:
    work = tmp_path / "w"
    world.build(work, only=["ccre", "biosamples"])
    bed = work / "downloads" / "ccre" / "ccre.bed"
    good = bed.read_bytes()
    bed.write_bytes(good.replace(b"RD1\t", b"RD2\t"))
    world.build(work, only=["signals"])
    assert bed.read_bytes() == good
    bed.unlink()
    world.files["ccre.bed"] = ("ccre", good.replace(b"RD1\t", b"RD2\t"))  # changed upstream
    with pytest.raises(FetchError, match=r"ccre\.bed: sha256 differs"):
        world.build(work, only=["signals"], force=True)


# --- the library versions -------------------------------------------------------------

OLD = {"numpy": "1", "polars": "1", "zstd": "1"}
NEW = {**OLD, "polars": "2"}


def _install(patch: pytest.MonkeyPatch, versions: dict[str, str]) -> None:
    patch.setattr(build_module, "library_versions", lambda: dict(versions))


def _built_with(work: Path) -> dict[str, str]:
    return load_recipe(work / "bundle").built_with


def test_recipe_names_the_versions_that_wrote_the_files(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "w"
    _install(monkeypatch, OLD)
    world.build(work)
    assert _built_with(work) == OLD
    _install(monkeypatch, NEW)
    assert world.build(work) == []  # an update makes no step run again
    world.build(work, only=["theta", "assemble"], force=True)
    assert _built_with(work) == OLD


def test_steps_of_different_versions_are_not_assembled(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "w"
    _install(monkeypatch, OLD)
    world.build(work, only=["ccre", "genes", "biosamples", "signals", "e2g"])
    _install(monkeypatch, NEW)
    world.build(work, only=["motifs", "theta"])
    with pytest.raises(BuildError) as caught:
        world.build(work, only=["assemble"])
    message = str(caught.value)
    assert "motifs: numpy 1, polars 2, zstd 1" in message
    assert "ccre, genes, biosamples, signals, e2g: numpy 1, polars 1, zstd 1" in message
    assert "--only ccre,genes,biosamples,signals,e2g --force" in message
    assert not (work / "bundle").exists()
    _install(monkeypatch, OLD)  # the other way round one step is enough
    with pytest.raises(BuildError, match="--only motifs --force"):
        world.build(work, only=["assemble"])
    assert world.build(work, only=["motifs"], force=True) == ["motifs"]
    assert world.build(work, only=["assemble"]) == ["assemble"]
    assert _built_with(work) == OLD


def test_state_without_versions_is_a_disagreement(tmp_path: Path, world: World) -> None:
    work = tmp_path / "w"
    world.build(work)
    path = work / "state" / "genes.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("versions", None)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BuildError, match=r"genes: not recorded.*--only genes --force"):
        world.build(work, only=["assemble"], force=True)
    world.build(work, only=["genes"], force=True)
    assert world.build(work, only=["assemble"]) == []


@pytest.mark.parametrize("recorded", [True, False])
def test_partial_output_of_another_version_is_not_resumed(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch, recorded: bool
) -> None:
    work = tmp_path / "w"

    def stop(*_: object) -> pl.DataFrame:
        raise KeyboardInterrupt

    def interrupted() -> dict[Path, int]:
        """The signal files that an interrupted run leaves, with the time of their writing."""
        with monkeypatch.context() as patch:
            patch.setattr(build_module, "build_group_signal", stop)
            with pytest.raises(KeyboardInterrupt):
                world.build(work)
        files = (work / "scratch" / "signals").glob("out-*/ccre_signal/*/*.zst")
        return {path: path.stat().st_mtime_ns for path in files}

    _install(monkeypatch, OLD)
    first = interrupted()
    assert len(first) == 8 and interrupted() == first  # the same version goes on
    if recorded:
        _install(monkeypatch, NEW)
    else:
        (work / "scratch" / "signals" / "versions.json").unlink(missing_ok=True)
    second = interrupted()
    assert second.keys() == first.keys()
    assert all(second[path] != first[path] for path in first)


# --- building from the sources --------------------------------------------------------

CASES = [("e2g",), ("signals",), ("ccre", "signals", "e2g"), ("genes", "motifs")]


class Fetched:
    """An author's build with restricted components, and a user's copy of its record."""

    def __init__(self, tmp_path: Path, *restricted: str, world: World | None = None) -> None:
        self.world = world or World(tmp_path / "author", restricted)
        self.world.build(tmp_path / "w")
        self.stage = tmp_path / "w" / "stage"
        packed = pack_bundle(tmp_path / "w" / "bundle", tmp_path / "record")
        self.record = {path.name: path.read_bytes() for path in packed}
        self.dest = tmp_path / "user 사용자" / "bundle"
        self.work = tmp_path / "user 사용자" / "bundle.work"
        self.refetch()

    def refetch(self) -> None:
        fetch_bundle(RECORD, self.dest, client=serve(self.record).client)

    def declare(self, component: str, path: str) -> None:
        """Let the record name one more component to build, as a later version may."""
        data = json.loads(self.record["bundle_manifest.json"])
        source = {"source": "s", "url": f"{URL}later", "assembly": "GRCh38", "file_format": "x"}
        data["fetch_from_source"].append(
            {"component": component, "paths": [path], "sources": [{**source, "bytes": 5000}]}
        )
        self.record["bundle_manifest.json"] = json.dumps(data).encode()
        shutil.rmtree(self.dest)
        self.refetch()

    def build(self, **options: Any) -> list[str]:
        return build_from_source(self.dest, self.work, client=self.world.client(), **options)

    def check(self, *components: str) -> None:
        """Every local file is the author's, byte for byte, and the bundle is complete."""
        assert verify_bundle(self.dest) == [] and unbuilt_components(self.dest) == []
        local = json.loads((self.dest / "local_files.json").read_text(encoding="utf-8"))
        expected = {
            name
            for c in load_manifest(self.dest).fetch_from_source
            if c.component in components
            for name in fetch_module.files_below(self.stage, c.paths)
        }
        assert set(local) == expected and expected
        for name in local:
            assert (self.dest / name).read_bytes() == (self.stage / name).read_bytes()


@pytest.mark.parametrize("restricted", CASES, ids="+".join)
def test_build_from_source(tmp_path: Path, restricted: tuple[str, ...]) -> None:
    fetched = Fetched(tmp_path, *restricted)
    before = tree(fetched.dest)
    assert sorted(unbuilt_components(fetched.dest)) == sorted(restricted)
    assert verify_bundle(fetched.dest) != []
    assert sorted(fetched.build()) == sorted(restricted)
    fetched.check(*restricted)
    after = tree(fetched.dest)
    assert {name: after[name] for name in before} == before  # no listed file was changed
    fetched.refetch()  # a later fetch accepts the directory
    seen: list[httpx.Request] = []
    again = build_from_source(fetched.dest, tmp_path / "x", client=fetched.world.client(seen))
    assert again == [] and seen == [] and not (tmp_path / "x").exists()
    assert tree(fetched.dest) == after


def test_components_one_after_the_other(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "ccre", "signals", "e2g")
    with pytest.raises(ConfigError, match="not a component to build for this bundle: genes"):
        fetched.build(components=["genes"])
    with pytest.raises(BuildError, match="signals: the component ccre has to be built first"):
        fetched.build(components=["signals"])
    assert fetched.build(components=["ccre"]) == ["ccre"]
    assert unbuilt_components(fetched.dest) == ["e2g", "signals"]
    assert fetched.build(components=["e2g"]) == ["e2g"]
    assert fetched.build() == ["signals"]
    fetched.check("ccre", "signals", "e2g")


LATER = [("compartments", "compartments.parquet"), ("loops", "loops.parquet")]  # optional; not


@pytest.mark.parametrize(("component", "path"), LATER)
def test_component_that_this_version_cannot_build(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, component: str, path: str
) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.declare(component, path)
    with pytest.raises(ConfigError, match=f"cannot build: {component}"):
        fetched.build(components=[component])
    caplog.clear()
    assert fetched.build() == ["e2g"]
    assert caplog.text.count(f"cannot build: {component}") == 1
    assert component in (fetched.work / "build.log").read_text(encoding="utf-8")
    caplog.clear()
    assert fetched.build() == []
    assert caplog.text.count(f"cannot build: {component}") == 1


@pytest.mark.parametrize(("component", "path"), LATER)
def test_fetch_command_names_what_it_cannot_build_apart(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, component: str, path: str
) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.declare(component, path)
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    call = ("fetch", "--record", RECORD, "--dest", fetched.dest)
    size = sum(len(data) for c, data in fetched.world.files.values() if c == "e2g")
    plain = cli(*call)
    assert (
        plain.exit_code == 0 and f"Cannot be built by this version: {component}\n" in plain.stdout
    )
    assert "from their sources: e2g\n" in plain.stdout and f" {size:,} bytes" in plain.stdout
    built = cli(*call, "--build-from-source")
    assert built.exit_code == 0 and "Built from their sources: e2g\n" in built.stdout
    assert ("The bundle is complete" in built.stdout) == (component == "compartments")
    again = cli(*call)  # nothing is left that could be built
    assert again.exit_code == 0 and "--build-from-source" not in again.stdout
    assert f"Cannot be built by this version: {component}\n" in again.stdout


def test_interrupted_download_resumes(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "signals", "e2g")
    data = fetched.world.files["links_b.bed.gz"][1]

    def chunks() -> Iterator[bytes]:
        yield data[:10]
        raise httpx.ReadError("dropped")

    def dropping(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/links_b.bed.gz":
            return httpx.Response(200, content=chunks())
        return fetched.world.answer(request)

    with pytest.raises(FetchError, match="links_b"):
        build_from_source(fetched.dest, fetched.work, client=client_for(dropping, []))
    assert verify_bundle(fetched.dest, complete=False) == []
    assert not (fetched.dest / "local_files.json").exists()
    seen: list[httpx.Request] = []
    built = build_from_source(fetched.dest, fetched.work, client=fetched.world.client(seen))
    assert built == ["signals", "e2g"]
    asked = {r.url.path: r.headers.get("range") for r in seen}
    assert asked == {"/links_b.bed.gz": "bytes=10-", "/links_d.bed.gz": None}
    fetched.check("signals", "e2g")


def test_other_content_of_the_same_size_is_refused(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    before = tree(fetched.dest)
    links = [("chr1", 1000, "ENSG_A", 0.9), ("chr1", 2000, "ENSG_A", 0.2)]  # 0.1 at the author
    other = _gz(_links(links))
    good = fetched.world.files["links_a.bed.gz"][1]
    assert len(other) == len(good) and other != good
    fetched.world.files["links_a.bed.gz"] = ("e2g", other)
    with pytest.raises(FetchError, match=r"links_a\.bed\.gz: sha256 differs"):
        fetched.build()
    assert tree(fetched.dest) == before


def test_other_library_versions_are_reported_once(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    fetched = Fetched(tmp_path, "ccre", "e2g")
    caplog.clear()
    fetched.build(components=["ccre"])
    assert "was built with" not in caplog.text
    data = json.loads(fetched.record["build_recipe.json"])
    data["built_with"] |= {"polars": "0.1", "other": "7"}
    recipe = json.dumps(data).encode()
    manifest = json.loads(fetched.record["bundle_manifest.json"])
    manifest["files"]["build_recipe.json"] = {"sha256": _sha(recipe), "bytes": len(recipe)}
    fetched.record["build_recipe.json"] = recipe
    fetched.record["bundle_manifest.json"] = json.dumps(manifest).encode()
    shutil.rmtree(fetched.dest)
    shutil.rmtree(fetched.work)
    fetched.refetch()
    caplog.clear()
    assert fetched.build() == ["ccre", "e2g"]
    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert f"polars 0.1 (here {pl.__version__})" in warnings[0]
    assert "other 7 (here unknown)" in warnings[0] and "zstd" not in warnings[0]


def test_interrupted_move_resumes_without_building_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = Fetched(tmp_path, "ccre", "signals")
    original = build_module._move  # pyright: ignore[reportPrivateUsage]
    moved: list[Path] = []

    def move(source: Path, target: Path) -> None:
        if len(moved) == 4:
            raise KeyboardInterrupt
        moved.append(target)
        original(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(build_module, "_move", move)
        with pytest.raises(KeyboardInterrupt):
            fetched.build()
    # Files are there, but not recorded: they do not count.
    assert all(path.is_file() for path in moved)
    assert not (fetched.dest / "local_files.json").exists()
    assert set(unbuilt_components(fetched.dest)) == {"ccre", "signals"}
    fetched.refetch()
    seen: list[httpx.Request] = []
    build_from_source(fetched.dest, fetched.work, client=fetched.world.client(seen))
    assert seen == []
    fetched.check("ccre", "signals")


def test_moved_file_that_was_damaged_is_made_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fetched = Fetched(tmp_path, "e2g")

    def stop(*_: object) -> None:
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(build_module, "_write_local_files", stop)
        with pytest.raises(KeyboardInterrupt):
            fetched.build()
    path = fetched.dest / "e2g_links" / "chr1.parquet"
    path.write_bytes(bytes(path.stat().st_size))
    fetched.build()
    fetched.check("e2g")


def test_damaged_local_file_is_made_again(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "ccre", "e2g")
    fetched.build()
    (fetched.dest / "e2g_links" / "chr1.parquet").write_bytes(b"broken")
    assert fetched.build() == ["e2g"]
    fetched.check("ccre", "e2g")


def test_work_on_another_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched = Fetched(tmp_path, "ccre", "e2g")
    original = Path.replace

    def replace(self: Path, target: Path) -> Path:
        inside = fetched.dest in Path(target).parents
        if inside and fetched.work in self.parents:
            raise OSError(build_module.errno.EXDEV, "another device")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", replace)
    fetched.build()
    fetched.check("ccre", "e2g")
    assert not [name for name in tree(fetched.dest) if name.endswith(".part")]


def test_files_in_the_way_and_damaged_bundles(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    stray = fetched.dest / "e2g_links" / "chr7.parquet"
    stray.parent.mkdir()
    stray.write_bytes(b"mine")
    with pytest.raises(BundleError, match=r"in the way.*chr7\.parquet"):
        fetched.build()
    assert stray.read_bytes() == b"mine" and len(list(stray.parent.iterdir())) == 1
    stray.unlink()
    genes = (fetched.dest / "genes.parquet").read_bytes()
    (fetched.dest / "genes.parquet").write_bytes(b"x")
    with pytest.raises(BundleError, match=r"genes\.parquet: size differs"):
        fetched.build()
    (fetched.dest / "genes.parquet").write_bytes(genes)
    fetched.build()
    fetched.check("e2g")


def test_nothing_is_written_through_a_link(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    outside = tmp_path / "outside"
    outside.mkdir()
    try:
        (fetched.dest / "e2g_links").symlink_to(outside, target_is_directory=True)
    except OSError:
        pytest.skip("this system does not allow symlinks")
    with pytest.raises(BundleError, match="e2g_links: is a link"):
        fetched.build()
    assert list(outside.iterdir()) == []


def test_work_directory_apart_from_the_bundle(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    for work in (fetched.dest / "work", fetched.dest, fetched.dest.parent):
        with pytest.raises(ConfigError, match="inside each other"):
            build_from_source(fetched.dest, work)


def _steps_only(world: World, work: Path) -> None:
    """An author's work directory as it is before ``assemble``."""
    world.build(work, only=["ccre", "genes", "motifs", "biosamples", "signals"])


@pytest.mark.parametrize("keep", [False, True])
@pytest.mark.parametrize("assembled", [False, True])
def test_work_directory_of_the_author_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, assembled: bool, keep: bool
) -> None:
    fetched = Fetched(tmp_path, "signals", "e2g")
    author = tmp_path / "w"
    if not assembled:
        author = tmp_path / "steps"
        _steps_only(fetched.world, author)
    before, bundle = tree(author), tree(fetched.dest)
    with pytest.raises(ConfigError, match="not the work directory of"):
        build_from_source(fetched.dest, author, client=fetched.world.client())
    with pytest.raises(ConfigError, match="not the work directory of"):
        build_module.remove_work(author, fetched.dest)
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    options = ["--keep-work"] if keep else []
    call = ("fetch", "--dest", fetched.dest, "--build-from-source", "--work", author, *options)
    result = cli(*call)
    assert result.exit_code == 2 and "not the work directory of" in result.stderr
    assert tree(author) == before and tree(fetched.dest) == bundle


@pytest.mark.parametrize("keep", [False, True])
def test_work_directory_of_another_bundle_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keep: bool
) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.build()
    before = tree(fetched.work)
    other = tmp_path / "other" / "bundle"
    fetch_bundle(RECORD, other, client=serve(fetched.record).client)
    with pytest.raises(ConfigError, match="another bundle directory"):
        build_from_source(other, fetched.work, client=fetched.world.client())
    with pytest.raises(ConfigError, match="another bundle directory"):
        build_module.remove_work(fetched.work, other)
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    options = ["--keep-work"] if keep else []
    call = ("fetch", "--dest", other, "--build-from-source", "--work", fetched.work, *options)
    result = cli(*call)
    assert result.exit_code == 2 and "another bundle directory" in result.stderr
    assert tree(fetched.work) == before


def test_unreadable_marker_is_refused(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.build()
    for content in ("", "[]", "{}", '{"bundle": 1}'):
        (fetched.work / "user_build.json").write_text(content, encoding="utf-8")
        with pytest.raises(ConfigError, match=r"user_build\.json"):
            build_module.remove_work(fetched.work, fetched.dest)
    assert (fetched.work / "downloads").is_dir()


def test_author_refuses_the_work_directory_of_a_user(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.build()
    before = tree(fetched.work)
    with pytest.raises(ConfigError, match="bundle fetch --build-from-source"):
        fetched.world.build(fetched.work)
    assert tree(fetched.work) == before


def test_work_directory_whose_marker_was_being_written(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.work.mkdir()
    (fetched.work / "user_build.json.part").write_bytes(b"{")
    assert fetched.build() == ["e2g"]
    build_module.remove_work(fetched.work, fetched.dest)
    assert not fetched.work.exists()


def test_only_a_marked_directory_is_removed(tmp_path: Path) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.work.mkdir()
    build_module.remove_work(fetched.work, fetched.dest)  # empty, but not made by a build
    assert fetched.work.is_dir()
    fetched.build()
    (fetched.work / "thesis.txt").write_bytes(b"mine")
    before = tree(fetched.work)
    with pytest.raises(ConfigError, match=r"thesis\.txt"):
        build_module.remove_work(fetched.work, fetched.dest)
    assert tree(fetched.work) == before


@pytest.mark.parametrize("gone", ["build.log", "downloads", "scratch", "stage", "state"])
def test_interrupted_removal_is_finished_by_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, gone: str
) -> None:
    fetched = Fetched(tmp_path, "e2g")
    fetched.build()
    path = fetched.work / gone
    shutil.rmtree(path) if path.is_dir() else path.unlink()
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    result = cli("fetch", "--dest", fetched.dest, "--build-from-source")
    assert result.exit_code == 0, result.output
    assert not fetched.work.exists()
    fetched.check("e2g")


def test_marker_is_removed_last(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched = Fetched(tmp_path, "e2g")
    original = build_module._remove  # pyright: ignore[reportPrivateUsage]
    for stop in range(5):
        fetched.refetch()
        build_from_source(fetched.dest, fetched.work, client=fetched.world.client())
        calls: list[Path] = []

        def remove(path: Path, calls: list[Path] = calls, stop: int = stop) -> None:
            if len(calls) == stop:
                raise KeyboardInterrupt
            calls.append(path)
            original(path)

        with monkeypatch.context() as patch:
            patch.setattr(build_module, "_remove", remove)
            with pytest.raises(KeyboardInterrupt):
                build_module.remove_work(fetched.work, fetched.dest)
        assert (fetched.work / "user_build.json").is_file()
        build_module.remove_work(fetched.work, fetched.dest)
        assert not fetched.work.exists()
        shutil.rmtree(fetched.dest)


# --- the commands ---------------------------------------------------------------------


def cli(*args: object) -> Result:
    return CliRunner().invoke(app, ["bundle", *map(str, args)])


def _serve_everything(
    monkeypatch: pytest.MonkeyPatch, world: World, record: dict[str, bytes] | None = None
) -> None:
    """Every client that the package opens itself talks to the synthetic sources."""
    zenodo = None if record is None else serve(record).client
    real = httpx.Client

    def answer(request: httpx.Request) -> httpx.Response:
        if zenodo is not None and str(request.url).startswith(API):
            return zenodo.send(request, stream=True)
        return world.answer(request)

    def client() -> httpx.Client:
        return real(transport=httpx.MockTransport(answer))

    monkeypatch.setattr(httpx, "Client", client)


def test_build_command(tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    _serve_everything(monkeypatch, world)
    call = ("build", "--sources", world.sources, "--work", tmp_path / "w 작업")
    result = cli(*call)
    assert result.exit_code == 0, result.output
    assert "Steps that ran: ccre, genes, motifs" in result.stdout
    assert cli("verify", tmp_path / "w 작업" / "bundle").exit_code == 0
    assert "up to date" in cli(*call).stdout

    unknown = cli(*call, "--only", "genes,e3g")
    assert unknown.exit_code == 2 and "'e3g'" in unknown.stderr
    assert cli(*call, "--only", "").exit_code == 2
    assert cli(*call, "--config", tmp_path / "none.yaml").exit_code == 2
    assert cli("build", "--sources", tmp_path / "none", "--work", tmp_path / "v").exit_code == 2
    taken = cli(*call, "--version", "3")
    assert taken.exit_code == 1 and "--force" in taken.stderr
    again = cli(*call, "--version", "2.0.0-rc2", "--only", "assemble", "--force")
    assert again.exit_code == 0 and again.stdout == "Steps that ran: assemble\n"
    missing = cli("build", "--sources", world.sources, "--work", tmp_path / "v", "--only", "e2g")
    assert missing.exit_code == 1 and "run the step genes first" in missing.stderr
    for failed in (unknown, taken, missing):
        assert "Traceback" not in failed.output and isinstance(failed.exception, SystemExit)


def test_failed_download_of_the_build_command(
    tmp_path: Path, world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    _serve_everything(monkeypatch, world)
    world.files["ccre.bed"] = ("ccre", world.files["ccre.bed"][1] + b"more")
    result = cli("build", "--sources", world.sources, "--work", tmp_path / "w")
    assert result.exit_code == 1 and "ccre.bed: has " in result.stderr
    assert "Traceback" not in result.output


def test_fetch_command_builds_from_source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched = Fetched(tmp_path, "ccre", "signals", "e2g")
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    monkeypatch.chdir(tmp_path)
    dest = tmp_path / "새 bundle"
    call = ("fetch", "--record", RECORD, "--dest", dest)
    plain = cli(*call)
    size = sum(len(d) for c, d in fetched.world.files.values() if c in ("ccre", "signals", "e2g"))
    assert plain.exit_code == 0 and f"{size:,} bytes" in plain.stdout
    assert "--build-from-source" in plain.stdout

    result = cli(*call, "--build-from-source")
    assert result.exit_code == 0, result.output
    assert verify_bundle(dest) == [] and not (tmp_path / "새 bundle.work").exists()
    assert "Built from their sources: ccre, signals, e2g" in result.stdout

    # On a directory that is fetched already, without a record.
    kept = tmp_path / "kept"
    result = cli(
        "fetch", "--dest", fetched.dest, "--build-from-source", "--work", kept, "--keep-work"
    )
    assert result.exit_code == 0 and (kept / "build.log").is_file()
    fetched.check("ccre", "signals", "e2g")


@pytest.mark.parametrize("keyed", [True, False])
@pytest.mark.parametrize("restricted", [("signals",), ("ccre", "signals")], ids="+".join)
def test_fetch_command_counts_the_bed_that_the_signals_need(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, restricted: tuple[str, ...], keyed: bool
) -> None:
    world = World(tmp_path / "author", restricted)
    if not keyed:  # no matrix is keyed by rDHS, so the BED is not needed for them
        del world.data["signals"]["matrices"]["h3k27ac"], world.files["h3k27ac.txt.gz"]
        world.write()
    fetched = Fetched(tmp_path, world=world)
    if "ccre" in restricted:
        fetched.build(components=["ccre"])
    seen: list[httpx.Request] = []
    client = fetched.world.client(seen)
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    printed = cli("fetch", "--record", RECORD, "--dest", fetched.dest).stdout
    assert build_from_source(fetched.dest, tmp_path / "new", client=client) == ["signals"]
    asked = {request.url.path.removeprefix("/") for request in seen}
    assert ("ccre.bed" in asked) == keyed
    assert f" {sum(len(fetched.world.files[name][1]) for name in asked):,} bytes" in printed


def test_fetch_command_failures(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fetched = Fetched(tmp_path, "e2g")
    _serve_everything(monkeypatch, fetched.world, fetched.record)
    call = ("fetch", "--dest", fetched.dest, "--build-from-source")
    assert cli("fetch", "--dest", tmp_path / "no", "--build-from-source").exit_code == 2
    assert cli("fetch", "--record", RECORD, "--work", tmp_path / "x").exit_code == 2
    assert cli(*call, "--work", fetched.dest / "x").exit_code == 2
    mine = tmp_path / "mine"
    (mine / "downloads").mkdir(parents=True)
    (mine / "downloads" / "thesis.txt").write_bytes(b"x")
    refused = cli(*call, "--work", mine)
    assert refused.exit_code == 2 and "another directory with --work" in refused.stderr
    assert (mine / "downloads" / "thesis.txt").is_file()

    good = fetched.world.files["links_a.bed.gz"]
    fetched.world.files["links_a.bed.gz"] = ("e2g", b"x" * len(good[1]))
    failed = cli(*call)
    assert failed.exit_code == 1 and "links_a.bed.gz: sha256 differs" in failed.stderr
    assert "Traceback" not in failed.output and fetched.work.is_dir()  # kept for the next try
    assert unbuilt_components(fetched.dest) == ["e2g"]
