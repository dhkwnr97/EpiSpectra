# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the annotation bundle reader, its verification and the synthetic mini bundle."""

import functools
import json
import shutil
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest

from epispectra.bundle import manifest as manifest_module
from epispectra.bundle.manifest import BundleError, verify_bundle
from epispectra.bundle.reader import Bundle
from epispectra.core.theta import PRESPECIFIED
from tests.fixtures import mini_bundle
from tests.fixtures.mini_bundle import make_mini_bundle

_MARKS = ("q_access", "q_h3k27ac", "q_h3k4me1", "q_h3k4me3", "q_h3k27me3", "q_ctcf")


def test_major_mismatch_is_refused_before_any_read(tmp_path, genome):  # Review Focus 5
    mb = make_mini_bundle(tmp_path, genome, major=3)
    with pytest.raises(BundleError, match=r"bundle major 3.*supports 2"):
        Bundle(mb.root)


def test_unknown_group_lists_valid_names(mini):  # Review Focus 5
    with pytest.raises(BundleError, match=r"b_cel.*b_cell.*hepatocyte.*t_cell"):
        Bundle(mini.root).resolve_groups(["b_cel"])
    assert Bundle(mini.root).resolve_groups(["t_cell", "b_cell"]) == ["b_cell", "t_cell"]
    assert Bundle(mini.root).resolve_groups("all") == ["all"]


def test_verify_detects_corruption_and_missing(mini):
    assert verify_bundle(mini.root) == []
    (mini.root / "genes.parquet").write_bytes(b"broken")
    (mini.root / "tss.parquet").unlink()
    assert sorted(p.split(":")[0] for p in verify_bundle(mini.root)) == [
        "genes.parquet",
        "tss.parquet",
    ]


def test_optional_files_may_be_absent(mini):
    assert Bundle(mini.root).compartments() is None and verify_bundle(mini.root) == []


def test_e2g_window_query(mini):
    chrom, pos = mini.spots["linked_enhancer"]
    links = Bundle(mini.root).e2g(chrom, pos - 1, pos)
    assert links.height >= 1 and {"start", "end", "gene_id", "biosample_idx", "score"} <= set(
        links.columns
    )


def test_theta_frozen_is_validated(mini):
    assert Bundle(mini.root).theta_frozen().values == PRESPECIFIED


# --- manifest -------------------------------------------------------------------------


def _edit_manifest(root: Path, change: Callable[[dict[str, Any]], object]) -> None:
    path = root / "bundle_manifest.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_manifest_fields(mini):
    bundle = Bundle(mini.root)
    assert bundle.version == "2.0.0-mini" and bundle.doi is None


def test_manifest_alone_is_read_on_open(mini):
    for path in mini.root.iterdir():
        if path.name != "bundle_manifest.json":
            shutil.rmtree(path) if path.is_dir() else path.unlink()
    assert Bundle(mini.root).version == "2.0.0-mini"


def test_major_is_checked_before_the_other_keys(tmp_path):
    (tmp_path / "bundle_manifest.json").write_text('{"schema_major": 3}', encoding="utf-8")
    with pytest.raises(BundleError, match=r"bundle major 3.*supports 2"):
        Bundle(tmp_path)


@pytest.mark.parametrize("content", [None, b"{not json", b"[]", b"\xff\xfe"])
def test_missing_or_unparsable_manifest_is_named(tmp_path, content):
    if content is not None:
        (tmp_path / "bundle_manifest.json").write_bytes(content)
    with pytest.raises(BundleError, match=r"bundle_manifest\.json"):
        Bundle(tmp_path)
    assert [p.split(":")[0] for p in verify_bundle(tmp_path)] == ["bundle_manifest.json"]


@pytest.mark.parametrize("key", ["schema_major", "bundle_version", "files", "optional"])
def test_manifest_with_a_missing_key_is_refused(mini, key):
    _edit_manifest(mini.root, lambda data: data.pop(key))
    with pytest.raises(BundleError, match=rf"bundle_manifest\.json.*{key}"):
        Bundle(mini.root)


_BAD_NAMES = [
    "",
    "..",
    "../outside.txt",
    "a/../../outside.txt",
    "./genes.parquet",
    "a/./b",
    "a//b",
    ".. /outside.txt",
    "/abs/outside.txt",
    "//server/share/x",
    "\\\\server\\share\\x",
    "a\\b",
    "C:/outside.txt",
    "C:outside.txt",
    "genes.parquet:stream",
]


@pytest.mark.parametrize("key", ["files", "optional"])
@pytest.mark.parametrize("name", _BAD_NAMES)
def test_manifest_name_that_can_leave_the_bundle_is_refused(mini, key, name):
    def add(data: dict[str, Any]) -> None:
        if key == "files":
            data["files"][name] = {"sha256": "0" * 64, "bytes": 3}
        else:
            data["optional"].append(name)

    _edit_manifest(mini.root, add)
    with pytest.raises(BundleError) as excinfo:
        Bundle(mini.root)
    message = str(excinfo.value)
    assert message.startswith(f"bundle_manifest.json: {key}:") and repr(name) in message
    assert verify_bundle(mini.root) == [message]


def test_file_outside_the_bundle_is_not_opened(mini, monkeypatch):
    outside = mini.root.parent / "outside.txt"
    outside.write_bytes(b"abc")
    opened: list[Path] = []
    monkeypatch.setattr(manifest_module, "sha256_file", opened.append)
    entry = {"sha256": "0" * 64, "bytes": 3}
    for name in ("../outside.txt", outside.as_posix()):
        files = {name: entry}
        _edit_manifest(mini.root, functools.partial(dict.update, files=files))
        assert [p.split(":")[0] for p in verify_bundle(mini.root)] == ["bundle_manifest.json"]
    assert opened == []


# --- verify ---------------------------------------------------------------------------


def test_manifest_lists_every_file_with_forward_slashes(mini):
    data = json.loads((mini.root / "bundle_manifest.json").read_text(encoding="utf-8"))
    on_disk = {p.relative_to(mini.root).as_posix() for p in mini.root.rglob("*") if p.is_file()}
    assert set(data["files"]) == on_disk - {"bundle_manifest.json"}
    assert {"e2g_links/chr1.parquet", "motifs/pwms.npz"} <= set(data["files"])


def test_verify_checksums_can_be_skipped(mini):
    path = mini.root / "genes.parquet"
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 0xFF
    path.write_bytes(bytes(content))
    assert verify_bundle(mini.root, checksums=False) == []
    assert verify_bundle(mini.root) == ["genes.parquet: sha256 differs"]
    path.write_bytes(bytes(content) + b"x")
    (mini.root / "tss.parquet").unlink()
    problems = verify_bundle(mini.root, checksums=False)
    assert [p.split(":")[0] for p in problems] == ["genes.parquet", "tss.parquet"]
    assert "size differs" in problems[0] and "missing" in problems[1]


def test_verify_reports_an_unreadable_file(mini, monkeypatch):
    real = manifest_module.sha256_file

    def refuse(path: Path) -> str:
        if path.name == "genes.parquet":
            raise PermissionError(13, "denied", str(path))
        return real(path)

    monkeypatch.setattr(manifest_module, "sha256_file", refuse)
    assert verify_bundle(mini.root) == ["genes.parquet: unreadable (PermissionError)"]


def test_optional_file_that_is_present_is_checked(mini):
    path = mini.root / "compartments.parquet"
    path.write_bytes(b"abc")
    entry = {"sha256": "0" * 64, "bytes": 3}
    _edit_manifest(mini.root, lambda data: data["files"].update({path.name: entry}))
    assert verify_bundle(mini.root) == ["compartments.parquet: sha256 differs"]
    path.unlink()
    assert verify_bundle(mini.root) == []


def test_optional_directory_entry_covers_its_files(mini):
    entry = {"sha256": "0" * 64, "bytes": 3}
    _edit_manifest(mini.root, lambda data: data["files"].update({"ccre_signal/a.parquet": entry}))
    assert verify_bundle(mini.root) == []


# --- tables ---------------------------------------------------------------------------

_TABLES: dict[str, dict[str, Any]] = {
    "ccre": {
        "ccre_idx": pl.UInt32,
        "ccre_id": pl.String,
        "chrom": pl.String,
        "start": pl.Int64,
        "end": pl.Int64,
        "ccre_class": pl.String,
    },
    "groups": {
        "group": pl.String,
        "family": pl.String,
        "curated": pl.Boolean,
        "description": pl.String,
        **{
            f"n_{name}": pl.UInt32
            for name in (
                "biosamples",
                "access",
                "h3k27ac",
                "h3k4me1",
                "h3k4me3",
                "h3k27me3",
                "ctcf",
            )
        },
    },
    "biosamples": {
        "biosample_idx": pl.UInt16,
        "biosample_id": pl.String,
        "name": pl.String,
        "ontology_id": pl.String,
        "group": pl.String,
        **{
            f"has_{name}": pl.Boolean
            for name in ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")
        },
    },
    "top_biosamples": {
        "ccre_idx": pl.UInt32,
        "rank": pl.UInt8,
        "biosample_idx": pl.UInt16,
        "q_access": pl.UInt8,
        "q_h3k27ac": pl.UInt8,
    },
    "genes": {
        "gene_id": pl.String,
        "gene_symbol": pl.String,
        "chrom": pl.String,
        "start": pl.Int64,
        "end": pl.Int64,
        "strand": pl.String,
        "gene_type": pl.String,
    },
    "tss": {"gene_id": pl.String, "chrom": pl.String, "pos": pl.Int64, "strand": pl.String},
    "exons": {
        "gene_id": pl.String,
        "chrom": pl.String,
        "start": pl.Int64,
        "end": pl.Int64,
        "is_cds": pl.Boolean,
    },
    "splice_sites": {"gene_id": pl.String, "chrom": pl.String, "start": pl.Int64, "end": pl.Int64},
}
_SIGNAL = {"ccre_idx": pl.UInt32, "group": pl.String, **dict.fromkeys(_MARKS, pl.UInt8)}
_E2G = {
    "start": pl.Int64,
    "end": pl.Int64,
    "gene_id": pl.String,
    "biosample_idx": pl.UInt16,
    "score": pl.Float32,
}


@pytest.mark.parametrize("name", list(_TABLES))
def test_table_columns_and_types(mini, name):
    table: pl.DataFrame = getattr(Bundle(mini.root), name)()
    assert list(table.schema.items()) == list(_TABLES[name].items()) and table.height > 0


def test_columns_are_reordered_and_cast(mini):
    path = mini.root / "tss.parquet"
    table = pl.read_parquet(path.read_bytes())  # bytes: the same file is written below
    table.select("strand", "pos", "chrom", "gene_id").with_columns(
        pl.col("pos").cast(pl.Int32), extra=pl.lit(1)
    ).write_parquet(path)
    assert list(Bundle(mini.root).tss().schema.items()) == list(_TABLES["tss"].items())


@pytest.mark.parametrize("content", [None, b"broken"])
def test_unreadable_table_is_named(mini, content):
    path = mini.root / "genes.parquet"
    path.unlink() if content is None else path.write_bytes(content)
    with pytest.raises(BundleError, match=r"genes\.parquet"):
        Bundle(mini.root).genes()


def test_table_without_a_column_is_named(mini):
    path = mini.root / "genes.parquet"
    pl.read_parquet(path.read_bytes()).drop("strand").write_parquet(path)
    with pytest.raises(BundleError, match=r"genes\.parquet"):
        Bundle(mini.root).genes()


def test_root_with_glob_characters(tmp_path, genome):
    mb = make_mini_bundle(tmp_path / "out [1] 한글", genome)
    assert Bundle(mb.root).genes().height > 0 and verify_bundle(mb.root) == []


def test_group_signal_returns_only_named_groups(mini):
    bundle = Bundle(mini.root)
    n_ccre = bundle.ccre().height
    signal = bundle.group_signal(["t_cell", "b_cell"])
    assert list(signal.schema.items()) == list(_SIGNAL.items())
    assert signal.height == 2 * n_ccre and set(signal["group"]) == {"b_cell", "t_cell"}
    assert set(bundle.group_signal(["all"])["group"]) == {"all"}
    with pytest.raises(BundleError, match="b_cell"):
        bundle.group_signal(["bcell"])


def test_resolve_groups_other_inputs(mini):
    bundle = Bundle(mini.root)
    assert bundle.resolve_groups(["b_cell", "all", "b_cell"]) == ["all", "b_cell"]
    with pytest.raises(BundleError, match=r"auto.*context-matching step"):
        bundle.resolve_groups("auto")
    with pytest.raises(BundleError, match="no group"):
        bundle.resolve_groups([])
    with pytest.raises(BundleError, match="b_cell"):
        bundle.resolve_groups("b_cell")  # a bare name is not a list of names


def test_e2g_overlap_is_half_open(mini):
    bundle = Bundle(mini.root)
    chrom, pos = mini.spots["linked_enhancer"]
    links = bundle.e2g(chrom, pos - 1, pos)
    assert list(links.schema.items()) == list(_E2G.items())
    start, end = links["start"][0], links["end"][0]
    assert bundle.e2g(chrom, start - 10, start).height == 0
    assert bundle.e2g(chrom, end, end + 10).height == 0
    assert bundle.e2g(chrom, end - 1, end).height == links.height


def test_e2g_chromosome_without_links_is_empty_and_typed(mini):
    links = Bundle(mini.root).e2g("chrX", 0, 1_000_000)
    assert links.height == 0 and list(links.schema.items()) == list(_E2G.items())


@pytest.mark.parametrize("chrom", ["../x", "..\\x", "sub/x", "C:x", "ABSOLUTE"])
def test_e2g_chrom_cannot_leave_the_link_directory(mini, chrom):
    # Link tables where a joined name would find them.
    source = mini.root / "e2g_links" / "chr1.parquet"
    (mini.root / "e2g_links" / "sub").mkdir()
    for target in (mini.root / "x.parquet", mini.root / "e2g_links" / "sub" / "x.parquet"):
        shutil.copy(source, target)
    if chrom == "ABSOLUTE":
        chrom = (mini.root / "x").as_posix()
    assert Bundle(mini.root).e2g(chrom, 0, 4_000_000).height == 0


def test_e2g_file_listed_but_absent_is_an_error(mini):
    (mini.root / "e2g_links" / "chr1.parquet").unlink()
    with pytest.raises(BundleError, match=r"e2g_links/chr1\.parquet"):
        Bundle(mini.root).e2g("chr1", 0, 1_000_000)


def test_compartments_when_present(mini):
    pl.DataFrame(
        {"compartment": ["A"], "chrom": ["chr1"], "start": [0], "end": [10], "group": ["b_cell"]}
    ).write_parquet(mini.root / "compartments.parquet")
    table = Bundle(mini.root).compartments()
    assert table is not None
    assert table.columns == ["chrom", "start", "end", "group", "compartment"]


# --- JSON files -------------------------------------------------------------------------


def _theta_text(mini, **patch: object) -> str:
    data = json.loads((mini.root / "theta_frozen.json").read_text(encoding="utf-8"))
    return json.dumps(data | patch)


@pytest.mark.parametrize(
    ("patch", "cause"),
    [
        ("{not json", json.JSONDecodeError),
        ({"schema": 99}, ValueError),
        ({"theta": None}, TypeError),
        ({"intervals": [1]}, AttributeError),
        ("{}", ValueError),
        ('{"schema": 1}', KeyError),
        ("[]", AttributeError),
        (None, FileNotFoundError),
    ],
)
def test_malformed_theta_frozen_is_named(mini, patch, cause):
    path = mini.root / "theta_frozen.json"
    if patch is None:
        path.unlink()
    else:
        text = patch if isinstance(patch, str) else _theta_text(mini, **patch)
        path.write_text(text, encoding="utf-8")
    with pytest.raises(BundleError, match=r"theta_frozen\.json") as excinfo:
        Bundle(mini.root).theta_frozen()
    assert isinstance(excinfo.value.__cause__, cause)


def test_read_json(mini):
    bundle = Bundle(mini.root)
    transform = bundle.read_json("ag_transform.json")
    assert set(transform) == {"schema", "version", "source", "input_scale", "cut"}
    assert transform["input_scale"] == "quantile"
    (mini.root / "ag_transform.json").write_text("[1]", encoding="utf-8")
    for name in ("ag_transform.json", "absent.json"):
        with pytest.raises(BundleError, match=name.replace(".", r"\.")):
            bundle.read_json(name)


# --- the mini bundle ------------------------------------------------------------------


def _contents(root: Path) -> dict[str, bytes]:
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_mini_bundle_is_deterministic(tmp_path, genome, mini):
    again = make_mini_bundle(tmp_path / "again", genome)
    assert again.spots == mini.spots and _contents(again.root) == _contents(mini.root)
    other = make_mini_bundle(tmp_path / "other", genome, seed=1)
    assert _contents(other.root) != _contents(mini.root)
    with zipfile.ZipFile(mini.root / "motifs" / "pwms.npz") as archive:
        assert {info.date_time for info in archive.infolist()} == {(1980, 1, 1, 0, 0, 0)}


def test_mini_bundle_spots(mini):
    assert set(mini.spots) == {
        "active_enhancer",
        "inactive_enhancer",
        "active_promoter",
        "linked_enhancer",
        "linked_elsewhere",
        "cds",
        "splice_site",
        "no_ccre",
    }
    assert {chrom for chrom, _ in mini.spots.values()} <= {"chr1", "chr2"}
    assert len({pos for _, pos in mini.spots.values()}) == len(mini.spots)


def test_mini_bundle_tables_agree(mini):
    bundle = Bundle(mini.root)
    ccre, groups, biosamples = bundle.ccre(), bundle.groups(), bundle.biosamples()
    assert set(groups["group"]) == {"b_cell", "t_cell", "hepatocyte", "all"}
    assert set(ccre["ccre_class"]) == {"PLS", "pELS", "dELS", "CTCF-only"}
    assert ccre["ccre_idx"].to_list() == list(range(ccre.height))
    assert ccre.equals(ccre.sort("chrom", "start"))
    assert set(ccre["chrom"]) == {"chr1", "chr2", "chr8", "chr22"}

    signal = bundle.group_signal(["all", "b_cell", "hepatocyte", "t_cell"])
    assert signal.equals(signal.sort("group", "ccre_idx"))
    expected = (
        signal.filter(pl.col("group") != "all")
        .group_by("ccre_idx")
        .agg(pl.col(*_MARKS).max())
        .sort("ccre_idx")
    )
    assert signal.filter(group="all").drop("group").equals(expected)

    for row in groups.iter_rows(named=True):
        members = biosamples
        if row["group"] != "all":
            members = biosamples.filter(group=row["group"])
        assert row["n_biosamples"] == members.height
        for mark in _MARKS:
            assert row[f"n_{mark[2:]}"] == members[f"has_{mark[2:]}"].sum()

    top = bundle.top_biosamples()
    assert top.height == 3 * ccre.height and set(top["rank"]) == {1, 2, 3}
    strength = top.with_columns(strength=pl.max_horizontal("q_access", "q_h3k27ac"))
    assert strength["strength"].diff().filter(strength["rank"] > 1).max() <= 0  # type: ignore[operator]


def test_mini_bundle_genes(mini):
    bundle = Bundle(mini.root)
    genes, tss, exons = bundle.genes(), bundle.tss(), bundle.exons()
    assert (genes.filter(chrom="chr1")["start"].diff().drop_nulls() == 100_000).all()
    assert exons.filter("is_cds").group_by("gene_id").len()["len"].unique().to_list() == [2]
    joined = tss.join(genes, on="gene_id", suffix="_gene")
    assert joined.height == genes.height and set(genes["strand"]) == {"+", "-"}
    assert (
        joined.select(
            pl.when(pl.col("strand") == "+")
            .then(pl.col("pos") == pl.col("start") + 1)
            .otherwise(pl.col("pos") == pl.col("end"))
        )
        .to_series()
        .all()
    )
    splice = bundle.splice_sites()
    assert splice.height == 2 * genes.height and (splice["end"] - splice["start"] == 2).all()


def test_mini_bundle_links(mini):
    bundle = Bundle(mini.root)
    ccre = bundle.ccre()
    links = pl.concat([bundle.e2g(chrom, 0, 4_000_000) for chrom in ("chr1", "chr2")])
    distal = ccre.filter((pl.col("ccre_class") == "dELS") & pl.col("chrom").is_in(["chr1", "chr2"]))
    assert links.select("start", "end").unique().height / distal.height == pytest.approx(
        0.2, abs=0.01
    )
    assert links["start"].len() > 0 and set(links["gene_id"]) <= set(bundle.genes()["gene_id"])


def test_mini_bundle_motifs(mini):
    motifs = pl.read_parquet(mini.root / "motifs" / "motifs.parquet")
    assert motifs.columns == ["motif_id", "tf_names", "length", "offset", "threshold", "excluded"]
    with np.load(mini.root / "motifs" / "pwms.npz") as archive:
        logodds = archive["logodds"]
    assert motifs.height == 3 and logodds.dtype == np.float32
    assert logodds.shape == (motifs["length"].sum(), 4)
    for row in motifs.iter_rows(named=True):
        matrix = logodds[row["offset"] : row["offset"] + row["length"]]
        assert row["threshold"] == pytest.approx(float(matrix.max(axis=1).sum()) - 2)


@pytest.mark.parametrize(
    "swap", [("hepatocyte", "t_cell"), ("b_cell", "all")], ids=["two_groups", "group_and_all"]
)
def test_mislabelled_signal_table_fails_at_build_time(tmp_path, genome, monkeypatch, swap):
    real = mini_bundle._signal_table  # pyright: ignore[reportPrivateUsage]
    names = {swap[0]: swap[1], swap[1]: swap[0]}

    def mislabelled(q: Any) -> pl.DataFrame:
        return real(q).with_columns(pl.col("group").replace(names))

    monkeypatch.setattr(mini_bundle, "_signal_table", mislabelled)
    with pytest.raises(AssertionError):
        make_mini_bundle(tmp_path, genome)


@pytest.mark.parametrize(
    "entry", ["ccre.parquet", "theta_frozen.json", "e2g_links/", "e2g_links/chr1.parquet", "motifs/"]
)
def test_required_file_that_is_optional_is_refused(mini, entry):
    _edit_manifest(mini.root, lambda data: data["optional"].append(entry))
    (problem,) = verify_bundle(mini.root)
    assert problem.startswith("bundle_manifest.json: ")
    assert "required files cannot be optional" in problem and entry.rstrip("/") in problem
    with pytest.raises(BundleError, match="cannot be optional"):
        Bundle(mini.root)
