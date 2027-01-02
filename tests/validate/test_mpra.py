"""V4: agreement of the PIPs with MPRA results. Every MPRA row here is made up."""
# The test bodies from the task brief are kept and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

import gzip
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from epispectra.config import load_config
from epispectra.validate.metrics import calibration_table
from epispectra.validate.mpra import load_mpra, match_counts, mpra_enrichment, mpra_table
from epispectra.validate.report import InputLoader

# The run fixtures of the integration tests.
from tests.integration.conftest import fake_cfg, genome_path, offline_cfg, with_fake
from tests.validate.helpers import (
    LOG,
    move_bundle,
    noisy_run,
    prepare,
    record,
    table,
    validate,
)
from tests.validate.test_replication import V, fake_run

__all__ = ["fake_cfg", "genome_path", "offline_cfg", "with_fake"]


def frame(**columns: Any) -> pl.DataFrame:
    return pl.DataFrame(columns)


def test_mpra_table_and_enrichment():
    post = frame(variant_id=[f"v{i}" for i in range(8)], locus_id=["L1"] * 4 + ["L2"] * 4,
                 pip=[0.95, 0.6, 0.005, 0.001, 0.7, 0.002, 0.003, 0.2], alpha_uniform=[0.3] * 8)
    mpra = frame(variant_id=[f"v{i}" for i in range(8)], emvar=[True, True, False, False, False, True, False, False], cell_type=["K562"] * 8)
    t = mpra_table(post, mpra, min_n=2).filter(pl.col("method") == "prior")
    assert t.filter(pl.col("bin") == "[0.5, 0.9)").select("n_tested", "n_emvar").row(0) == (2, 1)
    assert not mpra_table(post, mpra, min_n=20)["sufficient"].any()
    e = mpra_enrichment(post, mpra, n_boot=50).filter(pl.col("method") == "prior").row(0, named=True)
    assert e["enrichment"] == pytest.approx((2 / 3) / (1 / 4))          # 2 of the 3 with PIP >= 0.5, 1 of the 4 below 0.01
    assert (e["n_hi"], e["n_lo"]) == (3, 4)


def test_bins_have_the_labels_of_the_calibration_table_and_null_when_empty():
    post = frame(variant_id=["v1"], locus_id=["L"], pip=[1.0], alpha_uniform=[0.0])
    mpra = frame(variant_id=["v1"], emvar=[True], cell_type=["K562"])
    t = mpra_table(post, mpra)
    labels = calibration_table(post["pip"].to_numpy(), mpra["emvar"].to_numpy())["bin"].to_list()
    prior = t.filter(pl.col("method") == "prior")
    assert prior["bin"].to_list() == labels
    assert prior["frac"].to_list() == [None, None, None, None, 1.0]
    assert t.filter(pl.col("method") == "uniform")["n_tested"].to_list() == [1, 0, 0, 0, 0]


@pytest.mark.parametrize("emvar", [[False, True, True], [True, False, False], [False, True, False]])
def test_enrichment_is_null_without_both_groups_or_without_a_confirmed_low_one(emvar):
    # prior: high v1, low v2 v3; uniform: no high one.
    post = frame(variant_id=["v1", "v2", "v3"], locus_id=["a", "b", "c"], pip=[0.9, 0.001, 0.002], alpha_uniform=[0.2, 0.001, 0.001])
    mpra = frame(variant_id=["v1", "v2", "v3"], emvar=emvar, cell_type=["K562"] * 3)
    rows = {r["method"]: r for r in mpra_enrichment(post, mpra, n_boot=100).iter_rows(named=True)}
    assert rows["uniform"]["enrichment"] is None and rows["uniform"]["n_dropped"] == 100
    if any(emvar[1:]):
        assert rows["prior"]["enrichment"] == pytest.approx(float(emvar[0]) / 0.5)
        assert 0 < rows["prior"]["n_dropped"] < 100  # a replicate may lack one of the groups
    else:
        assert rows["prior"]["enrichment"] is None


def test_the_cluster_column_is_used_for_the_bootstrap():
    post = frame(variant_id=["v1", "v2", "v3", "v4"], locus_id=["a", "b", "c", "d"], pip=[0.9, 0.001, 0.9, 0.001], alpha_uniform=[0.1] * 4)
    mpra = frame(variant_id=["v1", "v2", "v3", "v4"], emvar=[True, True, False, True], cell_type=["K562"] * 4)
    one = mpra_enrichment(post.with_columns(cluster=pl.lit("one")), mpra, n_boot=100).row(0, named=True)
    assert one["ci_low"] == one["ci_high"] == one["enrichment"]
    apart = mpra_enrichment(post, mpra, n_boot=100).row(0, named=True)
    assert apart["ci_low"] < apart["ci_high"]


def test_a_variant_is_true_in_any_cell_type_and_matches_with_swapped_alleles():
    post = frame(variant_id=["chr2:10:A:G", "chr2:20:C:T", "chr2:30:G:C"], locus_id=["L"] * 3, pip=[0.95, 0.95, 0.95], alpha_uniform=[0.1] * 3)
    mpra = frame(
        variant_id=["chr2:10:G:A", "chr2:10:G:A", "chr2:20:C:T", "chr2:99:C:T"],
        emvar=[False, True, False, True],
        cell_type=["K562", "HepG2", "K562", "K562"],
    )
    top = mpra_table(post, mpra).filter(pl.col("method") == "prior", pl.col("bin") == "[0.9, 1.0]")
    assert top.select("n_tested", "n_emvar").row(0) == (2, 1)
    assert match_counts(post["variant_id"], mpra) == {"variants": 3, "matched": 2, "matched only after swapping the alleles": 1, "matched nothing": 1}


# --- load_mpra ---

_ROWS = "variant_id\temvar\tcell_type\nchr2:10:A:G\tTrue\tK562\nchr2:20:C:T\t0\tHepG2\nchr8:5:A:G\tyes\tK562\n"


@pytest.mark.parametrize("name", ["m.tsv", "m.tsv.gz", "m.parquet"])
def test_load_mpra_reads_tsv_and_parquet_without_the_holdout(tmp_path, name):
    path = tmp_path / name
    if name == "m.parquet":
        frame(variant_id=["chr2:10:A:G", "chr2:20:C:T", "chr8:5:A:G"], emvar=[True, False, True], cell_type=["K562", "HepG2", "K562"]).write_parquet(path)
    else:
        path.write_bytes(gzip.compress(_ROWS.encode()) if name.endswith("gz") else _ROWS.encode())
    assert load_mpra(path).rows() == [("chr2:10:A:G", True, "K562"), ("chr2:20:C:T", False, "HepG2")]
    assert load_mpra(path, cell_types=["HepG2"]).rows() == [("chr2:20:C:T", False, "HepG2")]


def test_load_mpra_with_other_names_and_the_four_columns(tmp_path):
    path = tmp_path / "m.tsv"
    path.write_bytes(b"CHR\tBP\tA1\tA2\thit\tcell\n2\t10\ta\tG\t1\tK562\nchr8\t5\tA\tG\t1\tK562\n")
    names = {"chrom": "CHR", "pos": "BP", "ref": "A1", "alt": "A2", "emvar": "hit", "cell_type": "cell"}
    assert load_mpra(path, names).rows() == [("chr2:10:A:G", True, "K562")]
    opened = InputLoader()
    opened.open_holdout(tmp_path / "log.tsv", "v4", "ab" * 32, None)
    assert load_mpra(path, names, loader=opened)["variant_id"].to_list() == ["chr2:10:A:G", "chr8:5:A:G"]


@pytest.mark.parametrize(
    ("content", "columns", "cells", "message"),
    [
        ("variant_id\temvar\nchr2:1:A:G\t1\n", None, None, "cell_type"),
        ("emvar\tcell_type\n1\tK\n", None, None, "variant_id"),
        ("variant_id\temvar\tcell_type\nrs123\t1\tK\n", None, None, "column variant_id, data row 1"),
        ("variant_id\temvar\tcell_type\nchr2:1:A:G\t1\tK\n2:1:A:G\t1\tK\n", None, None, "column variant_id, data row 2"),
        ("variant_id\temvar\tcell_type\nchr2:1:A:G\tmaybe\tK\n", None, None, "column emvar, data row 1"),
        ("variant_id\thit\tcell_type\nchr2:1:A:G\t\tK\n", {"emvar": "hit"}, None, "column hit, data row 1"),
        ("variant_id\temvar\tcell_type\nchr2:1:A:G\t1\tK\n", {"emVar": "emvar"}, None, "emVar"),
        ("variant_id\temvar\tcell_type\nchr2:1:A:G\t1\tK\n", None, ["K562"], "K562"),
        ("chrom\tpos\tref\talt\temvar\tcell_type\nchr2\tx\tA\tG\t1\tK\n", None, None, "columns chrom, pos, ref, alt, data row 1"),
        # The number is that of the row in the file, whatever the cell types drop before it.
        ("variant_id\temvar\tcell_type\nchr2:1:A:G\t1\tX\nchr8:1:A:G\t0.73\tK\n", None, ["K"], "column emvar, data row 2"),
    ],
)
def test_load_mpra_errors(tmp_path, content, columns, cells, message):
    path = tmp_path / "m.tsv"
    path.write_bytes(content.encode())
    with pytest.raises(ValueError, match=message) as error:
        load_mpra(path, columns, cells)
    for value in ("rs123", "2:1:A:G", "maybe", "0.73", "chr2:x"):
        assert value not in str(error.value)


# --- the command ---


@pytest.fixture
def run(tmp_path, fake_cfg, with_fake, monkeypatch) -> Path:
    directory = noisy_run(fake_cfg, tmp_path / "a", seed=1)
    monkeypatch.chdir(tmp_path)
    windows = pl.read_parquet(directory / "m1_variants.parquet")["variant_id"].to_list()
    rows = [f"{v}\t{int(i % 3 == 0)}\tK562" for i, v in enumerate(windows[::4])]
    Path("mpra.tsv").write_bytes("\n".join(["id\temvar\tcell_type", *rows, ""]).encode())
    return directory


def _section(run: Path, **changes: object) -> dict[str, object]:
    return {"mpra": "mpra.tsv", "columns": {"variant_id": "id"}, "cell_types": None, "runs": [str(run)], **changes}


def _prepare(run: Path, **changes: object) -> None:
    """The spec, with the frozen files of the bundle of ``run``."""
    bundle = load_config(run / "config.resolved.yaml").reference.bundle
    prepare(Path.cwd(), bundle=bundle, v4=_section(run, **changes))


def test_v4_report_counts_every_variant_of_the_windows(run):
    _prepare(run)
    result = validate("v4")
    assert result.exit_code == 0, result.stderr
    bins = table("v4_bins")
    assert bins.columns == ["method", "bin", "n_tested", "n_emvar", "frac", "sufficient"]
    windows = pl.read_parquet(run / "m1_variants.parquet")
    chr2 = [v for v in windows["variant_id"].to_list()[::4] if v.startswith("chr2:")]
    assert bins.filter(pl.col("method") == "prior")["n_tested"].sum() == len(chr2) > 0
    assert bins.filter(pl.col("method") == "uniform")["n_tested"].sum() == len(chr2)
    assert table("v4_enrichment")["method"].to_list() == ["prior", "uniform"]
    notes = dict(table("v4_notes").iter_rows())
    assert notes["note"] == "The cell types of the MPRA may differ from the cell-type groups of the traits."
    assert "PIP 0" in notes["population"]
    assert int(notes["MPRA variants matched nothing"]) == 0
    assert not Path("out/acceptance.tsv").exists()
    assert not Path("out/v4_bins_holdout.tsv").exists()
    assert notes["run 1: bundle"] == "its frozen files are the pre-registered ones"


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"mpra": "no.tsv"}, "no such MPRA file"),
        ({"columns": {}}, "variant_id"),
        ({"columns": {"variant": "id"}}, "variant"),
        ({"runs": []}, "runs"),
        ({"runs": ["nowhere"]}, "no such run directory"),
    ],
)
def test_v4_refuses(run, changes, message):
    _prepare(run, **changes)
    result = validate("v4")
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not Path("out").exists()


def test_v4_a_bad_value_is_a_usage_error(run):
    Path("mpra.tsv").write_bytes(b"id\temvar\tcell_type\nchr2:1:A:G\tmaybe\tK562\n")
    _prepare(run)
    result = validate("v4")
    assert result.exit_code == 2, result.output
    assert "data row 1" in result.stderr and "maybe" not in result.stderr


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ("rs123\t1\tK562", "column id, data row 1"),
        ("chr2:1:A:G\tmaybe\tK562", "column emvar, data row 1"),
        ("chr8:1:A:G\tmaybe\tK562", "column emvar, data row 1"),  # a held-out row is no later surprise either
    ],
)
def test_v4_a_bad_table_spends_no_use_of_the_holdout(run, row, message):
    _prepare(run)
    record()
    Path("mpra.tsv").write_bytes(f"id\temvar\tcell_type\n{row}\n".encode())
    result = validate("v4", "--holdout")
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert "maybe" not in result.stderr and "rs123" not in result.stderr
    assert not LOG.exists()
    assert not Path("out").exists()


def test_v4_refuses_a_run_whose_bundle_differs_from_the_pre_registered_files(run):
    _prepare(run)
    Path("ag_transform.json").write_bytes(b'{"schema": 2}\n')
    result = validate("v4")
    assert result.exit_code == 2, result.output
    assert "v4: ag_transform.json of the bundle differs" in result.stderr
    assert not Path("out").exists()


def test_v4_says_when_the_bundle_of_a_run_cannot_be_compared(run):
    _prepare(run)
    move_bundle(run)
    result = validate("v4")
    assert result.exit_code == 0, result.stderr
    assert "could not be compared" in dict(table("v4_notes").iter_rows())["run 1: bundle"]


def test_v4_with_the_holdout_reports_the_held_out_loci_apart(tmp_path, monkeypatch):
    held = [V("chr8:100:A:G", "chr8_100", 0.95, 0.95, "chr8"), V("chr22:100:A:G", "chr22_100", 0.001, 0.001, "chr22")]
    directory = fake_run(tmp_path / "a", [V("chr2:100:A:G", "chr2_100", 0.95, 0.95), *held])
    monkeypatch.chdir(tmp_path)
    rows = ["chr2:100:A:G\t1\tK", "chr8:100:A:G\t1\tK", "chr22:100:A:G\t0\tK"]
    Path("mpra.tsv").write_bytes("\n".join(["variant_id\temvar\tcell_type", *rows, ""]).encode())
    prepare(tmp_path, v4={"mpra": "mpra.tsv", "runs": [str(directory)]})
    record()
    assert validate("v4").exit_code == 0
    closed = {name: table(name) for name in ("v4_bins", "v4_enrichment")}
    assert not Path("out/v4_bins_holdout.tsv").exists()

    result = validate("v4", "--holdout")
    assert result.exit_code == 0, result.stderr
    for name, before in closed.items():
        assert table(name).equals(before), name
    assert not Path("out/acceptance.tsv").exists()  # no verdict, and none of A8 to change

    def tested(name: str) -> list[tuple[str, int, int]]:
        prior = table(name).filter(pl.col("method") == "prior", pl.col("n_tested") > 0)
        return prior.select("bin", "n_tested", "n_emvar").rows()

    assert tested("v4_bins") == [("[0.9, 1.0]", 1, 1)]
    assert tested("v4_bins_holdout") == [("[0.0, 0.01)", 1, 0), ("[0.9, 1.0]", 1, 1)]
    assert table("v4_enrichment_holdout").filter(method="prior").select("n_hi", "n_lo").row(0) == (1, 1)
    notes = dict(table("v4_notes").iter_rows())
    assert (notes["MPRA variants"], notes["MPRA variants_holdout"]) == ("1", "2")
    assert LOG.read_text(encoding="utf-8").splitlines()[-1].split("\t")[1] == "v4"
