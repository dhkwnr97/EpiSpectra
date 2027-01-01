"""M0 gives the tables and counts that the code of commit 13f1b98 gave.

Integers, strings, booleans and lists are exactly equal, floats to 1e-12 relative,
with nulls and NaN in the same places. See ``tests/fixtures/make_m0_goldens.py``.
"""

import hashlib
import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from epispectra.config import InputConfig, load_config
from epispectra.m0 import harmonize as harmonize_module
from epispectra.m0 import sumstats_file
from epispectra.m0.harmonize import Filters, harmonize, read_sumstats, run
from epispectra.m0.liftover import Lifter
from epispectra.m0.refseq import RefGenome
from epispectra.pipeline import RunContext
from tests.conftest import write_cfg
from tests.fixtures.m0_golden import (
    CASES,
    GOLDEN_DIR,
    input_config,
    make_reference,
    missing_chromosome_error_genome,
    typed,
    write_input,
)

META: dict[str, Any] = json.loads((GOLDEN_DIR / "meta.json").read_text(encoding="utf-8"))

Reference = tuple[RefGenome, Lifter]


@pytest.fixture(scope="module")
def reference(tmp_path_factory: pytest.TempPathFactory) -> Reference:
    return make_reference(tmp_path_factory.mktemp("golden_reference"))


def assert_same(table: pl.DataFrame, golden: str) -> None:
    expected = pl.read_parquet(GOLDEN_DIR / f"{golden}.parquet")
    assert table.schema == expected.schema
    assert table.height == expected.height
    floats = [name for name, dtype in expected.schema.items() if dtype.is_float()]
    assert_frame_equal(table.drop(floats), expected.drop(floats), check_exact=True)
    for name in floats:
        got, want = table[name], expected[name]
        assert_frame_equal(got.is_null().to_frame(), want.is_null().to_frame(), check_exact=True)
        a, b = got.drop_nulls().to_numpy(), want.drop_nulls().to_numpy()
        assert a == pytest.approx(b, rel=1e-12, abs=0.0, nan_ok=True), name


def _input(name: str, directory: Path, reference: Reference) -> tuple[InputConfig, Path]:
    path = write_input(CASES[name], directory, *reference)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == META[name]["input_sha256"], "the generator no longer makes the golden input"
    return input_config(CASES[name], path), path


@pytest.fixture(params=["whole", "small_parts"])
def parts(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """The second run parses a few lines and cleans a few rows at a time."""
    if request.param == "small_parts":
        monkeypatch.setattr(sumstats_file, "_BLOCK", 257)
        monkeypatch.setattr(harmonize_module, "_CHUNK", 97)


@pytest.mark.usefixtures("parts")
@pytest.mark.parametrize("name", CASES)
def test_read_and_harmonize(name: str, tmp_path: Path, reference: Reference) -> None:
    case = CASES[name]
    genome, lifter = reference
    cfg, path = _input(name, tmp_path, reference)
    raw = read_sumstats(path, cfg.columns)
    assert_same(raw, f"{name}.raw")
    filters = Filters(case.autosomes_only, case.min_maf, case.min_info)
    chain = lifter if case.build == "hg19" else None
    table, counts = harmonize(raw, cfg, genome, chain, filters)
    assert counts == META[name]["counts"]["out"]
    assert_same(table, f"{name}.out")


def test_numeric_positions_and_p_values(tmp_path: Path, reference: Reference) -> None:
    genome, lifter = reference
    cfg, path = _input("hg19_autosomes", tmp_path, reference)
    table, counts = harmonize(typed(read_sumstats(path, cfg.columns)), cfg, genome, lifter)
    assert counts == META["hg19_autosomes"]["counts"]["typed"]
    assert_same(table, "hg19_autosomes.typed")


def test_missing_chromosomes_are_all_named(tmp_path: Path, reference: Reference) -> None:
    cfg, path = _input("hg19_autosomes", tmp_path, reference)
    genome = missing_chromosome_error_genome(tmp_path)
    with pytest.raises(ValueError, match="no sequence") as error:
        harmonize(read_sumstats(path, cfg.columns), cfg, genome, reference[1])
    assert str(error.value) == META["missing_chromosome_error"]


def test_stage_writes_the_golden_table(tmp_path: Path, reference: Reference) -> None:
    case = CASES["hg19_autosomes"]
    _input("hg19_autosomes", tmp_path, reference)
    make_reference(tmp_path)  # the same genome and chain, where the config points
    # The golden input puts rows on the other strand on purpose, and this test is not
    # about the stop on such a file, so the stop is off.
    stop_off = {"max_strand_flipped": 1}
    config = write_cfg(
        tmp_path,
        input={"sumstats": str(tmp_path / "sumstats.tsv"), "build": case.build, **stop_off},
        reference={"chain": str(next(tmp_path.glob("*.chain")))},
    )
    ctx = RunContext(
        cfg=load_config(config), run_dir=tmp_path / "run", log=logging.getLogger("test_golden")
    )
    record = run(ctx)
    counts: dict[str, int] = META["hg19_autosomes"]["counts"]["out"]
    written = pl.read_parquet(ctx.path("m0_variants.parquet"))
    assert_same(written, "hg19_autosomes.out")
    assert record.rows == {"m0_variants.parquet": written.height}
    assert record.warnings == [f"excluded {k}: {v}" for k, v in sorted(counts.items())]
    assert sorted(record.input_hashes) == ["chain", "genome", "sumstats"]
    assert list(record.outputs) == ["m0_variants.parquet"]
