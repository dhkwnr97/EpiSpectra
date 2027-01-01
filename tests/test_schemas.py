# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the stage table contracts and of ``RunContext``."""

import json
import logging
from pathlib import Path

import polars as pl
import pytest

from epispectra import schemas
from epispectra.config import load_config
from epispectra.core.theta import ANNOTATIONS
from epispectra.pipeline import RunContext
from epispectra.schemas import validate_columns, write_parquet_atomic
from tests.conftest import write_cfg


def test_validate_columns_lists_all_missing():
    with pytest.raises(ValueError, match="m0_variants.*ea_is_alt.*flags"):  # noqa: RUF043
        validate_columns(pl.DataFrame({"variant_id": ["x"]}), ("variant_id", "ea_is_alt", "flags"), "m0_variants")


def test_extra_columns_are_allowed() -> None:
    validate_columns(pl.DataFrame({"a": [1], "b": [2]}), ("a",), "t")


def test_posterior_has_one_value_and_one_contribution_column_per_annotation() -> None:
    columns = schemas.M5_POSTERIOR
    assert columns[:3] == ("locus_id", "variant_id", "log_bf")
    assert columns[3 : 3 + 2 * len(ANNOTATIONS)] == ANNOTATIONS + tuple(
        f"contrib_{name}" for name in ANNOTATIONS
    )
    assert len(columns) == len(set(columns))


def test_write_parquet_atomic_replaces_and_leaves_no_temporary_file(tmp_path: Path) -> None:
    path = tmp_path / "sub" / "t.parquet"
    write_parquet_atomic(pl.DataFrame({"a": [1]}), path)
    write_parquet_atomic(pl.DataFrame({"a": [2]}), path)
    assert pl.read_parquet(path)["a"].to_list() == [2]
    assert [p.name for p in path.parent.iterdir()] == ["t.parquet"]


def test_write_parquet_atomic_keeps_the_old_file_when_writing_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "t.parquet"
    write_parquet_atomic(pl.DataFrame({"a": [1]}), path)

    def fail(self: pl.DataFrame, file: Path) -> None:
        file.write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(pl.DataFrame, "write_parquet", fail)
    with pytest.raises(OSError, match="disk full"):
        write_parquet_atomic(pl.DataFrame({"a": [2]}), path)
    monkeypatch.undo()
    assert pl.read_parquet(path)["a"].to_list() == [1]
    assert [p.name for p in tmp_path.iterdir()] == ["t.parquet"]


def test_run_context_reads_and_writes_checked_tables(tmp_path: Path) -> None:
    ctx = RunContext(load_config(write_cfg(tmp_path)), tmp_path / "run", logging.getLogger("t"))
    assert ctx.secrets == () and ctx.path("m0_variants.parquet") == tmp_path / "run" / "m0_variants.parquet"
    frame = pl.DataFrame({"variant_id": ["chr1:1:A:G"], "flags": [["a"]]})
    ctx.write("t.parquet", frame, ("variant_id", "flags"))
    assert ctx.read("t.parquet", ("variant_id",)).equals(frame)
    with pytest.raises(ValueError, match=r"t\.parquet.*pip"):
        ctx.read("t.parquet", ("pip",))
    with pytest.raises(ValueError, match="pip"):
        ctx.write("u.parquet", frame, ("pip",))
    assert not ctx.path("u.parquet").exists()


def test_run_context_writes_and_reads_json(tmp_path: Path) -> None:
    ctx = RunContext(load_config(write_cfg(tmp_path)), tmp_path / "run", logging.getLogger("t"))
    ctx.write_json("a.json", {"b": ["한글"], "a": 1.5})
    text = ctx.path("a.json").read_bytes().decode("utf-8")
    assert text == json.dumps({"b": ["한글"], "a": 1.5}, indent=2, sort_keys=True) + "\n"
    assert ctx.read_json("a.json") == {"a": 1.5, "b": ["한글"]}


def test_write_json_keeps_the_old_file_for_an_unwritable_value(tmp_path: Path) -> None:
    ctx = RunContext(load_config(write_cfg(tmp_path)), tmp_path / "run", logging.getLogger("t"))
    ctx.write_json("a.json", {"a": 1})
    with pytest.raises(ValueError, match="JSON compliant"):
        ctx.write_json("a.json", {"a": float("nan")})
    assert ctx.read_json("a.json") == {"a": 1}
    assert [p.name for p in (tmp_path / "run").iterdir()] == ["a.json"]


def test_read_json_wants_an_object(tmp_path: Path) -> None:
    ctx = RunContext(load_config(write_cfg(tmp_path)), tmp_path / "run", logging.getLogger("t"))
    ctx.run_dir.mkdir()
    ctx.path("a.json").write_text("[1]", encoding="utf-8")
    with pytest.raises(ValueError, match=r"a\.json"):
        ctx.read_json("a.json")
