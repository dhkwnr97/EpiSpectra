import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from epispectra.m2.backend import ScorerBlock, VariantScores
from epispectra.m2.cache import LookupCache
from epispectra.m2.fake import FakeBackend


def open_cache(directory: Path, **key: str) -> LookupCache:
    parts = {"backend": "fake", "model_version": "v1", "scorer_hash": "h1"} | key
    return LookupCache(directory / "c.sqlite", **parts)


def scores(variant_id: str) -> VariantScores:
    return next(iter(FakeBackend().score_variants([variant_id])))


def rows_on_disk(path: Path) -> int:
    with closing(sqlite3.connect(path)) as db:
        return db.execute("SELECT COUNT(*) FROM lookups").fetchone()[0]


def test_cache_roundtrip_and_key_isolation(tmp_path: Path):
    vs = next(iter(FakeBackend().score_variants(["chr1:1000:A:G"])))
    c = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1")
    c.put(vs)
    c.close()
    got = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1").get_many(
        ["chr1:1000:A:G", "chr1:2:A:G"]
    )
    assert set(got) == {"chr1:1000:A:G"} and np.array_equal(
        got["chr1:1000:A:G"].blocks[0].raw, vs.blocks[0].raw
    )
    assert got["chr1:1000:A:G"].avi == vs.avi
    assert LookupCache(tmp_path / "c.sqlite", "fake", "v2", "h1").get_many(["chr1:1000:A:G"]) == {}
    assert LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h2").get_many(["chr1:1000:A:G"]) == {}


def test_backend_name_is_part_of_the_key(tmp_path: Path):
    c = open_cache(tmp_path)
    c.put(scores("chr1:1000:A:G"))
    c.close()
    assert open_cache(tmp_path, backend="atlas").get_many(["chr1:1000:A:G"]) == {}


def test_cache_does_not_store_errors(tmp_path: Path):
    c = LookupCache(tmp_path / "c.sqlite", "fake", "v1", "h1")
    c.put(VariantScores("chr1:9:A:G", "error", error="timeout"))
    c.put(VariantScores("chr1:5:AT:A", "not_in_backend"))
    assert set(c.get_many(["chr1:9:A:G", "chr1:5:AT:A"])) == {"chr1:5:AT:A"}


def test_any_block_layout_comes_back_as_it_was_put_in(tmp_path: Path):
    f4 = np.float32
    blocks = (
        ScorerBlock(
            "Z scorer: 'one'", np.array([1.5, np.nan, -2.0], f4), np.array([0.1, np.nan, -1], f4)
        ),
        ScorerBlock("raw_only", np.array([np.inf], f4), None),
        ScorerBlock("empty", np.array([], f4), np.array([], f4)),
        ScorerBlock("all_missing", np.array([0.0, 1.0], f4), np.array([np.nan, np.nan], f4)),
    )
    stored = [
        VariantScores("chr1:1:A:G", "ok", blocks, avi=0.1),
        VariantScores("chr1:2:A:G", "ok", blocks[::-1], avi=None),
        VariantScores("chr1:3:A:G", "ok", (), avi=float("nan")),
        VariantScores("chr1:4:A:G", "not_in_backend"),
    ]
    c = open_cache(tmp_path)
    for item in stored:
        c.put(item)
    c.close()
    got = open_cache(tmp_path).get_many([item.variant_id for item in stored])
    for item in stored:
        back = got[item.variant_id]
        assert (back.variant_id, back.status, back.error) == (item.variant_id, item.status, None)
        assert [b.scorer for b in back.blocks] == [b.scorer for b in item.blocks]
        for a, b in zip(back.blocks, item.blocks, strict=True):
            assert a.raw.dtype == np.float32 and a.raw.flags.writeable
            assert np.array_equal(a.raw, b.raw, equal_nan=True)
            assert (a.quantile is None) == (b.quantile is None)
            if a.quantile is not None and b.quantile is not None:
                assert a.quantile.dtype == np.float32
                assert np.array_equal(a.quantile, b.quantile, equal_nan=True)
    assert got["chr1:1:A:G"].avi == 0.1 and got["chr1:2:A:G"].avi is None
    assert got["chr1:3:A:G"].avi is not None and np.isnan(got["chr1:3:A:G"].avi)


def test_put_refuses_a_block_that_could_not_be_read_back(tmp_path: Path):
    c = open_cache(tmp_path)
    for bad in (
        ScorerBlock("x", np.zeros((2, 2), np.float32), None),
        ScorerBlock("x", np.zeros(3, np.float32), np.zeros(2, np.float32)),
    ):
        with pytest.raises(ValueError, match="x"):
            c.put(VariantScores("v", "ok", (bad,)))
    assert c.stats()["rows"] == 0


def test_put_replaces_and_stats_count(tmp_path: Path):
    c = open_cache(tmp_path)
    assert c.stats() == {"hits": 0, "misses": 0, "rows": 0}
    c.put(scores("chr1:1:A:G"))
    c.put(VariantScores("chr1:1:A:G", "not_in_backend"))
    assert (
        c.get_many(["chr1:1:A:G", "chr1:2:A:G", "chr1:1:A:G"])["chr1:1:A:G"].status
        == "not_in_backend"
    )
    assert c.stats() == {"hits": 1, "misses": 1, "rows": 1}
    c.close()
    other = open_cache(tmp_path, scorer_hash="h2")
    assert other.stats() == {"hits": 0, "misses": 0, "rows": 0}


def test_get_many_takes_more_ids_than_one_query_holds(tmp_path: Path):
    c = open_cache(tmp_path)
    ids = [f"chr1:{i}:A:G" for i in range(40_000)]
    for variant_id in ids[::1000]:
        c.put(VariantScores(variant_id, "not_in_backend"))
    assert list(c.get_many(ids)) == ids[::1000]


def test_commit_every_200_puts_and_on_close(tmp_path: Path):
    c = open_cache(tmp_path)
    path = tmp_path / "c.sqlite"
    for i in range(199):
        c.put(VariantScores(f"chr1:{i}:A:G", "not_in_backend"))
    c.put(VariantScores("chr1:e:A:G", "error"))  # not stored, so not counted
    assert rows_on_disk(path) == 0
    c.put(VariantScores("chr1:199:A:G", "not_in_backend"))
    assert rows_on_disk(path) == 200
    c.put(VariantScores("chr1:200:A:G", "not_in_backend"))
    assert rows_on_disk(path) == 200
    c.close()
    c.close()  # closing twice is harmless
    assert rows_on_disk(path) == 201


def test_file_can_be_removed_after_close_and_parents_are_made(tmp_path: Path):
    path = tmp_path / "캐시 dir" / "sub" / "c.sqlite"
    c = LookupCache(path, "fake", "v1", "h1")
    c.put(scores("chr1:1:A:G"))
    c.get_many(["chr1:1:A:G"])
    c.close()
    assert [p.name for p in path.parent.iterdir()] == ["c.sqlite"]
    path.unlink()


def test_error_text_is_not_written(tmp_path: Path):
    c = open_cache(tmp_path)
    c.put(VariantScores("chr1:1:A:G", "not_in_backend", error="key=SECRET-123"))
    c.close()
    assert b"SECRET-123" not in (tmp_path / "c.sqlite").read_bytes()
