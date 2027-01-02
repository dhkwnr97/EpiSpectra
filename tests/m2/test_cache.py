import sqlite3
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

from epispectra.m2 import cache as cache_module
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


def stored(variant_id: str) -> VariantScores:
    return VariantScores(variant_id, "not_in_backend")


def ids(prefix: str, count: int) -> list[str]:
    return [f"{prefix}:{i}:A:G" for i in range(count)]


def assert_unlocked(path: Path) -> None:
    """Nothing holds any lock on the file: an exclusive one is had without waiting."""
    with closing(sqlite3.connect(path, timeout=0, isolation_level=None)) as db:
        db.execute("BEGIN EXCLUSIVE")
        db.execute("ROLLBACK")


@pytest.fixture
def connections(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[sqlite3.Connection]]:
    """Every connection that the test opens, kept alive so that only code can close it."""
    opened: list[sqlite3.Connection] = []
    connect = sqlite3.connect

    def spy(*args: object, **kwargs: object) -> sqlite3.Connection:
        opened.append(connect(*args, **kwargs))  # pyright: ignore
        return opened[-1]

    monkeypatch.setattr(sqlite3, "connect", spy)
    yield opened
    for db in opened:
        db.close()


def assert_closed(db: sqlite3.Connection) -> None:
    with pytest.raises(sqlite3.ProgrammingError):
        db.execute("SELECT 1")


def test_no_lock_is_held_between_batches(tmp_path: Path):
    path = tmp_path / "c.sqlite"
    with closing(open_cache(tmp_path)) as c:
        for variant_id in ids("chr1", 199):
            c.put(stored(variant_id))
        assert_unlocked(path)
        c.get_many(ids("chr1", 3))
        c.stats()
        assert_unlocked(path)
        c.put(stored("chr1:last:A:G"))  # writes the batch
        assert rows_on_disk(path) == 200
        c.get_many(ids("chr1", 3))
        c.stats()
        assert_unlocked(path)


def test_two_caches_write_to_one_file(tmp_path: Path):
    # Large blocks: 150 of them are far more than SQLite keeps in memory.
    large = list(FakeBackend(tracks_per_scorer=600).score_variants(ids("chr1", 150)))
    with closing(open_cache(tmp_path)) as first:
        for item in large:
            first.put(item)
        with closing(open_cache(tmp_path)) as second:
            assert second.get_many(ids("chr1", 2)) == {}  # not written yet
            for variant_id in ids("chr2", 200):
                second.put(stored(variant_id))
            assert rows_on_disk(tmp_path / "c.sqlite") == 200
            assert list(first.get_many(ids("chr2", 2))) == ids("chr2", 2)
            for variant_id in ids("chr3", 5):
                second.put(stored(variant_id))
    assert rows_on_disk(tmp_path / "c.sqlite") == 355
    with closing(open_cache(tmp_path)) as third:
        back = third.get_many([item.variant_id for item in large])
        assert len(back) == 150
        assert np.array_equal(back[large[-1].variant_id].blocks[0].raw, large[-1].blocks[0].raw)


def test_two_writers_of_one_variant(tmp_path: Path):
    with closing(open_cache(tmp_path)) as first, closing(open_cache(tmp_path)) as second:
        first.put(scores("chr1:1:A:G"))
        second.put(stored("chr1:1:A:G"))
        first.close()
        second.close()
    assert rows_on_disk(tmp_path / "c.sqlite") == 1
    with closing(open_cache(tmp_path)) as c:
        assert c.get_many(["chr1:1:A:G"])["chr1:1:A:G"].status == "not_in_backend"


def test_unwritten_results_are_read_and_counted(tmp_path: Path):
    with closing(open_cache(tmp_path)) as c:
        c.put(stored("chr1:1:A:G"))
        c.put(stored("chr1:2:A:G"))
        c.close()
    vs = scores("chr1:1:A:G")
    with closing(open_cache(tmp_path)) as c:
        c.put(vs)  # replaces a row that is on disk
        c.put(scores("chr1:3:A:G"))
        got = c.get_many(["chr1:3:A:G", "chr1:2:A:G", "chr1:1:A:G", "chr1:4:A:G"])
        assert list(got) == ["chr1:3:A:G", "chr1:2:A:G", "chr1:1:A:G"]
        assert got["chr1:1:A:G"].status == "ok" and got["chr1:1:A:G"].avi == vs.avi
        assert np.array_equal(got["chr1:1:A:G"].blocks[0].raw, vs.blocks[0].raw)
        assert c.stats() == {"hits": 3, "misses": 1, "rows": 3}
        assert rows_on_disk(tmp_path / "c.sqlite") == 2


def test_a_killed_run_leaves_whole_batches(tmp_path: Path):
    code = """
import os, sys
from pathlib import Path
from epispectra.m2.backend import VariantScores
from epispectra.m2.cache import LookupCache
cache = LookupCache(Path(sys.argv[1]), "fake", "v1", "h1")
for i in range(250):
    cache.put(VariantScores(f"chr1:{i}:A:G", "not_in_backend"))
os._exit(0)
"""
    path = tmp_path / "c.sqlite"
    subprocess.run([sys.executable, "-c", code, str(path)], check=True)
    with closing(open_cache(tmp_path)) as c:
        assert c.stats()["rows"] == 200


def test_a_busy_file_is_waited_for(tmp_path: Path):
    path = tmp_path / "c.sqlite"
    held = threading.Event()

    def hold() -> None:
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("BEGIN EXCLUSIVE")
            held.set()
            time.sleep(6.0)  # longer than the 5 s that sqlite3 waits by default
            db.execute("COMMIT")

    with closing(open_cache(tmp_path)) as c:
        c.put(stored("chr1:1:A:G"))
        other = threading.Thread(target=hold)
        other.start()
        try:
            assert held.wait(30)
            c.close()
        finally:
            other.join()
    assert rows_on_disk(path) == 1


def test_a_failed_write_keeps_the_batch_for_the_next_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(cache_module, "_BUSY_TIMEOUT_S", 0.1)
    path = tmp_path / "c.sqlite"
    with closing(open_cache(tmp_path)) as c:
        for variant_id in ids("chr1", 199):
            c.put(stored(variant_id))
        with closing(sqlite3.connect(path, isolation_level=None)) as db:
            db.execute("BEGIN EXCLUSIVE")
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                c.put(stored("chr1:last:A:G"))
            db.execute("ROLLBACK")
    assert rows_on_disk(path) == 200


def test_close_releases_the_file_when_the_write_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, connections: list[sqlite3.Connection]
):
    monkeypatch.setattr(cache_module, "_BUSY_TIMEOUT_S", 0.1)
    c = open_cache(tmp_path)
    mine = connections[-1]
    c.put(stored("chr1:1:A:G"))
    with closing(sqlite3.connect(tmp_path / "c.sqlite", isolation_level=None)) as db:
        db.execute("BEGIN EXCLUSIVE")
        with pytest.raises(sqlite3.OperationalError, match="locked"):
            c.close()
        assert_closed(mine)
        db.execute("ROLLBACK")
    c.close()  # closing again is still harmless


def test_a_file_that_cannot_be_opened_is_released(
    tmp_path: Path, connections: list[sqlite3.Connection]
):
    (tmp_path / "c.sqlite").write_bytes(b"this is not a database\n" * 100)
    with pytest.raises(sqlite3.DatabaseError):
        open_cache(tmp_path)
    assert_closed(connections[-1])


def test_put_after_close_is_refused(tmp_path: Path):
    c = open_cache(tmp_path)
    c.close()
    with pytest.raises(sqlite3.ProgrammingError):
        c.put(stored("chr1:1:A:G"))


def test_a_write_that_fails_at_commit_leaves_no_lock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # A reader lets the rows be inserted and refuses only the commit.
    monkeypatch.setattr(cache_module, "_BUSY_TIMEOUT_S", 0.1)
    path = tmp_path / "c.sqlite"
    with closing(open_cache(tmp_path)) as c:
        with closing(sqlite3.connect(path, isolation_level=None)) as reader:
            reader.execute("BEGIN")
            reader.execute("SELECT COUNT(*) FROM lookups").fetchall()
            for variant_id in ids("chr1", 199):
                c.put(stored(variant_id))
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                c.put(stored("chr1:last:A:G"))
            reader.execute("COMMIT")
        assert_unlocked(path)
        assert c.stats()["rows"] == 200 and rows_on_disk(path) == 0
    assert rows_on_disk(path) == 200
