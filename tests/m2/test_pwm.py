"""Log-odds matrices, their score thresholds and the motif files of the bundle."""

import itertools
import json
import math
import zipfile
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import polars as pl
import pytest
from numpy.typing import NDArray

from epispectra.bundle_build.motifs import build_motifs
from epispectra.m2.motifs import parse_jaspar, pfm_to_logodds, pwm_threshold
from tests.fixtures.mini_bundle import MiniBundle


def jaspar_entry(motif_id: str, name: str, consensus: str, depth: int = 20) -> str:
    lines = [f">{motif_id}\t{name}"]
    for base in "ACGT":
        counts = " ".join(f"{depth if c == base else 0:>6}" for c in consensus)
        lines.append(f"{base}  [ {counts} ]")
    return "\n".join(lines) + "\n"


def write_jaspar(path: Path, entries: Sequence[str]) -> Path:
    path.write_text("".join(entries), encoding="utf-8", newline="\n")
    return path


def two_matrices(tmp_path: Path) -> Path:
    entries = [
        jaspar_entry("MA0001.1", "Arnt", "CACGTG"),
        jaspar_entry("MA0002.2", "MAX::MYC", "ACGTACGTAC"),
    ]
    return write_jaspar(tmp_path / "pfms.jaspar", entries)


def test_logodds_values() -> None:
    lo = pfm_to_logodds(np.array([[10.0, 0, 0, 0]]))
    assert lo[0, 0] == pytest.approx(math.log2((10.2 / 10.8) / 0.25), abs=1e-6)
    assert lo[0, 1] == pytest.approx(math.log2((0.2 / 10.8) / 0.25), abs=1e-6)
    assert lo.dtype == np.float32 and lo.shape == (1, 4)


def test_threshold_is_exact_tail() -> None:
    def pwm(n: int) -> NDArray[np.float32]:
        return np.tile(np.array([[2.0, -2.0, -2.0, -2.0]], dtype=np.float32), (n, 1))

    assert pwm_threshold(pwm(8)) == pytest.approx(
        16.0, abs=0.01
    )  # exact match 1 / 65536 <= 1e-4 < 25 / 65536
    assert pwm_threshold(pwm(6)) is None  # 1 / 4096 > 1e-4
    assert pwm_threshold(pwm(8), p=25 / 65536) == pytest.approx(12.0, abs=0.01)


def brute_force(logodds: np.ndarray, p: float, step: float) -> float | None:
    rounded = np.rint(logodds.astype(np.float64) / step).astype(int).tolist()
    totals = sorted(map(sum, itertools.product(*rounded)), reverse=True)
    best = None
    for score in sorted(set(totals), reverse=True):
        if sum(t >= score for t in totals) > p * len(totals):
            break
        best = score * step
    return best


@pytest.mark.parametrize("p", [1e-4, 1e-2, 0.3, 1.0])
def test_threshold_agrees_with_enumeration(p: float) -> None:
    rng = np.random.default_rng(1)
    for length in (1, 3, 7):
        logodds = rng.normal(0.0, 2.0, size=(length, 4)).astype(np.float32)
        assert pwm_threshold(logodds, p=p) == brute_force(logodds, p, 0.01)


def test_threshold_of_a_long_matrix_is_exact() -> None:
    # 4**40 words do not fit into 64 bits. With +1 for one base and 0 for the others the
    # score is the number of matches, which is binomial.
    logodds = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (40, 1))
    tail = [sum(math.comb(40, j) * 3 ** (40 - j) for j in range(k, 41)) for k in range(41)]
    for k in (2, 17, 39, 40):
        p = tail[k] / 4**40
        if p * 4**40 < tail[k]:  # the float of the ratio was rounded down
            p = math.nextafter(p, 1.0)
        assert pwm_threshold(logodds, p=p, step=1.0) == float(k)
        assert pwm_threshold(logodds, p=p * (1 - 1e-9), step=1.0) == (
            float(k + 1) if k < 40 else None
        )


@pytest.mark.parametrize(
    ("logodds", "p", "step"),
    [
        (np.zeros((0, 4)), 1e-4, 0.01),
        (np.zeros((2, 3)), 1e-4, 0.01),
        (np.full((2, 4), np.nan), 1e-4, 0.01),
        (np.zeros((2, 4)), 0.0, 0.01),
        (np.zeros((2, 4)), 1e-4, 0.0),
    ],
)
def test_threshold_rejects_bad_input(logodds: np.ndarray, p: float, step: float) -> None:
    with pytest.raises(ValueError):
        pwm_threshold(logodds.astype(np.float32), p=p, step=step)


def test_parse_jaspar(tmp_path: Path) -> None:
    text = (
        ">MA0004.1\tArnt\r\n"
        "A  [     4    19     0     0     0     0 ]\r\n"
        "C  [    16     0    20     0     0     0 ]\r\n"
        "G  [     0     1     0    20     0    20 ]\r\n"
        "T  [     0     0     0     0    20     0 ]\r\n"
        "\r\n"
        ">MA0059.1\tMAX::MYC\nA [1.5 0]\nC [0 2]\nG [0 0]\nT [0 0]\n"
    )
    path = tmp_path / "p.jaspar"
    path.write_bytes(text.encode())
    (first, second) = parse_jaspar(path)
    assert first[:2] == ("MA0004.1", ["Arnt"]) and second[:2] == ("MA0059.1", ["MAX", "MYC"])
    assert first[2].shape == (6, 4) and first[2].dtype == np.float64
    assert first[2][0].tolist() == [4, 16, 0, 0] and first[2][1].tolist() == [19, 0, 1, 0]
    assert second[2].tolist() == [[1.5, 0, 0, 0], [0, 2, 0, 0]]


ROWS = "A [1 2]\nC [1 2]\nG [1 2]\nT [1 2]\n"


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("A [1]\n", "line 1"),
        (">M1\n" + ROWS, "line 1"),
        (">M1\tX\nA [1 2]\nG [1 2]\nC [1 2]\nT [1 2]\n", "line 3"),
        (">M1\tX\nA [1 2]\nC [1]\nG [1 2]\nT [1 2]\n", "line 1"),
        (">M1\tX\nA [1 2]\nC [1 x]\nG [1 2]\nT [1 2]\n", "line 3"),
        (">M1\tX\nA [1 -2]\nC [1 2]\nG [1 2]\nT [1 2]\n", "line 2"),
        (">M1\tX\nA [1 2]\n", "line 1"),
        (">M1\tX\nA []\nC []\nG []\nT []\n", "line 2"),
        (">M1\tX\n" + ROWS + ">M1\tY\n" + ROWS, "line 6"),
        ("", "no matrix"),
    ],
)
def test_parse_jaspar_rejects_bad_files(tmp_path: Path, text: str, message: str) -> None:
    path = tmp_path / "bad.jaspar"
    path.write_bytes(text.encode())
    with pytest.raises(ValueError, match=message):
        parse_jaspar(path)


def test_build_motifs_marks_short_matrices_excluded(tmp_path: Path) -> None:
    out = tmp_path / "motifs"
    table = build_motifs(two_matrices(tmp_path), out, "2024")
    assert table["excluded"].to_list() == [True, False]
    assert table["threshold"][0] is None and table["threshold"][1] is not None
    assert table["offset"].to_list() == [0, 6] and table["length"].to_list() == [6, 10]
    assert table["tf_names"].to_list() == [["Arnt"], ["MAX", "MYC"]]
    assert pl.read_parquet(out / "motifs.parquet").equals(table)
    with np.load(out / "pwms.npz") as archive:
        logodds = archive["logodds"]
    assert logodds.shape == (16, 4) and logodds.dtype == np.float32
    assert table["threshold"][1] == pwm_threshold(logodds[6:])
    release = (out / "release.json").read_bytes()
    assert b"\r" not in release
    assert json.loads(release) == {"n_matrices": 2, "release": "2024"}


def test_build_motifs_is_byte_identical(tmp_path: Path) -> None:
    source = two_matrices(tmp_path)
    build_motifs(source, tmp_path / "a", "2024")
    build_motifs(source, tmp_path / "b", "2024")
    for name in ("motifs.parquet", "pwms.npz", "release.json"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes(), name
    # Nothing in the archive may follow from the clock or the operating system.
    with zipfile.ZipFile(tmp_path / "a" / "pwms.npz") as archive:
        (entry,) = archive.infolist()
    assert entry.date_time == (1980, 1, 1, 0, 0, 0) and entry.create_system == 3


def test_motif_files_match_the_mini_bundle(tmp_path: Path, mini: MiniBundle) -> None:
    table = build_motifs(two_matrices(tmp_path), tmp_path / "motifs", "2024")
    other = pl.read_parquet(mini.root / "motifs" / "motifs.parquet")
    assert table.schema == other.schema
    with (
        np.load(tmp_path / "motifs" / "pwms.npz") as ours,
        np.load(mini.root / "motifs" / "pwms.npz") as theirs,
    ):
        assert ours.files == theirs.files
        assert ours["logodds"].dtype == theirs["logodds"].dtype
