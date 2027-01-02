"""Tests for scripts/v2/make_sim_windows.py. bcftools itself is not run."""
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from epispectra.validate.sim import load_windows

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "v2" / "make_sim_windows.py"


def _load_script() -> ModuleType:
    """Load the script by path: ``scripts/`` is not a package."""
    spec = importlib.util.spec_from_file_location("make_sim_windows", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


script: Any = _load_script()


def test_window_order_is_seeded_and_leaves_out_mhc_and_holdout():
    order = script.window_order(20270101)
    assert order == script.window_order(20270101) and order != script.window_order(1)
    assert len(set(order)) == len(order) > 9000
    assert {c for c, _, _ in order} == {f"chr{i}" for i in range(1, 23) if i not in (8, 22)}
    assert all(end - start == 250_000 and start % 250_000 == 0 for _, start, end in order)
    assert not any(c == "chr6" and start < 34_000_000 and end > 25_000_000 for c, start, end in order)
    assert max(end for c, _, end in order if c == "chr21") <= 46_709_983


def test_write_window_keeps_common_variants_and_is_loadable(tmp_path):
    rng = np.random.default_rng(0)
    g = rng.binomial(2, 0.3, size=(300, 150)).astype(np.int8)
    g[:, 0] = 0  # monomorphic
    g[:, 1] = 0
    g[0, 1] = 1  # minor allele frequency 1/600
    g[:, 2] = 2 - g[:, 2]  # the other allele is the minor one
    pos = np.arange(1, 151)
    kept = script.write_window(tmp_path / "chr2_0_250000.npz", "chr2", g, pos, ["A"] * 150, ["G"] * 150)
    assert kept == 148
    with np.load(tmp_path / "chr2_0_250000.npz") as data:
        assert sorted(data.files) == ["alt", "chrom", "g", "maf", "pos", "ref"]
        assert data["g"].dtype == np.int8 and data["g"].shape == (300, 148) and data["pos"][0] == 3
        assert data["maf"].min() >= 0.01 and data["maf"].max() <= 0.5
        assert str(data["chrom"]) == "chr2"
    (window,) = load_windows(tmp_path)
    assert window.id == "chr2_0_250000" and window.x.shape == (300, 148)


def test_write_window_skips_a_window_with_few_variants(tmp_path):
    g = np.random.default_rng(0).binomial(2, 0.3, size=(100, 99)).astype(np.int8)
    assert script.write_window(tmp_path / "w.npz", "chr1", g, np.arange(99), ["A"] * 99, ["G"] * 99) == 0
    assert not (tmp_path / "w.npz").exists()


def test_make_windows_goes_down_the_order_until_it_has_enough(tmp_path):
    rng = np.random.default_rng(0)

    def extract(chrom: str, start: int, end: int):
        m = 0 if chrom == "chr1" else 120
        g = rng.binomial(2, 0.3, size=(100, m)).astype(np.int8)
        return g, np.arange(start + 1, start + 1 + m), ["A"] * m, ["G"] * m

    order = [("chr1", 0, 250_000), ("chr2", 0, 250_000), ("chr3", 250_000, 500_000), ("chr4", 0, 250_000)]
    rows = script.make_windows(order, extract, tmp_path / "windows", n_windows=2)
    assert [r[0] for r in rows] == ["chr2_0_250000", "chr3_250000_500000"]
    assert sorted(p.name for p in (tmp_path / "windows").iterdir()) == ["chr2_0_250000.npz", "chr3_250000_500000.npz"]
    script.write_window_list(tmp_path / "list.tsv", rows)
    lines = (tmp_path / "list.tsv").read_bytes().decode().split("\n")
    assert lines[0] == "id\tchrom\tstart\tend\tn_variants"
    assert lines[1].split("\t")[:4] == ["chr2_0_250000", "chr2", "0", "250000"] and lines[-1] == ""
    with pytest.raises(ValueError, match="only 2"):
        script.make_windows(order[:3], extract, tmp_path / "more", n_windows=3)


def test_parse_query():
    text = "250000\tA\tG\t0|0\t0|1\t1|1\n250001\tAT\tA\t1/0\t0/0\t0/0\n500001\tC\tT\t0|1\t0|1\t0|1\n"
    g, pos, ref, alt = script.parse_query(text, 249_999, 500_000)
    assert g.dtype == np.int8 and g.tolist() == [[0, 1], [1, 0], [2, 0]]
    assert pos.tolist() == [250_000, 250_001] and ref == ["A", "AT"] and alt == ["G", "A"]
    g, pos, _, _ = script.parse_query("", 0, 10)
    assert g.shape == (0, 0) and pos.size == 0
    for bad in (".|.", "0|.", "1", "0|2"):
        with pytest.raises(ValueError, match="genotype"):
            script.parse_query(f"5\tA\tG\t{bad}\n", 0, 10)
