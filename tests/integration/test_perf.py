# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702
"""Time and memory of a run of the reference size, without the network."""

import json

import pytest

from epispectra.pipeline import run_pipeline


@pytest.mark.perf
def test_reference_size_run_without_network(perf_cfg, with_fake):          # 300 loci, 60,000 candidates
    rd = run_pipeline(perf_cfg); m = json.loads((rd / "manifest.json").read_text())
    assert m["n_loci"] == 300 and 55_000 <= m["backend"]["lookups"] <= 60_000
    assert sum(s["seconds"] for s in m["stages"].values()) <= 1800 and max(s["max_rss_mb"] for s in m["stages"].values()) <= 8192
