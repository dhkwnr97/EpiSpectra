# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the run configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from epispectra.config import config_hash, load_config, parse_region, resolved_yaml
from tests.conftest import write_cfg


def test_unknown_key_is_error(tmp_path):
    p = write_cfg(tmp_path, prior={"mode": "fixed", "moed": 1})
    with pytest.raises(ValidationError, match="moed"):
        load_config(p)


def test_defaults_match_spec(tmp_path):
    c = load_config(write_cfg(tmp_path))
    assert (c.loci.p_threshold, c.loci.window_kb, c.loci.max_loci, c.loci.exclude_regions, c.loci.restrict_to) == (5e-8, 500, 300, ["mhc"], None)
    assert (c.finemap.method, c.finemap.w, c.finemap.credible_level) == ("abf", "auto", 0.95)
    assert (c.prior.mode, c.prior.ridge_lambda, c.prior.eb_include_lookup) == ("fixed", 1.0, False)
    s = c.sequence
    assert (s.backend, s.scope, s.candidate_coverage, s.max_candidates_per_locus, s.max_lookups, s.live_top_k, s.live_fill_max) == ("atlas", "candidates", 0.999, 1000, 60000, 100, 500)
    assert (c.cards.min_pip, c.cards.max_cards, c.runtime.threads, c.runtime.seed) == (0.1, 500, 10, 20270101)
    assert (c.cards.thresholds.strong, c.cards.thresholds.impact, c.cards.thresholds.active) == (0.99, 0.9, 0.5)


@pytest.mark.parametrize("patch", [
    {"input": {"build": "hg19"}},                                            # chain 없음
    {"loci": {"restrict_to": ["chr1:1-2000002"]}},                           # 2 Mb 초과
    {"loci": {"restrict_to": ["chr1:1-500000", "chr1:400000-900000"]}},      # 겹침
    {"context": {"groups": []}},
    {"sequence": {"candidate_coverage": 1.5}},
])
def test_invalid_configs(tmp_path, patch):
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, **patch))


def test_parse_region():
    assert parse_region("mhc") == ("chr6", 25_000_000, 34_000_000)
    assert parse_region("chr1:1000001-1500000") == ("chr1", 1_000_000, 1_500_000)


@pytest.mark.parametrize("text", ["MHC ", "1:1-5", "chr1:0-5", "chr1:10-9", "chr1:1,000-2,000"])
def test_parse_region_rejects(text: str) -> None:
    with pytest.raises(ValueError, match="region"):
        parse_region(text)


@pytest.mark.parametrize(
    "patch",
    [
        {"input": {"case_fraction": 0.0}},
        {"input": {"case_fraction": 1.0}},
        {"sequence": {"candidate_coverage": 0.0}},
        {"loci": {"exclude_regions": ["chr1"]}},
        {"loci": {"restrict_to": ["mhc"]}},
    ],
)
def test_more_invalid_configs(tmp_path: Path, patch: dict[str, dict[str, object]]) -> None:
    with pytest.raises(ValidationError):
        load_config(write_cfg(tmp_path, **patch))


def test_boundary_values_are_accepted(tmp_path: Path) -> None:
    cfg = load_config(
        write_cfg(
            tmp_path,
            input={"build": "hg19", "case_fraction": 0.5},
            reference={"chain": "hg19ToHg38.over.chain.gz"},
            loci={"restrict_to": ["chr1:1-2000000", "chr1:2000001-2500000", "chr2:1-500000"]},
            context={"groups": "auto"},
            sequence={"candidate_coverage": 1.0},
        )
    )
    assert cfg.sequence.candidate_coverage == 1.0 and cfg.context.groups == "auto"


def test_config_is_frozen(tmp_path: Path) -> None:
    cfg = load_config(write_cfg(tmp_path))
    with pytest.raises(ValidationError):
        cfg.runtime.seed = 1


def test_resolved_yaml_loads_back_to_the_same_config(tmp_path: Path) -> None:
    cfg = load_config(write_cfg(tmp_path, input={"ancestry": "동아시아"}))
    path = tmp_path / "config.resolved.yaml"
    path.write_text(resolved_yaml(cfg), encoding="utf-8")
    assert load_config(path) == cfg


def test_config_hash_rejects_unknown_section(tmp_path: Path) -> None:
    cfg = load_config(write_cfg(tmp_path))
    with pytest.raises(ValueError, match="locii"):
        config_hash(cfg, ["input", "locii"])
