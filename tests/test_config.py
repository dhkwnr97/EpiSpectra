# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
"""Tests of the run configuration."""

import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
import yaml
from pydantic import BaseModel, ValidationError
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.config import Config, config_hash, load_config, parse_region, resolved_yaml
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


_OUT_OF_RANGE: list[tuple[str, object]] = [
    ("input.n_total", 0),
    ("input.case_fraction", 1.5),
    ("input.max_strand_flipped", True),
    ("input.max_strand_flipped", -0.01),
    ("loci.p_threshold", 0),
    ("loci.p_threshold", 1),
    ("loci.window_kb", 0),
    ("loci.max_loci", 0),
    ("finemap.w", -0.04),
    ("finemap.w", 0),
    ("finemap.w", float("inf")),
    ("finemap.credible_level", 95),
    ("finemap.credible_level", 1),
    ("finemap.credible_level", 0),
    ("prior.ridge_lambda", -1),
    ("prior.ridge_lambda", float("nan")),
    ("sequence.candidate_coverage", 1.01),
    ("sequence.max_candidates_per_locus", 0),
    ("sequence.max_lookups", 0),
    ("sequence.max_workers", 0),
    ("sequence.live_top_k", -1),
    ("sequence.live_fill_max", -1),
    ("cards.min_pip", 1.1),
    ("cards.max_cards", -1),
    ("cards.thresholds.strong", 99),
    ("cards.thresholds.impact", -0.1),
    ("cards.thresholds.active", 1.5),
    ("runtime.threads", 0),
    ("runtime.seed", -1),
]


def _nested(key: str, value: object) -> dict[str, Any]:
    """``{"a": {"b": value}}`` for the key ``a.b``."""
    for name in reversed(key.split(".")):
        value = {name: value}
    return cast(dict[str, Any], value)


@pytest.mark.parametrize(("key", "value"), _OUT_OF_RANGE)
def test_a_value_out_of_range_is_a_config_error_that_names_the_key(
    tmp_path: Path, key: str, value: object
) -> None:
    path = write_cfg(tmp_path, **_nested(key, value))
    result = CliRunner().invoke(app, ["run", str(path)])
    # The message itself, as the CLI gives it; a terminal may wrap a line.
    assert result.exit_code == 2 and key in "".join(result.stderr.split()), result.output
    with pytest.raises(ValidationError, match=key.replace(".", r"\.")):
        load_config(path)


def test_every_number_of_the_config_has_a_bad_value_above() -> None:
    def numbers(model: type[BaseModel], prefix: str = "") -> Iterator[str]:
        for name, field in model.model_fields.items():
            kind = field.annotation
            if isinstance(kind, type) and issubclass(kind, BaseModel):
                yield from numbers(kind, f"{prefix}{name}.")
            elif re.search(r"\b(int|float)\b", str(kind)):
                yield prefix + name

    assert set(numbers(Config)) == {key for key, _ in _OUT_OF_RANGE}


def test_values_at_the_ends_of_their_ranges_are_accepted(tmp_path: Path) -> None:
    sections: dict[str, dict[str, Any]] = {
        "input": {"max_strand_flipped": 1},
        "loci": {"max_loci": 1, "window_kb": 1},
        "prior": {"ridge_lambda": 0},
        "sequence": {
            "max_candidates_per_locus": 1, "max_lookups": 1, "max_workers": 1,
            "live_top_k": 0, "live_fill_max": 0,
        },
        "cards": {"max_cards": 0, "thresholds": {"strong": 1, "impact": 0, "active": 0}},
        "runtime": {"threads": 1, "seed": 0},
    }
    cfg = load_config(write_cfg(tmp_path, **sections))
    assert cfg.sequence.live_top_k == 0 and cfg.input.max_strand_flipped == 1.0


@pytest.mark.parametrize(
    "patch",
    [
        {"loci": {"max_loci": "periwinkle"}},
        {"finemap": {"w": "periwinkle"}},
        {"runtime": {"threads": ["periwinkle"]}},
        {"cards": {"thresholds": {"strong": "periwinkle"}}},
        {"prior": {"mode": "periwinkle"}},
        {"loci": {"exclude_regions": ["periwinkle"]}},
        {"loci": {"restrict_to": ["periwinkle"]}},
        {"cards": "periwinkle"},
    ],
)
def test_an_error_does_not_repeat_the_value_of_the_file(
    tmp_path: Path, patch: dict[str, Any]
) -> None:
    path = write_cfg(tmp_path)
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    for section, values in patch.items():
        data[section] = {**data.get(section, {}), **values} if isinstance(values, dict) else values
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(path)])
    assert result.exit_code == 2 and next(iter(patch)) in result.stderr
    assert "periwinkle" not in result.output


def test_a_yaml_error_gives_the_place_and_not_the_line(tmp_path: Path) -> None:
    path = tmp_path / "c.yaml"
    path.write_text("input:\n  sumstats: [periwinkle\nloci: {}\n", encoding="utf-8")
    result = CliRunner().invoke(app, ["run", str(path)])
    assert result.exit_code == 2 and "line" in result.stderr and "periwinkle" not in result.output
