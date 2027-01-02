"""Run configuration: one YAML file, validated into frozen pydantic models.

Unknown keys are errors. Relative paths are kept as written, so they are resolved
against the working directory.
"""

import hashlib
import json
import re
from collections.abc import Sequence
from itertools import pairwise
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from epispectra.core.abf import TraitType

MHC: tuple[str, int, int] = ("chr6", 25_000_000, 34_000_000)  # BED

_REGION = re.compile(r"(chr[0-9A-Za-z]+):([0-9]+)-([0-9]+)")
_MAX_RESTRICT_BP = 2_000_000


def parse_region(text: str) -> tuple[str, int, int]:
    """Turn ``"mhc"`` or ``"chr1:1000001-1500000"`` into a BED interval.

    The written form is 1-based with both ends included; the result is 0-based and
    half-open. The messages do not repeat the text, which comes from the config file.
    """
    if text == "mhc":
        return MHC
    match = _REGION.fullmatch(text)
    if match is None:
        raise ValueError('a region must be "mhc" or of the form chr1:1000001-1500000')
    first, last = int(match[2]), int(match[3])
    if not 1 <= first <= last:
        raise ValueError("a region must satisfy 1 <= start <= end")
    return match[1], first - 1, last


def _parse_entry(number: int, text: str) -> tuple[str, int, int]:
    try:
        return parse_region(text)
    except ValueError as error:
        raise ValueError(f"entry {number}: {error}") from None


class _Section(BaseModel):
    # An error names the key and never the value: a secret may be pasted in by mistake.
    model_config = ConfigDict(
        extra="forbid", frozen=True, hide_input_in_errors=True, allow_inf_nan=False
    )


class InputConfig(_Section):
    sumstats: Path
    build: Literal["hg19", "hg38"]
    trait_type: TraitType
    n_total: float | None = Field(default=None, gt=0)
    case_fraction: float | None = Field(default=None, gt=0, lt=1)
    ancestry: str | None = None
    columns: dict[str, str] = {}
    # Largest share of the kept rows that may match the reference on the other strand only.
    # Strict, because "on" would otherwise be read as 1, which turns the check off.
    max_strand_flipped: float = Field(default=0.05, ge=0, le=1, strict=True)


class ReferenceConfig(_Section):
    genome: Path
    bundle: Path
    chain: Path | None = None


class LociConfig(_Section):
    p_threshold: float = Field(default=5e-8, gt=0, lt=1)
    window_kb: int = Field(default=500, gt=0)
    exclude_regions: list[str] = ["mhc"]
    max_loci: int = Field(default=300, ge=1)
    restrict_to: list[str] | None = None

    @field_validator("exclude_regions")
    @classmethod
    def _check_excluded(cls, value: list[str]) -> list[str]:
        for number, text in enumerate(value, 1):
            _parse_entry(number, text)
        return value

    @field_validator("restrict_to")
    @classmethod
    def _check_restricted(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        regions = sorted(
            (_parse_entry(number, text), number) for number, text in enumerate(value, 1)
        )
        for (_, start, end), number in regions:
            if end - start > _MAX_RESTRICT_BP:
                raise ValueError(f"entry {number}: the region is longer than 2 Mb")
        for ((chrom, _, end), one), ((next_chrom, next_start, _), other) in pairwise(regions):
            if chrom == next_chrom and next_start < end:
                raise ValueError(f"the regions of entries {one} and {other} overlap")
        return value


class FinemapConfig(_Section):
    method: Literal["abf", "susie_rss"] = "abf"
    w: Annotated[float, Field(gt=0)] | Literal["auto"] = "auto"
    credible_level: float = Field(default=0.95, gt=0, lt=1)
    ld_dir: Path | None = None


class PriorConfig(_Section):
    mode: Literal["uniform", "fixed", "eb"] = "fixed"
    ag_source: Literal["avi", "context_max"] = "avi"
    ridge_lambda: float = Field(default=1.0, ge=0)
    eb_include_lookup: bool = False


class ContextConfig(_Section):
    groups: list[str] | Literal["auto", "all"]

    @field_validator("groups")
    @classmethod
    def _check_groups(cls, value: list[str] | str) -> list[str] | str:
        if not value:
            raise ValueError('groups must name at least one group, or be "auto" or "all"')
        return value


class SequenceConfig(_Section):
    backend: Literal["atlas", "live", "none"] = "atlas"
    scope: Literal["candidates", "all"] = "candidates"
    candidate_coverage: float = Field(default=0.999, gt=0, le=1)
    max_candidates_per_locus: int = Field(default=1000, ge=1)
    max_lookups: int = Field(default=60000, ge=1)  # every locus has a candidate
    max_workers: int = Field(default=10, ge=1)
    live_top_k: int = Field(default=100, ge=0)  # 0: no live analysis
    live_fill_max: int = Field(default=500, ge=0)  # 0: no live fill


class Thresholds(_Section):
    strong: float = Field(default=0.99, ge=0, le=1)
    impact: float = Field(default=0.9, ge=0, le=1)
    active: float = Field(default=0.5, ge=0, le=1)


class CardsConfig(_Section):
    min_pip: float = Field(default=0.1, ge=0, le=1)
    max_cards: int = Field(default=500, ge=0)
    thresholds: Thresholds = Thresholds()


class RuntimeConfig(_Section):
    out_dir: Path = Path("runs")
    cache_dir: Path = Path("cache")
    threads: int = Field(default=10, ge=1)
    seed: int = Field(default=20270101, ge=0)


class Config(_Section):
    input: InputConfig
    reference: ReferenceConfig
    loci: LociConfig = LociConfig()
    finemap: FinemapConfig = FinemapConfig()
    prior: PriorConfig = PriorConfig()
    context: ContextConfig
    sequence: SequenceConfig = SequenceConfig()
    cards: CardsConfig = CardsConfig()
    runtime: RuntimeConfig = RuntimeConfig()

    @model_validator(mode="after")
    def _check_chain(self) -> Self:
        if self.input.build == "hg19" and self.reference.chain is None:
            raise ValueError("reference.chain is required when input.build is hg19")
        return self


def load_config(path: Path) -> Config:
    """Read and validate a YAML config; raises ``pydantic.ValidationError``.

    Text that is not YAML is a ``ValueError`` with its place only: the message of the
    parser quotes the line.
    """
    text = path.read_text(encoding="utf-8")
    try:
        data: object = yaml.safe_load(text)
    except yaml.MarkedYAMLError as error:
        mark = error.problem_mark
        where = "" if mark is None else f" at line {mark.line + 1}, column {mark.column + 1}"
        raise ValueError(f"not valid YAML{where}") from None
    return Config.model_validate(data)


def resolved_yaml(cfg: Config) -> str:
    """The config with every default filled in, as YAML that ``load_config`` reads."""
    return yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


def config_hash(cfg: Config, sections: Sequence[str] | None = None) -> str:
    """SHA-256 of the config, or of the named top-level sections only."""
    data = cfg.model_dump(mode="json")
    if sections is not None:
        unknown = sorted(set(sections) - set(data))
        if unknown:
            raise ValueError(f"unknown config sections: {', '.join(unknown)}")
        data = {name: data[name] for name in sections}
    text = json.dumps(data, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
