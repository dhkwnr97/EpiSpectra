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
from typing import Literal, Self

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from epispectra.core.abf import TraitType

MHC: tuple[str, int, int] = ("chr6", 25_000_000, 34_000_000)  # BED

_REGION = re.compile(r"(chr[0-9A-Za-z]+):([0-9]+)-([0-9]+)")
_MAX_RESTRICT_BP = 2_000_000


def parse_region(text: str) -> tuple[str, int, int]:
    """Turn ``"mhc"`` or ``"chr1:1000001-1500000"`` into a BED interval.

    The written form is 1-based with both ends included; the result is 0-based and
    half-open.
    """
    if text == "mhc":
        return MHC
    match = _REGION.fullmatch(text)
    if match is None:
        raise ValueError(f'region {text!r} is neither "mhc" nor of the form chr1:1000001-1500000')
    first, last = int(match[2]), int(match[3])
    if not 1 <= first <= last:
        raise ValueError(f"region {text!r} must satisfy 1 <= start <= end")
    return match[1], first - 1, last


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class InputConfig(_Section):
    sumstats: Path
    build: Literal["hg19", "hg38"]
    trait_type: TraitType
    n_total: float | None = None
    case_fraction: float | None = Field(default=None, gt=0, lt=1)
    ancestry: str | None = None
    columns: dict[str, str] = {}
    # Largest share of the kept rows that may match the reference on the other strand only.
    max_strand_flipped: float = Field(default=0.05, ge=0, le=1)


class ReferenceConfig(_Section):
    genome: Path
    bundle: Path
    chain: Path | None = None


class LociConfig(_Section):
    p_threshold: float = 5e-8
    window_kb: int = 500
    exclude_regions: list[str] = ["mhc"]
    max_loci: int = 300
    restrict_to: list[str] | None = None

    @field_validator("exclude_regions")
    @classmethod
    def _check_excluded(cls, value: list[str]) -> list[str]:
        for text in value:
            parse_region(text)
        return value

    @field_validator("restrict_to")
    @classmethod
    def _check_restricted(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return value
        regions = sorted((parse_region(text), text) for text in value)
        for (_, start, end), text in regions:
            if end - start > _MAX_RESTRICT_BP:
                raise ValueError(f"restrict_to region {text!r} is longer than 2 Mb")
        for ((chrom, _, end), text), ((next_chrom, next_start, _), next_text) in pairwise(regions):
            if chrom == next_chrom and next_start < end:
                raise ValueError(f"restrict_to regions {text!r} and {next_text!r} overlap")
        return value


class FinemapConfig(_Section):
    method: Literal["abf", "susie_rss"] = "abf"
    w: float | Literal["auto"] = "auto"
    credible_level: float = 0.95
    ld_dir: Path | None = None


class PriorConfig(_Section):
    mode: Literal["uniform", "fixed", "eb"] = "fixed"
    ag_source: Literal["avi", "context_max"] = "avi"
    ridge_lambda: float = 1.0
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
    max_candidates_per_locus: int = 1000
    max_lookups: int = 60000
    max_workers: int = 10
    live_top_k: int = 100
    live_fill_max: int = 500


class Thresholds(_Section):
    strong: float = 0.99
    impact: float = 0.9
    active: float = 0.5


class CardsConfig(_Section):
    min_pip: float = Field(default=0.1, ge=0, le=1)
    max_cards: int = Field(default=500, ge=0)
    thresholds: Thresholds = Thresholds()


class RuntimeConfig(_Section):
    out_dir: Path = Path("runs")
    cache_dir: Path = Path("cache")
    threads: int = 10
    seed: int = 20270101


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
    """Read and validate a YAML config; raises ``pydantic.ValidationError``."""
    return Config.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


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
