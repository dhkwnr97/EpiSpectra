"""Project-wide pytest fixtures.

Keep this small: only fixtures used by ≥ 2 test modules belong here. Domain-
specific fixtures live next to their tests.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from epispectra.config import InputConfig
from epispectra.m0.harmonize import GWAS_SSF, harmonize
from epispectra.m0.refseq import RefGenome
from epispectra.schemas import M2_TRACKS
from epispectra.util.seeds import SEED, set_global_seed
from tests.fixtures.genome import make_genome
from tests.fixtures.mini_bundle import MiniBundle, make_mini_bundle
from tests.fixtures.sumstats import SynthLocus, synth_sumstats


@pytest.fixture(autouse=True)
def _seed_every_test() -> None:  # pyright: ignore[reportUnusedFunction]
    """Reset the global seed before every test for byte-level reproducibility."""
    set_global_seed(SEED)


@pytest.fixture(autouse=True)
def _no_real_api_key(  # pyright: ignore[reportUnusedFunction]
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No test but a ``live`` one sees the key of the person who runs it."""
    if request.node.get_closest_marker("live") is None:
        monkeypatch.delenv("ALPHAGENOME_API_KEY", raising=False)


@pytest.fixture
def tmp_data_root(tmp_path: Path) -> Path:
    """Disposable `epispectra_data/` root for tests that need on-disk paths."""
    root = tmp_path / "epispectra_data"
    (root / "raw").mkdir(parents=True)
    (root / "interim").mkdir()
    (root / "processed").mkdir()
    (root / "artifacts").mkdir()
    return root


@pytest.fixture(scope="session")
def genome(tmp_path_factory: pytest.TempPathFactory) -> RefGenome:
    """The synthetic reference genome, written once per session."""
    return RefGenome(make_genome(tmp_path_factory.mktemp("genome")))


@pytest.fixture
def mini(tmp_path: Path, genome: RefGenome) -> MiniBundle:
    """A synthetic annotation bundle of the test's own, which it may change."""
    return make_mini_bundle(tmp_path, genome)


@pytest.fixture
def ssf_cfg(tmp_path: Path) -> InputConfig:
    """An hg38 quantitative-trait input with GWAS-SSF column names."""
    return InputConfig(
        sumstats=tmp_path / "sumstats.tsv",
        build="hg38",
        trait_type="quantitative",
        n_total=100_000,
        columns=GWAS_SSF,
    )


@pytest.fixture
def synth_m0(genome: RefGenome, ssf_cfg: InputConfig) -> pl.DataFrame:
    """The ``M0_VARIANTS`` table of five synthetic loci on chr1 and chr2."""
    loci = [
        SynthLocus("chr1", 800_000, 8.0),
        SynthLocus("chr1", 3_000_000, -7.5),
        SynthLocus("chr2", 2_000_000, 9.0),
        SynthLocus("chr1", 2_000_000, -10.0),
        SynthLocus("chr2", 3_000_000, 7.0),
    ]
    names = {column: name for name, column in GWAS_SSF.items()}
    raw = synth_sumstats(genome, loci).rename(names)
    return harmonize(raw, ssf_cfg, genome, None)[0]


def variant_at(chrom: str, pos: int, ref: str = "A", alt: str = "C") -> pl.DataFrame:
    """A one-row ``M0_VARIANTS`` frame with the column types that M0 writes.

    ``ref`` is nominal: it is not checked against the genome.
    """
    row: dict[str, tuple[object, pl.DataType | type[pl.DataType]]] = {
        "variant_id": (f"{chrom}:{pos}:{ref}:{alt}", pl.String),
        "chrom": (chrom, pl.String),
        "pos": (pos, pl.Int64),
        "ref": (ref, pl.String),
        "alt": (alt, pl.String),
        "ea_is_alt": (True, pl.Boolean),
        "eaf": (0.3, pl.Float64),
        "beta": (0.01, pl.Float64),
        "se": (0.01, pl.Float64),
        "z": (1.0, pl.Float64),
        "v": (0.0001, pl.Float64),
        "n": (100_000.0, pl.Float64),
        "flags": ([], pl.List(pl.String)),
    }
    return pl.DataFrame(
        {name: [value] for name, (value, _) in row.items()},
        schema={name: dtype for name, (_, dtype) in row.items()},
    )


def frame(
    rows: Sequence[Mapping[str, object]] | None = None, **columns: Sequence[object]
) -> pl.DataFrame:
    """A polars frame from a list of row dicts or from one list per column.

    A key that a row lacks is null in that row.
    """
    if rows is not None:
        names = dict.fromkeys(name for row in rows for name in row)
        columns = {name: [row.get(name) for row in rows] for name in names}
    return pl.DataFrame(columns, strict=False)


def tracks_frame(rows: Sequence[tuple[object, ...]]) -> pl.DataFrame:
    """The ``m2_tracks`` rows of one variant, with the column types that M2 writes.

    A row is ``(output_type, biosample, quantile_score, in_context, selected_by[,
    target])``. Besides ``M2_TRACKS`` the table has ``target``.
    """
    schema: dict[str, type[pl.DataType]] = {
        **dict.fromkeys(M2_TRACKS, pl.String),
        "raw_score": pl.Float32,
        "quantile_score": pl.Float32,
        "in_context": pl.Boolean,
        "target": pl.String,
    }
    records: list[dict[str, object]] = []
    for i, row in enumerate(rows):
        output_type, biosample, quantile, in_context, selected_by, *target = row
        records.append(
            {
                "variant_id": "chr1:1:A:C",
                "output_type": output_type,
                "track_id": f"track{i}",
                "biosample": biosample,
                "assay": output_type,
                "raw_score": quantile,
                "quantile_score": quantile,
                "in_context": in_context,
                "selected_by": selected_by,
                "target": target[0] if target else None,
            }
        )
    return pl.DataFrame(records, schema=schema)


def write_cfg(directory: Path, **sections: dict[str, Any]) -> Path:
    """Write a minimal valid run config as YAML and return its path.

    Each keyword argument is a config section whose keys are written over the base
    ones. All paths are inside ``directory``; none of the input files is created.
    """
    config: dict[str, dict[str, Any]] = {
        "input": {
            "sumstats": str(directory / "sumstats.tsv"),
            "build": "hg38",
            "trait_type": "quantitative",
        },
        "reference": {
            "genome": str(directory / "genome.fa"),
            "bundle": str(directory / "bundle"),
        },
        "context": {"groups": ["b_cell"]},
        "runtime": {"out_dir": str(directory / "runs"), "cache_dir": str(directory / "cache")},
    }
    for name, patch in sections.items():
        config[name] = {**config.get(name, {}), **patch}
    path = directory / "config.yaml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    return path
