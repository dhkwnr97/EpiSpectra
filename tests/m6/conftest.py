"""The tables of two complete runs, and helpers that change one variant in them."""

import dataclasses
from pathlib import Path

import polars as pl
import pytest

from epispectra.config import Config, Thresholds
from epispectra.m0.refseq import RefGenome
from epispectra.m2 import lookup
from epispectra.m2.fake import FakeBackend, FakeLiveBackend
from epispectra.m6.cards import RunTables, load_run_tables
from epispectra.pipeline import run_pipeline
from tests.fixtures.mini_bundle import make_mini_bundle
from tests.fixtures.runs import with_patch
from tests.integration.conftest import genome_path, ld_locus, make_offline_cfg

__all__ = ["genome_path"]

# Every stage before m6, so that a defect of m6 cannot stop these fixtures.
_BEFORE = ("m0", "m1_bf", "m3", "m4", "m1_pass1", "m2_lookup", "m5", "m2_motifs", "m2_live")


@pytest.fixture(scope="session")
def base_cfg(
    tmp_path_factory: pytest.TempPathFactory, genome: RefGenome, genome_path: Path
) -> Config:
    """Four loci with four close candidates each, without a backend; group b_cell."""
    root = tmp_path_factory.mktemp("m6")
    mini = make_mini_bundle(root, genome)
    names = ("active_enhancer", "active_promoter", "linked_elsewhere", "cds")
    loci = [part for i, name in enumerate(names) for part in ld_locus(*mini.spots[name], i)]
    return with_patch(
        make_offline_cfg(root, genome, genome_path, mini, loci), loci={"window_kb": 50}
    )


@pytest.fixture(scope="session")
def fake_run(base_cfg: Config) -> Path:
    """The directory of a run with the fake backends, up to ``m2_live``."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(lookup, "make_backend", lambda cfg: FakeBackend())  # pyright: ignore[reportUnknownLambdaType]
        patch.setattr(lookup, "make_live", lambda cfg: FakeLiveBackend())  # pyright: ignore[reportUnknownLambdaType]
        return run_pipeline(with_patch(base_cfg, sequence={"backend": "atlas"}), _BEFORE)


@pytest.fixture(scope="session")
def no_backend_run(base_cfg: Config) -> Path:
    return run_pipeline(base_cfg, _BEFORE)


@pytest.fixture
def tables(fake_run: Path) -> RunTables:
    """The tables of ``fake_run``; a test may change its own copy."""
    return load_run_tables(fake_run, Thresholds())


@pytest.fixture
def tables_no_backend(no_backend_run: Path) -> RunTables:
    return load_run_tables(no_backend_run, Thresholds())


def top_variant(t: RunTables) -> str:
    """The variant with the largest PIP of the run."""
    return t.selected.sort("pip", "variant_id", descending=[True, False])["variant_id"][0]


def change(t: RunTables, **values: object) -> None:
    """Replace fields of ``t`` in place, for the tests that go on using the same object."""
    assert set(values) <= {field.name for field in dataclasses.fields(t)}
    for name, value in values.items():
        object.__setattr__(t, name, value)


def set_row(
    t: RunTables, table: str, where: pl.Expr, **values: object
) -> None:
    """Set columns of the rows of one table for which ``where`` holds; the types stay."""
    frame: pl.DataFrame = getattr(t, table)
    assert frame.filter(where).height > 0, table
    change(
        t,
        **{
            table: frame.with_columns(
                pl.when(where)
                .then(pl.lit(value, dtype=frame.schema[name]))
                .otherwise(pl.col(name))
                .alias(name)
                for name, value in values.items()
            )
        },
    )


def variant_with_z(t: RunTables, z: float) -> str:
    """The top variant, after its z is set to ``z``."""
    variant_id = top_variant(t)
    set_row(t, "m0", pl.col("variant_id") == variant_id, z=z)
    return variant_id


def planted(t: RunTables, *, quantile: float, ea_is_alt: bool | None, beta: float) -> str:
    """The top variant, after its largest accessibility quantile and its effect are set."""
    variant_id = top_variant(t)
    own = pl.col("variant_id") == variant_id
    set_row(t, "m0", own, ea_is_alt=ea_is_alt, beta=beta)
    top = pl.col("selected_by").str.split(",").list.contains("top_output")
    set_row(
        t, "tracks", own & top & (pl.col("output_type") == "accessibility"), quantile_score=quantile
    )
    return variant_id

