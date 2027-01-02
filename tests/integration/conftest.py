"""Configs of complete offline runs on synthetic data, and the command line runner."""

from collections.abc import Callable, Sequence
from pathlib import Path

import pytest
from click.testing import Result
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.config import (
    Config,
    ContextConfig,
    InputConfig,
    ReferenceConfig,
    RuntimeConfig,
    SequenceConfig,
)
from epispectra.m0.refseq import RefGenome
from epispectra.m2 import lookup
from epispectra.m2.fake import FakeBackend, FakeLiveBackend
from tests.fixtures.genome import make_genome
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.runs import with_patch, write_yaml
from tests.fixtures.sumstats import SynthLocus, synth_sumstats

# The loci of the ``synth_m0`` fixture; test_m0_table_is_the_synth_m0_fixture compares them.
_LOCI = (
    SynthLocus("chr1", 800_000, 8.0),
    SynthLocus("chr1", 3_000_000, -7.5),
    SynthLocus("chr2", 2_000_000, 9.0),
    SynthLocus("chr1", 2_000_000, -10.0),
    SynthLocus("chr2", 3_000_000, 7.0),
)


def _offline(
    tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle, loci: Sequence[SynthLocus]
) -> Config:
    sumstats = tmp_path / "sumstats.tsv"
    synth_sumstats(genome, loci).write_csv(sumstats, separator="\t")
    return Config(
        input=InputConfig(
            sumstats=sumstats, build="hg38", trait_type="quantitative", n_total=100_000
        ),
        reference=ReferenceConfig(genome=genome_path, bundle=mini.root),
        context=ContextConfig(groups=["b_cell"]),
        sequence=SequenceConfig(backend="none"),
        runtime=RuntimeConfig(out_dir=tmp_path / "runs", cache_dir=tmp_path / "cache"),
    )


@pytest.fixture(scope="session")
def genome_path(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A FASTA file with the sequences of ``genome`` and its index next to it."""
    path = make_genome(tmp_path_factory.mktemp("reference"))
    RefGenome(path)  # writes the index
    return path


@pytest.fixture
def planted() -> tuple[SynthLocus, ...]:
    """The loci of ``offline_cfg`` with their causal positions."""
    return _LOCI


@pytest.fixture
def offline_cfg(tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle) -> Config:
    """Five loci (three on chr1, two on chr2), no backend, group b_cell."""
    return _offline(tmp_path, genome, genome_path, mini, _LOCI)


@pytest.fixture
def offline_cfg_null(
    tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle
) -> Config:
    """The same run with summary statistics that hold no significant variant."""
    return _offline(tmp_path, genome, genome_path, mini, ())


@pytest.fixture
def fake_cfg(offline_cfg: Config) -> Config:
    """``offline_cfg`` with a backend, which a test replaces by ``FakeBackend``."""
    return with_patch(offline_cfg, sequence={"backend": "atlas"})


def _ld_locus(chrom: str, pos: int, number: int) -> list[SynthLocus]:
    """A lead variant at ``pos`` and three proxies with nearly its z, 3 to 9 kb away."""
    sign = -1.0 if number % 2 else 1.0
    proxies = [
        SynthLocus(chrom, pos + shift, sign * z, n_variants=1)
        for shift, z in ((-3_037, 6.6), (4_029, 6.8), (9_043, 6.5))
    ]
    return [SynthLocus(chrom, pos, sign * 7.0, n_variants=60, span=40_000), *proxies]


@pytest.fixture
def fake_cfg_60_loci(
    tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle
) -> Config:
    """60 loci, 18 each on chr1 and chr2 and 12 each on chr8 and chr22, with a backend.

    The leads lie 200 kb apart in cCREs of the synthetic bundle and their proxies between
    cCREs, so that each locus has several candidates and ``ctx_active`` marks the lead.
    The window is 50 kb, for 60 loci to fit into the synthetic genome.
    """
    counts = {"chr1": 18, "chr2": 18, "chr8": 12, "chr22": 12}
    places = [(chrom, 201_101 + 200_000 * i) for chrom, count in counts.items() for i in range(count)]
    loci = [part for i, (chrom, pos) in enumerate(places) for part in _ld_locus(chrom, pos, i)]
    cfg = _offline(tmp_path, genome, genome_path, mini, loci)
    return with_patch(cfg, sequence={"backend": "atlas"}, loci={"window_kb": 50})


@pytest.fixture
def with_fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    """``lookup.make_backend`` gives one ``FakeBackend``, which this returns.

    ``lookup.make_live`` gives a ``FakeLiveBackend``, so that no test depends on a key.
    """
    backend = FakeBackend()
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    monkeypatch.setattr(lookup, "make_live", lambda cfg: FakeLiveBackend())  # pyright: ignore[reportUnknownLambdaType]
    return backend


@pytest.fixture
def offline_cfg_path(tmp_path: Path, offline_cfg: Config) -> Path:
    return write_yaml(tmp_path, offline_cfg)


@pytest.fixture
def cli() -> Callable[[Sequence[str]], Result]:
    """Run the command line app in this process."""
    return lambda args: CliRunner().invoke(app, list(args))
