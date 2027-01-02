"""Configs of complete offline runs on synthetic data, and the command line runner."""

from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl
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
from tests.fixtures.mini_bundle import MiniBundle, make_mini_bundle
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


def make_offline_cfg(
    tmp_path: Path,
    genome: RefGenome,
    genome_path: Path,
    mini: MiniBundle,
    loci: Sequence[SynthLocus] = _LOCI,
) -> Config:
    """A run without a backend on synthetic summary statistics of ``loci``; group b_cell."""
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
    return make_offline_cfg(tmp_path, genome, genome_path, mini, _LOCI)


@pytest.fixture
def offline_cfg_null(
    tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle
) -> Config:
    """The same run with summary statistics that hold no significant variant."""
    return make_offline_cfg(tmp_path, genome, genome_path, mini, ())


@pytest.fixture
def fake_cfg(offline_cfg: Config) -> Config:
    """``offline_cfg`` with a backend, which a test replaces by ``FakeBackend``."""
    return with_patch(offline_cfg, sequence={"backend": "atlas"})


@pytest.fixture
def fake_cfg_long_indel(fake_cfg: Config, genome: RefGenome) -> Config:
    """``fake_cfg`` whose causal variant at chr1:2000000 is a deletion of 45 bp."""
    path, pos = fake_cfg.input.sumstats, 2_000_000
    ref = genome.fetch("chr1", pos - 1, pos + 45)
    here = (pl.col("chromosome") == 1) & (pl.col("base_pair_location") == pos)
    table = pl.read_csv(path, separator="\t")
    assert table.filter(here).height == 1
    table.with_columns(
        pl.when(here).then(pl.lit(ref[0])).otherwise("effect_allele").alias("effect_allele"),
        pl.when(here).then(pl.lit(ref)).otherwise("other_allele").alias("other_allele"),
    ).write_csv(path, separator="\t")
    return fake_cfg


def ld_locus(chrom: str, pos: int, number: int) -> list[SynthLocus]:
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
    loci = [part for i, (chrom, pos) in enumerate(places) for part in ld_locus(chrom, pos, i)]
    cfg = make_offline_cfg(tmp_path, genome, genome_path, mini, loci)
    return with_patch(cfg, sequence={"backend": "atlas"}, loci={"window_kb": 50})


@pytest.fixture
def perf_cfg(tmp_path: Path) -> Config:
    """300 loci with 250 variants of nearly equal z each, on 8 chromosomes of 20 Mb.

    The leads are 520 kb apart, 38 on a chromosome, so that no two loci merge. The credible
    sets would take all 75,000 variants, which the limit on the lookups cuts to 60,000.
    """
    fasta = make_genome(tmp_path, {f"chr{number}": 20_000_000 for number in range(1, 9)})
    genome = RefGenome(fasta)
    per_chrom, n_variants = 38, 250
    loci = [
        SynthLocus(f"chr{1 + i // per_chrom}", 300_000 + 520_000 * (i % per_chrom), 7.0, n_variants, 400_000)
        for i in range(300)
    ]
    cfg = make_offline_cfg(tmp_path, genome, fasta, make_mini_bundle(tmp_path, genome), loci)
    table = pl.read_csv(cfg.input.sumstats, separator="\t")
    # The rows of the loci come first, 250 for each. A lead keeps the largest z of its locus.
    row = pl.int_range(pl.len())
    z = 7.0 - 0.0001 * (row % n_variants)
    table.with_columns(
        beta=pl.when(row < len(loci) * n_variants)
        .then(z * pl.col("standard_error"))
        .otherwise("beta")
    ).write_csv(cfg.input.sumstats, separator="\t")
    return with_patch(cfg, sequence={"backend": "atlas"})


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
