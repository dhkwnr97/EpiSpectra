"""Panel traits and synthetic summary statistics shared by the panel tests."""

from pathlib import Path

import pytest

from epispectra.bundle.reader import Bundle
from epispectra.m0.refseq import RefGenome
from epispectra.panel.traits import PanelTrait
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.sumstats import SynthLocus, synth_sumstats

# chr1: the first locus lies in the control window of the tests; chr8 and chr22 are held out.
LOCI = (
    SynthLocus("chr1", 1_000_000, 8.0),
    SynthLocus("chr1", 2_500_000, -8.5),
    SynthLocus("chr1", 3_600_000, 7.5),
    SynthLocus("chr2", 1_000_000, 9.0),
    SynthLocus("chr2", 2_500_000, -7.0),
    SynthLocus("chr8", 1_000_000, 9.5),
    SynthLocus("chr22", 1_000_000, 9.5),
)
CONTROL = ("chr1", 900_000, 1_100_000)


def make_trait(trait_id: str = "t0", **changes: object) -> PanelTrait:
    values: dict[str, object] = {
        "trait_id": trait_id,
        "trait_name": f"Trait {trait_id}",
        "ancestry": "EAS",
        "accession": "GCST000000",
        "url": "http://example.org/x",
        "license": "CC0 1.0",
        "trait_type": "quantitative",
        "n_total": 100_000.0,
        "case_fraction": None,
        "build": "hg38",
        "context_groups": ("b_cell",),
        "group_rationale": "synthetic",
        "reference_doi": "10.0/x",
    }
    return PanelTrait(**(values | changes))  # pyright: ignore[reportArgumentType]


def write_sumstats(genome: RefGenome, path: Path, seed: int = 0) -> Path:
    synth_sumstats(genome, LOCI, seed=seed).write_csv(path, separator="\t")
    return path


@pytest.fixture
def panel_inputs(tmp_path: Path, genome: RefGenome, mini: MiniBundle) -> dict[str, object]:
    """The keyword arguments of ``build_trait_batch`` but the excluded windows."""
    return {
        "trait": make_trait(),
        "sumstats": write_sumstats(genome, tmp_path / "t0.tsv"),
        "bundle": Bundle(mini.root),
        "genome": genome,
        "lifter": None,
    }
