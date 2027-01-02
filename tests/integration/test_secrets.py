# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# pyright: reportUnknownLambdaType=false
"""The API key stays off the disk, and ``panel fit`` never asks a backend."""

from pathlib import Path

import pytest

from epispectra.m0.refseq import RefGenome
from epispectra.m2 import lookup
from epispectra.m2.fake import FakeBackend
from epispectra.panel.traits import TRAIT_COLUMNS
from epispectra.pipeline import run_pipeline
from tests.fixtures.mini_bundle import MiniBundle
from tests.panel.conftest import write_sumstats


@pytest.fixture
def panel_cli_args(
    tmp_path: Path, genome: RefGenome, genome_path: Path, mini: MiniBundle
) -> list[str]:
    """The options of ``panel fit`` for a panel of one trait."""
    sumstats = tmp_path / "panel_sumstats"
    sumstats.mkdir()
    write_sumstats(genome, sumstats / "a.tsv")
    row = dict.fromkeys(TRAIT_COLUMNS, "x") | {
        "trait_id": "a",
        "ancestry": "EAS",
        "context_groups": "b_cell",
        "trait_type": "quantitative",
        "n_total": "100000",
        "case_fraction": "",
        "build": "GRCh38",
    }
    traits = tmp_path / "traits.tsv"
    traits.write_bytes(("\t".join(TRAIT_COLUMNS) + "\n" + "\t".join(row.values()) + "\n").encode())
    controls = tmp_path / "controls.tsv"
    controls.write_bytes(b"chrom\tstart\tend\tname\nchr1\t900000\t1100000\tcontrol\n")
    options = {
        "--traits": traits,
        "--sumstats-dir": sumstats,
        "--bundle": mini.root,
        "--genome": genome_path,
        "--controls": controls,
        "--reference-trait": "sle",
        "--out": tmp_path / "panel_out",
    }
    return [word for key, value in options.items() for word in (key, str(value))]


def test_fake_key_never_reaches_disk(fake_cfg, monkeypatch):          # spec test 11
    monkeypatch.setenv("ALPHAGENOME_API_KEY", "FAKE-KEY-9d1c")
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: FakeBackend())
    rd = run_pipeline(fake_cfg)
    for root in (rd, fake_cfg.runtime.cache_dir):
        for f in Path(root).rglob("*"):
            assert f.is_dir() or b"FAKE-KEY-9d1c" not in f.read_bytes(), f


def test_panel_fit_makes_no_backend_calls(panel_cli_args, cli, monkeypatch):   # spec test 19
    fb = FakeBackend(); monkeypatch.setattr(lookup, "make_backend", lambda cfg: fb)  # noqa: E702
    assert cli(["panel", "fit", *panel_cli_args]).exit_code in (0, 1) and fb.calls == 0


def test_a_key_in_an_error_of_the_backend_reaches_no_file(fake_cfg, monkeypatch, capsys):
    key = "FAKE-KEY-9d1c"
    monkeypatch.setenv("ALPHAGENOME_API_KEY", key)

    class Refuses(FakeBackend):
        def score_variants(self, variant_ids):
            raise RuntimeError(f"refused {key}")

    monkeypatch.setattr(lookup, "make_backend", lambda cfg: Refuses())
    with pytest.raises(RuntimeError):
        run_pipeline(fake_cfg)
    for root in (fake_cfg.runtime.out_dir, fake_cfg.runtime.cache_dir):
        for f in Path(root).rglob("*"):
            assert f.is_dir() or key.encode() not in f.read_bytes(), f
    assert key not in capsys.readouterr().err
