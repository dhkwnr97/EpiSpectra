"""A working directory for ``epispectra validate`` and two-cohort runs with the fake backend."""

import hashlib
from pathlib import Path

import numpy as np
import polars as pl
import yaml
from click.testing import Result
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.config import Config, load_config, resolved_yaml
from epispectra.core.theta import prespecified_theta, save_theta_frozen
from epispectra.pipeline import run_pipeline
from tests.fixtures.runs import with_patch

LOG = Path("design/v2/measurements/holdout_log.tsv")


def prepare(directory: Path, bundle: Path | None = None, **sections: object) -> None:
    """Write the frozen files, no record, and ``spec.yaml`` with ``sections``.

    With ``bundle`` the frozen files are those that it has, so that its runs pass the
    comparison with them.
    """
    log = directory / LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    save_theta_frozen(prespecified_theta(), directory / "theta_frozen.json", estimation=None)
    (directory / "ag_transform.json").write_bytes(b'{"schema": 1}\n')
    for name in ("theta_frozen.json", "ag_transform.json"):
        if bundle is not None and (bundle / name).is_file():
            (directory / name).write_bytes((bundle / name).read_bytes())
    spec = {
        "pre_registration": {
            "record": "decisions.md",
            "theta_frozen": "theta_frozen.json",
            "ag_transform": "ag_transform.json",
        },
        **sections,
    }
    (directory / "spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")


def validate(which: str, *extra: str) -> Result:
    """The command, in the current directory, with ``spec.yaml`` and ``--out out``."""
    args = ["validate", "--which", which, "--spec", "spec.yaml", "--out", "out", *extra]
    return CliRunner().invoke(app, args)


def table(name: str) -> pl.DataFrame:
    """A section of the report in ``out``."""
    return pl.read_csv(Path("out") / f"{name}.tsv", separator="\t")


def record() -> None:
    """Record the two frozen files of the current directory, which ``--holdout`` needs."""
    lines = [
        f"{name} {hashlib.sha256(Path(name).read_bytes()).hexdigest()}"
        for name in ("theta_frozen.json", "ag_transform.json")
    ]
    Path("decisions.md").write_text("\n".join(lines), encoding="utf-8")


def move_bundle(run_dir: Path) -> None:
    """Make the config of the run name a bundle that is not there."""
    path = run_dir / "config.resolved.yaml"
    cfg = with_patch(load_config(path), reference={"bundle": run_dir / "no_bundle"})
    path.write_text(resolved_yaml(cfg), encoding="utf-8")


def noisy_run(cfg: Config, directory: Path, seed: int) -> Path:
    """A run of ``cfg`` on its summary statistics with noise on every effect."""
    directory.mkdir(parents=True, exist_ok=True)
    stats = pl.read_csv(cfg.input.sumstats, separator="\t")
    noise = np.random.default_rng(seed).normal(0.0, 1.0, stats.height)
    noisy = directory / "sumstats.tsv"
    stats.with_columns(
        beta=pl.col("beta") + pl.Series(noise) * pl.col("standard_error")
    ).write_csv(noisy, separator="\t")
    return run_pipeline(
        with_patch(cfg, input={"sumstats": noisy}, runtime={"out_dir": directory / "runs"})
    )
