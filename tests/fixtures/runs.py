"""Helpers for tests that run the whole pipeline."""

from pathlib import Path
from typing import Any, NoReturn

from click.testing import Result

from epispectra.config import Config, resolved_yaml
from epispectra.pipeline import RunContext


def with_patch(cfg: Config, **sections: dict[str, Any]) -> Config:
    """A new config with the given keys of each section replaced."""
    data = cfg.model_dump()
    for name, patch in sections.items():
        data[name] = {**data[name], **patch}
    return Config.model_validate(data)


def write_yaml(directory: Path, cfg: Config) -> Path:
    """Write ``cfg`` to ``directory / "config.yaml"`` and return the path."""
    path = directory / "config.yaml"
    path.write_text(resolved_yaml(cfg), encoding="utf-8", newline="\n")
    return path


def last_run(res: Result) -> Path:
    """The run directory that a CLI call printed as its last line."""
    return Path(res.stdout.strip().splitlines()[-1])


def latest_run_dir(cfg: Config) -> Path:
    """The run directory of ``cfg.runtime.out_dir`` whose name sorts last."""
    return max(path for path in cfg.runtime.out_dir.iterdir() if path.is_dir())


def raising_stage(ctx: RunContext) -> NoReturn:
    """A stage that writes one of its files and then fails."""
    ctx.write_json("m4_links.parquet", {})
    raise RuntimeError("the stage failed")
