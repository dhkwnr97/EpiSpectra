"""Write ``m0_golden/`` with the M0 code of commit 13f1b98.

``python -m tests.fixtures.make_m0_goldens`` from the repository root. The stored files
come from ``src/epispectra/m0/harmonize.py`` of commit 13f1b98, read with ``git show``.
"""

import hashlib
import json
import subprocess
import sys
import tempfile
import types
from pathlib import Path

from epispectra.m0.harmonize import Filters as CurrentFilters
from tests.fixtures.m0_golden import (
    CASES,
    GOLDEN_DIR,
    input_config,
    make_reference,
    missing_chromosome_error_genome,
    typed,
    write_input,
)

COMMIT = "13f1b98"


def old_harmonize() -> types.ModuleType:
    """The harmonize module as it was at ``COMMIT``."""
    source = subprocess.run(
        ["git", "show", f"{COMMIT}:src/epispectra/m0/harmonize.py"],
        capture_output=True,
        check=True,
        cwd=GOLDEN_DIR.parents[2],
    ).stdout.decode()
    module = types.ModuleType("m0_harmonize_golden")
    sys.modules[module.__name__] = module  # dataclasses looks it up
    exec(compile(source, f"{COMMIT}:harmonize.py", "exec"), module.__dict__)
    return module


def main() -> None:
    old = old_harmonize()
    assert CurrentFilters.__name__ == old.Filters.__name__
    GOLDEN_DIR.mkdir(exist_ok=True)
    meta: dict[str, object] = {}
    with tempfile.TemporaryDirectory() as temporary:
        directory = Path(temporary)
        genome, lifter = make_reference(directory)
        for name, case in CASES.items():
            path = write_input(case, directory, genome, lifter)
            cfg = input_config(case, path)
            filters = old.Filters(case.autosomes_only, case.min_maf, case.min_info)
            chain = lifter if case.build == "hg19" else None
            raw = old.read_sumstats(path, cfg.columns)
            tables = {"raw": raw}
            counts = {}
            tables["out"], counts["out"] = old.harmonize(raw, cfg, genome, chain, filters)
            if name == "hg19_autosomes":
                tables["typed"], counts["typed"] = old.harmonize(
                    typed(raw), cfg, genome, chain, filters
                )
                try:
                    short = missing_chromosome_error_genome(directory)
                    old.harmonize(raw, cfg, short, chain, filters)
                except ValueError as error:
                    meta["missing_chromosome_error"] = str(error)
            for kind, table in tables.items():
                table.write_parquet(
                    GOLDEN_DIR / f"{name}.{kind}.parquet",
                    compression="zstd",
                    compression_level=22,
                )
            meta[name] = {
                "input_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "counts": counts,
            }
            print(name, {kind: table.height for kind, table in tables.items()}, counts["out"])
    (GOLDEN_DIR / "meta.json").write_text(
        json.dumps(meta, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
    )


if __name__ == "__main__":
    main()
