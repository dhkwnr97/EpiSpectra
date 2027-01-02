"""One run of the installed ``epispectra`` command on synthetic data (CI job ``package``).

Run it in an environment that holds the built wheel. The synthetic bundle, genome and summary
statistics are those of the tests, taken from the checkout; the package is not: the script
fails if ``epispectra`` is imported from inside the checkout.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import epispectra

ROOT = Path(__file__).resolve().parents[2]


def missing_outputs(run_dir: Path) -> list[str]:
    """What the run lacks of a locus, a mechanism card and a locus report."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    reports = [p for p in (run_dir / "reports").glob("*.md") if p.name != "summary.md"]
    found = {
        "a locus": bool(manifest.get("n_loci")),
        "a mechanism card": any((run_dir / "cards").glob("*/*.json")),
        "a locus report": bool(reports),
    }
    return [name for name, there in found.items() if not there]


def main() -> int:
    package = Path(epispectra.__file__).resolve()
    print(f"epispectra.__file__: {package}")
    command = shutil.which("epispectra")
    if package.is_relative_to(ROOT) or command is None:
        print("Error: the installed wheel is not what runs", file=sys.stderr)
        return 1

    sys.path.append(str(ROOT))  # for tests/fixtures; it holds no package named epispectra
    from tests.fixtures.genome import make_genome
    from tests.fixtures.mini_bundle import make_mini_bundle
    from tests.fixtures.sumstats import SynthLocus, synth_sumstats

    from epispectra.config import (
        Config,
        ContextConfig,
        InputConfig,
        ReferenceConfig,
        RuntimeConfig,
        SequenceConfig,
        resolved_yaml,
    )
    from epispectra.m0.refseq import RefGenome

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        work = Path(scratch)
        fasta = make_genome(work)
        genome = RefGenome(fasta)
        loci = (SynthLocus("chr1", 800_000, 8.0), SynthLocus("chr2", 2_000_000, 9.0))
        sumstats = work / "sumstats.tsv"
        synth_sumstats(genome, loci).write_csv(sumstats, separator="\t")
        cfg = Config(
            input=InputConfig(
                sumstats=sumstats, build="hg38", trait_type="quantitative", n_total=100_000
            ),
            reference=ReferenceConfig(genome=fasta, bundle=make_mini_bundle(work, genome).root),
            context=ContextConfig(groups=["b_cell"]),
            sequence=SequenceConfig(backend="none"),
            runtime=RuntimeConfig(out_dir=work / "runs", cache_dir=work / "cache"),
        )
        config = work / "config.yaml"
        config.write_text(resolved_yaml(cfg), encoding="utf-8")
        result = subprocess.run(
            [command, "run", str(config)], cwd=work, capture_output=True, text=True, check=False
        )
        print(result.stdout + result.stderr)
        if result.returncode != 0:
            return result.returncode
        missing = missing_outputs(Path(result.stdout.strip().splitlines()[-1]))
        if missing:
            print(f"Error: the run lacks {', '.join(missing)}", file=sys.stderr)
            return 1
        print("the run kept a locus and wrote a mechanism card and a locus report")
        return 0


if __name__ == "__main__":
    sys.exit(main())
