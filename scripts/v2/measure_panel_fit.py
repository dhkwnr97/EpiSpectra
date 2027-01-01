"""Time and peak memory of ``fit_panel`` on a synthetic panel of the real size.

``python scripts/v2/measure_panel_fit.py`` fits 20 traits of 150 loci with 3,000
variants each, with 200 bootstrap replicates. Run it from the repository root; it uses
the simulation of the tests. The peak comes from ``resource`` (Linux, macOS).
"""

import argparse
import resource
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from tests.fixtures.simulate import simulate_batch

from epispectra.panel import fit as fit_module

TRUE = {"ctx_active": 1.0, "e2g_linked": 0.4, "coding_splice": 2.0}


def peak_gb() -> float:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak * (1 if sys.platform == "darwin" else 1024) / 1e9


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--traits", type=int, default=20)
    parser.add_argument("--loci", type=int, default=150)
    parser.add_argument("--variants", type=int, default=3000)
    parser.add_argument("--boot", type=int, default=200)
    args = parser.parse_args()

    started = time.perf_counter()
    batches = {
        f"t{i:02d}": simulate_batch(args.loci, args.variants, TRUE, seed=i)
        for i in range(args.traits)
    }
    ancestry = {name: "EAS" if i % 2 else "EUR" for i, name in enumerate(batches)}
    held = sum(b.log_bf.nbytes + b.a.nbytes + b.offsets.nbytes for b in batches.values())
    print(
        f"simulated {args.traits * args.loci * args.variants:,} variants in "
        f"{time.perf_counter() - started:.0f} s; batches hold {held / 1e9:.2f} GB; "
        f"peak so far {peak_gb():.2f} GB",
        flush=True,
    )

    started = time.perf_counter()
    result = fit_module.fit_panel(batches, ancestry, n_boot=args.boot)
    print(
        f"fit_panel with {args.boot} replicates: {time.perf_counter() - started:.0f} s; "
        f"peak of the process {peak_gb():.2f} GB"
    )
    print({name: round(result.theta.values[name], 3) for name in TRUE}, result.theta.intervals)
    print(f"failed replicates: {result.n_boot_failed}")


if __name__ == "__main__":
    main()
