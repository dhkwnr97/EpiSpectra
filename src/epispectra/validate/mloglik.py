"""V6: the marginal likelihood per locus under the prior and under a uniform one (A7).

The statistic has two steps, because the candidates of a locus were chosen with the local
prior. A prior normalised over the candidates alone is biased downwards: the informative
one puts more of its mass on them than the uniform one does. So, for each locus, with W
the window (every variant, local annotations) and C the candidates (all annotations):

- ``part1 = lm_W(theta_loc) - lm_W(0)``: the local weights, on the whole window,
- ``part2 = lm_C(theta) - lm_C(theta with lookup weights 0)``: the lookup weights given
  the local ones, on the candidates,

and ``fixed_vs_uniform = part1 + part2``. This is the difference on the whole window when
a variant outside the candidates gets the average lookup factor of the candidates of its
locus, weighted as in ``part2``. lm is the log marginal likelihood of a locus.
"""

import json
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra.core.eb import LocusBatch, log_marginals, start_offsets
from epispectra.core.theta import LOCAL, LOOKUP, Theta
from epispectra.m1.finemap import join_local, locus_slices
from epispectra.m5.estimate import candidate_batch, window_batch
from epispectra.m5.integrate import assemble_annotations
from epispectra.m6.notice import has_backend
from epispectra.panel.traits import HOLDOUT_CHROMS
from epispectra.validate.report import InputLoader, ItemResult

_Floats = NDArray[np.float64]
_QUANTILES = (2.5, 97.5)
EB_ROW = "eb_vs_uniform_holdout"
_N_BOOT = 2000
_SEED = 20270101
_CRITERION = (
    "lower 95% end of the two-step mean log marginal likelihood difference, fixed - uniform, "
    "is at least 0"
)
# What the rows of the table are, for the reader of the report.
_ROW_NOTES = (
    "fixed_vs_uniform is a two-step value: the local weights against the uniform prior on the "
    "whole window (local_vs_uniform_window) plus the lookup weights given the local ones on the "
    "candidates (lookup_given_local_candidates).",
    "It approximates the difference on the whole window, which cannot be computed because only "
    "candidates have lookup scores. In a simulation with every lookup known it was within 0.02 "
    "nats per locus of that difference.",
    "fixed_vs_uniform_candidates normalises both priors over the candidates, as the comparison "
    "was first defined. The selection of the candidates biases it downwards, so it is reported "
    "without a verdict.",
)
_EB_NOTE = "The row uses the weights that the run estimated, whatever these decisions were."
_SCHEMA: dict[str, type[pl.DataType]] = {
    "comparison": pl.String,
    "mean_diff": pl.Float64,
    "ci_low": pl.Float64,
    "ci_high": pl.Float64,
    "n_loci": pl.Int64,
}


def read_run_record(run_dir: Path) -> dict[str, Any]:
    """``m5_theta.json`` of the run: its mode, backend and weights."""
    data: object = json.loads((run_dir / "m5_theta.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("m5_theta.json does not hold a JSON object")
    return cast(dict[str, Any], data)


def batches_from_run(
    run_dir: Path, loader: InputLoader | None = None
) -> tuple[LocusBatch, LocusBatch, list[str]]:
    """The candidates (``ANNOTATIONS``), the windows (``LOCAL``) and each locus's chromosome.

    Both batches hold the same loci in the same order. The annotation values are those of
    stage m5, with what stands in for a missing score. The tables are read through
    ``loader``, without one with the loci of chr8 and chr22 dropped.
    """
    read = (loader or InputLoader()).table
    backend = read_run_record(run_dir)["backend"]
    variants = read(run_dir / "m1_variants.parquet")
    loci = read(run_dir / "m1_loci.parquet")
    local = join_local(read(run_dir / "m3_context.parquet"), read(run_dir / "m4_variant.parquet"))
    m2_variant = None if backend == "none" else read(run_dir / "m2_variant.parquet")

    window = window_batch(variants, local)
    is_candidate = variants["is_candidate"].to_numpy()
    annot = assemble_annotations(variants.filter("is_candidate"), local, m2_variant)
    cand = candidate_batch(window, is_candidate, annot)
    chrom_of = dict(loci.select("locus_id", "chrom").iter_rows())
    locus_ids = list(locus_slices(variants))  # the order of both batches
    if set(locus_ids) != set(chrom_of):
        raise ValueError("m1_variants.parquet and m1_loci.parquet do not hold the same loci")
    return cand, window, [chrom_of[locus_id] for locus_id in locus_ids]


def _marginals(
    batch: LocusBatch, values: Mapping[str, float], zero: Collection[str] = ()
) -> _Floats:
    """lm of each locus under the weights ``values``, those named in ``zero`` set to 0.

    The weights are taken by the names of the batch; a name that it lacks is ignored.
    """
    theta = np.array([0.0 if name in zero else values[name] for name in batch.names])
    return log_marginals(theta, batch)


def _two_step(
    cand: LocusBatch, window: LocusBatch, values: Mapping[str, float]
) -> tuple[_Floats, _Floats]:
    part1 = _marginals(window, values, LOOKUP) - _marginals(window, values, window.names)
    part2 = _marginals(cand, values) - _marginals(cand, values, LOOKUP)
    return part1, part2


def per_locus_differences(cand: LocusBatch, window: LocusBatch, theta: Theta) -> dict[str, _Floats]:
    """The value of each locus behind every row of ``v6_table`` but that of the estimate."""
    if cand.n_loci != window.n_loci:
        raise ValueError(
            f"the candidate and window batches hold {cand.n_loci} and {window.n_loci} loci"
        )
    values = theta.values
    part1, part2 = _two_step(cand, window, values)
    plain = _two_step(cand, window, {**values, "ag_x_ctx": 0.0})
    return {
        "fixed_vs_uniform": part1 + part2,
        "local_vs_uniform_window": part1,
        "lookup_given_local_candidates": part2,
        "fixed_vs_uniform_candidates": _marginals(cand, values)
        - _marginals(cand, values, cand.names),
        "fixed_no_interaction_vs_uniform": plain[0] + plain[1],
    }


def _bootstrap_means(differences: Sequence[_Floats], n_boot: int, seed: int) -> list[_Floats]:
    """The mean of each of ``differences`` in every replicate.

    A replicate draws the loci once, with replacement, for all of them.
    """
    n = differences[0].size
    rng = np.random.default_rng(seed)
    means = np.empty((len(differences), n_boot))
    for b in range(n_boot):
        drawn = rng.integers(0, n, n)
        means[:, b] = [d[drawn].mean() for d in differences]
    return list(means)


def _rows(differences: Mapping[str, _Floats], n_boot: int, seed: int) -> list[tuple[Any, ...]]:
    n = next(iter(differences.values())).size
    if n == 0:
        return [(name, None, None, None, 0) for name in differences]
    replicates = _bootstrap_means(list(differences.values()), n_boot, seed)
    rows: list[tuple[Any, ...]] = []
    for (name, d), means in zip(differences.items(), replicates, strict=True):
        low, high = (float(v) for v in np.percentile(means, _QUANTILES))
        rows.append((name, float(d.mean()), low, high, n))
    return rows


def _take(batch: LocusBatch, keep: NDArray[np.bool_]) -> LocusBatch:
    sizes = np.diff(batch.offsets)
    rows = np.repeat(keep, sizes)
    return LocusBatch(batch.log_bf[rows], batch.a[rows], start_offsets(sizes[keep]), batch.names)


def v6_table(
    cand: LocusBatch,
    window: LocusBatch,
    chroms: Sequence[str],
    theta_fixed: Theta,
    theta_eb: Theta | None = None,
    n_boot: int = 2000,
    seed: int = 20270101,
) -> pl.DataFrame:
    """``comparison``, ``mean_diff``, ``ci_low``, ``ci_high``, ``n_loci``.

    ``mean_diff`` is the mean over loci and the interval its percentile locus bootstrap.
    ``chroms`` is the chromosome of each locus. With ``theta_eb`` there is one more row,
    the two-step value of the estimate on the loci of ``HOLDOUT_CHROMS`` only; it holds
    nulls if there is none.
    """
    differences = per_locus_differences(cand, window, theta_fixed)
    if len(chroms) != window.n_loci:
        raise ValueError(f"{len(chroms)} chromosomes for {window.n_loci} loci")
    rows = _rows(differences, n_boot, seed)
    if theta_eb is not None:
        held_out = np.array([chrom in HOLDOUT_CHROMS for chrom in chroms], dtype=np.bool_)
        part1, part2 = (
            _two_step(_take(cand, held_out), _take(window, held_out), theta_eb.values)
            if held_out.any()
            else (np.zeros(0), np.zeros(0))
        )
        rows += _rows({EB_ROW: part1 + part2}, n_boot, seed)
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row")


def a7_entry(table: pl.DataFrame, holdout: bool, backend: str) -> dict[str, object]:
    """The verdict of A7 from ``v6_table``, with the loci that it is about."""
    row = table.row(by_predicate=pl.col("comparison") == "fixed_vs_uniform", named=True)
    low = row["ci_low"]
    verdict = "not evaluable" if low is None else "pass" if low >= 0 else "fail"
    entry: dict[str, object] = {
        "criterion": _CRITERION,
        "verdict": verdict,
        "scope": "all loci" if holdout else f"loci outside {' and '.join(HOLDOUT_CHROMS)}",
        "n_loci": row["n_loci"],
        "backend of the run": backend,
    }
    if low is None:
        return entry | {"reason": "the run has no locus that may be read"}
    return entry | {"mean_diff": row["mean_diff"], "ci_low": low, "ci_high": row["ci_high"]}


def _estimate(record: Mapping[str, Any]) -> Theta | None:
    """The weights that a run of mode "eb" estimated, also if it did not use them.

    The lookup weights are estimated only with ``prior.eb_include_lookup``; else, and
    for the run without a backend, they are those of the run. None without an estimate.
    """
    fit, lookup = record.get("fit"), record.get("lookup")
    if fit is None:
        return None
    values = {**record["theta"], **fit["theta"]}
    if lookup is not None:
        values |= lookup["fit"]["theta"]
    return Theta(values=values, source={}, version="eb")


def _decision(step: Mapping[str, Any]) -> str:
    reason = step["reason"]
    return f"used {step['used']}" + (f" ({reason})" if reason else "")


def run_v6(
    run_dir: Path, loader: InputLoader, theta: Theta, bundle_notes: Mapping[str, str]
) -> ItemResult:
    """V6 on the run directory of a finished run.

    ``bundle_notes`` are notes about the files of the bundle and the pre-registered ones.
    """
    record = read_run_record(run_dir)
    mode, backend = record["mode"], record["backend"]
    cand, window, chroms = batches_from_run(run_dir, loader)
    theta_eb = _estimate(record) if mode == "eb" and loader.holdout else None
    table = v6_table(cand, window, chroms, theta, theta_eb, _N_BOOT, _SEED)

    notes: dict[str, object] = {
        **{f"note {i}": text for i, text in enumerate(_ROW_NOTES, 1)},
        **bundle_notes,
        "mode of the run": mode,
        "backend of the run": backend,
        "bundle version of the run": record["bundle_version"],
        "loci": window.n_loci,
        "weights (theta_fixed)": theta.version,
        "bootstrap replicates": _N_BOOT,
        "seed": _SEED,
    }
    if mode == "fixed":  # the candidates were chosen with the local weights of the run
        names = LOCAL if backend == "none" else theta.values
        same = all(record["theta"][name] == theta.values[name] for name in names)
        notes["weights of the run equal theta_fixed"] = "yes" if same else "no"
    # The held-out loci took part in this choice, so it is quoted only with them open.
    if mode == "eb" and loader.holdout:
        notes["decision of the run, local step"] = _decision(record)
        if record["lookup"] is not None:
            notes["decision of the run, lookup step"] = _decision(record["lookup"])
        if theta_eb is None:
            notes["estimate of the run"] = "none was made"
        else:
            notes["note on eb_vs_uniform_holdout"] = _EB_NOTE
    loci = loader.table(run_dir / "m5_loci.parquet")
    if "excluded_mass_bound" in loci.columns:
        largest = cast("float | None", loci["excluded_mass_bound"].max())
        notes["largest excluded_mass_bound"] = None if largest is None else f"{largest:.6g}"

    return ItemResult(
        sections={
            "v6_loglik": table,
            "v6_notes": pl.DataFrame(
                {
                    "key": list(notes),
                    "value": ["" if v is None else str(v) for v in notes.values()],
                }
            ),
        },
        acceptance={"A7": a7_entry(table, loader.holdout, backend)},
        ag_output=has_backend(backend),
    )
