"""Write the result of the panel estimation: the weights, a report and two tables."""

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Literal

import jinja2
import polars as pl

from epispectra import __version__
from epispectra.core.theta import LOCAL, LOOKUP, save_theta_frozen
from epispectra.m0.harmonize import REASONS
from epispectra.panel.fit import M0Counts, PanelFit
from epispectra.panel.traits import (
    EST_CHROMS,
    MIN_LOCI,
    MIN_LOCI_PER_TRAIT,
    MIN_TRAITS,
    REQUIRED_ANCESTRY,
    TRAIT_COLUMNS,
    VAL_CHROMS,
    PanelTrait,
)

_BUILD_NAMES = {"hg19": "GRCh37", "hg38": "GRCh38"}
_COUNT_COLUMNS = ("rows_read", "rows_kept", *REASONS, "strand_flipped")


def _num(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{value:.4f}"


def _cell(text: str) -> str:
    return text.replace("|", "\\|")


def _counted(counts: M0Counts | None) -> list[str]:
    """The cells of ``_COUNT_COLUMNS``, empty if there are no counts."""
    if counts is None:
        return [""] * len(_COUNT_COLUMNS)
    dropped = [counts.dropped.get(reason, 0) for reason in REASONS]
    values = [counts.rows_read, counts.rows_kept, *dropped, counts.strand_flipped]
    return [str(value) for value in values]


def _write(path: Path, text: str) -> None:
    path.write_text(text, encoding="utf-8", newline="\n")


def _field(trait: PanelTrait, name: str) -> str:
    if name == "build":
        return _BUILD_NAMES[trait.build]
    if name == "context_groups":
        return ";".join(trait.context_groups)
    value = getattr(trait, name)
    if value is None:
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _tsv(header: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    return "".join("\t".join(row) + "\n" for row in [header, *rows])


def write_panel_outputs(
    fit: PanelFit,
    traits: Sequence[PanelTrait],
    validation: pl.DataFrame,
    out_dir: Path,
    *,
    violations: Sequence[str] | None = None,
    reference_trait: str | None = None,
    file_builds: Mapping[str, Literal["hg19", "hg38"]] | None = None,
    traits_file: Path | None = None,
    m0_counts: Mapping[str, M0Counts] | None = None,
) -> None:
    """Write ``theta_frozen.json``, ``panel_report.md``, ``panel_traits.tsv``, ``per_trait.tsv``.

    ``traits`` may hold more than the panel; only the traits of ``fit`` are written.
    ``violations`` is the result of ``check_panel_conditions``, None if it was not run.
    ``file_builds`` holds the traits whose ``<trait_id>.yaml`` states the build of the
    file; for the others the build of the traits table was used. ``traits_file`` is the
    table that ``traits`` was read from; ``panel_traits.tsv`` is not written onto it.
    ``m0_counts`` holds what harmonisation did with the rows of each trait's file.
    """
    used = sorted((t for t in traits if t.trait_id in fit.n_loci), key=lambda t: t.trait_id)
    unknown = sorted(set(fit.n_loci) - {t.trait_id for t in used})
    if unknown:
        raise ValueError(f"no trait description for: {', '.join(unknown)}")
    out_dir.mkdir(parents=True, exist_ok=True)
    n_loci = sum(fit.n_loci.values())
    save_theta_frozen(
        fit.theta,
        out_dir / "theta_frozen.json",
        estimation={
            "chromosomes": list(EST_CHROMS),
            "objective": fit.fit.objective,
            "converged": fit.fit.converged,
            "multiple_optima": fit.fit.multiple_optima,
            "n_traits": len(used),
            "n_loci": n_loci,
            "ridge_lambda": fit.ridge_lambda,
            "n_boot": len(fit.boot) + fit.n_boot_failed,
            "n_boot_failed": fit.n_boot_failed,
            "seed": fit.seed,
            "code_version": __version__,
        },
    )

    stated = file_builds or {}
    builds = {
        t.trait_id: (
            _BUILD_NAMES[stated.get(t.trait_id, t.build)],
            f"{t.trait_id}.yaml" if t.trait_id in stated else "traits table",
        )
        for t in used
    }
    counted = {t.trait_id: _counted((m0_counts or {}).get(t.trait_id)) for t in used}
    intervals = fit.theta.intervals or {}
    environment = jinja2.Environment(
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
        undefined=jinja2.StrictUndefined,
        autoescape=False,  # Markdown, not HTML
    )
    environment.filters["num"] = _num
    environment.filters["cell"] = _cell
    template = resources.files("epispectra.panel") / "templates" / "panel_report.md.j2"
    ranges: list[tuple[str, float, float]] = []
    for name in LOCAL:
        found = [v[name] for v in fit.leave_one_out.values() if not math.isnan(v[name])]
        ranges.append((name, min(found, default=math.nan), max(found, default=math.nan)))
    report = environment.from_string(template.read_text(encoding="utf-8")).render(
        local=LOCAL,
        builds=builds,
        count_columns=_COUNT_COLUMNS,
        counted=counted,
        estimates=[(n, fit.theta.values[n], *intervals[n]) for n in LOCAL],
        lookup=[(n, fit.theta.values[n]) for n in LOOKUP],
        fit=fit,
        n_traits=len(used),
        n_loci=n_loci,
        n_boot=len(fit.boot) + fit.n_boot_failed,
        ranges=ranges,
        validation=validation.rows(named=True),
        violations=violations,
        reference_trait=reference_trait,
        conditions=[
            ("Traits", len(used), MIN_TRAITS),
            ("Estimation loci", n_loci, MIN_LOCI),
            ("Fewest estimation loci of a trait", min(fit.n_loci.values()), MIN_LOCI_PER_TRAIT),
            (
                f"{REQUIRED_ANCESTRY} traits",
                Counter(t.ancestry for t in used)[REQUIRED_ANCESTRY],
                1,
            ),
        ],
        groups=sorted({g for t in used for g in t.context_groups}),
        max_odds=fit.theta.max_noncoding_prior_odds(),
        est_chroms=EST_CHROMS,
        val_chroms=VAL_CHROMS,
        version=__version__,
    )
    _write(out_dir / "panel_report.md", report)
    copy = out_dir / "panel_traits.tsv"
    # The confirmed list is the author's: it may hold traits and columns that a copy loses.
    if traits_file is None or not (copy.exists() and copy.samefile(traits_file)):
        _write(copy, _tsv(TRAIT_COLUMNS, [[_field(t, n) for n in TRAIT_COLUMNS] for t in used]))
    _write(
        out_dir / "per_trait.tsv",
        _tsv(
            ("trait_id", "weight", "estimate", "n_loci", "build", "build_source", *_COUNT_COLUMNS),
            [
                (
                    t.trait_id,
                    name,
                    repr(fit.per_trait[t.trait_id][name]),
                    str(fit.n_loci[t.trait_id]),
                    *builds[t.trait_id],
                    *counted[t.trait_id],
                )
                for t in used
                for name in LOCAL
            ],
        ),
    )
