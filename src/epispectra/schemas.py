"""Required columns of the stage tables, and how the tables are checked and written.

A stage may add columns; the ones listed here must be there. A ``flags`` column holds
a sorted list of strings.
"""

import os
import uuid
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path

import polars as pl

from epispectra.core.theta import ANNOTATIONS

M0_VARIANTS: tuple[str, ...] = (
    "variant_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "ea_is_alt",
    "eaf",
    "beta",
    "se",
    "z",
    "v",
    "n",
    "flags",
)
M1_LOCI: tuple[str, ...] = (
    "locus_id",
    "chrom",
    "start",
    "end",
    "lead_variant",
    "lead_z",
    "n_variants",
    "n_candidates",
    "coverage",
    "excluded_mass_bound",
    "uniform_mass_outside",
    "flags",
)
M1_VARIANTS: tuple[str, ...] = (
    "locus_id",
    "variant_id",
    "log_bf",
    "alpha_pass1",
    "alpha_uniform",
    "is_candidate",
)
M2_VARIANT: tuple[str, ...] = (
    "variant_id",
    "avi",
    "ag_impact",
    "ag_source",
    "backend",
    "model_version",
    "backend_missing",
)
M2_TRACKS: tuple[str, ...] = (
    "variant_id",
    "output_type",
    "track_id",
    "biosample",
    "assay",
    "raw_score",
    "quantile_score",
    "in_context",
    "selected_by",
)
M2_MOTIFS: tuple[str, ...] = (
    "variant_id",
    "motif_id",
    "tf_names",
    "change",
    "score_ref",
    "score_alt",
    "strand",
    "offset",
    "source",
)
M2_LIVE: tuple[str, ...] = (
    "variant_id",
    "tier2_status",
    "tier2_reason",
    "ism_scorer",
    "ism_track_id",
    "ism_summary",
    "motif_compare",
    "ag_ref_concordance",
    "ag_ref_rank_diff",
    "ag_ref_n_ccre",
    "ag_ref_discordant",
)
M3_CONTEXT: tuple[str, ...] = (
    "variant_id",
    "ccre_id",
    "ccre_class",
    "q_access",
    "q_h3k27ac",
    "q_h3k4me1",
    "q_h3k4me3",
    "q_h3k27me3",
    "q_ctcf",
    "ctx_active",
    "top_biosamples",
    "compartment",
    "n_biosamples_in_group",
)
M4_LINKS: tuple[str, ...] = (
    "variant_id",
    "gene_id",
    "gene_symbol",
    "link_source",
    "score",
    "n_biosamples",
    "distance_to_tss",
    "rank",
)
M5_POSTERIOR: tuple[str, ...] = (
    "locus_id",
    "variant_id",
    "log_bf",
    *ANNOTATIONS,
    *(f"contrib_{name}" for name in ANNOTATIONS),
    "prior_score",
    "log_z_locus",
    "log_alpha",
    "alpha",
    "alpha_uniform",
    "pip",
    "in_cs95",
    "in_cs95_uniform",
    "rank",
    "flags",
)
M5_LOCI: tuple[str, ...] = (
    "locus_id",
    "n_variants",
    "n_candidates",
    "coverage",
    "excluded_mass_bound",
    "uniform_mass_outside",
    "lead_z",
    "lead_neg_log10_p",
    "cs95_size",
    "cs95_size_uniform",
    "top_variant",
    "top_variant_uniform",
    "prior_changed_top",
    "w_stable",
    "theta_stable",
    "flags",
)
# What a run with ``finemap.method: susie_rss`` adds. ``m5_posterior`` then has one more column,
# ``effect`` (1 to L of susieR, null on the single-signal path and for a locus where no effect
# was found): ``log_bf``, ``log_z_locus``, ``log_alpha`` and ``alpha`` are those of the effect,
# and ``pip`` combines the effects. ``alpha_uniform``, ``in_cs95_uniform`` and what is derived
# from them stay the single-signal values of ``m1_bf``. The columns of ``m5_loci`` below are
# null for a locus on the single-signal path.
M5_LOCI_SUSIE: tuple[str, ...] = (
    "ld_z_lambda",
    "alpha_outside_max",
    "n_effects",
    "n_no_ld",
    "n_no_direction",
    "alpha_max_abs_diff",
)
# Per kept effect, the candidates and the members of its credible set. ``in_cs`` is membership
# in that set, which counts in ``m5_posterior`` only with a ``cs_purity`` of 0.5 or more.
M5_EFFECTS: tuple[str, ...] = (
    "locus_id",
    "effect",
    "variant_id",
    "lbf",
    "log_z",
    "log_alpha",
    "alpha",
    "in_cs",
    "cs_purity",
)


def validate_columns(df: pl.DataFrame, required: Sequence[str], name: str) -> None:
    """Raise ``ValueError`` naming every column of ``required`` that ``df`` lacks."""
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f"{name} is missing columns: {', '.join(missing)}")


@contextmanager
def atomic_path(path: Path) -> Generator[Path]:
    """Yield a temporary path next to ``path`` and rename it to ``path`` on success."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        yield temporary
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def write_parquet_atomic(df: pl.DataFrame, path: Path) -> None:
    """Write ``df`` so that ``path`` never holds a partly written file."""
    with atomic_path(path) as temporary:
        df.write_parquet(temporary)
