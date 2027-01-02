"""The mechanism cards: which variants get one, its content, and stage ``m6``.

A card is a JSON object made of the outputs of the earlier stages. Its Markdown, the locus
reports and the run summary are rendered by ``m6.render``.
"""

import dataclasses
import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import polars as pl
from scipy.stats import norm

import epispectra
from epispectra.config import Thresholds, config_hash
from epispectra.core.theta import ANNOTATIONS
from epispectra.m1.finemap import mass_outside
from epispectra.m2 import lookup
from epispectra.m2.backend import SCORER_OUTPUT_TYPE
from epispectra.m6 import mechanism, notice
from epispectra.pipeline import STAGES, RunContext
from epispectra.provenance import StageRecord, make_stage_record, scrub, sha256_file
from epispectra.schemas import (
    M0_VARIANTS,
    M1_VARIANTS,
    M2_LIVE,
    M2_MOTIFS,
    M2_TRACKS,
    M2_VARIANT,
    M3_CONTEXT,
    M4_LINKS,
    M5_EFFECTS,
    M5_LOCI,
    M5_POSTERIOR,
    validate_columns,
)

STAGE = "m6"
SECTIONS = ("cards", "finemap", "input")
CARD_SCHEMA = 1
TERMS_OUTPUT = "LEGALLY_BINDING_TERMS_OF_USE.txt"
CLASS_NOTE = "A hypothesis class, not a validated mechanism."
# The keys of ``molecular`` that hold a track.
OUTPUT_TYPES: tuple[str, ...] = (*dict.fromkeys(SCORER_OUTPUT_TYPE.values()), "other")
# Their scorers give sizes only (``is_signed`` is false in the client), so no direction.
_UNSIGNED_OUTPUTS = frozenset({"splicing"})
_MARKS = ("access", "h3k27ac", "h3k4me1", "h3k4me3", "h3k27me3", "ctcf")
_MAX_ALLELE_LENGTH = 40  # of REF and ALT together, in a file name
_TRACK_STORE_WARNING = (
    f"TF-binding tracks outside the group are stored from |quantile| "
    f"{lookup.STRONG_STORE_QUANTILE}; cards.thresholds.strong below that does not see the others"
)
_MOTIF_WARNING = (
    "the config differs from that of the motif scan: cards without a motif change say that "
    "the scan may not have covered their variant"
)
_STAGES_BEFORE = STAGES[: STAGES.index(STAGE)]
# Files of the run directory, by input name. ``m4_variant`` and the others without a
# constant in ``schemas`` are checked for the columns used here.
_FILES = {
    "m0_variants": "m0_variants.parquet",
    "m1_variants": "m1_variants.parquet",
    "m2_variant": "m2_variant.parquet",
    "m2_tracks": "m2_tracks.parquet",
    "m2_backend": "m2_backend.json",
    "m2_motifs": "m2_motifs.parquet",
    "m2_live": "m2_live.parquet",
    "m3_context": "m3_context.parquet",
    "m3_enrichment": "m3_enrichment.parquet",
    "m3_groups": "m3_groups.json",
    "m4_links": "m4_links.parquet",
    "m4_variant": "m4_variant.parquet",
    "m5_posterior": "m5_posterior.parquet",
    "m5_loci": "m5_loci.parquet",
    "m5_theta": "m5_theta.json",
}
# Of a finemap.method "susie_rss" run only.
_EFFECTS_FILE = "m5_effects.parquet"
_M4_VARIANT = ("variant_id", "in_cds", "near_splice", "link_fallback")
_ENRICHMENT = ("group", "enrichment", "ci_low", "ci_high", "select_low", "n_loci")
# Where single values come from that are not in a file named by the ``source`` of their part.
_OTHER_SOURCES = {
    "mechanism_class": [
        "m2_motifs.parquet",
        "m2_tracks.parquet",
        "m2_variant.parquet",
        "m3_context.parquet",
        "m4_variant.parquet",
    ],
    "context.groups": ["m3_groups.json"],
    "molecular.backend": ["m2_backend.json"],
    "molecular.judged_by": ["m2_backend.json", "m3_groups.json"],
    "stat.rank_uniform": ["m1_variants.parquet"],
}

_TOP = 3
_COLUMNS = ("locus_id", "variant_id", "pip", "rank", "card_reason")


def select_card_variants(
    posterior: pl.DataFrame, min_pip: float = 0.1, max_cards: int = 500
) -> pl.DataFrame:
    """The rows of ``posterior`` that get a card.

    Of each locus the variants in the 95% credible set with a ``pip`` of at least
    ``min_pip`` ("cs95_pip"); of a locus without one, the three with the largest ``pip``
    ("top3"). More than ``max_cards`` are cut to those with the largest ``pip``. Of equal
    ``pip`` the smaller ``variant_id`` goes first. The rows are ordered by ``locus_id``,
    then ``pip`` from the largest, then ``variant_id``.

    ``posterior`` needs ``locus_id``, ``variant_id``, ``pip``, ``rank`` and ``in_cs95``.
    A ``min_pip`` outside [0, 1] or a negative ``max_cards`` is a ``ValueError``.
    """
    if not 0 <= min_pip <= 1:
        raise ValueError(f"min_pip must be between 0 and 1, not {min_pip}")
    if max_cards < 0:
        raise ValueError(f"max_cards must be 0 or more, not {max_cards}")
    strong = pl.col("in_cs95") & (pl.col("pip") >= min_pip)
    # The place of a variant in its locus, by pip and then variant_id.
    place = pl.int_range(pl.len()).over("locus_id")
    return (
        posterior.sort(["locus_id", "pip", "variant_id"], descending=[False, True, False])
        .with_columns(strong=strong, any_strong=strong.any().over("locus_id"), place=place)
        .filter(pl.when("any_strong").then("strong").otherwise(pl.col("place") < _TOP))
        .with_columns(
            card_reason=pl.when("any_strong").then(pl.lit("cs95_pip")).otherwise(pl.lit("top3"))
        )
        .sort(["pip", "variant_id"], descending=[True, False])
        .head(max_cards)
        .sort(["locus_id", "pip", "variant_id"], descending=[False, True, False])
        .select(_COLUMNS)
    )


def safe_name(variant_id: str) -> str:
    """The name, without a suffix, of the files of a variant's card.

    It is the ID with ``_`` for ``:``. Long alleles are replaced by their lengths and a hash
    of the ID, so that the name stays short and holds only ``[A-Za-z0-9_.-]``.
    """
    chrom, pos, ref, alt = variant_id.split(":")
    if len(ref) + len(alt) > _MAX_ALLELE_LENGTH or not re.fullmatch(r"[A-Za-z]+", ref + alt):
        digest = hashlib.sha256(variant_id.encode("utf-8")).hexdigest()[:8]
        return f"{chrom}_{pos}_{len(ref)}_{len(alt)}_{digest}"
    return f"{chrom}_{pos}_{ref}_{alt}"


def trait_increasing_allele(ref: str, alt: str, ea_is_alt: bool | None, beta: float) -> str | None:
    """The allele that raises the trait, or the risk; None if it cannot be told.

    ``beta`` is the effect of the effect allele, which ``ea_is_alt`` names.
    """
    if ea_is_alt is None or not (beta > 0 or beta < 0):
        return None
    return alt if ea_is_alt == (beta > 0) else ref


@dataclass(frozen=True)
class RunTables:
    """What the cards and reports read of a run directory.

    ``posterior`` has one more column than ``M5_POSTERIOR``, ``rank_uniform``: the rank of
    the variant under the uniform prior among all variants of its locus window. ``m0``,
    ``context``, ``links`` and ``m4_variant`` hold the rows of the candidates, ``tracks``
    those of the variants in ``selected`` only.
    """

    m0: pl.DataFrame
    posterior: pl.DataFrame
    loci: pl.DataFrame
    m2_variant: pl.DataFrame
    tracks: pl.DataFrame
    motifs: pl.DataFrame
    live: pl.DataFrame
    context: pl.DataFrame
    links: pl.DataFrame
    m4_variant: pl.DataFrame
    groups: dict[str, Any]
    theta: dict[str, Any]
    thresholds: Thresholds
    backend: dict[str, Any] = field(default_factory=dict[str, Any])  # m2_backend.json
    enrichment: pl.DataFrame = field(default_factory=pl.DataFrame)
    selected: pl.DataFrame = field(default_factory=pl.DataFrame)  # select_card_variants
    n_qualified: int = 0  # the variants that qualify for a card, before ``max_cards``
    credible_level: float = 0.95
    # Whether the motif scan is known to have covered every variant in ``selected``.
    motifs_scanned: bool = True
    effects: pl.DataFrame = field(default_factory=pl.DataFrame)  # m5_effects; empty without SuSiE
    # By locus, the share of the first-pass posterior that its candidates hold.
    first_pass_share: dict[str, float] = field(default_factory=dict[str, float])


def _scan(run_dir: Path, name: str, required: Sequence[str]) -> pl.LazyFrame:
    path = run_dir / _FILES[name]
    table = pl.scan_parquet(path, glob=False)
    validate_columns(table.head(0).collect(), required, path.name)
    return table


def _read_object(path: Path) -> dict[str, Any]:
    data: object = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} does not hold a JSON object")
    return cast(dict[str, Any], data)


def _first_pass_share(run_dir: Path) -> dict[str, float]:
    """By locus, the share of ``alpha_pass1`` that the candidates hold: 1 - ``mass_outside``."""
    table = (
        _scan(run_dir, "m1_variants", M1_VARIANTS)
        .select("locus_id", "alpha_pass1", "is_candidate")
        .collect()
    )
    return {
        locus_id: 1.0
        - mass_outside(part["alpha_pass1"].to_numpy(), part["is_candidate"].to_numpy())
        for (locus_id,), part in table.group_by(["locus_id"], maintain_order=True)
    }


def load_run_tables(
    run_dir: Path, thresholds: Thresholds, *, min_pip: float = 0.1, max_cards: int = 500
) -> RunTables:
    """Read the tables of a run; the tracks of the card variants only.

    ``min_pip`` and ``max_cards`` are those of ``select_card_variants``.
    """
    posterior = _scan(run_dir, "m5_posterior", M5_POSTERIOR).collect()
    ids = posterior.select("variant_id").lazy()
    # Over the whole window: a variant that is no candidate can rank higher.
    uniform = (
        _scan(run_dir, "m1_variants", M1_VARIANTS)
        .select("locus_id", "variant_id", "alpha_uniform")
        .sort(["locus_id", "alpha_uniform", "variant_id"], descending=[False, True, False])
        .select("variant_id", rank_uniform=pl.int_range(pl.len()).over("locus_id") + 1)
        .join(ids, on="variant_id", how="semi")
        .collect()
    )
    posterior = posterior.join(
        uniform, on="variant_id", how="left", validate="1:1", maintain_order="left"
    )
    missing = posterior["rank_uniform"].null_count()
    if missing:
        raise ValueError(f"m1_variants.parquet lacks {missing} candidates")
    qualified = select_card_variants(posterior, min_pip, posterior.height)
    selected = select_card_variants(posterior, min_pip, max_cards)

    def of_candidates(name: str, required: Sequence[str]) -> pl.DataFrame:
        table = _scan(run_dir, name, required)
        return table.join(ids, on="variant_id", how="semi").collect()

    chosen = pl.col("variant_id").is_in(selected["variant_id"].to_list())
    loci = _scan(run_dir, "m5_loci", M5_LOCI).collect()
    effects = pl.DataFrame()
    if "n_effects" in loci.columns:  # a run with SuSiE
        effects = pl.read_parquet(run_dir / _EFFECTS_FILE, glob=False)
        validate_columns(effects, M5_EFFECTS, _EFFECTS_FILE)
    return RunTables(
        m0=of_candidates("m0_variants", M0_VARIANTS),
        posterior=posterior,
        loci=loci,
        effects=effects,
        m2_variant=_scan(run_dir, "m2_variant", M2_VARIANT).collect(),
        tracks=_scan(run_dir, "m2_tracks", (*M2_TRACKS, "target")).filter(chosen).collect(),
        motifs=_scan(run_dir, "m2_motifs", M2_MOTIFS).collect(),
        live=_scan(run_dir, "m2_live", M2_LIVE).collect(),
        context=of_candidates("m3_context", M3_CONTEXT),
        links=of_candidates("m4_links", (*M4_LINKS, "in_context")),
        m4_variant=of_candidates("m4_variant", _M4_VARIANT),
        groups=_read_object(run_dir / _FILES["m3_groups"]),
        theta=_read_object(run_dir / _FILES["m5_theta"]),
        thresholds=thresholds,
        backend=_read_object(run_dir / _FILES["m2_backend"]),
        enrichment=_scan(run_dir, "m3_enrichment", _ENRICHMENT).collect(),
        selected=selected,
        n_qualified=qualified.height,
        first_pass_share=_first_pass_share(run_dir),
    )


def _row(table: pl.DataFrame, variant_id: str, name: str) -> dict[str, Any]:
    """The one row of a variant."""
    rows = table.filter(pl.col("variant_id") == variant_id)
    if rows.height != 1:
        raise ValueError(f"{name} has {rows.height} rows for {variant_id}, not 1")
    return rows.row(0, named=True)


def _finite(value: Any) -> Any:
    """``value`` with None for every NaN and infinity in it."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: _finite(item) for key, item in cast(dict[str, Any], value).items()}
    if isinstance(value, list):
        return [_finite(item) for item in cast(list[Any], value)]
    return value


def _stat(
    m0: Mapping[str, Any], own: Mapping[str, Any], locus: Mapping[str, Any]
) -> dict[str, Any]:
    z = m0["z"]
    # The uniform-prior values are those of one signal, which do not compare with the
    # values of a locus fitted with several.
    several = locus.get("n_effects") is not None
    log_p = math.log(2) + float(norm.logsf(abs(z)))  # p itself underflows for a large z
    # Without a beta the sign of z tells the same, unless M0 had a p value only.
    beta = m0["beta"] if m0["beta"] is not None else z
    known = None if "direction_unknown" in m0["flags"] else m0["ea_is_alt"]
    return {
        "source": ["m0_variants.parquet", "m5_posterior.parquet", "m5_loci.parquet"],
        "z": z,
        "neg_log10_p": -log_p / math.log(10),
        "effect_allele": None if known is None else m0["alt"] if known else m0["ref"],
        "trait_increasing_allele": trait_increasing_allele(m0["ref"], m0["alt"], known, beta),
        "log_bf": own["log_bf"],
        "pip": own["pip"],
        "pip_uniform": None if several else own["alpha_uniform"],
        "rank": own["rank"],
        "rank_uniform": None if several else own["rank_uniform"],
        "cs95_size": locus["cs95_size"],
        "cs95_size_uniform": None if several else locus["cs95_size_uniform"],
        "in_cs95": own["in_cs95"],
        "in_cs95_uniform": None if several else own["in_cs95_uniform"],
    }


def _comparison(
    own: Mapping[str, Any], other: Mapping[str, Any], rank: int | None
) -> dict[str, Any]:
    """The differences between a variant and another, from their posterior terms."""
    difference = own["log_alpha"] - other["log_alpha"]
    return {
        "variant_id": other["variant_id"],
        "rank": rank,  # None: the other variant is no candidate
        "log_bf_diff": own["log_bf"] - other["log_bf"],
        "prior_diff": own["prior_score"] - other["prior_score"],
        "log_posterior_diff": difference,
        # Null beyond the range of a float.
        "posterior_ratio": math.exp(difference) if abs(difference) < 700 else None,
    }


def _within_effect(
    own: Mapping[str, Any], of_locus: pl.DataFrame, effects: pl.DataFrame
) -> tuple[dict[str, Any] | None, list[dict[str, Any]]]:
    """The comparison of a variant with its neighbour in its main effect, and the other
    variants of that effect: its rows of ``m5_effects``, by falling alpha, whatever their
    own main effect is."""
    rows = effects.filter(
        pl.col("locus_id") == own["locus_id"], pl.col("effect") == own["effect"]
    ).sort(["alpha", "variant_id"], descending=[True, False])
    names: list[str] = rows["variant_id"].to_list()
    place = names.index(own["variant_id"])
    ranks = dict(of_locus.select("variant_id", "rank").iter_rows())
    others = [
        {
            "variant_id": row["variant_id"],
            "alpha": row["alpha"],
            "in_cs": row["in_cs"],
            "rank": ranks.get(row["variant_id"]),
        }
        for row in rows.filter(pl.col("variant_id") != own["variant_id"]).iter_rows(named=True)
    ]
    if not others:
        return None, others
    neighbour = rows.row(1 if place == 0 else place - 1, named=True)
    # log_alpha = lbf + prior score - log_z, in every row.
    terms = neighbour | {
        "log_bf": neighbour["lbf"],
        "prior_score": neighbour["log_alpha"] - neighbour["lbf"] + neighbour["log_z"],
    }
    return _comparison(own, terms, ranks.get(neighbour["variant_id"])), others


def _ledger(
    own: Mapping[str, Any], posterior: pl.DataFrame, susie: bool, effects: pl.DataFrame
) -> dict[str, Any]:
    """The terms of a variant's log posterior and the comparison with its neighbour.

    For a locus fitted with SuSiE (``susie``) the terms are those of the variant's main
    effect, and the comparison is made inside that effect (``effects``: ``m5_effects``).
    """
    terms: list[tuple[str, float | None, float]] = [
        ("log_bf", None, own["log_bf"]),
        *((name, own[name], own[f"contrib_{name}"]) for name in ANNOTATIONS),
        ("locus_normalizer", None, -own["log_z_locus"]),
        ("total", None, own["log_alpha"]),
    ]
    of_locus = posterior.filter(pl.col("locus_id") == own["locus_id"])
    head: dict[str, Any] = {"effect": own["effect"]} if susie else {}
    sources = ["m5_posterior.parquet"]
    if susie and own["effect"] is not None:
        compared, head["effect_variants"] = _within_effect(own, of_locus, effects)
        sources.append(_EFFECTS_FILE)
    else:
        # The next variant by rank; for one that is not the first, the one above it. With
        # SuSiE and no effect, all alphas are those of the prior alone.
        other_rank = 2 if own["rank"] == 1 else own["rank"] - 1
        others = of_locus.filter(pl.col("rank") == other_rank)
        compared = (
            _comparison(own, others.row(0, named=True), other_rank) if others.height else None
        )
    return head | {
        "source": sources,
        "terms": [
            {"name": name, "value": value, "nat": nat, "log10": nat / math.log(10)}
            for name, value, nat in terms
        ],
        "next_variant": compared,
    }


def _direction(quantile: float, output_type: str, flip: bool | None) -> str | None:
    """How the trait-increasing allele changes an output, from a score of ALT against REF."""
    if flip is None or quantile == 0 or output_type in _UNSIGNED_OUTPUTS:
        return None
    return "increase" if (quantile > 0) != flip else "decrease"


def _top_tracks(tracks: pl.DataFrame, flip: bool | None) -> dict[str, dict[str, Any] | None]:
    """The track with the largest absolute quantile of each output type; None without one."""
    found: dict[str, dict[str, Any] | None] = dict.fromkeys(OUTPUT_TYPES)
    top = tracks.filter(
        pl.col("selected_by").str.split(",").list.contains("top_output"),
        pl.col("quantile_score").is_finite(),
    )
    for row in top.iter_rows(named=True):
        output_type = row["output_type"]
        found[output_type] = {
            "track_id": row["track_id"],
            "biosample": row["biosample"],
            "target": row["target"],
            "quantile": row["quantile_score"],
            "direction": _direction(row["quantile_score"], output_type, flip),
            "in_context": row["in_context"],
        }
    return found


def _motifs(motifs: pl.DataFrame, flip: bool | None) -> list[dict[str, Any]]:
    other = {"gain": "loss", "loss": "gain"}
    return [
        {
            "motif_id": row["motif_id"],
            "tf_names": row["tf_names"],
            "change": row["change"],
            "direction": None if flip is None else other[row["change"]] if flip else row["change"],
            "source": row["source"],
        }
        for row in motifs.sort("motif_id").iter_rows(named=True)
    ]


def _tier2(live: pl.DataFrame) -> dict[str, Any] | None:
    """The tier 2 results of a variant; None if it was not analysed."""
    if live.is_empty():
        return None
    row = live.row(0, named=True)
    parsed = {
        name: None if row[name] is None else json.loads(row[name])
        for name in ("ism_summary", "motif_compare")
    }
    return {
        "status": row["tier2_status"],
        "reason": row["tier2_reason"],
        "ism_scorer": row["ism_scorer"],
        "ism_track_id": row["ism_track_id"],
        "ism": parsed["ism_summary"],
        "motif_compare": parsed["motif_compare"],
        "ref_concordance": {
            "spearman": row["ag_ref_concordance"],
            "rank_diff": row["ag_ref_rank_diff"],
            "n_ccre": row["ag_ref_n_ccre"],
            "discordant": row["ag_ref_discordant"],
        },
    }


def _genes(links: pl.DataFrame) -> dict[str, Any]:
    columns = ("gene_symbol", "gene_id", "link_source", "score", "distance_to_tss", "in_context")
    return {
        "source": ["m4_links.parquet"],
        "list": links.sort("rank").select(columns).rows(named=True),
    }


def build_card(variant_id: str, t: RunTables) -> dict[str, Any]:
    """The card of a variant as a JSON object without NaN.

    ``variant_id`` must be one of ``t.selected``: of the others the tracks are not loaded.
    """
    if variant_id not in t.selected["variant_id"]:
        raise ValueError(f"{variant_id} is not among the variants selected for a card")
    thr, mine = t.thresholds, pl.col("variant_id") == variant_id
    own = _row(t.posterior, variant_id, "m5_posterior.parquet")
    m0 = _row(t.m0, variant_id, "m0_variants.parquet")
    score = _row(t.m2_variant, variant_id, "m2_variant.parquet")
    has_context = not t.context.filter(mine).is_empty()
    context: dict[str, Any] = (
        _row(t.context, variant_id, "m3_context.parquet")
        if has_context
        else dict.fromkeys(t.context.columns)
    )
    linked = _row(t.m4_variant, variant_id, "m4_variant.parquet")
    locus = t.loci.row(by_predicate=pl.col("locus_id") == own["locus_id"], named=True)
    tracks, motifs = t.tracks.filter(mine), t.motifs.filter(mine)

    stat = _stat(m0, own, locus) | {"credible_level": t.credible_level}
    raising = stat["trait_increasing_allele"]
    flip = None if raising is None else raising == m0["ref"]

    groups: list[str] = t.groups["groups"]
    resolved = "all" not in groups and "context_unresolved" not in t.groups["flags"]
    by_tracks = resolved and bool(t.backend.get("context_tracks_stored"))
    impact = None if score["backend_missing"] else score["ag_impact"]
    strong: frozenset[str] = frozenset()
    fallback: frozenset[str] = frozenset()
    hits: tuple[tuple[str, str], ...] = ()
    if impact is not None:  # a variant without a score can have tracks, which do not count
        strong, fallback = mechanism.strong_outputs(tracks, impact, by_tracks, thr)
        hits = mechanism.tf_hits(tracks, motifs, thr)
    cls = mechanism.classify(
        mechanism.MechanismInputs(
            in_cds=linked["in_cds"],
            near_splice=linked["near_splice"],
            ccre_class=context["ccre_class"],
            ctx_active=context["ctx_active"] or 0.0,
            ag_impact=impact or 0.0,
            strong=strong,
            tf_hits=hits,
        ),
        thr,
    )
    tier2 = _tier2(t.live.filter(mine))
    variant_flags: list[str] = list(own["flags"])
    if raising is None:
        variant_flags.append("direction_ambiguous")
    flags = mechanism.card_flags(
        variant_flags,
        locus["flags"],
        cls,
        tracks,
        linked["link_fallback"],
        None if tier2 is None else tier2["ref_concordance"]["discordant"],
        resolved,
        thr,
    )
    card: dict[str, Any] = {
        "card_schema": CARD_SCHEMA,
        "variant_id": variant_id,
        "locus_id": own["locus_id"],
        "mechanism_class": cls,
        "class_note": CLASS_NOTE,
        "thresholds": {"strong": thr.strong, "impact": thr.impact, "active": thr.active},
        "other_sources": _OTHER_SOURCES,
        "stat": stat,
        "ledger": _ledger(own, t.posterior, locus.get("n_effects") is not None, t.effects),
        "molecular": {
            "source": ["m2_variant.parquet", "m2_tracks.parquet"],
            **_top_tracks(tracks, flip),
            "backend": t.backend.get("name"),
            "avi": score["avi"],
            "ag_source": score["ag_source"],
            "ag_impact": impact,
            "judged_by": "group_tracks" if by_tracks else "impact_score",
            "strong_outputs": sorted(strong),
            "fallback_outputs": sorted(fallback),
        },
        "sequence": {
            "source": ["m2_motifs.parquet", "m2_tracks.parquet", "m2_live.parquet"],
            "motifs": _motifs(motifs, flip),
            "motifs_scanned": t.motifs_scanned or not motifs.is_empty(),
            "tf_hits": [{"tf": tf, "biosample": biosample} for tf, biosample in hits],
            "tier2": tier2,
        },
        "context": {
            "source": ["m3_context.parquet"],
            # Null if the table has no row for the variant.
            "in_ccre": context["ccre_id"] is not None if has_context else None,
            "ccre_id": context["ccre_id"],
            "ccre_class": context["ccre_class"],
            **{f"q_{mark}": context[f"q_{mark}"] for mark in _MARKS},
            "ctx_active": context["ctx_active"],
            "top_biosamples": context["top_biosamples"],
            "compartment": context["compartment"],
            "groups": groups,
            "groups_resolved": resolved,
        },
        "genes": _genes(t.links.filter(mine)),
        "flags": {
            "source": [
                "m0_variants.parquet",
                "m2_live.parquet",
                "m2_tracks.parquet",
                "m4_variant.parquet",
                "m5_loci.parquet",
                "m5_posterior.parquet",
            ],
            "list": flags,
            "text": {name: mechanism.ALL_FLAG_TEXT[name] for name in flags},
        },
    }
    card = _finite(card)
    due = notice.needs_notice(card)
    return card | {
        "notice": notice.AG_OUTPUT_NOTICE if due else None,
        "modification_note": notice.AG_MODIFICATION_NOTE if due else None,
    }


def inputs(ctx: RunContext) -> dict[str, Path]:
    """The files that the stage reads, among them the records of the stages before it."""
    files = {name: ctx.path(file) for name, file in _FILES.items()}
    records = {f"record_{name}": ctx.path(f"stages/{name}.json") for name in _STAGES_BEFORE}
    if ctx.cfg.finemap.method == "susie_rss":
        files["m5_effects"] = ctx.path(_EFFECTS_FILE)
    return files | records


def load_inputs(ctx: RunContext) -> tuple[RunTables, dict[str, dict[str, Any]]]:
    """Everything that the stage reads: the tables, and the stage records by stage name."""
    # Imported here: the stages of M2 import this module.
    from epispectra.m2 import motifs

    cfg = ctx.cfg.cards
    records = {name: _read_object(ctx.path(f"stages/{name}.json")) for name in _STAGES_BEFORE}
    tables = load_run_tables(
        ctx.run_dir, cfg.thresholds, min_pip=cfg.min_pip, max_cards=cfg.max_cards
    )
    scan_hash = records[motifs.STAGE]["config_hash"]
    tables = dataclasses.replace(
        tables,
        credible_level=ctx.cfg.finemap.credible_level,
        motifs_scanned=scan_hash == config_hash(ctx.cfg, motifs.SECTIONS),
    )
    return tables, records


def _warnings(t: RunTables) -> list[str]:
    found: list[str] = []
    if (
        notice.has_backend(t.backend.get("name"))
        and t.thresholds.strong < lookup.STRONG_STORE_QUANTILE
    ):
        found.append(_TRACK_STORE_WARNING)
    if t.n_qualified > t.selected.height:
        found.append(
            f"{t.n_qualified} variants qualify for a card; the {t.selected.height} with the "
            "largest PIP have one (cards.max_cards)"
        )
    if not t.motifs_scanned:
        found.append(_MOTIF_WARNING)
    return found


def _manifest(
    ctx: RunContext, t: RunTables, records: Mapping[str, dict[str, Any]], warnings: list[str]
) -> dict[str, Any]:
    """The entries of ``manifest.json`` that the summary prints.

    The manifest is written after the last stage, so they are taken from the same files as
    its own entries. Neither the input file nor the bundle is read.
    """
    return {
        "run_dir": ctx.run_dir.resolve().name,
        "input": {
            "path": scrub(ctx.cfg.input.sumstats.name),
            "sha256": records["m0"]["input_hashes"]["sumstats"],
        },
        "epispectra_version": epispectra.__version__,
        "seed": ctx.cfg.runtime.seed,
        "bundle_version": t.theta["bundle_version"],
        "backend": {name: t.backend[name] for name in ("name", "model_version", "lookups")},
        "stages": {
            **{name: {"warnings": record["warnings"]} for name, record in records.items()},
            STAGE: {"warnings": warnings},
        },
    }


def _render(
    ctx: RunContext, t: RunTables, records: Mapping[str, dict[str, Any]], warnings: list[str]
) -> tuple[dict[str, str], int]:
    """The text of every output by its name in the run directory, and the number of cards."""
    from epispectra.m6 import render  # imports this module

    texts: dict[str, str] = {}
    by_locus: dict[str, list[dict[str, Any]]] = {}
    for variant_id in t.selected["variant_id"].to_list():
        card = build_card(variant_id, t)
        by_locus.setdefault(card["locus_id"], []).append(card)
        path = Path("cards") / card["locus_id"] / safe_name(variant_id)
        text = json.dumps(card, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True)
        texts[f"{path.as_posix()}.json"] = text + "\n"
        texts[f"{path.as_posix()}.md"] = render.render_card_md(card)
    reports = Path("reports")
    for locus_id in t.loci["locus_id"].to_list():
        name = (reports / f"{locus_id}.md").as_posix()
        texts[name] = render.render_locus_report(locus_id, by_locus.get(locus_id, []), t)
    cards = [card for group in by_locus.values() for card in group]
    summary = render.render_summary(t, cards, _manifest(ctx, t, records, warnings))
    texts[(reports / "summary.md").as_posix()] = summary
    if any(text.rstrip().endswith(notice.AG_OUTPUT_NOTICE) for text in texts.values()):
        texts[TERMS_OUTPUT] = notice.AG_OUTPUT_NOTICE + "\n"
    return texts, len(cards)


def _remove_earlier(run_dir: Path) -> None:
    """Remove what an earlier run of the stage wrote, whether or not it left a record.

    Only files with the names that the stage gives are removed, and directories that are
    empty then.
    """
    locus = r"chr[0-9A-Za-z]+_[0-9]+"
    names = re.compile(
        rf"cards/{locus}/{locus}_[0-9A-Za-z_]+\.(json|md)|reports/({locus}|summary)\.md"
    )
    for top in (run_dir / "cards", run_dir / "reports"):
        # The deepest first, so that a directory comes after what it holds.
        for path in sorted(top.rglob("*"), reverse=True):
            if path.is_dir():
                if not any(path.iterdir()):
                    path.rmdir()
            elif names.fullmatch(path.relative_to(run_dir).as_posix()):
                path.unlink()
        if top.is_dir() and not any(top.iterdir()):
            top.rmdir()
    (run_dir / TERMS_OUTPUT).unlink(missing_ok=True)


def run(ctx: RunContext) -> StageRecord:
    """Write the cards and reports and return the record, which the caller writes.

    Every text is made before the first file is written.
    """
    started = datetime.now(UTC)
    input_hashes = {name: sha256_file(path) for name, path in inputs(ctx).items()}
    tables, records = load_inputs(ctx)
    warnings = _warnings(tables)
    for warning in warnings:
        ctx.log.warning("%s: %s", STAGE, warning)
    texts, n_cards = _render(ctx, tables, records, warnings)
    _remove_earlier(ctx.run_dir)
    for name, text in texts.items():
        ctx.write_text(name, text)
    return make_stage_record(
        STAGE,
        ctx.run_dir,
        input_hashes=input_hashes,
        config_hash=config_hash(ctx.cfg, SECTIONS),
        outputs=list(texts),
        rows={},
        warnings=warnings,
        started=started,
        counts={"cards": n_cards, "loci": tables.loci.height},
    )
