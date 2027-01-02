"""Cards, locus reports and the run summary as Markdown.

Every fixed sentence is in a template under ``templates``; this module holds the number
formats and the rows of the report tables. A card is rendered from its JSON object alone.
An undefined field is an error (``jinja2.UndefinedError``), and None is ``No data.``.
"""

import math
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from decimal import ROUND_DOWN, Decimal
from functools import cache
from typing import Any

import jinja2
import polars as pl

from epispectra.core.theta import ANNOTATIONS, LOCAL
from epispectra.m3.context import AUTO_MIN_LOCI
from epispectra.m5.estimate import EB_LOOKUP_NOTICE
from epispectra.m6 import mechanism, notice
from epispectra.m6.cards import CLASS_NOTE, RunTables
from epispectra.pipeline import STAGES

NO_DATA = "No data."
# Posterior ratios are written out between these natural logs, as 10^x beyond them.
_PLAIN_RATIO = math.log(1e4)
_AT_BOUND = 1e-9  # a weight this close to a bound of its range lies at it


def _or_no_data(form: Callable[[float], str]) -> Callable[[Any], str]:
    """A filter that writes a number with ``form`` and None as ``NO_DATA``.

    ``float`` of an undefined value is an error.
    """

    def write(value: Any) -> str:
        return NO_DATA if value is None else form(float(value))

    return write


def _fixed(digits: int, sign: str = "") -> Callable[[float], str]:
    """``digits`` decimals, without a minus sign at a value that rounds to 0."""
    return lambda value: f"{round(value, digits) + 0.0:{sign}.{digits}f}"


def _three_down(value: float) -> str:
    """Three decimals, truncated towards zero from the shortest decimal form of ``value``."""
    cut = Decimal(repr(value)).quantize(Decimal("0.001"), rounding=ROUND_DOWN)
    return f"{abs(cut) if cut == 0 else cut}"


def _significant(value: float) -> str:
    """Three significant digits, with trailing zeros and without a trailing point."""
    return f"{value:#.3g}".rstrip(".")


def _ratio(log_ratio: float) -> str:
    """A ratio given by its natural log."""
    if abs(log_ratio) <= _PLAIN_RATIO:
        return _significant(math.exp(log_ratio))
    return f"10^{log_ratio / math.log(10):.1f}"


def _cell(value: Any) -> str:
    """Text for a table cell or a sentence; a list is joined with commas."""
    if isinstance(value, list | tuple):
        value = ", ".join(str(item) for item in value)  # pyright: ignore[reportUnknownVariableType, reportUnknownArgumentType]
    text = "" if value is None else str(value)  # an undefined value is an error here
    return " ".join(text.split()).replace("|", "\\|") or NO_DATA


def _yes_no(value: Any) -> str:
    return NO_DATA if value is None else "yes" if value else "no"


def _given(value: Any) -> bool:
    """Whether ``value`` is not None; an undefined value is an error, unlike with ``is none``."""
    str(value)
    return value is not None


@cache
def _environment() -> jinja2.Environment:
    environment = jinja2.Environment(
        loader=jinja2.PackageLoader("epispectra.m6", "templates"),
        undefined=jinja2.StrictUndefined,
        autoescape=False,  # Markdown
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    environment.filters.update(
        pip=_or_no_data(_significant),
        two=_or_no_data(_fixed(2)),
        three=_or_no_data(_fixed(3)),
        three_down=_or_no_data(_three_down),
        offset=_or_no_data(lambda value: f"{value:+.0f}" if value else "0"),
        whole=_or_no_data(lambda value: f"{value:.0f}"),
        percent=_or_no_data(lambda value: f"{100 * value:g}%"),
        p_value=_or_no_data(lambda value: f"10^{_fixed(1)(-value)}"),
        ratio=_or_no_data(_ratio),
        cell=_cell,
        yes_no=_yes_no,
    )
    environment.tests["given"] = _given
    return environment


def _render(template: str, **values: object) -> str:
    text = _environment().get_template(template).render(**values)
    return text.rstrip("\n") + "\n"


def render_card_md(card: Mapping[str, Any]) -> str:
    """The Markdown of a card, from its JSON object alone."""
    return _render("card.md.j2", card=card)


def _notices(cards: Sequence[Mapping[str, Any]], t: RunTables) -> dict[str, str | None]:
    """The notice entries of a report: due in every report of a run with a backend.

    The reports show the prior terms, and PIPs that depend on them.
    """
    due = notice.has_backend(t.backend.get("name")) or any(map(notice.needs_notice, cards))
    return {
        "notice": notice.AG_OUTPUT_NOTICE if due else None,
        "modification_note": notice.AG_MODIFICATION_NOTE if due else None,
    }


def _first_genes(t: RunTables) -> pl.DataFrame:
    """The gene of rank 1 of each variant, by symbol or else by ID."""
    return t.links.filter(pl.col("rank") == 1).select(
        "variant_id", gene=pl.coalesce("gene_symbol", "gene_id")
    )


def _classes(cards: Sequence[Mapping[str, Any]]) -> dict[str, str]:
    return {card["variant_id"]: card["mechanism_class"] for card in cards}


def render_locus_report(locus_id: str, cards: Sequence[Mapping[str, Any]], t: RunTables) -> str:
    """The report of a locus; ``cards`` are the cards of its variants."""
    locus = t.loci.row(by_predicate=pl.col("locus_id") == locus_id, named=True)
    posterior = t.posterior.filter(pl.col("locus_id") == locus_id).sort("rank")
    classes = _classes(cards)
    candidates = [
        row | {"mechanism_class": classes.get(row["variant_id"])}
        for row in posterior.join(
            _first_genes(t), on="variant_id", how="left", maintain_order="left"
        ).iter_rows(named=True)
    ]
    shared = posterior.filter("in_cs95", "in_cs95_uniform").height
    return _render(
        "locus_report.md.j2",
        locus=locus,
        first_pass_share=t.first_pass_share[locus_id],
        candidates=candidates,
        annotations=ANNOTATIONS,
        log_z_locus=posterior["log_z_locus"][0],
        level=t.credible_level,
        shared=shared,
        class_note=CLASS_NOTE,
        flag_text=mechanism.ALL_FLAG_TEXT,
        susie=locus.get("n_effects") is not None,
        **_notices(cards, t),
    )


def _theta_rows(theta: Mapping[str, Any]) -> list[dict[str, Any]]:
    """One row for each prior weight: its value, interval, source and a rejected estimate.

    Of a weight estimated in the run it is also said whether the value or an end of the
    interval lies at a bound of the range that the estimate was restricted to.
    """
    intervals = theta["intervals"] or {}
    lookup = theta.get("lookup") or {}
    rows: list[dict[str, Any]] = []
    for name in ANNOTATIONS:
        part = "local" if name in LOCAL else "lookup"
        reason = theta.get("reason") if part == "local" else lookup.get("reason")
        value, interval = theta["theta"][name], intervals.get(name)
        bounds = theta["constraints"][name] if theta["source"][part] == "eb" else ()
        at_bound, low, high = (
            any(math.isclose(x, bound, abs_tol=_AT_BOUND) for bound in bounds)
            for x in (value, *(interval or (math.nan, math.nan)))
        )
        rows.append(
            {
                "name": name,
                "value": value,
                "interval": interval,
                "at_bound": at_bound,
                "low_at_bound": low,
                "high_at_bound": high,
                "marked": at_bound or low or high,
                "part": part,
                "source": theta["source"][part],
                "rejected": reason,
            }
        )
    return rows


def _locus_rows(t: RunTables, cards: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The rows of the locus table, in the order of ``t.loci``."""
    classes = _classes(cards)
    n_cards = Counter(card["locus_id"] for card in cards)
    top = t.posterior.filter(pl.col("rank") == 1).select("locus_id", "pip")
    table = t.loci.join(top, on="locus_id", how="left", maintain_order="left").join(
        _first_genes(t),
        left_on="top_variant",
        right_on="variant_id",
        how="left",
        maintain_order="left",
    )
    return [
        row
        | {
            "mechanism_class": classes.get(row["top_variant"]),
            "n_cards": n_cards[row["locus_id"]],
        }
        for row in table.iter_rows(named=True)
    ]


def _diagnostics(t: RunTables) -> dict[str, Any]:
    loci = t.loci

    def flagged(name: str) -> int:
        return loci.filter(pl.col("flags").list.contains(name)).height

    return {
        "n_loci": loci.height,
        # The checks of W and of the weights are made on the single-signal loci only.
        "n_single_signal": loci["theta_stable"].count(),
        "n_candidates": t.posterior.height,
        "n_missing": int(t.m2_variant["backend_missing"].sum()),
        "prior_changed_top": int(loci["prior_changed_top"].sum()),
        "theta_sensitive": flagged("theta_sensitive"),
        "w_sensitive": flagged("w_sensitive"),
        "coverage_low": flagged("coverage_low"),
        "coverage_lowered": flagged("coverage_lowered"),
        "max_bound": loci["excluded_mass_bound"].max(),
        "sensitivity": t.theta["sensitivity"],
    }


def render_summary(
    t: RunTables, cards: Sequence[Mapping[str, Any]], manifest: Mapping[str, Any]
) -> str:
    """The summary of the run.

    Of ``manifest`` the entries ``run_dir``, ``input``, ``epispectra_version``, ``seed``,
    ``bundle_version``, ``backend`` and the ``warnings`` of ``stages`` are read, so that
    the content of ``manifest.json`` will do.
    """
    raised = Counter(name for card in cards for name in card["flags"]["list"])
    stages = manifest["stages"]
    susie_run = "n_effects" in t.loci.columns
    lookup = t.theta.get("lookup") or {}
    return _render(
        "summary.md.j2",
        loci=_locus_rows(t, cards),
        level=t.credible_level,
        n_cards=len(cards),
        class_note=CLASS_NOTE,
        theta=t.theta,
        weights=_theta_rows(t.theta),
        eb=t.theta if t.theta["mode"] == "eb" else None,
        eb_lookup_notice=EB_LOOKUP_NOTICE if lookup.get("used") == "eb" else None,
        diagnostics=_diagnostics(t),
        flags=[
            (name, raised[name])
            for name in (*mechanism.FLAGS, *(mechanism.PATH_FLAGS if susie_run else ()))
        ],
        flag_text=mechanism.ALL_FLAG_TEXT,
        susie_run=susie_run,
        groups=t.groups,
        auto_min_loci=AUTO_MIN_LOCI,
        enrichment=t.enrichment.rows(named=True),
        manifest=manifest,
        warnings=[
            (name, warning)
            for name in STAGES
            if name in stages
            for warning in stages[name]["warnings"]
        ],
        **_notices(cards, t),
    )
