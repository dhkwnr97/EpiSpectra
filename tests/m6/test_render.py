# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702, E741
"""Cards and reports as Markdown, and the AlphaGenome notice."""

import json
import re
from typing import Any

import jinja2
import polars as pl
import pytest

from epispectra.m5.estimate import EB_LOOKUP_NOTICE
from epispectra.m6.cards import RunTables, build_card
from epispectra.m6.mechanism import CLASSES, FLAG_TEXT, FLAGS
from epispectra.m6.notice import AG_MODIFICATION_NOTE, AG_OUTPUT_NOTICE
from epispectra.m6.render import render_card_md, render_locus_report, render_summary
from tests.m6.conftest import change, planted, set_row, top_variant


def test_markdown_is_deterministic_and_plain(tables):
    card = build_card(top_variant(tables), tables); md = render_card_md(card)
    assert md == render_card_md(json.loads(json.dumps(card)))
    lines = md.splitlines()
    assert lines[0] == f"# {card['variant_id']}, locus {card['locus_id']}" and "A hypothesis class, not a validated mechanism." in lines[2]
    assert [l for l in lines if l.startswith("## ")] == ["## 1. Statistical evidence", "## 2. Evidence ledger", "## 3. Molecular effect", "## 4. Sequence cause",
                                                       "## 5. Observed context", "## 6. Target genes", "## 7. Reliability flags"]
    assert not re.search(r"[\u2500-\u257f]|\+--|--\+", md)                 # no box-drawing characters


def test_notice_follows_alphagenome_content(tables, tables_no_backend):    # A11
    with_ag = build_card(top_variant(tables), tables); without = build_card(top_variant(tables_no_backend), tables_no_backend)
    assert render_card_md(with_ag).rstrip().endswith(AG_OUTPUT_NOTICE.rstrip()) and with_ag["notice"] == AG_OUTPUT_NOTICE
    assert without["notice"] is None and AG_OUTPUT_NOTICE not in render_card_md(without)


def test_missing_field_fails_loudly(tables):
    card = build_card(top_variant(tables), tables); del card["stat"]["pip"]
    with pytest.raises(jinja2.UndefinedError):
        render_card_md(card)


# --- rules beyond the brief ------------------------------------------------------


def _card(t: RunTables) -> dict[str, Any]:
    return build_card(top_variant(t), t)


def _cards(t: RunTables) -> list[dict[str, Any]]:
    return [build_card(v, t) for v in t.selected["variant_id"].to_list()]


def _manifest(**stages: list[str]) -> dict[str, Any]:
    return {
        "run_dir": "run-1", "input": {"path": "sumstats.tsv", "sha256": "0" * 64}, "epispectra_version": "2.0.0",
        "seed": 1, "bundle_version": "2.0.0-mini", "backend": {"name": "fake", "model_version": None, "lookups": 3},
        "stages": {name: {"warnings": warnings} for name, warnings in stages.items()},
    }


def test_every_statistic_of_a_card_must_be_there(tables: RunTables) -> None:
    card = _card(tables)
    card["context"]["in_ccre"] = True  # outside an element its fields are not shown
    for part in ("stat", "context"):
        for name in set(card[part]) - {"source"}:
            less = card | {part: {k: v for k, v in card[part].items() if k != name}}
            with pytest.raises(jinja2.UndefinedError):
                render_card_md(less)
    for name in ("avi", "ag_impact", "ag_source", "judged_by", "splicing", "strong_outputs"):
        less = card | {"molecular": {k: v for k, v in card["molecular"].items() if k != name}}
        with pytest.raises(jinja2.UndefinedError):
            render_card_md(less)
    for name in ("motifs", "motifs_scanned", "tf_hits", "tier2"):
        less = card | {"sequence": {k: v for k, v in card["sequence"].items() if k != name}}
        with pytest.raises(jinja2.UndefinedError):
            render_card_md(less)
    for name in ("notice", "ledger", "genes", "flags", "class_note", "mechanism_class", "thresholds"):
        with pytest.raises(jinja2.UndefinedError):
            render_card_md({k: v for k, v in card.items() if k != name})


def test_number_formats(tables: RunTables) -> None:
    card = _card(tables)
    card["stat"] |= {"pip": 0.5, "pip_uniform": 0.000123456, "neg_log10_p": 349.437, "log_bf": -0.001, "z": 7.005}
    card["molecular"]["accessibility"]["quantile"] = -0.99679
    md = render_card_md(card)
    assert "| PIP | 0.500 | 0.000123 |" in md and "- p: 10^-349.4\n" in md
    assert "- Log Bayes factor: 0.00 nats" in md and "| -0.996 |" in md
    card["stat"] |= {"pip": 1.0, "pip_uniform": 1.5e-9}
    assert "| PIP | 1.00 | 1.50e-09 |" in render_card_md(card)


def test_missing_values_are_no_data(tables_no_backend: RunTables) -> None:
    t = tables_no_backend
    variant_id = top_variant(t)
    change(t, links=t.links.clear())
    change(t, context=t.context.filter(pl.col("variant_id") != variant_id))
    md = render_card_md(build_card(variant_id, t))
    sections = {part.splitlines()[0]: part for part in md.split("\n## ")[1:]}
    assert sections["3. Molecular effect"].splitlines()[2] == "No data."
    assert sections["6. Target genes"].splitlines()[2:] == ["No data."]
    for line in ("- Regulatory element (cCRE): No data.", "- Activity (ctx_active): No data.", "| Accessibility | No data. |"):
        assert line in sections["5. Observed context"]
    assert "None" not in md and "nan" not in md


def test_every_class_has_its_rule_and_every_flag_its_sentence(tables: RunTables) -> None:
    card = _card(tables)
    rules = {name: render_card_md(card | {"mechanism_class": name}).splitlines()[4] for name in CLASSES}
    assert len(set(rules.values())) == len(CLASSES)
    flags = {"list": list(FLAGS), "text": FLAG_TEXT}
    md = render_card_md(card | {"flags": flags})
    assert all(f"- {name}: {FLAG_TEXT[name]}\n" in md for name in FLAGS)


def test_judged_by_has_one_sentence_each(tables: RunTables) -> None:
    card = _card(tables)
    md = {
        rule: render_card_md(card | {"molecular": card["molecular"] | {"judged_by": rule}})
        for rule in ("group_tracks", "impact_score")
    }
    first, second = "judged on the tracks of the run's cell-type group", "judged together on the impact score"
    assert first in md["group_tracks"] and second not in md["group_tracks"]
    assert second in md["impact_score"] and first not in md["impact_score"]


def test_avi_is_labelled_by_its_source(tables: RunTables) -> None:
    card = _card(tables)
    other = card | {"molecular": card["molecular"] | {"ag_source": "context_max"}}
    assert "- AVI score" in render_card_md(card) and "AVI" not in render_card_md(other)


def test_motif_sentences(tables: RunTables) -> None:
    card = _card(tables)
    motif = {"motif_id": "M|1", "tf_names": ["JUN", "FOS"], "change": "gain", "direction": "loss", "source": "local_scan"}

    def text(**sequence: object) -> str:
        return render_card_md(card | {"sequence": card["sequence"] | sequence})

    sentence = "A sequence match only; not evidence of binding."
    assert "| M\\|1 | JUN, FOS | gain | loss | local_scan |" in text(motifs=[motif]) and sentence in text(motifs=[motif])
    assert "The motif scan found no gained or lost motif." in text(motifs=[], motifs_scanned=True)
    unknown = text(motifs=[], motifs_scanned=False)
    assert "may not have covered this variant" in unknown and "found no" not in unknown and sentence not in unknown


@pytest.mark.parametrize("status, reason", [("skipped", "no_live_backend"), ("failed", "LiveError")])
def test_tier2_without_a_result(tables: RunTables, status: str, reason: str) -> None:
    card = _card(tables)
    concordance = {"spearman": None, "rank_diff": None, "n_ccre": None, "discordant": None}
    tier2 = {
        "status": status, "reason": reason, "ism_scorer": None, "ism_track_id": None, "ism": None,
        "motif_compare": None, "ref_concordance": concordance,
    }
    md = render_card_md(card | {"sequence": card["sequence"] | {"tier2": tier2}})
    assert f"Tier 2 analysis: {status} ({reason})." in md and "In silico mutagenesis: No data." in md
    assert "- Discordant: No data." in md
    md = render_card_md(card | {"sequence": card["sequence"] | {"tier2": None}})
    assert "No data. This variant was not analysed." in md


def test_palindromic_allele_gets_a_caution(tables: RunTables) -> None:
    variant_id = planted(tables, quantile=0.5, ea_is_alt=True, beta=0.1)
    card = build_card(variant_id, tables)
    caution = "may be reversed"
    card["flags"]["list"] = [name for name in card["flags"]["list"] if name != "direction_ambiguous"]
    assert caution not in render_card_md(card)
    card["flags"] = {"list": ["direction_ambiguous"], "text": FLAG_TEXT}
    assert caution in render_card_md(card)


def test_locus_report(tables: RunTables) -> None:
    locus_id = tables.loci["locus_id"][0]
    cards = [card for card in _cards(tables) if card["locus_id"] == locus_id]
    candidates = tables.posterior.filter(pl.col("locus_id") == locus_id).sort("rank")
    set_row(tables, "loci", pl.col("locus_id") == locus_id, flags=["coverage_lowered", "single_signal_assumed"])
    md = render_locus_report(locus_id, cards, tables)
    rows = [line for line in md.splitlines() if re.match(r"\| \d+ \| chr", line)]
    assert [row.split(" | ")[1] for row in rows] == candidates["variant_id"].to_list()
    classes = {card["variant_id"]: card["mechanism_class"] for card in cards}
    genes = dict(tables.links.filter(pl.col("rank") == 1).select("variant_id", "gene_symbol").iter_rows())
    assert len(classes) < candidates.height
    for row in rows:
        cells = [cell.strip() for cell in row.split("|")[1:-1]]
        assert cells[-2] == classes.get(cells[1], "") and cells[-1] == genes[cells[1]]
    assert "- coverage_lowered: " in md and f"- single_signal_assumed: {FLAG_TEXT['single_signal_assumed']}" in md
    assert md.endswith(f"\n\n{AG_MODIFICATION_NOTE}\n\n{AG_OUTPUT_NOTICE}\n")


def test_summary_counts_and_warnings(tables: RunTables) -> None:
    cards = _cards(tables)
    warnings = ['a "quoted" <warning> & more', "second | one"]
    md = render_summary(tables, cards, _manifest(m6=["last"], m2_lookup=warnings, m0=[]))
    at = [md.index(f"- {stage}: {text}\n") for stage, text in (("m2_lookup", warnings[0]), ("m2_lookup", warnings[1]), ("m6", "last"))]
    assert at == sorted(at)
    for name in FLAGS:
        n = sum(name in card["flags"]["list"] for card in cards)
        assert f"| {name} | {n} | {FLAG_TEXT[name]} |" in md
    assert all(f"[{locus_id}]({locus_id}.md)" in md for locus_id in tables.loci["locus_id"])
    for row in tables.enrichment.iter_rows(named=True):
        assert f"| {row['group']} | {row['enrichment']:.2f} |" in md
    assert md.endswith(f"{AG_MODIFICATION_NOTE}\n\n{AG_OUTPUT_NOTICE}\n")


def _sources(t: RunTables, **theta: object) -> dict[str, str]:
    change(t, theta=t.theta | theta)
    md = render_summary(t, [], _manifest())
    rows = [line.split(" | ") for line in md.split("## Prior weights")[1].split("##")[0].splitlines()]
    return {row[0][2:].split(" ")[0]: row[3][:-2] for row in rows if len(row) == 4 and "(" in row[0] and "nats" not in row[1]}


_HOLDOUT_USE = "the held-out loci choose the weights, so that the score is not an independent validation"
_TEST = {"n_loci": 24, "mean_diff": 1.25, "se": 0.17, "t": 7.19, "df": 23, "p": 0.99, "alpha": 0.05, "significant": False}


def _eb_record(**values: object) -> dict[str, Any]:
    """The entries that mode "eb" adds to ``m5_theta.json``; numbers that occur nowhere else."""
    fit = {"theta": {"ctx_active": 1.0}, "objective": 615.6, "converged": True}
    return {
        "used": "eb", "reason": None, "fit": fit, "multiple_optima": False,
        "holdout": {"uniform": 16.191, "fixed": 16.514, "eb": 17.44}, "holdout_test": _TEST, "holdout_use": _HOLDOUT_USE,
        "n_loci_est": 36, "n_loci_holdout": 24, "lookup": None, "n_boot": 213,
    } | values


def _lookup_record(**values: object) -> dict[str, Any]:
    fit = {"theta": {"ag_impact": 1.0, "ag_x_ctx": 0.2}, "objective": 10.0, "converged": True}
    return {
        "used": "eb", "reason": None, "fit": fit, "multiple_optima": False,
        "holdout": {"none": 3.111, "fixed": 3.222, "eb": 3.333}, "holdout_test": _TEST, "holdout_use": _HOLDOUT_USE,
    } | values


def _weights_section(t: RunTables) -> str:
    return render_summary(t, [], _manifest()).split("## Prior weights")[1].split("## Diagnostics")[0]


def _with_eb(t: RunTables, ctx_active: float, interval: list[float], **record: object) -> str:
    """The section on the weights of a run whose local weights were estimated."""
    theta = t.theta | {"mode": "eb", "source": {"local": "eb", "lookup": "prespecified"}} | _eb_record(**record)
    theta["theta"] = t.theta["theta"] | {"ctx_active": ctx_active}
    theta["intervals"] = {"ctx_active": interval, "e2g_linked": [-0.5, 0.25], "coding_splice": [0.1, 0.2]}
    change(t, theta=theta)
    return _weights_section(t)


def test_a_weight_at_its_bound_is_marked_with_its_interval(tables: RunTables) -> None:
    low, high = tables.theta["constraints"]["ctx_active"]
    text = _with_eb(tables, high, [3.5, high])
    (row,) = [line for line in text.splitlines() if line.startswith("| ctx_active")]
    assert f"| {high:.2f} (bound) | 3.50 to {high:.2f} (bound) | estimated in this run |" in row
    assert text.count("(bound)") == 3 and "(bound) marks an estimated weight" in text
    # The pre-specified ag_x_ctx sits at its bound too, which says nothing of an estimate.
    assert tables.theta["theta"]["ag_x_ctx"] == pytest.approx(tables.theta["constraints"]["ag_x_ctx"][1])
    text = _with_eb(tables, 1.0, [low, 2.0])
    assert f"| 1.00 | {low:.2f} (bound) to 2.00 |" in text


def test_summary_of_an_estimate_says_what_it_rests_on(tables: RunTables) -> None:
    text = _with_eb(tables, 1.5, [0.5, 2.5])
    assert "(bound)" not in text and "| 1.50 | 0.50 to 2.50 | estimated in this run |" in text
    assert "95% percentile bootstrap interval over loci, from 213 resamples" in text
    assert "used 36 loci; the number of loci held out is 24" in text
    (line,) = [x for x in text.splitlines() if x.startswith("Held-out comparison")]
    for part in ("uniform prior 16.191", "frozen weights 16.514", "estimate 17.440", "Decision: the estimate is used.", _HOLDOUT_USE):
        assert part in line
    assert "convergence" not in text and "optimum" not in text and "not tested" not in text
    assert "\n\n\n" not in text


def test_summary_of_an_estimate_that_is_not_the_good_case(tables: RunTables) -> None:
    fit = _eb_record()["fit"] | {"converged": False}
    text = _with_eb(tables, 1.5, [0.5, 2.5], fit=fit, multiple_optima=True, holdout_test=None)
    assert "did not report convergence" in text and "more than one optimum" in text
    assert "was not tested" in text
    text = _with_eb(tables, 1.5, [0.5, 2.5], holdout=None, holdout_test=None, n_loci_holdout=0)
    assert "not made, because there was no held-out locus. Decision: the estimate is used." in text
    rejected = _with_eb(tables, 1.5, [0.5, 2.5], used="fixed", reason="coverage_bound", n_boot=0)
    assert "Decision: the frozen weights are used (coverage_bound)." in rejected and "resamples" not in rejected
    few = _with_eb(tables, 1.5, [0.5, 2.5], used="fixed", reason="too_few_loci", fit=None, multiple_optima=None,
                   holdout=None, holdout_test=None, n_boot=0, n_loci_est=12)
    assert "were not estimated, because only 12 loci were available" in few
    assert "not made, because there was no estimate." in few and "(too_few_loci)" in few


def test_summary_of_estimated_lookup_weights(tables: RunTables) -> None:
    text = _with_eb(tables, 1.5, [0.5, 2.5], lookup=_lookup_record(multiple_optima=True))
    (line,) = [x for x in text.splitlines() if "AlphaGenome weights (on the candidates)" in x]
    for part in ("weights of 0 3.111", "frozen weights 3.222", "estimate 3.333", _HOLDOUT_USE):
        assert part in line
    assert "estimate of the AlphaGenome weights has more than one optimum" in text
    assert "\n\n\n" not in text


def test_a_run_with_fixed_weights_says_nothing_of_an_estimate(tables: RunTables) -> None:
    assert tables.theta["mode"] == "fixed"
    text = _weights_section(tables)
    for word in ("(bound)", "resamples", "eld-out", "eld out", "convergence", "optimum"):
        assert word not in text, word


def test_sources_of_the_prior_weights_in_words(tables: RunTables) -> None:
    def source(local: str, lookup: str) -> dict[str, str]:
        return {"local": local, "lookup": lookup}

    fixed = _sources(tables, source=source("panel", "prespecified"))
    assert fixed["ctx_active"] == "panel estimate" and fixed["ag_impact"] == "pre-specified" and len(fixed) == 5
    none = _sources(tables, source=source("prespecified", "uniform"))
    assert none["ag_impact"] == "set to 0 (no AlphaGenome backend)"
    uniform = _sources(tables, mode="uniform", source=source("uniform", "uniform"))
    assert set(uniform.values()) == {"set to 0 (uniform prior)"}
    eb = {"mode": "eb", "reason": None, "lookup": None} | _eb_record()
    kept = _sources(tables, **eb, source=source("eb", "prespecified"))
    assert kept["ctx_active"] == "estimated in this run" and kept["ag_impact"] == "pre-specified"
    rejected = _sources(tables, **eb | {"reason": "too_few_loci", "used": "fixed"}, source=source("panel", "prespecified"))
    assert rejected["ctx_active"] == "estimate rejected (too_few_loci); frozen weights used"
    assert rejected["ag_impact"] == "pre-specified"
    lookup = _lookup_record() | {"used": "fixed", "reason": "holdout_worse_than_none"}
    half = _sources(tables, **eb | {"lookup": lookup}, source=source("eb", "prespecified"))
    assert half["ag_impact"] == "estimate rejected (holdout_worse_than_none); frozen weights used"
    assert half["ctx_active"] == "estimated in this run"


@pytest.mark.parametrize("used, shown", [("eb", True), ("fixed", False)])
def test_notice_of_lookup_weights_estimated_from_alphagenome(tables: RunTables, used: str, shown: bool) -> None:
    change(tables, theta=tables.theta | {"mode": "eb"} | _eb_record(lookup=_lookup_record(used=used)))
    assert (EB_LOOKUP_NOTICE in render_summary(tables, [], _manifest())) == shown


def test_intervals_are_shown_where_given(tables: RunTables) -> None:
    change(tables, theta=tables.theta | {"intervals": {"ctx_active": [0.5, 1.25]}})
    md = render_summary(tables, [], _manifest())
    assert "| 0.50 to 1.25 |" in md and "| No data. | pre-specified |" in md


def test_reports_without_alphagenome_carry_no_notice(tables_no_backend: RunTables) -> None:
    t = tables_no_backend
    for text in (render_summary(t, _cards(t), _manifest()), render_locus_report(t.loci["locus_id"][0], [], t)):
        assert AG_OUTPUT_NOTICE not in text and AG_MODIFICATION_NOTE not in text


def test_reports_of_a_backend_run_without_any_score_carry_the_notice(tables: RunTables) -> None:
    empty = pl.lit(None, pl.Float64)
    change(tables, m2_variant=tables.m2_variant.with_columns(avi=empty, ag_impact=empty, backend_missing=True))
    for text in (
        render_summary(tables, [], _manifest()),
        render_locus_report(tables.loci["locus_id"][0], [], tables),
    ):
        assert text.endswith(f"\n\n{AG_MODIFICATION_NOTE}\n\n{AG_OUTPUT_NOTICE}\n")


def test_variant_outside_an_element_says_so(tables: RunTables) -> None:
    card = _card(tables)
    sentence = "The variant does not lie in a regulatory element (cCRE) of the reference bundle."
    fields = ("Regulatory element (cCRE):", "Element class:", "| Mark |", "Biosamples with the strongest signal", "Rank difference of the")
    empty = dict.fromkeys(name for name in card["context"] if name.startswith(("q_", "ccre_")) or name == "top_biosamples")
    for in_ccre in (True, False, None):
        md = render_card_md(card | {"context": card["context"] | empty | {"in_ccre": in_ccre}})
        assert (sentence in md) == (in_ccre is False)
        assert [name in md for name in fields] == [in_ccre is not False] * len(fields)
        section = md.split("## 5. Observed context")[1].split("## 6")[0]
        assert ("- Regulatory element (cCRE): No data." in section) == (in_ccre is not False)
        assert "- Activity (ctx_active):" in section and "- Chromatin compartment:" in section


def test_ledger_says_what_stands_in_for_a_missing_score(
    tables: RunTables, tables_no_backend: RunTables
) -> None:
    variant_id = top_variant(tables)
    medians = (
        "This variant has no AlphaGenome score of its own. The annotation values of ag_impact and ag_x_ctx in the "
        "ledger are the medians of each over the scored candidates of the locus, or 0 if the locus has none, so "
        "the ag_x_ctx row is not this variant's impact score times its activity."
    )
    unused = (
        "This run used no sequence backend, so the two AlphaGenome terms, ag_impact and ag_x_ctx, are not used: "
        "their values and contributions are 0."
    )
    md = render_card_md(build_card(variant_id, tables))
    assert medians not in md and unused not in md
    set_row(tables, "posterior", pl.col("variant_id") == variant_id, flags=["backend_missing"])
    md = render_card_md(build_card(variant_id, tables))
    assert medians in md and unused not in md
    card = _card(tables_no_backend)
    md = render_card_md(card)
    assert unused in md and medians not in md
    terms = {term["name"]: term for term in card["ledger"]["terms"]}
    assert all(terms[name]["value"] == terms[name]["nat"] == 0 for name in ("ag_impact", "ag_x_ctx"))


def test_summary_states_the_levels_of_the_enrichment_bounds(tables: RunTables) -> None:
    assert (
        "Enrichment is the posterior under the uniform prior that lies in active elements of a group, divided by the "
        "fraction of variants in them. Each interval is a 95% percentile bootstrap interval for its group alone. The "
        "simultaneous lower bound is a one-sided 97.5% bound that holds for all groups at once (bootstrap-t on the log "
        "scale); because the two use different bootstrap methods, it can lie above the lower end of a group's own "
        "interval.\n"
    ) in render_summary(tables, [], _manifest())


@pytest.mark.parametrize(
    "value, shown",
    [
        (-0.98961, "-0.989"), (0.99, "0.990"), (0.98996, "0.989"), (0.9899999999999999, "0.989"),
        (-0.0004, "0.000"), (0.0, "0.000"), (1.0, "1.000"), (5e-324, "0.000"), (None, "No data."),
    ],
)
def test_quantiles_are_truncated(tables: RunTables, value: float | None, shown: str) -> None:
    card = _card(tables)
    card["molecular"]["accessibility"]["quantile"] = value
    card["molecular"] |= {"avi": value, "ag_impact": value}
    card["context"] |= {"in_ccre": True, "ctx_active": value, "q_ctcf": value}
    card["ledger"]["terms"][1]["value"] = 0.98996
    md = render_card_md(card)
    (row,) = [line for line in md.splitlines() if line.startswith("| accessibility |")]
    assert row.split(" | ")[4] == shown
    assert f"- Impact score derived from it: {shown}\n" in md and f"- Activity (ctx_active): {shown}\n" in md
    assert f"| CTCF | {shown} |" in md and " | 0.989 | " in md
    assert md.count("truncated") == 1


def test_locus_report_tells_the_level_from_the_measured_share(tables: RunTables) -> None:
    locus_id = tables.loci["locus_id"][0]
    set_row(tables, "loci", pl.col("locus_id") == locus_id, coverage=0.999)
    change(tables, first_pass_share=tables.first_pass_share | {locus_id: 0.25796})
    md = render_locus_report(locus_id, [], tables)
    assert "- Coverage level used to choose the candidates: 0.999\n" in md
    assert "- Share of the first-pass posterior that the candidates hold: 0.257\n" in md


def test_summary_says_which_loci_the_enrichment_covers(tables: RunTables) -> None:
    def text(requested: object, flags: list[str], excluded: list[str], n: int) -> str:
        scope = {"excluded_chroms": excluded, "n_loci": n, "n_loci_run": 60}
        groups = {"requested": requested, "groups": ["b_cell"], "flags": flags, "enrichment": scope}
        change(tables, groups=groups)
        return render_summary(tables, [], _manifest())

    auto = text("auto", ["context_auto_selected"], ["chr8", "chr22"], 36)
    assert "The table covers the loci outside chr8 and chr22: 36 of the 60 loci of the run.\n" in auto
    rule = (
        "The setting auto takes the group with the largest enrichment among those whose simultaneous lower bound is "
        "above 1, if the table has at least 10 loci; the interval of a group plays no part.\n"
    )
    assert rule in auto and "context_auto_selected: the group was chosen" in auto
    unresolved = text("auto", ["context_unresolved"], ["chr8", "chr22"], 36)
    assert rule in unresolved and "context_unresolved: no group met the conditions" in unresolved
    named = text(["b_cell"], [], [], 60)
    assert "The table covers all loci of the run: 60 of 60.\n" in named and rule not in named


@pytest.mark.parametrize("bound, shown", [(None, "not defined"), (0.0, "not defined"), (1.234, "1.23")])
def test_a_bound_that_is_not_defined_is_no_number(tables: RunTables, bound: float | None, shown: str) -> None:
    change(tables, enrichment=tables.enrichment.with_columns(select_low=pl.lit(bound, pl.Float64)))
    section = render_summary(tables, [], _manifest()).split("| Group | Enrichment |")[1]
    rows = [line for line in section.splitlines()[2:] if line.startswith("| ")]
    assert rows and all(row.split(" | ")[3] == shown for row in rows[: tables.enrichment.height])
