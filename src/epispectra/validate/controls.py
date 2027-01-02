"""V5: the positive-control loci (A9).

A person judges A9. Each control is a run restricted to one locus; the table puts what is
expected from the literature next to what the card of the variant says. The three machine
checks are for reference.
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Self

import polars as pl
import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from epispectra.bundle import Bundle
from epispectra.config import load_config
from epispectra.m6.cards import safe_name
from epispectra.m6.mechanism import CLASSES
from epispectra.validate.report import InputLoader, ItemResult, uses_backend

_TOP_GENES = 3
_CHECKS = ("class_ok", "context_ok", "gene_ok")
VERDICT = "judged by the owner"
_CRITERION = "the mechanism cards of the positive-control loci agree with the literature"
_CONTEXT_RULE = (
    "true if the groups of the run overlap the expected groups and the card says that the "
    "element of the variant is active there (ctx_active is at least the threshold active of "
    "the card), or if the groups of the top biosamples of the card overlap the expected groups"
)


class ExpectedControl(BaseModel):
    """One control of the file of expected values."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    variant_id: str
    alternates: list[str] = []  # other IDs of the same signal
    classes: list[str]
    groups: list[str]
    genes: list[str]
    doi: str | None = None
    note: str | None = None

    @field_validator("classes")
    @classmethod
    def _check_classes(cls, value: list[str]) -> list[str]:
        unknown = sorted(set(value) - set(CLASSES))
        if unknown:
            raise ValueError(f"unknown class {', '.join(unknown)}; the classes are {CLASSES}")
        return value

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        for variant_id in (self.variant_id, *self.alternates):
            if len(variant_id.split(":")) != 4:
                raise ValueError(f"{variant_id!r} is not a variant ID chr:pos:ref:alt")
        return self


class _Expected(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    loci: list[ExpectedControl] = Field(min_length=1)


def load_expected(path: Path) -> list[ExpectedControl]:
    """The controls of the file; a ``ValueError`` if it does not hold them."""
    loci = _Expected.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))).loci
    if len({entry.name for entry in loci}) != len(loci):
        raise ValueError(f"{path.name}: two controls have one name")
    return loci


def _card(run_dir: Path, variant_id: str) -> dict[str, Any] | None:
    """The card of the variant, that of the largest PIP if two loci have one."""
    paths = sorted((run_dir / "cards").glob(f"*/{safe_name(variant_id)}.json"))
    cards: list[dict[str, Any]] = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    cards = [card for card in cards if card["variant_id"] == variant_id]
    return max(cards, key=lambda card: card["stat"]["pip"]) if cards else None


def _groups_of(run_dir: Path, biosamples: Sequence[str]) -> list[str] | None:
    """The groups of the biosamples, from the bundle of the run; None without it."""
    root = load_config(run_dir / "config.resolved.yaml").reference.bundle
    if not root.is_dir():
        return None
    table = Bundle(root).biosamples()
    return sorted(set(table.filter(pl.col("biosample_id").is_in(list(biosamples)))["group"]))


def control_row(
    run_dir: Path, expected: Mapping[str, Any], loader: InputLoader | None = None
) -> dict[str, Any]:
    """What the run says about one control.

    ``name``, ``variant_id``, ``found`` (a card of the variant or of an alternate),
    ``rank``, ``pip``, ``mechanism_class``, ``groups``, ``top_biosamples``, ``top_genes``,
    ``class_ok``, ``context_ok`` (``_CONTEXT_RULE``), ``gene_ok``; ``ctx_active`` of the
    card; ``in_input``, ``top_variant_id`` (the
    largest PIP of the run), ``card_variant_id``, ``biosample_groups``, and the expected
    values under ``expected_classes``, ``expected_groups``, ``expected_genes``, ``doi``
    and ``note``. Without a card the three checks are false, and ``rank`` and ``pip``
    are those of the posterior if the variant is a candidate. The tables are read through
    ``loader``, without one with the rows of chr8 and chr22 dropped.
    """
    loader = loader or InputLoader()
    wanted = ExpectedControl.model_validate(dict(expected))
    ids = [
        v for v in (wanted.variant_id, *wanted.alternates) if loader.allows(v.split(":")[0])
    ]
    m0 = loader.table(run_dir / "m0_variants.parquet", ("variant_id",))
    posterior = loader.table(run_dir / "m5_posterior.parquet").sort(
        ["pip", "variant_id"], descending=[True, False]
    )
    card_id, card = next(
        ((v, card) for v in ids if (card := _card(run_dir, v)) is not None), (None, None)
    )
    row: dict[str, Any] = {
        "name": wanted.name,
        "variant_id": wanted.variant_id,
        "found": card is not None,
        "rank": None,
        "pip": None,
        "mechanism_class": None,
        "groups": [],
        "ctx_active": None,
        "top_biosamples": [],
        "biosample_groups": [],
        "top_genes": [],
        **dict.fromkeys(_CHECKS, False),
        "in_input": m0.filter(pl.col("variant_id").is_in(ids)).height > 0,
        "top_variant_id": posterior["variant_id"][0] if posterior.height else None,
        "card_variant_id": card_id,
        "expected_classes": wanted.classes,
        "expected_groups": wanted.groups,
        "expected_genes": wanted.genes,
        "doi": wanted.doi,
        "note": wanted.note,
    }
    if card is None:
        for variant_id in ids:
            mine = posterior.filter(pl.col("variant_id") == variant_id)
            if mine.height:
                row |= {"rank": mine["rank"][0], "pip": mine["pip"][0]}
                break
        return row
    groups: list[str] = card["context"]["groups"]
    biosamples: list[str] = card["context"]["top_biosamples"] or []
    of_biosamples = _groups_of(run_dir, biosamples)
    genes = [gene["gene_symbol"] for gene in card["genes"]["list"][:_TOP_GENES]]
    # The configured group alone would be right by configuration (ruling S23).
    active: float | None = card["context"]["ctx_active"]
    active_in_run = active is not None and active >= card["thresholds"]["active"]
    return row | {
        "rank": card["stat"]["rank"],
        "pip": card["stat"]["pip"],
        "mechanism_class": card["mechanism_class"],
        "groups": groups,
        "ctx_active": active,
        "top_biosamples": biosamples,
        "biosample_groups": of_biosamples,
        "top_genes": genes,
        "class_ok": card["mechanism_class"] in wanted.classes,
        "context_ok": (active_in_run and bool(set(wanted.groups) & set(groups)))
        or bool(set(wanted.groups) & set(of_biosamples or [])),
        "gene_ok": bool(set(wanted.genes) & set(genes)),
    }


def _text(value: object) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        return ", ".join(_text(item) for item in value)  # pyright: ignore[reportUnknownVariableType]
    return str(value)


def _columns(row: Mapping[str, Any]) -> dict[str, str]:
    """The cells of one control: expected next to what the run says."""
    unknown = row["biosample_groups"] is None
    cells: dict[str, object] = {
        "locus": row["name"],
        "expected variant": row["variant_id"],
        "card variant": row["card_variant_id"],
        "top variant of the run": row["top_variant_id"],
        "found": row["found"],
        "in input": row["in_input"],
        "rank": row["rank"],
        "pip": row["pip"],
        "expected classes": row["expected_classes"],
        "card class": row["mechanism_class"],
        "class_ok": row["class_ok"],
        "expected groups": row["expected_groups"],
        "run groups": row["groups"],
        "ctx_active": row["ctx_active"],
        "groups of the top biosamples": "bundle not available" if unknown else row["biosample_groups"],
        "top biosamples": row["top_biosamples"],
        "context_ok": row["context_ok"],
        "expected genes": row["expected_genes"],
        "card genes": row["top_genes"],
        "gene_ok": row["gene_ok"],
        "doi": row["doi"],
        "note": row["note"],
        "judgement (owner)": None,
    }
    return {name: _text(value).replace("\n", " ") for name, value in cells.items()}


def controls_report(rows: Sequence[Mapping[str, Any]]) -> str:
    """A Markdown table of the rows of ``control_row``, with a column for the owner."""
    cells = [_columns(row) for row in rows]
    names = list(cells[0]) if cells else []
    lines = [names, ["---"] * len(names), *([c[n].replace("|", "\\|") for n in names] for c in cells)]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def a9_entry(rows: Sequence[Mapping[str, Any]]) -> dict[str, object]:
    return {
        "criterion": _CRITERION,
        "verdict": VERDICT,
        "controls listed": len(rows),
        "controls with all three checks true": sum(all(row[c] for c in _CHECKS) for row in rows),
    }


def run_v5(
    expected: Sequence[ExpectedControl],
    runs: Mapping[str, Path],
    loader: InputLoader,
    run_notes: Mapping[str, str],
) -> ItemResult:
    """V5 on one finished run per control. ``run_notes`` are added to the notes."""
    rows = [control_row(runs[e.name], e.model_dump(), loader) for e in expected]
    table = pl.DataFrame([_columns(row) for row in rows])
    notes = {"context_ok": _CONTEXT_RULE, **run_notes}
    return ItemResult(
        sections={
            "v5_controls": table,
            "v5_notes": pl.DataFrame({"key": list(notes), "value": list(notes.values())}),
        },
        acceptance={"A9": a9_entry(rows)},
        ag_output=uses_backend(runs[e.name] for e in expected),
    )
