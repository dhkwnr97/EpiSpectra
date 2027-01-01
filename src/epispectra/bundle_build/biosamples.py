"""The biosample and group tables of the bundle from biosample metadata and group rules.

``metadata`` has one row per biosample with these columns; other columns are ignored.

- ``biosample_id`` (String): unique, used as a file name.
- ``name`` (String)
- ``ontology_id`` (String): the term that the rules match, for example ``CL:0000236``.
- ``organ`` (String, may be null): one organ, used for a biosample no rule names.
- ``has_access``, ``has_h3k27ac``, ``has_h3k4me1``, ``has_h3k4me3``, ``has_h3k27me3``,
  ``has_ctcf`` (Boolean): whether a signal file of the mark exists. H3K4me1 and
  H3K27me3 are not built, so their flags are false.

Accessibility comes from DNase-seq only.

The rules file is YAML: ``groups`` is a list of entries with ``group``, ``family``,
``curated``, ``description`` and ``terms`` (ontology ids). A biosample whose term
no entry lists goes to ``auto_<organ>``, or ``auto_other`` without an organ.
"""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import polars as pl
import yaml

from epispectra.bundle.reader import BIOSAMPLES_SCHEMA, GROUPS_SCHEMA
from epispectra.bundle_build.signals import BUILT_MARKS, MARKS, check_biosample_ids

_LOG = logging.getLogger(__name__)
_NAME = re.compile(r"[a-z0-9_]+")
_KEYS = {"group", "family", "curated", "description", "terms"}
_METADATA = ("biosample_id", "name", "ontology_id", "organ", *(f"has_{m}" for m in MARKS))


@dataclass(frozen=True)
class _Rule:
    group: str
    family: str
    curated: bool
    description: str


def _load_rules(path: Path) -> dict[str, _Rule]:
    """From ontology id to its rule."""

    def fail(problem: str) -> ValueError:
        return ValueError(f"{path.name}: {problem}")

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    entries = data.get("groups") if isinstance(data, dict) else None
    if not isinstance(entries, list):
        raise fail("expected a list under 'groups'")
    rules: dict[str, _Rule] = {}
    names: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != _KEYS:
            raise fail(f"every group has the keys {', '.join(sorted(_KEYS))}")
        group, family, terms = entry["group"], entry["family"], entry["terms"]
        for value in (group, family):
            if not isinstance(value, str) or not _NAME.fullmatch(value):
                raise fail(f"{value!r} is not a name of lower-case letters, digits and '_'")
        if group == "all" or group.startswith("auto_"):
            raise fail(f"the group name {group!r} is reserved")
        if group in names:
            raise fail(f"group {group!r} is listed twice")
        names.add(group)
        if not isinstance(entry["curated"], bool):
            raise fail(f"{group}: curated is true or false")
        if not isinstance(terms, list) or not all(isinstance(t, str) for t in terms):
            raise fail(f"{group}: terms is a list of ontology ids")
        rule = _Rule(group, family, entry["curated"], str(entry["description"]))
        for term in terms:
            if term in rules:
                raise fail(f"{term} is in {rules[term].group!r} and {group!r}")
            rules[term] = rule
    return rules


def _automatic(organ: str | None) -> _Rule:
    slug = re.sub(r"[^a-z0-9]+", "_", (organ or "").lower()).strip("_") or "other"
    return _Rule(
        f"auto_{slug}",
        slug,
        False,
        f"automatic draft: biosamples of organ '{slug}' that no rule names",
    )


def draft_groups(metadata: pl.DataFrame, rules: Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The tables ``biosamples`` and ``groups``; ``groups`` ends with the group ``all``.

    ``biosample_idx`` follows the order of ``biosample_id``. The biosample table
    also has ``access_assay``. The number of groups is logged.
    """
    missing = [column for column in _METADATA if column not in metadata.columns]
    if missing:
        raise ValueError(f"metadata lacks the columns {', '.join(missing)}")
    required = [column for column in _METADATA if column != "organ"]
    if sum(metadata.select(required).null_count().row(0)):
        raise ValueError("metadata has a null outside the column organ")
    if metadata["biosample_id"].is_duplicated().any():
        raise ValueError("metadata lists a biosample_id twice")
    check_biosample_ids(metadata["biosample_id"])
    for mark in sorted(set(MARKS) - set(BUILT_MARKS)):
        if metadata[f"has_{mark}"].any():
            raise ValueError(f"has_{mark} is true, but {mark} is not built")

    by_term = _load_rules(rules)
    rows = metadata.sort("biosample_id")
    chosen = [
        by_term.get(term) or _automatic(organ)
        for term, organ in rows.select("ontology_id", "organ").iter_rows()
    ]
    biosamples = rows.with_columns(
        biosample_idx=pl.int_range(pl.len()),
        group=pl.Series([rule.group for rule in chosen], dtype=pl.String),
        access_assay=pl.when("has_access").then(pl.lit("DNase-seq")),
    ).select(
        *(pl.col(name).cast(dtype) for name, dtype in BIOSAMPLES_SCHEMA.items()),
        "access_assay",
    )

    used = {rule.group: rule for rule in chosen}
    group_rows: list[dict[str, object]] = []
    for name in [*sorted(used), "all"]:
        members = biosamples if name == "all" else biosamples.filter(pl.col("group") == name)
        rule = used.get(name) or _Rule("all", "all", False, "maximum over all groups")
        group_rows.append(
            {
                "group": name,
                "family": rule.family,
                "curated": rule.curated,
                "description": rule.description,
                "n_biosamples": members.height,
                **{f"n_{mark}": int(members[f"has_{mark}"].sum()) for mark in MARKS},
            }
        )
    groups = pl.DataFrame(group_rows, schema=GROUPS_SCHEMA)
    n_curated = sum(rule.curated for rule in used.values())
    _LOG.info(
        "%d groups (%d curated, %d not curated) and 'all' for %d biosamples",
        len(used),
        n_curated,
        len(used) - n_curated,
        biosamples.height,
    )
    unused = sorted({r.group for r in by_term.values()} - set(used))
    if unused:
        _LOG.warning("no biosample for the groups %s", ", ".join(unused))
    return biosamples, groups
