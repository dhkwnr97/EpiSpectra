"""The biosample and group tables from synthetic metadata, and the rules file of the repo."""

from pathlib import Path

import polars as pl
import pytest
import yaml

from epispectra.bundle.reader import BIOSAMPLES_SCHEMA, GROUPS_SCHEMA
from epispectra.bundle_build.biosamples import draft_groups
from epispectra.bundle_build.signals import BUILT_MARKS, MARKS

RULES_FILE = Path(__file__).parents[2] / "design" / "v2" / "bundle" / "group_rules.yaml"


def rule(group: str, curated: bool, *terms: str, family: str = "immune") -> dict[str, object]:
    return {
        "group": group,
        "family": family,
        "curated": curated,
        "description": f"group {group}",
        "terms": list(terms),
    }


def write_rules(tmp_path: Path, *entries: dict[str, object]) -> Path:
    path = tmp_path / "rules.yaml"
    path.write_text(yaml.safe_dump({"groups": list(entries)}), encoding="utf-8")
    return path


def metadata(*rows: tuple[str, str, str | None, tuple[str, ...]]) -> pl.DataFrame:
    return pl.DataFrame(
        [
            {"biosample_id": i, "name": f"name of {i}", "ontology_id": term, "organ": organ}
            | {f"has_{mark}": mark in marks for mark in MARKS}
            for i, term, organ, marks in rows
        ],
        schema_overrides={"organ": pl.String},
    )


METADATA = metadata(
    ("s3", "CL:0000182", "liver", ("access", "h3k27ac")),
    ("s1", "CL:0000236", "blood", ("access",)),
    ("s2", "CL:0000236", "blood", ("h3k27ac", "ctcf")),
    ("s4", "UBERON:0002048", "lung", ("access",)),
    ("s5", "UBERON:0001013", "adipose tissue", ("ctcf",)),
    ("s6", "EFO:0000001", None, ()),
)


def test_draft_groups_applies_rules_and_marks_curated(tmp_path: Path) -> None:
    rules = write_rules(
        tmp_path,
        rule("b_cell", True, "CL:0000236"),
        rule("hepatocyte", False, "CL:0000182", family="liver"),
        rule("unused", True, "CL:9999999"),
    )
    biosamples, groups = draft_groups(METADATA, rules)
    assert dict(biosamples.schema) == BIOSAMPLES_SCHEMA | {"access_assay": pl.String}
    assert biosamples.columns == [*BIOSAMPLES_SCHEMA, "access_assay"]
    assert biosamples["biosample_id"].to_list() == ["s1", "s2", "s3", "s4", "s5", "s6"]
    assert biosamples["biosample_idx"].to_list() == list(range(6))
    assert biosamples["group"].to_list() == [
        "b_cell", "b_cell", "hepatocyte", "auto_lung", "auto_adipose_tissue", "auto_other",
    ]  # fmt: skip
    assert biosamples["access_assay"].to_list() == [
        "DNase-seq", None, "DNase-seq", "DNase-seq", None, None,
    ]  # fmt: skip

    assert dict(groups.schema) == GROUPS_SCHEMA
    by_name = {row["group"]: row for row in groups.iter_rows(named=True)}
    assert groups["group"].to_list() == [
        "auto_adipose_tissue", "auto_lung", "auto_other", "b_cell", "hepatocyte", "all",
    ]  # fmt: skip
    assert by_name["b_cell"]["curated"] and not by_name["hepatocyte"]["curated"]
    assert not by_name["auto_lung"]["curated"] and by_name["auto_lung"]["family"] == "lung"
    assert by_name["auto_other"]["family"] == "other"
    for name, row in by_name.items():
        members = biosamples if name == "all" else biosamples.filter(group=name)
        assert row["n_biosamples"] == members.height
        for mark in MARKS:
            assert row[f"n_{mark}"] == members[f"has_{mark}"].sum()
    assert by_name["all"]["n_biosamples"] == 6


def test_draft_groups_does_not_depend_on_the_input_order(tmp_path: Path) -> None:
    rules = write_rules(tmp_path, rule("b_cell", True, "CL:0000236"))
    one, two = draft_groups(METADATA, rules), draft_groups(METADATA.reverse(), rules)
    assert one[0].equals(two[0]) and one[1].equals(two[1])


@pytest.mark.parametrize(
    ("entries", "message"),
    [
        ([rule("a", True, "X:1"), rule("b", True, "X:1")], "X:1 is in"),
        ([rule("a", True, "X:1"), rule("a", True, "X:2")], "twice"),
        ([rule("all", True, "X:1")], "reserved"),
        ([rule("auto_x", True, "X:1")], "reserved"),
        ([rule("B cell", True, "X:1")], "not a name"),
        ([{"group": "a"}], "keys"),
    ],
)
def test_draft_groups_rejects_bad_rules(
    tmp_path: Path, entries: list[dict[str, object]], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        draft_groups(METADATA, write_rules(tmp_path, *entries))


def test_draft_groups_rejects_bad_metadata(tmp_path: Path) -> None:
    rules = write_rules(tmp_path, rule("a", True, "X:1"))
    for table, message in (
        (METADATA.drop("organ"), "lacks the columns organ"),
        (pl.concat([METADATA, METADATA]), "twice"),
        (METADATA.with_columns(has_h3k4me1=pl.lit(True)), "not built"),
        (METADATA.with_columns(ontology_id=pl.lit(None, dtype=pl.String)), "null"),
    ):
        with pytest.raises(ValueError, match=message):
            draft_groups(table, rules)


def test_the_rules_of_the_repo(tmp_path: Path) -> None:
    entries = yaml.safe_load(RULES_FILE.read_text(encoding="utf-8"))["groups"]
    assert {e["group"] for e in entries} >= {
        "b_cell", "t_cell", "nk_cell", "monocyte", "megakaryocyte", "erythroid",
        "hepatocyte", "adipocyte", "pancreatic_islet",
    }  # fmt: skip
    assert all(e["curated"] and e["terms"] for e in entries)
    # Loading checks the format and that no term is in two groups.
    rows = [(f"s{i}", e["terms"][0], None, BUILT_MARKS) for i, e in enumerate(entries)]
    biosamples, _ = draft_groups(metadata(*rows), RULES_FILE)
    assert sorted(biosamples["group"]) == sorted(e["group"] for e in entries)
    # Every term of the file is listed in GROUPS.md with its group.
    table = (RULES_FILE.parent / "GROUPS.md").read_text(encoding="utf-8")
    for entry in entries:
        for term in entry["terms"]:
            assert f"| {entry['group']} | {entry['family']} | {term} |" in table
