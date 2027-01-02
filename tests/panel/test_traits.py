# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# ruff: noqa: SIM300
"""The trait table, the input files of the traits and the panel conditions."""

import csv
from pathlib import Path

import pytest
import yaml

from epispectra.panel.traits import (
    EST_CHROMS,
    HOLDOUT_CHROMS,
    MIN_LOCI,
    TRAIT_COLUMNS,
    VAL_CHROMS,
    check_panel_conditions,
    find_sumstats,
    load_columns,
    load_controls,
    load_panel_traits,
)
from tests.panel.conftest import make_trait

DESIGN = Path(__file__).parents[2] / "design" / "v2"
CANDIDATES = DESIGN / "panel" / "panel_traits.candidates.tsv"
CONFIRMED = DESIGN / "panel" / "panel_traits.tsv"

_GROUP_NAMES: tuple[str, ...] = ("erythroid", "hepatocyte", "t_cell")
TEN_TRAITS = [
    make_trait(
        f"t{i}", ancestry="EAS" if i == 0 else "EUR", context_groups=(_GROUP_NAMES[i % 3],)
    )
    for i in range(10)
]
FAMILIES: dict[str, str] = {"erythroid": "erythroid", "hepatocyte": "liver", "t_cell": "blood_immune"}
ONE_FAMILY: dict[str, str] = dict.fromkeys(_GROUP_NAMES, "blood_immune")


def test_chromosome_sets():
    assert EST_CHROMS == tuple(f"chr{i}" for i in range(1, 23, 2))
    assert VAL_CHROMS == ("chr2", "chr4", "chr6", "chr10", "chr12", "chr14", "chr16", "chr18", "chr20")
    assert not set(EST_CHROMS) & set(VAL_CHROMS) and not set(HOLDOUT_CHROMS) & (set(EST_CHROMS) | set(VAL_CHROMS))


def test_conditions():
    ok = check_panel_conditions(TEN_TRAITS, {t.trait_id: 120 for t in TEN_TRAITS}, FAMILIES, "sle")
    assert ok == []
    bad = check_panel_conditions(TEN_TRAITS[:9], {t.trait_id: 15 for t in TEN_TRAITS[:9]}, ONE_FAMILY, TEN_TRAITS[0].trait_name)
    assert len(bad) == 5      # 형질 수, locus 합계, 계열 수, 형질별 locus 수, reference 형질 포함


def test_conditions_need_an_eas_trait_and_name_the_short_ones():
    eur = [make_trait(f"t{i}", ancestry="EUR", context_groups=t.context_groups)
           for i, t in enumerate(TEN_TRAITS)]
    counts = {t.trait_id: 200 for t in eur} | {"t3": 19}
    bad = check_panel_conditions(eur, counts, FAMILIES, "sle")
    assert len(bad) == 2 and "t3 (19)" in bad[0] and "EAS" in bad[1]


def test_conditions_count_missing_traits_and_ignore_the_family_all():
    counts = {t.trait_id: 200 for t in TEN_TRAITS[1:]}
    family = {"erythroid": "all", "hepatocyte": "liver", "t_cell": "blood_immune"}
    bad = check_panel_conditions(TEN_TRAITS, counts, family, "T0")
    assert len(bad) == 3
    assert "2 cell-type families" in bad[0] and "t0 (0)" in bad[1] and "reference" in bad[2]


def test_conditions_unknown_group_is_an_error():
    with pytest.raises(ValueError, match="t_cell"):
        check_panel_conditions(TEN_TRAITS, {}, {"erythroid": "a", "hepatocyte": "b"}, "sle")


def _row(trait_id: str = "a", **changes: str) -> dict[str, str]:
    row = {
        "trait_id": trait_id,
        "trait_name": "A trait",
        "ancestry": "EAS",
        "accession": "GCST1",
        "url": "http://example.org",
        "license": "CC0",
        "trait_type": "quantitative",
        "n_total": "1000",
        "case_fraction": "",
        "build": "GRCh37",
        "context_groups": "b_cell;t_cell",
        "group_rationale": 'a "quoted" word, and the study\'s own',
        "reference_doi": "10.0/x",
    }
    return row | changes


def _table(tmp_path: Path, *rows: dict[str, str]) -> Path:
    path = tmp_path / "traits.tsv"
    lines = ["\t".join(rows[0]), *("\t".join(row.values()) for row in rows)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_load_maps_builds_and_splits_groups(tmp_path):
    rows = [
        _row(trait_id, build=build)
        for trait_id, build in zip("abcd", ("GRCh37", "GRCh38", "hg19", "hg38"), strict=True)
    ]
    rows[1] |= {"case_fraction": "0.25", "trait_type": "case_control"}
    traits = load_panel_traits(_table(tmp_path, *rows))
    assert [t.build for t in traits] == ["hg19", "hg38", "hg19", "hg38"]
    assert traits[0].context_groups == ("b_cell", "t_cell") and traits[0].case_fraction is None
    assert traits[1].case_fraction == 0.25 and traits[0].n_total == 1000
    assert traits[0].group_rationale == 'a "quoted" word, and the study\'s own'


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"meets_conditions": "no"}, "meets_conditions"),
        ({"meets_conditions": "unknown"}, "meets_conditions"),
        ({"trait_id": ""}, "trait_id is empty"),
        ({"context_groups": " ; "}, "context_groups is empty"),
        ({"trait_type": "binary"}, "trait_type"),
        ({"build": "unknown"}, "build"),
        ({"n_total": ""}, "n_total"),
        ({"case_fraction": "1.5"}, "case_fraction"),
    ],
)
def test_load_refuses_the_row_and_names_it(tmp_path, changes, message):
    good = _row("a", meets_conditions="yes")
    bad = _row("b", meets_conditions="yes") | changes
    with pytest.raises(ValueError, match=message) as error:
        load_panel_traits(_table(tmp_path, good, bad))
    assert "row 2" in str(error.value)


def test_load_refuses_a_repeated_trait_and_a_wrong_table(tmp_path):
    with pytest.raises(ValueError, match="repeated"):
        load_panel_traits(_table(tmp_path, _row("a"), _row("a")))
    with pytest.raises(ValueError, match="unknown columns: extra"):
        load_panel_traits(_table(tmp_path, _row(extra="1")))
    row = _row()
    del row["license"]
    with pytest.raises(ValueError, match="missing columns: license"):
        load_panel_traits(_table(tmp_path, row))


def test_real_candidates_load_once_filtered_to_yes(tmp_path):
    with pytest.raises(ValueError, match="meets_conditions"):
        load_panel_traits(CANDIDATES)
    with CANDIDATES.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle, delimiter="\t", quoting=csv.QUOTE_NONE))
    yes = [row for row in rows if row["meets_conditions"] == "yes"]
    traits = load_panel_traits(_table(tmp_path, *yes))
    assert len(traits) == len(yes) >= 10 and set(TRAIT_COLUMNS) < set(rows[0])
    assert {t.build for t in traits} == {"hg19", "hg38"}


def test_confirmed_panel_is_the_yes_rows_of_the_candidates():
    """Owner decision of 2027-01-02: the 24 candidates that meet the conditions."""
    header, *rows = CANDIDATES.read_bytes().splitlines(keepends=True)
    column = header.rstrip().split(b"\t").index(b"meets_conditions")
    yes = [row for row in rows if row.rstrip(b"\r\n").split(b"\t")[column] == b"yes"]
    assert CONFIRMED.read_bytes() == b"".join([header, *yes])

    traits = load_panel_traits(CONFIRMED)
    assert len(traits) == 24
    rules = yaml.safe_load((DESIGN / "bundle" / "group_rules.yaml").read_text(encoding="utf-8"))
    family_of = {group["group"]: group["family"] for group in rules["groups"]}
    # Loci are counted from the summary statistics, so enough of them are assumed here.
    n_loci = {trait.trait_id: MIN_LOCI for trait in traits}
    assert check_panel_conditions(traits, n_loci, family_of, "Systemic lupus erythematosus") == []


def test_controls(tmp_path):
    path = tmp_path / "controls.tsv"
    path.write_text("chrom\tstart\tend\tname\nchr1\t0\t100\tSORT1\n", encoding="utf-8")
    assert load_controls(path) == [("chr1", 0, 100)]
    for row in ("1\t0\t100\tx", "chr1\t100\t100\tx", "chr1\ta\t100\tx"):
        path.write_text(f"chrom\tstart\tend\tname\n{row}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="row 1"):
            load_controls(path)


def test_sumstats_file_and_columns(tmp_path):
    with pytest.raises(ValueError, match=r"trait a: .*found none"):
        find_sumstats(tmp_path, "a")
    (tmp_path / "a.tsv.gz").write_text("x", encoding="utf-8")
    (tmp_path / "ab.tsv").write_text("x", encoding="utf-8")
    assert load_columns(tmp_path, "a") == {}
    (tmp_path / "a.yaml").write_text("columns:\n  beta: effect\n", encoding="utf-8")
    assert find_sumstats(tmp_path, "a") == tmp_path / "a.tsv.gz"
    assert load_columns(tmp_path, "a") == {"beta": "effect"}
    (tmp_path / "a.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="trait a"):
        find_sumstats(tmp_path, "a")
    (tmp_path / "a.yaml").write_text("beta: effect\n", encoding="utf-8")
    with pytest.raises(ValueError, match="columns"):
        load_columns(tmp_path, "a")
