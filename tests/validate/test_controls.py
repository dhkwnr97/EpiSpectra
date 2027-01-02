"""V5: the positive-control loci (acceptance A9), and their files in the repository."""
# The test bodies from the task brief are kept and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702

import csv
import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
import yaml

from epispectra.config import load_config, parse_region
from epispectra.m6.cards import safe_name
from epispectra.m6.mechanism import CLASSES
from epispectra.pipeline import run_pipeline
from epispectra.validate import ValidationSpec
from epispectra.validate.controls import control_row, controls_report, load_expected

# The run fixtures of the integration tests.
from tests.integration.conftest import fake_cfg, genome_path, offline_cfg, with_fake
from tests.validate.helpers import prepare, table, validate

__all__ = ["fake_cfg", "genome_path", "offline_cfg", "with_fake"]

_ROOT = Path(__file__).parents[2]
_DESIGN = _ROOT / "design" / "v2"
_NAMES = ("SORT1", "FTO", "BCL11A", "TNFAIP3")


def _cards(rd: Path) -> list[dict[str, Any]]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted((rd / "cards").glob("*/*.json"))]


def top_card(rd: Path) -> dict[str, Any]:
    """The card of the largest PIP among the first-ranked ones that name a gene."""
    cards = [c for c in _cards(rd) if c["stat"]["rank"] == 1 and c["genes"]["list"]]
    return max(cards, key=lambda c: c["stat"]["pip"])


def test_control_row(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg); top = top_card(rd)
    ok = control_row(rd, {"name": "x", "variant_id": top["variant_id"], "classes": [top["mechanism_class"]], "groups": ["b_cell"],
                          "genes": [top["genes"]["list"][0]["gene_symbol"]]})
    assert (ok["found"], ok["class_ok"], ok["context_ok"], ok["gene_ok"], ok["rank"]) == (True, True, True, True, 1)
    miss = control_row(rd, {"name": "y", "variant_id": "chr1:1:A:G", "classes": [], "groups": [], "genes": []})
    assert (miss["found"], miss["class_ok"], miss["gene_ok"]) == (False, False, False)
    assert (miss["context_ok"], miss["rank"], miss["pip"], miss["card_variant_id"], miss["in_input"]) == (False, None, None, None, False)
    assert ok["card_variant_id"] == top["variant_id"] and ok["in_input"]
    assert ok["top_variant_id"] == pl.read_parquet(rd / "m5_posterior.parquet").sort(["pip", "variant_id"], descending=[True, False])["variant_id"][0]


def test_an_alternate_is_used_when_the_main_id_has_no_card(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg); top = top_card(rd)
    gene = top["genes"]["list"][0]["gene_symbol"]
    row = control_row(rd, {"name": "x", "variant_id": "chr1:1:A:G", "alternates": [top["variant_id"]], "classes": [], "groups": ["t_cell"], "genes": [gene]})
    assert (row["found"], row["variant_id"], row["card_variant_id"], row["in_input"]) == (True, "chr1:1:A:G", top["variant_id"], True)
    # The run's group is b_cell and no class is accepted; the biosamples of the card may belong to another group.
    assert row["class_ok"] is False and row["gene_ok"] is True
    assert row["groups"] == ["b_cell"] and row["top_genes"] == [g["gene_symbol"] for g in top["genes"]["list"][:3]]
    assert row["context_ok"] is ("t_cell" in row["biosample_groups"])


def test_the_group_of_a_top_biosample_counts_for_the_context(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg); card = top_card(rd)
    biosample = pl.read_parquet(fake_cfg.reference.bundle / "biosamples.parquet").filter(pl.col("group") != "all").row(0, named=True)
    card["context"] |= {"groups": ["nothing"], "top_biosamples": [biosample["biosample_id"]]}
    _card_path(rd, card).write_text(json.dumps(card), encoding="utf-8")
    expected = {"name": "x", "variant_id": card["variant_id"], "classes": [], "groups": [biosample["group"]], "genes": []}
    row = control_row(rd, expected)
    assert row["context_ok"] is True and row["biosample_groups"] == [biosample["group"]]
    assert control_row(rd, expected | {"groups": ["other"]})["context_ok"] is False


def _card_path(rd: Path, card: dict[str, Any]) -> Path:
    return rd / "cards" / card["locus_id"] / f"{safe_name(card['variant_id'])}.json"


def test_controls_report_has_expected_and_found_side_by_side(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg); top = top_card(rd)
    rows = [
        control_row(rd, {"name": "one", "variant_id": top["variant_id"], "classes": [top["mechanism_class"]], "groups": ["b_cell"], "genes": ["ZZZ"]}),
        control_row(rd, {"name": "two", "variant_id": "chr1:1:A:G", "classes": ["coding"], "groups": ["b_cell"], "genes": []}),
    ]
    lines = controls_report(rows).strip().splitlines()
    header = [cell.strip() for cell in lines[0].strip("|").split("|")]
    assert header[-1] == "judgement (owner)"
    first = dict(zip(header, [c.strip() for c in lines[2].strip("|").split("|")], strict=True))
    assert first["expected genes"] == "ZZZ" and first["card class"] == top["mechanism_class"]
    assert first["judgement (owner)"] == "" and first["gene_ok"] == "false"
    assert len(lines) == 4


# --- the files of the repository ---


def _windows() -> dict[str, tuple[str, int, int]]:
    with (_DESIGN / "panel" / "controls.tsv").open(encoding="utf-8") as handle:
        return {r["name"]: (r["chrom"], int(r["start"]), int(r["end"])) for r in csv.DictReader(handle, delimiter="\t")}


def _groups() -> set[str]:
    rules = yaml.safe_load((_DESIGN / "bundle" / "group_rules.yaml").read_text(encoding="utf-8"))
    return {group["group"] for group in rules["groups"]}


def test_the_files_of_the_controls_agree():
    expected = load_expected(_DESIGN / "validation" / "v5_expected.yaml")
    assert [e.name for e in expected] == list(_NAMES)
    windows, groups = _windows(), _groups()
    for entry in expected:
        cfg = load_config(_DESIGN / "validation" / "v5" / f"{entry.name.lower()}.yaml")
        assert cfg.loci.restrict_to is not None and len(cfg.loci.restrict_to) == 1
        region = parse_region(cfg.loci.restrict_to[0])
        assert region == windows[entry.name]
        assert isinstance(cfg.context.groups, list)
        assert set(cfg.context.groups) <= groups and set(entry.groups) <= groups
        assert set(entry.classes) <= set(CLASSES) and entry.classes
        for variant_id in (entry.variant_id, *entry.alternates):
            chrom, pos, *_ = variant_id.split(":")
            assert chrom == region[0] and region[1] < int(pos) <= region[2]
        assert entry.genes and entry.doi
    assert sorted(p.stem for p in (_DESIGN / "validation" / "v5").glob("*.yaml")) == sorted(n.lower() for n in _NAMES)


def test_the_spec_file_of_the_repository_parses():
    text = (_DESIGN / "validation" / "validate.yaml").read_text(encoding="utf-8")
    spec = ValidationSpec.model_validate(yaml.safe_load(text))
    assert spec.v3 is not None and spec.v4 is not None and spec.v5 is not None
    assert list(spec.v5.runs) == list(_NAMES)


# --- the command ---


def _expected(path: Path, variant_id: str, **changes: object) -> None:
    entry = {"name": "made_up", "variant_id": variant_id, "classes": ["coding"], "groups": ["b_cell"], "genes": ["G"], "doi": "10.0/x", "note": None, **changes}
    path.write_text(yaml.safe_dump({"loci": [entry]}), encoding="utf-8")


def test_v5_report(tmp_path, fake_cfg, with_fake, monkeypatch):
    rd = run_pipeline(fake_cfg); top = top_card(rd)
    monkeypatch.chdir(tmp_path)
    _expected(Path("expected.yaml"), top["variant_id"])
    prepare(tmp_path, v5={"expected": "expected.yaml", "runs": {"made_up": str(rd)}})
    result = validate("v5")
    assert result.exit_code == 0, result.stderr
    rows = table("v5_controls")
    assert rows.height == 1 and rows["found"].to_list() == [True]
    acceptance = dict(table("acceptance").filter(pl.col("criterion") == "A9").select("key", "value").iter_rows())
    assert acceptance["verdict"] == "judged by the owner"
    assert (acceptance["controls listed"], acceptance["controls with all three checks true"]) == ("1", "0")
    report = Path("out/validation_report.md").read_text(encoding="utf-8")
    assert "| A9 | judged by the owner |" in report and "AlphaGenome" in report


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("chr8", "chr8"),
        ("chr22 alternate", "chr22"),
        ("no run", "made_up"),
        ("no directory", "no such run directory"),
        ("no cards stage", "stages/m6.json"),
        ("unknown key", "made_up_key"),
        ("class", "enhancr"),
    ],
)
def test_v5_refuses(tmp_path, monkeypatch, damage, message):
    run = tmp_path / "run"
    (run / "stages").mkdir(parents=True)
    for name in ("config.resolved.yaml", "m0_variants.parquet", "m5_posterior.parquet", "stages/m6.json"):
        (run / name).write_text("{}", encoding="utf-8")
    if damage == "no cards stage":
        (run / "stages/m6.json").unlink()
    monkeypatch.chdir(tmp_path)
    changes: dict[str, Any] = {
        "chr8": {"variant_id": "chr8:5:A:G"},
        "chr22 alternate": {"alternates": ["chr22:5:A:G"]},
        "unknown key": {"made_up_key": 1},
        "class": {"classes": ["enhancr"]},
    }.get(damage, {})
    _expected(Path("expected.yaml"), changes.pop("variant_id", "chr2:5:A:G"), **changes)
    runs = {"other": str(run)} if damage == "no run" else {"made_up": "nowhere" if damage == "no directory" else str(run)}
    prepare(tmp_path, v5={"expected": "expected.yaml", "runs": runs})
    result = validate("v5")
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not Path("out").exists()
