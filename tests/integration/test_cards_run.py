# The test bodies from the task brief are kept verbatim and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
# ruff: noqa: E702
"""Stage ``m6`` in complete runs, and ``epispectra report``."""

import json
import re
import shutil
from collections.abc import Callable, Sequence
from pathlib import Path

import polars as pl
import pytest
import yaml
from click.testing import Result

from epispectra.config import Config
from epispectra.m2.fake import FakeBackend
from epispectra.m6.cards import safe_name, select_card_variants
from epispectra.m6.notice import AG_OUTPUT_NOTICE
from epispectra.m6.render import render_card_md
from epispectra.pipeline import RunContext, UsageError, rebuild_reports, run_pipeline
from epispectra.provenance import sha256_file
from tests.fixtures.runs import with_patch


def test_run_writes_cards_and_reports(fake_cfg, with_fake):
    rd = run_pipeline(fake_cfg)
    sel = select_card_variants(pl.read_parquet(rd / "m5_posterior.parquet"))
    js = sorted((rd / "cards").rglob("*.json"))
    assert len(js) == sel.height == len(list((rd / "cards").rglob("*.md")))
    assert {json.loads(p.read_text(encoding="utf-8"))["variant_id"] for p in js} == set(sel["variant_id"])
    assert all(p.stem == safe_name(json.loads(p.read_text(encoding="utf-8"))["variant_id"]) for p in js)
    loci = pl.read_parquet(rd / "m5_loci.parquet")["locus_id"].to_list()
    assert sorted(p.stem for p in (rd / "reports").glob("chr*.md")) == sorted(loci) and (rd / "reports" / "summary.md").exists()
    assert (rd / "reports" / "summary.md").read_text(encoding="utf-8").rstrip().endswith(AG_OUTPUT_NOTICE.rstrip())


def test_out_dir_with_space_and_hangul(fake_cfg, with_fake, tmp_path):     # Review Focus 4
    rd = run_pipeline(with_patch(fake_cfg, runtime={"out_dir": str(tmp_path / "결과 폴더" / "run 1")}))
    assert list((rd / "cards").rglob("*.json")) and ":" not in "".join(p.name for p in (rd / "cards").rglob("*"))


def test_long_indel_gets_a_card_file(fake_cfg_long_indel, with_fake):      # Review Focus 4; the causal variant of a locus is a 45 bp deletion
    rd = run_pipeline(fake_cfg_long_indel)
    hit = [p for p in (rd / "cards").rglob("*.json") if len(json.loads(p.read_text(encoding="utf-8"))["variant_id"]) > 50]
    assert len(hit) == 1 and re.fullmatch(r"chr1_\d+_46_1_[0-9a-f]{8}", hit[0].stem)


def test_zero_locus_summary(offline_cfg_null):                             # Review Focus 2
    rd = run_pipeline(offline_cfg_null)
    assert "0 loci" in (rd / "reports" / "summary.md").read_text(encoding="utf-8") and not list((rd / "cards").rglob("*.json"))


def test_report_command_rebuilds_only_m6(fake_cfg, with_fake, cli):
    rd = run_pipeline(fake_cfg); before = {p: p.read_bytes() for p in rd.glob("*.parquet")}
    cards = {p: p.read_bytes() for p in (rd / "cards").rglob("*") if p.is_file()}
    shutil.rmtree(rd / "cards")
    assert cli(["report", str(rd)]).exit_code == 0
    assert {p: p.read_bytes() for p in (rd / "cards").rglob("*") if p.is_file()} == cards
    assert {p: p.read_bytes() for p in rd.glob("*.parquet")} == before
    assert cli(["report", str(rd / "missing")]).exit_code == 2


# --- rules beyond the brief ------------------------------------------------------

_TERMS = "LEGALLY_BINDING_TERMS_OF_USE.txt"
Cli = Callable[[Sequence[str]], Result]


def _files(rd: Path) -> dict[str, bytes]:
    return {p.relative_to(rd).as_posix(): p.read_bytes() for p in rd.rglob("*") if p.is_file()}


def _of_m6(rd: Path) -> dict[str, bytes]:
    return {k: v for k, v in _files(rd).items() if k.startswith(("cards/", "reports/")) or k == _TERMS}


def _record(rd: Path) -> dict[str, object]:
    return json.loads((rd / "stages" / "m6.json").read_text(encoding="utf-8"))


def _edit_cards(rd: Path, **values: object) -> None:
    path = rd / "config.resolved.yaml"
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    config["cards"] |= values
    path.write_text(yaml.safe_dump(config), encoding="utf-8", newline="\n")


def test_record_names_every_file(fake_cfg: Config, with_fake: FakeBackend) -> None:
    rd = run_pipeline(fake_cfg)
    written = _of_m6(rd)
    assert _record(rd)["outputs"] == {name: sha256_file(rd / name) for name in written}
    assert written[_TERMS] == (AG_OUTPUT_NOTICE + "\n").encode()
    assert all(b"\r" not in data and data.endswith(b"\n") for data in written.values())
    for name in written:
        if name.endswith(".json"):
            card = json.loads(written[name])
            text = json.dumps(card, ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True) + "\n"
            assert written[name] == text.encode()
            assert written[name[:-5] + ".md"] == render_card_md(card).encode()


def test_two_runs_give_the_same_bytes(fake_cfg: Config, with_fake: FakeBackend) -> None:
    first, second = (_of_m6(run_pipeline(fake_cfg)) for _ in range(2))
    del first["reports/summary.md"], second["reports/summary.md"]  # it names the run directory
    assert first == second


def test_no_backend_leaves_no_notice(offline_cfg: Config) -> None:
    written = _of_m6(run_pipeline(offline_cfg))
    assert _TERMS not in written and not any(AG_OUTPUT_NOTICE.encode() in data for data in written.values())


def test_a_rerun_leaves_nothing_of_the_earlier_one(
    fake_cfg: Config, with_fake: FakeBackend, cli: Cli
) -> None:
    rd = run_pipeline(fake_cfg)
    _edit_cards(rd, min_pip=0.0)
    assert cli(["report", str(rd)]).exit_code == 0
    many = _of_m6(rd)
    (rd / "cards" / "notes.txt").write_bytes(b"of the user")
    (rd / "stages" / "m6.json").unlink()  # the files of a stage without a record go too
    stale = rd / "cards" / "chr1_1" / "chr1_1_A_C.json"
    stale.parent.mkdir()
    stale.write_bytes(b"{}")
    _edit_cards(rd, min_pip=1.0, max_cards=1)
    assert cli(["report", str(rd)]).exit_code == 0
    few = _of_m6(rd)
    assert few.pop("cards/notes.txt") == b"of the user"
    assert set(few) == set(_record(rd)["outputs"]) and len([n for n in few if n.endswith(".json")]) == 1  # pyright: ignore[reportArgumentType]
    assert len(few) < len(many) and len([p for p in (rd / "cards").iterdir() if p.is_dir()]) == 1


def test_terms_file_goes_when_it_is_no_longer_due(fake_cfg: Config, with_fake: FakeBackend) -> None:
    rd = run_pipeline(fake_cfg)
    assert (rd / _TERMS).is_file()
    table = pl.read_parquet(rd / "m2_variant.parquet").with_columns(
        avi=pl.lit(None, pl.Float64), ag_impact=pl.lit(None, pl.Float64), backend_missing=True
    )
    table.write_parquet(rd / "m2_variant.parquet")
    for name in ("m2_tracks", "m2_live"):
        empty = pl.read_parquet(rd / f"{name}.parquet").clear()
        empty.write_parquet(rd / f"{name}.parquet")
    path = rd / "m2_backend.json"
    block = json.loads(path.read_text(encoding="utf-8")) | {"name": "none"}
    path.write_text(json.dumps(block), encoding="utf-8", newline="\n")
    rebuild_reports(rd)
    assert not (rd / _TERMS).exists()
    assert not any(AG_OUTPUT_NOTICE.encode() in data for data in _of_m6(rd).values())


def test_report_changes_only_what_m6_writes(fake_cfg: Config, with_fake: FakeBackend, cli: Cli) -> None:
    rd = run_pipeline(fake_cfg)
    before = _files(rd)
    fake_cfg.input.sumstats.unlink()  # neither the input nor the bundle is read
    shutil.rmtree(fake_cfg.reference.bundle)
    assert cli(["report", str(rd)]).exit_code == 0
    after = _files(rd)
    assert {name for name in before if after.get(name) != before[name]} == {
        "stages/m6.json", "manifest.json"
    }
    assert set(after) == set(before)
    old, new = (json.loads(files["manifest.json"]) for files in (before, after))
    assert new["stages"].pop("m6") == _record(rd) != old["stages"].pop("m6")
    assert new == old  # also the input hash and the bundle version, of files that are gone


def test_manifest_describes_the_cards_of_a_report(
    fake_cfg: Config, with_fake: FakeBackend, cli: Cli
) -> None:
    rd = run_pipeline(fake_cfg)
    parquet = {p: p.read_bytes() for p in rd.glob("*.parquet")}
    _edit_cards(rd, max_cards=1)
    assert cli(["report", str(rd)]).exit_code == 0
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["m6"] == _record(rd) and manifest["config"]["cards"]["max_cards"] == 1
    assert manifest["stages"]["m6"]["outputs"] == {name: sha256_file(rd / name) for name in _of_m6(rd)}
    assert {p: p.read_bytes() for p in rd.glob("*.parquet")} == parquet
    (rd / "manifest.json").unlink()  # as after a run that was killed
    rebuild_reports(rd)
    again = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert again["stages"]["m6"] == _record(rd) and again["n_loci"] == manifest["n_loci"]
    assert again["input"] == manifest["input"] and again["bundle_version"] == manifest["bundle_version"]


def test_a_failed_report_is_in_the_manifest(
    fake_cfg: Config, with_fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    rd = run_pipeline(fake_cfg)

    def fail(*args: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("epispectra.m6.render.render_summary", fail)
    with pytest.raises(OSError, match="disk full"):
        rebuild_reports(rd)
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["stages"]["m6"] == _record(rd) and _record(rd)["status"] == "failed"


def test_track_storage_warning_needs_a_backend(offline_cfg: Config) -> None:
    rd = run_pipeline(with_patch(offline_cfg, cards={"thresholds": {"strong": 0.95}}))
    assert _record(rd)["warnings"] == []


@pytest.mark.parametrize("damage", ["config", "table", "json", "record", "unreadable", "column", "bad_config"])
def test_report_with_something_missing_touches_nothing(
    fake_cfg: Config, with_fake: FakeBackend, cli: Cli, damage: str
) -> None:
    rd = run_pipeline(fake_cfg)
    if damage in ("config", "table", "json", "record"):
        name = {"config": "config.resolved.yaml", "table": "m4_links.parquet", "json": "m5_theta.json"}
        (rd / name.get(damage, "stages/m5.json")).unlink()
    elif damage == "unreadable":
        (rd / "m2_tracks.parquet").write_bytes(b"not a parquet file")
    elif damage == "column":
        data = pl.read_parquet(rd / "m5_loci.parquet").drop("cs95_size")
        data.write_parquet(rd / "m5_loci.parquet")
    else:
        (rd / "config.resolved.yaml").write_bytes(b"cards: [")
    before = _files(rd)
    with pytest.raises(UsageError):
        rebuild_reports(rd)
    result = cli(["report", str(rd)])
    assert result.exit_code == 2 and "Traceback" not in result.output
    assert _files(rd) == before


def test_warnings_of_m6(fake_cfg: Config, with_fake: FakeBackend) -> None:
    rd = run_pipeline(with_patch(fake_cfg, cards={"thresholds": {"strong": 0.95}, "max_cards": 2}))
    stored, cut = _record(rd)["warnings"]  # pyright: ignore[reportGeneralTypeIssues]
    assert stored == (
        "TF-binding tracks outside the group are stored from |quantile| 0.99; "
        "cards.thresholds.strong below that does not see the others"
    )
    assert cut.endswith("the 2 with the largest PIP have one (cards.max_cards)")
    summary = (rd / "reports" / "summary.md").read_text(encoding="utf-8")
    assert f"- m6: {stored}\n" in summary and f"- m6: {cut}\n" in summary


def test_summary_lists_the_warnings_of_every_stage(fake_cfg: Config, with_fake: FakeBackend) -> None:
    rd = run_pipeline(with_patch(fake_cfg, prior={"mode": "eb"}))
    manifest = json.loads((rd / "manifest.json").read_text(encoding="utf-8"))
    summary = (rd / "reports" / "summary.md").read_text(encoding="utf-8")
    warnings = [(name, text) for name, stage in manifest["stages"].items() for text in stage["warnings"]]
    assert any(name == "m5" for name, _ in warnings)
    assert all(f"- {name}: {text}\n" in summary for name, text in warnings)
    assert "estimate rejected (too_few_loci); frozen weights used" in summary


def test_cards_after_an_edited_selection_do_not_claim_a_motif_scan(
    fake_cfg: Config, with_fake: FakeBackend
) -> None:
    rd = run_pipeline(fake_cfg)
    _edit_cards(rd, min_pip=0.0)
    rebuild_reports(rd)
    assert any("motif scan" in text for text in _record(rd)["warnings"])  # pyright: ignore[reportGeneralTypeIssues]
    cards = [json.loads(p.read_text(encoding="utf-8")) for p in (rd / "cards").rglob("*.json")]
    assert all(card["sequence"]["motifs_scanned"] == bool(card["sequence"]["motifs"]) for card in cards)


def test_a_failed_m6_is_not_recorded_as_a_success(
    fake_cfg: Config, with_fake: FakeBackend, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = RunContext.write_text

    def fail(self: RunContext, name: str, text: str) -> None:
        if name.endswith("summary.md"):
            raise OSError("disk full")
        real(self, name, text)

    monkeypatch.setattr(RunContext, "write_text", fail)
    with pytest.raises(OSError, match="disk full"):
        run_pipeline(fake_cfg)
    rd = max(fake_cfg.runtime.out_dir.iterdir())
    assert _record(rd)["status"] == "failed" and not [n for n in _of_m6(rd) if n.endswith(("json", "md"))]
