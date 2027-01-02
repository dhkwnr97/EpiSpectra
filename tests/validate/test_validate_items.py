"""``epispectra validate --which v1`` and ``v6``: reports, verdicts and what is not written."""
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownMemberType=false

import hashlib
import json
import logging
import shutil
from pathlib import Path

import polars as pl
import pytest
import yaml
from click.testing import Result
from typer.testing import CliRunner

from epispectra.cli import app
from epispectra.m2 import lookup
from epispectra.m2.fake import FakeBackend
from epispectra.m6.notice import AG_MODIFICATION_NOTE, AG_OUTPUT_NOTICE
from epispectra.pipeline import run_pipeline
from epispectra.validate import traitgym
from epispectra.validate.mloglik import a7_entry
from epispectra.validate.traitgym import a4_entry
from tests.conftest import write_cfg
from tests.fixtures.mini_bundle import MiniBundle
from tests.fixtures.runs import with_patch

# The run fixtures of the integration tests.
from tests.integration.conftest import fake_cfg_60_loci, genome_path, offline_cfg_null, with_fake

__all__ = ["fake_cfg_60_loci", "genome_path", "offline_cfg_null", "with_fake"]

LOG = Path("design/v2/measurements/holdout_log.tsv")
_KEY = "unit-test-key-000111"


def _traitgym(path: Path) -> list[str]:
    """Matched sets of 1 positive and 4 controls on chr1, chr2 and chr8; returns the IDs.

    The positives lie in cCREs of the synthetic bundle, the controls between them.
    """
    rows, ids = [], []
    for chrom, groups in (("1", 3), ("2", 12), ("8", 2)):
        for g in range(groups):
            for i in range(5):
                pos = 201_101 + 5000 * (g * 5 + i) + (0 if i == 0 else 2000)
                rows.append(
                    (chrom, pos, "A", "C", 0.99 if i == 0 else 0.0, "t" if i == 0 else "", i == 0, 0.2, 1.0, "dELS", 100, f"dELS_{g}")
                )
                ids.append(f"chr{chrom}:{pos}:A:C")
    columns = ["chrom", "pos", "ref", "alt", "pip", "trait", "label", "maf", "ld_score", "consequence", "tss_dist", "match_group"]
    pl.DataFrame(rows, schema=columns, orient="row").write_parquet(path)
    return ids


def _spec(**items: object) -> None:
    spec = {
        "pre_registration": {"record": "decisions.md", "theta_frozen": "theta_frozen.json", "ag_transform": "ag_transform.json"},
        **items,
    }
    Path("spec.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")


def _record() -> None:
    lines = [
        f"{name} {hashlib.sha256(Path(name).read_bytes()).hexdigest()}"
        for name in ("theta_frozen.json", "ag_transform.json")
    ]
    Path("decisions.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _frozen_files(mini: MiniBundle) -> None:
    """The pre-registered files are those of the bundle that the runs use."""
    LOG.parent.mkdir(parents=True)
    for name in ("theta_frozen.json", "ag_transform.json"):
        shutil.copyfile(mini.root / name, name)


def _validate(which: str, *extra: str, out: str = "out") -> Result:
    return CliRunner().invoke(app, ["validate", "--which", which, "--spec", "spec.yaml", "--out", out, *extra])


def _report() -> str:
    return Path("out/validation_report.md").read_text(encoding="utf-8")


def _tsv(name: str) -> pl.DataFrame:
    return pl.read_csv(f"out/{name}.tsv", separator="\t", infer_schema_length=1000)


def _pairs(name: str) -> dict[str, str]:
    table = pl.read_csv(f"out/{name}.tsv", separator="\t", infer_schema_length=0)
    return dict(table.iter_rows())


def _acceptance(criterion: str) -> dict[str, str]:
    table = pl.read_csv("out/acceptance.tsv", separator="\t", infer_schema_length=0)
    return dict(table.filter(pl.col("criterion") == criterion).select("key", "value").iter_rows())


def _assert_notice(present: bool) -> None:
    text = _report()
    assert text.count(AG_OUTPUT_NOTICE) == text.count(AG_MODIFICATION_NOTE) == int(present)
    if present:
        assert text.index(AG_OUTPUT_NOTICE) > text.rindex("| --- |")  # after every table
        assert text.rstrip().endswith(AG_MODIFICATION_NOTE)


# --- V1 ----------------------------------------------------------------------------


@pytest.fixture
def v1_work(tmp_path: Path, mini: MiniBundle, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """A working directory with a spec of V1, a run config and the TraitGym-like file."""
    monkeypatch.chdir(tmp_path)
    _frozen_files(mini)
    ids = _traitgym(Path("traitgym.parquet"))
    write_cfg(tmp_path, sequence={"backend": "atlas"})
    monkeypatch.setattr(traitgym, "N_BOOT", 200)  # for speed; the verdict rules are the same
    _spec(v1={"traitgym": "traitgym.parquet", "config": "config.yaml"})
    return ids


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> FakeBackend:
    backend = FakeBackend()
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    return backend


def test_v1_report(v1_work, fake, monkeypatch):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", _KEY)
    result = _validate("v1")
    assert result.exit_code == 0, result.stderr
    assert fake.calls == 75  # chr8 is not read, so not looked up either
    table = _tsv("v1_auprc")
    assert table.filter(pl.col("name") == "prior_score")["n_total"].item() == 60  # chr2 only
    assert table.filter(pl.col("name") == "random")["auprc"].item() == pytest.approx(0.2)
    assert table["auprc"].null_count() == 0
    assert not Path("out/v1_auprc_holdout.tsv").exists()
    entry = _acceptance("A4")
    assert entry["verdict"] in ("pass", "fail")
    assert (entry["verdict"] == "pass") == (float(entry["ci_low"]) > -0.02)
    notes = _pairs("v1_notes")
    assert notes["backend"] == "fake" and notes["context groups"] == "all"
    assert notes["validation chromosomes: positives without a score"] == "0"
    assert notes["validation chromosomes: controls without a score"] == "0"
    assert notes["positives"] == "15"
    assert notes["rows"] == "75"
    assert not any("of the bundle" in key for key in notes)  # both files were compared
    assert "v1: 75 of 75 variants have a result, 0 failed, 0 not in backend" in result.stderr
    _assert_notice(True)
    assert _KEY not in result.stderr + result.stdout + _report()


def test_v1_writes_nothing_per_variant(v1_work, fake):
    assert _validate("v1").exit_code == 0
    files = [path for path in Path("out").rglob("*") if path.is_file()]
    assert {path.suffix for path in files} == {".md", ".tsv"}
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not any(variant_id in text for variant_id in v1_work), path.name
        if path.suffix == ".tsv":
            assert "variant_id" not in pl.read_csv(path, separator="\t", infer_schema_length=0).columns
    # the scores are in the lookup cache
    assert Path("cache/lookups.sqlite").is_file()


def test_v1_with_the_holdout_adds_a_table_without_a_verdict(v1_work, fake):
    assert _validate("v1").exit_code == 0
    plain = _acceptance("A4")
    _record()
    assert _validate("v1", "--holdout").exit_code == 0
    assert fake.calls == 85  # the 10 variants on chr8; the others came from the cache
    held = _tsv("v1_auprc_holdout")
    assert held.filter(pl.col("name") == "prior_score")["n_total"].item() == 10
    assert _acceptance("A4") == plain
    assert LOG.exists()


@pytest.mark.parametrize("backend", ["none", "atlas"])  # atlas: no key, so no backend
def test_v1_without_a_backend_is_not_evaluable(v1_work, tmp_path, backend):
    write_cfg(tmp_path, sequence={"backend": backend})
    result = _validate("v1")
    assert result.exit_code == 0, result.stderr
    entry = _acceptance("A4")
    assert entry["verdict"] == "not evaluable" and "no variant has a backend score" in entry["reason"]
    table = {row["name"]: row for row in _tsv("v1_auprc").iter_rows(named=True)}
    assert table["local_score"]["auprc"] > 0.2 and table["ctx_active"]["ci_low"] is not None
    for name in ("ag_raw", "ag_impact", "ag_x_ctx", "diff", "diff_no_interaction"):
        assert table[name]["auprc"] is None and table[name]["ci_low"] is None, name
    notes = _pairs("v1_notes")
    assert notes["backend"] == "none"
    assert notes["validation chromosomes: positives without a score"] == "12"
    assert notes["validation chromosomes: controls without a score"] == "48"
    assert ("ALPHAGENOME_API_KEY" in notes["why there is no backend"]) == (backend == "atlas")
    _assert_notice(False)


def _auprc_table(ci_low: float | None, dropped: int) -> pl.DataFrame:
    return pl.DataFrame(
        {"name": ["diff"], "auprc": [0.0], "ci_low": [ci_low], "ci_high": [0.1], "n_dropped": [dropped]},
        schema_overrides={"ci_low": pl.Float64},
    )


def test_a4_rule():
    def entry(ci_low: float | None, dropped: int = 0, without: tuple[int, int] = (0, 0), total: int = 100):
        return a4_entry(_auprc_table(ci_low, dropped), without, total, 2000)

    def verdict(ci_low: float | None, dropped: int = 0) -> object:
        return entry(ci_low, dropped)["verdict"]

    assert verdict(-0.0199) == "pass" and verdict(-0.02) == "fail" and verdict(0.3) == "pass"
    assert verdict(0.3, dropped=100) == "pass"  # 5% of the replicates
    found = entry(0.3, dropped=101)
    assert found["verdict"] == "not evaluable" and "101 of 2000" in str(found["reason"])
    assert verdict(None) == "not evaluable"
    found = entry(0.3, without=(1, 4))  # 5% of the variants
    assert (found["verdict"], found["variants with a score"], found["variants"]) == ("pass", 95, 100)
    found = entry(0.3, without=(2, 4))
    assert found["verdict"] == "not evaluable"
    assert "6 of 100 variants" in str(found["reason"]) and "2 positives, 4 controls" in str(found["reason"])
    assert (found["variants with a score"], found["variants"]) == (94, 100)
    for total in (100, 0):
        found = entry(0.3, without=(0, total), total=total)
        assert found["verdict"] == "not evaluable" and "no variant has a backend score" in str(found["reason"])


def test_v1_counts_the_variants_without_a_score_by_label(v1_work, monkeypatch):
    positive, controls = v1_work[15], v1_work[16:18]  # the first set on chr2
    odd, held = v1_work[0], v1_work[-5]  # chr1 and chr8
    backend = FakeBackend(missing=[positive, *controls, odd, held])
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    _record()
    assert _validate("v1", "--holdout").exit_code == 0
    notes = _pairs("v1_notes")
    assert notes["validation chromosomes: positives without a score"] == "1"
    assert notes["validation chromosomes: controls without a score"] == "2"
    for name, counts in (("v1_auprc", (1, 2)), ("v1_auprc_holdout", (1, 0))):
        table = _tsv(name)
        assert set(table["positives_without_score"]) == {counts[0]}, name
        assert set(table["controls_without_score"]) == {counts[1]}, name
    entry = _acceptance("A4")  # 3 of 60: 5%
    assert (entry["verdict"] != "not evaluable", entry["variants with a score"], entry["variants"]) == (True, "57", "60")


def test_v1_with_more_than_5_percent_without_a_score_is_not_evaluable(v1_work, monkeypatch):
    backend = FakeBackend(missing=v1_work[15:19])
    monkeypatch.setattr(lookup, "make_backend", lambda cfg: backend)  # pyright: ignore[reportUnknownLambdaType]
    assert _validate("v1").exit_code == 0
    entry = _acceptance("A4")
    assert entry["verdict"] == "not evaluable"
    assert "4 of 60 variants" in entry["reason"] and "1 positives, 3 controls" in entry["reason"]
    assert _tsv("v1_auprc")["auprc"].null_count() == 0  # the rows are still reported


def test_the_progress_log_reads_no_key_of_its_own(monkeypatch, capsys):
    monkeypatch.setenv("ALPHAGENOME_API_KEY", _KEY)
    given: list[tuple[object, ...]] = []
    real = traitgym.RedactingFormatter

    def formatter(*args: object, **kwargs: object):
        given.append((*args[1:], *kwargs.values()))
        return real(*args, **kwargs)  # pyright: ignore[reportArgumentType]

    monkeypatch.setattr(traitgym, "RedactingFormatter", formatter)
    with traitgym._logging_to_stderr():  # pyright: ignore[reportPrivateUsage]
        logging.getLogger("epispectra.validate.v1").info("key %s", _KEY)
    assert given == [()]  # no secret is handed over
    assert _KEY not in capsys.readouterr().err


# --- the files of the pre-registration ------------------------------------------------


@pytest.mark.parametrize("name", ["ag_transform.json", "theta_frozen.json"])
@pytest.mark.parametrize("recorded", [False, True])
def test_v1_refuses_a_bundle_file_that_differs(v1_work, fake, name, recorded):
    Path(name).write_bytes(Path(name).read_bytes() + b"\n")  # still the same JSON, other content
    if recorded:
        _record()
    result = _validate("v1", *(["--holdout"] if recorded else []))
    assert result.exit_code == 2, result.stderr
    assert f"v1: {name} of the bundle differs from the file named under pre_registration" in result.stderr
    assert fake.calls == 0 and not LOG.exists() and not Path("out/validation_report.md").exists()


def test_line_endings_of_the_bundle_files_do_not_matter(v1_work, fake, mini):
    for name in ("theta_frozen.json", "ag_transform.json"):
        Path(name).write_bytes((mini.root / name).read_bytes().replace(b"\n", b"\r\n"))
    assert _validate("v1").exit_code == 0


def test_v1_without_pre_registered_files_says_so(v1_work, fake):
    for name in ("theta_frozen.json", "ag_transform.json"):
        Path(name).unlink()
    assert _validate("v1").exit_code == 0
    notes = _pairs("v1_notes")
    assert notes["theta_frozen.json of the bundle"] == "no pre-registered file to compare with"
    assert notes["ag_transform.json of the bundle"] == "no pre-registered file to compare with"


def test_v6_refuses_a_bundle_file_that_differs(v6_work, fake_cfg_60_loci, with_fake):
    _run(fake_cfg_60_loci)
    Path("ag_transform.json").write_bytes(b'{"schema": 1}\n')
    result = _validate("v6")
    assert result.exit_code == 2, result.stderr
    assert "v6: ag_transform.json of the bundle differs from the file named under pre_registration" in result.stderr
    assert not Path("out/validation_report.md").exists()


def test_v6_says_when_the_bundle_cannot_be_compared(v6_work, fake_cfg_60_loci, with_fake, mini):
    _run(fake_cfg_60_loci)
    assert _validate("v6").exit_code == 0
    assert "could not be compared" not in _report()
    mini.root.rename(mini.root.with_name("moved"))
    Path("ag_transform.json").write_bytes(b'{"schema": 1}\n')
    assert _validate("v6").exit_code == 0
    assert "the bundle of the run could not be compared with the pre-registered files" in _report()


# --- nothing spends a use of the hold-out and then fails -----------------------------


@pytest.mark.parametrize("column", ["pos", "match_group"])
def test_a_missing_column_is_found_before_the_holdout_is_recorded(v1_work, fake, column):
    pl.read_parquet("traitgym.parquet").drop(column).write_parquet("less.parquet")
    _spec(v1={"traitgym": "less.parquet", "config": "config.yaml"})
    _record()
    result = _validate("v1", "--holdout")
    assert result.exit_code == 2 and f"lacks the column {column}" in result.stderr, result.stderr
    assert not LOG.exists() and fake.calls == 0


def test_a_file_that_is_not_parquet_is_a_usage_error(v1_work, fake):
    Path("traitgym.parquet").write_bytes(b"not parquet")
    _record()
    result = _validate("v1", "--holdout")
    assert result.exit_code == 2 and "traitgym.parquet" in result.stderr and not LOG.exists()


@pytest.mark.parametrize("backend", ["none", "atlas"])  # atlas: no key
def test_holdout_of_v1_needs_a_backend(v1_work, tmp_path, backend):
    write_cfg(tmp_path, sequence={"backend": backend})
    _record()
    result = _validate("v1", "--holdout")
    assert result.exit_code == 2 and "v1: --holdout needs a sequence backend" in result.stderr
    assert not LOG.exists() and not Path("out/validation_report.md").exists()


# --- V6 ----------------------------------------------------------------------------

_NOTES = [
    "fixed_vs_uniform is a two-step value: the local weights against the uniform prior on the whole window "
    "(local_vs_uniform_window) plus the lookup weights given the local ones on the candidates "
    "(lookup_given_local_candidates).",
    "It approximates the difference on the whole window, which cannot be computed because only candidates have "
    "lookup scores. In a simulation with every lookup known it was within 0.02 nats per locus of that difference.",
    "fixed_vs_uniform_candidates normalises both priors over the candidates, as the comparison was first defined. "
    "The selection of the candidates biases it downwards, so it is reported without a verdict.",
]
_EB_NOTE = "The row uses the weights that the run estimated, whatever these decisions were."


def _run(cfg) -> Path:
    rd = run_pipeline(cfg)
    _spec(v6={"run_dir": str(rd)})
    return rd


@pytest.fixture
def v6_work(tmp_path: Path, mini: MiniBundle, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    _frozen_files(mini)


def test_v6_report(v6_work, fake_cfg_60_loci, with_fake):
    rd = _run(fake_cfg_60_loci)
    result = _validate("v6")
    assert result.exit_code == 0, result.stderr
    table = _tsv("v6_loglik")
    assert table["comparison"][0] == "fixed_vs_uniform" and table["n_loci"].to_list() == [36] * 5
    entry = _acceptance("A7")
    assert entry["scope"] == "loci outside chr8 and chr22" and entry["n_loci"] == "36"
    assert (entry["verdict"] == "pass") == (float(entry["ci_low"]) >= 0)
    notes = _pairs("v6_notes")
    assert notes["mode of the run"] == "fixed" and notes["loci"] == "36" and notes["backend of the run"] == "atlas"
    loci = pl.read_parquet(rd / "m5_loci.parquet").filter(~pl.col("locus_id").str.contains("^chr(8|22)_"))
    assert float(notes["largest excluded_mass_bound"]) == pytest.approx(loci["excluded_mass_bound"].max(), rel=1e-5)
    assert notes["weights of the run equal theta_fixed"] == "yes"
    assert not any("decision of the run" in key for key in notes)
    assert [notes[f"note {i}"] for i in (1, 2, 3)] == _NOTES
    assert entry["criterion"] == (
        "lower 95% end of the two-step mean log marginal likelihood difference, fixed - uniform, is at least 0"
    )
    _assert_notice(True)
    assert str(rd) not in _report()


def test_v6_of_an_eb_run(v6_work, fake_cfg_60_loci, with_fake):
    _run(with_patch(fake_cfg_60_loci, prior={"mode": "eb"}))
    assert _validate("v6").exit_code == 0
    assert "eb_vs_uniform_holdout" not in _report() and "decision of the run" not in _report()
    _record()
    assert _validate("v6", "--holdout").exit_code == 0
    table = _tsv("v6_loglik")
    assert table["comparison"][-1] == "eb_vs_uniform_holdout"
    assert table["n_loci"].to_list() == [60] * 5 + [24]
    assert _acceptance("A7")["scope"] == "all loci"
    notes = _pairs("v6_notes")
    assert notes["mode of the run"] == "eb" and notes["decision of the run, local step"] == "used eb"
    assert "decision of the run, lookup step" not in notes  # the run estimated no lookup weights
    assert notes["note on eb_vs_uniform_holdout"] == _EB_NOTE


def test_v6_quotes_the_decision_of_both_steps(v6_work, fake_cfg_60_loci, with_fake):
    rd = _run(with_patch(fake_cfg_60_loci, prior={"mode": "eb", "eb_include_lookup": True}))
    record = json.loads((rd / "m5_theta.json").read_text(encoding="utf-8"))
    record["lookup"] |= {"used": "fixed", "reason": "holdout_worse_than_none"}
    (rd / "m5_theta.json").write_text(json.dumps(record), encoding="utf-8")
    _record()
    assert _validate("v6", "--holdout").exit_code == 0
    notes = _pairs("v6_notes")
    assert notes["decision of the run, local step"] == "used eb"
    assert notes["decision of the run, lookup step"] == "used fixed (holdout_worse_than_none)"
    assert notes["note on eb_vs_uniform_holdout"] == _EB_NOTE


def test_v6_of_a_run_without_a_backend_has_no_notice(v6_work, fake_cfg_60_loci):
    _run(with_patch(fake_cfg_60_loci, sequence={"backend": "none"}))
    assert _validate("v6").exit_code == 0
    assert _pairs("v6_notes")["backend of the run"] == "none"
    _assert_notice(False)


def test_a7_rule():
    def entry(low: float | None, n: int = 10) -> dict[str, object]:
        row = {"comparison": "fixed_vs_uniform", "mean_diff": 0.1, "ci_low": low, "ci_high": 0.2, "n_loci": n}
        table = pl.DataFrame([row], schema_overrides={"ci_low": pl.Float64})
        return a7_entry(table, holdout=False, backend="fake")

    assert entry(0.0)["verdict"] == "pass" and entry(-1e-12)["verdict"] == "fail"
    assert entry(None, 0)["verdict"] == "not evaluable"
    assert entry(0.1)["scope"] == "loci outside chr8 and chr22"


# --- usage errors --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("which", "items", "message"),
    [
        ("v1", {}, "no section v1"),
        ("v6", {}, "no section v6"),
        ("v1", {"v1": {"traitgym": "none.parquet", "config": "config.yaml"}}, "none.parquet"),
        ("v1", {"v1": {"traitgym": "traitgym.parquet", "config": "none.yaml"}}, "none.yaml"),
        ("v1", {"v1": {"traitgym": "traitgym.parquet"}}, "spec.yaml"),
        ("v1", {"v1": {"traitgym": "traitgym.parquet", "config": "config.yaml", "x": 1}}, "spec.yaml"),
        ("v6", {"v6": {"run_dir": "nowhere"}}, "nowhere"),
        ("v6", {"v6": {"run_dir": "."}}, "m5_theta.json"),
    ],
)
def test_missing_inputs_are_usage_errors(v1_work, which, items, message):
    _spec(**items)
    result = _validate(which)
    assert result.exit_code == 2 and message in result.stderr, result.stderr
    assert not Path("out/validation_report.md").exists()


def test_an_unusable_bundle_is_a_usage_error(v1_work, mini):
    (mini.root / "ccre.parquet").unlink()
    result = _validate("v1")
    assert result.exit_code == 2 and "ccre.parquet" in result.stderr


def test_a_missing_lookup_table_of_the_run_is_found_before_anything_is_read(
    v6_work, fake_cfg_60_loci, with_fake
):
    rd = _run(fake_cfg_60_loci)
    (rd / "m2_variant.parquet").unlink()
    _record()
    result = _validate("v6", "--holdout")
    assert result.exit_code == 2 and "m2_variant.parquet" in result.stderr
    assert not LOG.exists()


def test_run_record_names_no_variant(v6_work, fake_cfg_60_loci, with_fake):
    rd = _run(fake_cfg_60_loci)
    assert _validate("v6").exit_code == 0
    ids = pl.read_parquet(rd / "m1_variants.parquet")["variant_id"].to_list()
    written = "".join(path.read_text(encoding="utf-8") for path in Path("out").iterdir())
    assert not any(variant_id in written for variant_id in ids)
    assert json.loads((rd / "m5_theta.json").read_text())["mode"] == "fixed"


def test_v6_of_a_run_without_a_locus_is_not_evaluable(v6_work, offline_cfg_null):
    _run(offline_cfg_null)
    result = _validate("v6")
    assert result.exit_code == 0, result.stderr
    assert _acceptance("A7")["verdict"] == "not evaluable"
    assert _tsv("v6_loglik")["n_loci"].to_list() == [0] * 5


def test_v1_of_a_file_with_held_out_rows_only_is_not_evaluable(v1_work, fake):
    frame = pl.read_parquet("traitgym.parquet").filter(pl.col("chrom") == "8")
    frame.write_parquet("held.parquet")  # not the file that the frame was read from
    _spec(v1={"traitgym": "held.parquet", "config": "config.yaml"})
    result = _validate("v1")
    assert result.exit_code == 0, result.stderr
    assert fake.calls == 0 and _acceptance("A4")["verdict"] == "not evaluable"
