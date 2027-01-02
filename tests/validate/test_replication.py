"""V3: replication between two cohorts of one trait (acceptance A8)."""
# The test bodies from the task brief are kept and leave parameters unannotated.
# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import polars as pl
import pytest

from epispectra.config import (
    Config,
    ContextConfig,
    InputConfig,
    ReferenceConfig,
    load_config,
    resolved_yaml,
)
from epispectra.pipeline import run_pipeline
from epispectra.validate.replication import (
    a8_entry,
    cluster_column,
    failure_rate_diff,
    replication_failures,
    replication_targets,
    uniform_set,
)
from epispectra.validate.report import InputLoader
from tests.fixtures.runs import with_patch

# The run fixtures of the integration tests.
from tests.integration.conftest import fake_cfg, genome_path, offline_cfg, with_fake
from tests.validate.helpers import LOG, noisy_run, prepare, record, table, validate

__all__ = ["fake_cfg", "genome_path", "offline_cfg", "with_fake"]


@dataclass(frozen=True)
class V:
    """A variant of a made-up run; ``in_post`` says that it is a candidate."""

    variant: str
    locus: str
    pip: float
    alpha_uniform: float
    chrom: str = "chr2"
    in_cs: bool = False
    pos: int = 100
    in_post: bool = True
    start: int = 0
    end: int = 1000


def fake_run(
    directory: Path,
    variants: list[V],
    backend: str = "none",
    level: float = 0.95,
    input_hash: str | None = None,
) -> Path:
    """The tables and records of a run that V3 reads. Without ``input_hash`` the run was made
    from summary statistics of its own."""
    directory.mkdir(parents=True)
    (directory / "stages").mkdir()
    digest = input_hash or hashlib.sha256(str(directory).encode()).hexdigest()
    (directory / "stages" / "m0.json").write_text(
        json.dumps({"input_hashes": {"sumstats": digest}}), encoding="utf-8"
    )
    cfg = Config(
        input=InputConfig(sumstats=Path("s.tsv"), build="hg38", trait_type="quantitative"),
        reference=ReferenceConfig(genome=Path("g.fa"), bundle=Path("no_bundle")),
        context=ContextConfig(groups=["b_cell"]),
    )
    cfg = with_patch(cfg, sequence={"backend": backend}, finemap={"credible_level": level})
    (directory / "config.resolved.yaml").write_text(resolved_yaml(cfg), encoding="utf-8")
    (directory / "m5_theta.json").write_text(
        json.dumps({"mode": "fixed", "theta": {"ctx_active": 1.0}}), encoding="utf-8"
    )
    frame = pl.DataFrame(
        {
            "variant_id": [v.variant for v in variants],
            "locus_id": [v.locus for v in variants],
            "chrom": [v.chrom for v in variants],
            "pos": [v.pos for v in variants],
            "start": [v.start for v in variants],
            "end": [v.end for v in variants],
            "pip": [v.pip for v in variants],
            "alpha_uniform": [v.alpha_uniform for v in variants],
            "in_cs95": [v.in_cs for v in variants],
            "in_cs95_uniform": [v.in_cs for v in variants],
            "in_post": [v.in_post for v in variants],
        }
    )
    frame.select("variant_id", "chrom", "pos").unique(maintain_order=True).write_parquet(
        directory / "m0_variants.parquet"
    )
    frame.select("locus_id", "chrom", "start", "end").unique(maintain_order=True).write_parquet(
        directory / "m1_loci.parquet"
    )
    # The real m1 and m5 tables have no chrom column; the IDs "v1" give no chromosome.
    frame.select("locus_id", "variant_id", "chrom", "alpha_uniform").write_parquet(
        directory / "m1_variants.parquet"
    )
    frame.filter("in_post").select(
        "locus_id", "variant_id", "chrom", "pip", "alpha_uniform", "in_cs95", "in_cs95_uniform"
    ).write_parquet(directory / "m5_posterior.parquet")
    return directory


DISC = [
    V("v1", "L1", 0.95, 0.95, pos=100),
    V("v2", "L2", 0.92, 0.40, pos=2100, start=2000, end=3000),
    V("v3", "L3", 0.97, 0.91, "chr4", pos=100),
    V("v4", "L4", 0.93, 0.93, "chr8", pos=100),
]
REP = [
    V("v1", "R1", 0.97, 0.97, in_cs=True, pos=100),
    V("other1", "R1", 0.03, 0.03, pos=200),
    V("w2", "R2", 0.97, 0.97, in_cs=True, pos=2200, start=2000, end=3000),
    V("v2", "R2", 0.03, 0.03, pos=2100, start=2000, end=3000),
    V("v4", "R4", 0.97, 0.97, "chr8", in_cs=True, pos=100),
]


def test_replication_failures_and_rates(tmp_path):
    disc, rep = fake_run(tmp_path / "a", DISC), fake_run(tmp_path / "b", REP)
    f = replication_failures(disc, rep, chroms={"chr2", "chr4"})
    assert sorted(f.filter(pl.col("method") == "prior").select("variant_id", "failed").rows()) == [("v1", False), ("v2", True)]
    assert f.filter(pl.col("method") == "uniform").select("variant_id", "failed").rows() == [("v1", False)]
    d = failure_rate_diff(f, n_boot=100)
    assert (d["rate_prior"], d["rate_uniform"], d["diff"], d["n_prior"], d["n_uniform"]) == (0.5, 0.0, 0.5, 2, 1)
    assert (d["n_clusters"], d["n_dropped"] > 0) == (2, True)  # a replicate of L2 alone has no uniform target
    assert f.select("locus_id", "chrom", "start", "end").row(0) == ("L1", "chr2", 0, 1000)


def test_targets_without_a_place_in_the_replication_are_counted_by_reason(tmp_path):
    outside = [*REP, V("v3", "R3", 0.5, 0.5, "chr4", pos=100, start=4000, end=6000)]
    disc, rep = fake_run(tmp_path / "a", DISC), fake_run(tmp_path / "b", outside)
    targets = replication_targets(disc, rep, {"chr2", "chr4"})
    left = targets.filter(pl.col("status") != "target")
    # v3 is now in the replication input but its position 100 lies in no kept locus of chr4.
    assert sorted(left.select("method", "variant_id", "status").rows()) == [
        ("prior", "v3", "outside the kept replication loci"),
        ("uniform", "v3", "outside the kept replication loci"),
    ]
    assert left["failed"].is_null().all()
    missing = replication_targets(disc, fake_run(tmp_path / "c", REP), {"chr2", "chr4"})
    assert missing.filter(pl.col("variant_id") == "v3")["status"].unique().to_list() == [
        "not in the replication input"
    ]


def test_a_locus_interval_is_half_open(tmp_path):
    disc = fake_run(tmp_path / "a", [V("v1", "L1", 0.95, 0.95, pos=1000)])
    inside = fake_run(tmp_path / "b", [V("v1", "R1", 0.9, 0.9, pos=1000, end=1000)])
    assert replication_failures(disc, inside, {"chr2"}).height == 2
    first_outside = fake_run(tmp_path / "c", [V("v1", "R1", 0.9, 0.9, pos=1000, start=1000, end=2000)])
    assert replication_failures(disc, first_outside, {"chr2"}).is_empty()


def test_a_variant_of_two_replication_loci_replicates_in_either(tmp_path):
    disc = fake_run(tmp_path / "a", [V("v1", "L1", 0.95, 0.95)])
    rep = fake_run(
        tmp_path / "b",
        [
            V("v1", "R1", 0.01, 0.01),
            V("x", "R1", 0.99, 0.99, in_cs=True),
            V("v1", "R2", 0.99, 0.99, in_cs=True),
        ],
    )
    assert replication_failures(disc, rep, {"chr2"}).select("method", "failed").rows() == [
        ("prior", False),
        ("uniform", False),
    ]


def test_uniform_set_of_a_window_can_hold_a_variant_that_is_no_candidate(tmp_path):
    disc = fake_run(tmp_path / "a", [V("v1", "L1", 0.95, 0.95)])
    rep = fake_run(
        tmp_path / "b",
        [V("v1", "R1", 0.0, 0.6, in_post=False), V("x", "R1", 1.0, 0.4, in_cs=False)],
    )
    f = replication_failures(disc, rep, {"chr2"})
    assert f.select("method", "failed").rows() == [("prior", True), ("uniform", False)]


def test_uniform_set_equals_the_stored_one_on_the_candidates(fake_cfg, with_fake):
    run = run_pipeline(with_patch(fake_cfg, sequence={"scope": "all"}))  # candidates outside the set
    windows = InputLoader().table(run / "m1_variants.parquet")
    level = load_config(run / "config.resolved.yaml").finemap.credible_level
    found = windows.join(uniform_set(windows, level), on=["locus_id", "variant_id"], validate="1:1")
    stored = pl.read_parquet(run / "m5_posterior.parquet")
    joined = stored.join(found, on=["locus_id", "variant_id"], validate="1:1")
    assert joined.height == stored.height > 0
    assert joined["in_set"].to_list() == joined["in_cs95_uniform"].to_list()
    assert joined["in_set"].any() and not joined["in_set"].all()


def _fails(rows: list[tuple[str, str, int, int, str, bool]]) -> pl.DataFrame:
    """``(locus_id, chrom, start, end, method, failed)``, one variant each."""
    schema = ["locus_id", "chrom", "start", "end", "method", "failed"]
    return pl.DataFrame(rows, schema=schema, orient="row").with_row_index("variant_id")


def test_loci_that_overlap_across_directions_are_one_cluster():
    ab = _fails([("chr2_500", "chr2", 0, 1000, "prior", True), ("chr2_9000", "chr2", 8000, 9500, "prior", False)])
    ba = _fails([("chr2_900", "chr2", 400, 1400, "prior", True), ("chr4_500", "chr4", 0, 1000, "prior", False)])
    both = cluster_column(pl.concat([ab, ba]), "p")
    assert both["cluster"].n_unique() == 3
    assert both["cluster"][0] == both["cluster"][2] != both["cluster"][1]
    # Touching half-open intervals share no base.
    touching = _fails([("a", "chr2", 0, 10, "prior", True), ("b", "chr2", 10, 20, "prior", True)])
    assert cluster_column(touching, "p")["cluster"].n_unique() == 2


def test_merged_clusters_widen_the_interval():
    # 40 regions seen in both directions; the two loci of a region agree in what fails.
    rows = []
    for i in range(40):
        failed = i % 2 == 0
        for direction, shift in (("ab", 0), ("ba", 100)):
            start = 10_000 * i + shift
            rows.append((f"{direction}{i}", "chr2", start, start + 1000, "prior", failed))
            rows.append((f"{direction}{i}", "chr2", start, start + 1000, "uniform", False))
    fails = _fails(rows)
    apart = failure_rate_diff(fails, n_boot=500)
    merged = failure_rate_diff(cluster_column(fails, "p"), n_boot=500)
    assert (apart["n_clusters"], merged["n_clusters"]) == (80, 40)
    assert apart["diff"] == merged["diff"] == 0.5
    assert merged["ci_high"] - merged["ci_low"] > 1.2 * (apart["ci_high"] - apart["ci_low"])


def test_no_target_of_a_method_gives_nulls():
    d = failure_rate_diff(_fails([("a", "chr2", 0, 10, "prior", True)]), n_boot=20)
    assert (d["rate_prior"], d["rate_uniform"], d["diff"], d["ci_low"], d["ci_high"]) == (1.0, None, None, None, None)
    assert d["n_dropped"] == 20
    empty = failure_rate_diff(_fails([("a", "chr2", 0, 10, "prior", True)]).clear(), n_boot=20)
    assert (empty["n_prior"], empty["rate_prior"], empty["n_clusters"]) == (0, None, 0)


def _stats(**changes: object) -> dict[str, object]:
    base: dict[str, object] = {
        "rate_prior": 0.1, "rate_uniform": 0.1, "n_prior": 30, "n_uniform": 30, "diff": 0.0,
        "ci_low": -0.04, "ci_high": 0.04, "n_clusters": 20, "n_dropped": 100,
    }
    return base | changes


@pytest.mark.parametrize(
    ("changes", "verdict"),
    [
        ({}, "pass"),
        ({"ci_high": 0.05}, "fail"),
        ({"n_clusters": 19}, "not evaluable"),
        ({"n_prior": 0, "ci_high": None}, "not evaluable"),
        ({"n_uniform": 0, "ci_high": None}, "not evaluable"),
        ({"n_dropped": 101}, "not evaluable"),
    ],
)
def test_a8_verdict(changes, verdict):
    entry = a8_entry(_stats(**changes), n_boot=2000)
    assert entry["verdict"] == verdict
    assert ("reason" in entry) == (verdict == "not evaluable")
    assert {"n_prior", "n_uniform", "n_clusters", "n_dropped", "ci_high"} <= set(entry)


# --- the command ---


@pytest.fixture
def pair(tmp_path, fake_cfg, with_fake, monkeypatch) -> tuple[Path, Path]:
    """Two runs on noisy copies of the same summary statistics, and a spec for them."""
    run_a = noisy_run(fake_cfg, tmp_path / "a", seed=1)
    run_b = noisy_run(fake_cfg, tmp_path / "b", seed=2)
    monkeypatch.chdir(tmp_path)
    prepare(
        tmp_path,
        bundle=fake_cfg.reference.bundle,
        v3={"pairs": [{"name": "synthetic", "run_a": str(run_a), "run_b": str(run_b)}]},
    )
    return run_a, run_b


def test_v3_report(pair):
    result = validate("v3")
    assert result.exit_code == 0, result.stderr
    rows = table("v3_replication")
    assert rows.select("pip_min", "pair").rows() == [
        (0.9, "synthetic"), (0.9, "pooled"), (0.5, "synthetic"), (0.5, "pooled"),
    ]
    assert rows.row(0)[2:] == rows.row(1)[2:]  # one pair
    # chr2 only: the other loci of the synthetic data are on chr1.
    assert 0 < rows["n_clusters"][1] <= 2
    notes = dict(table("v3_notes").iter_rows())
    assert "This item only checks that the prior does not harm replication." in notes["note"]
    assert notes["synthetic run_a: prior.mode"] == "fixed"
    assert notes["synthetic run_b: backend"] == "atlas"
    excluded = table("v3_excluded")
    assert excluded.columns == ["pip_min", "pair", "method", "reason", "n"]
    assert excluded.height == 16  # two thresholds, the pair and pooled, two methods, two reasons
    report = Path("out/validation_report.md").read_text(encoding="utf-8")
    assert "| A8 | not evaluable |" in report and "AlphaGenome" in report
    assert not Path("out/v3_replication_holdout.tsv").exists()


def test_v3_with_the_holdout_reports_the_held_out_loci_apart(tmp_path, monkeypatch):
    def at(chrom: str, pip: float, in_cs: bool) -> V:
        start = 0 if chrom != "chr22" else 5000
        return V(f"{chrom}:100:A:G", f"{chrom}_100", pip, pip, chrom, in_cs, 100 + start, start=start, end=start + 1000)

    # Replication holds the chr2 variant in its set and not the chr8 and chr22 ones.
    disc = [at(c, 0.95, True) for c in ("chr2", "chr8", "chr22")]
    rep = [at("chr2", 0.99, True), at("chr8", 0.01, False), at("chr22", 0.01, False)]
    rep += [V(f"{c}:200:A:G", f"{c}_100", 0.4, 0.99, c, False, 5200 if c == "chr22" else 200,
              start=5000 if c == "chr22" else 0, end=6000 if c == "chr22" else 1000) for c in ("chr8", "chr22")]
    rep.sort(key=lambda v: v.locus)  # the rows of a locus are consecutive, as in a run
    run_a, run_b = fake_run(tmp_path / "a", disc), fake_run(tmp_path / "b", rep)
    monkeypatch.chdir(tmp_path)
    prepare(tmp_path, v3={"pairs": [{"name": "p", "run_a": str(run_a), "run_b": str(run_b)}]})
    record()
    assert validate("v3").exit_code == 0
    closed = {name: table(name) for name in ("v3_replication", "v3_excluded", "acceptance")}
    assert not Path("out/v3_replication_holdout.tsv").exists()

    result = validate("v3", "--holdout")
    assert result.exit_code == 0, result.stderr
    for name, frame_ in closed.items():
        assert table(name).equals(frame_), name
    assert table("acceptance")["criterion"].unique().to_list() == ["A8"]
    first = {"pip_min": 0.9, "pair": "pooled"}
    main = table("v3_replication").filter(**first).row(0, named=True)
    held = table("v3_replication_holdout").filter(**first).row(0, named=True)
    # chr2 only: the variant of both directions, which replicates.
    assert (main["n_prior"], main["rate_prior"], main["n_clusters"]) == (2, 0.0, 1)
    # chr8 and chr22: two targets of run a that fail under the prior; run b has none at 0.9.
    assert (held["n_prior"], held["rate_prior"], held["n_clusters"]) == (2, 1.0, 2)
    assert table("v3_excluded_holdout").height == table("v3_excluded").height
    assert LOG.read_text(encoding="utf-8").splitlines()[-1].split("\t")[1] == "v3"


def test_a_locus_without_a_target_bridges_the_clusters_of_two_others(tmp_path, monkeypatch):
    disc = [
        V("v1", "L1", 0.95, 0.95, pos=900, start=0, end=1000),
        V("v2", "L2", 0.95, 0.95, pos=1900, start=1800, end=2800),
    ]
    # The one locus of the other direction overlaps both and holds no target.
    rep = [
        V("v1", "R", 0.4, 0.4, pos=900, start=800, end=2000),
        V("v2", "R", 0.4, 0.4, pos=1900, start=800, end=2000),
    ]
    run_a, run_b = fake_run(tmp_path / "a", disc), fake_run(tmp_path / "b", rep)
    monkeypatch.chdir(tmp_path)
    prepare(tmp_path, v3={"pairs": [{"name": "p", "run_a": str(run_a), "run_b": str(run_b)}]})
    assert validate("v3").exit_code == 0
    rows = table("v3_replication").filter(pip_min=0.9)
    assert rows["n_prior"].to_list() == [2, 2]
    assert rows["n_clusters"].to_list() == [1, 1]


def _pairs(*pairs: tuple[str, str, str]) -> dict[str, Any]:
    return {"pairs": [{"name": n, "run_a": a, "run_b": b} for n, a, b in pairs]}


@pytest.mark.parametrize(
    ("pairs", "message"),
    [
        ([("p", "a", "a")], "the two runs of pair p are the same directory"),
        ([("p", "a", "./a")], "the two runs of pair p are the same directory"),
        ([("p", "a", "b"), ("q", "a", "b")], "is in pair p and in pair q"),
        ([("p", "a", "b"), ("q", "c", "./b")], "is in pair p and in pair q"),
        ([("p", "a", "copy_of_a")], "made from the same summary statistics"),
    ],
)
def test_v3_refuses_runs_that_would_be_counted_twice(tmp_path, monkeypatch, pairs, message):
    monkeypatch.chdir(tmp_path)
    for name, digest in (("a", "1"), ("b", "2"), ("c", "3"), ("copy_of_a", "1")):
        fake_run(Path(name), REP, input_hash=digest * 64)
    prepare(tmp_path, v3=_pairs(*pairs))
    result = validate("v3")
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not Path("out").exists()


@pytest.mark.parametrize("content", [None, "{}", "not json"])
def test_v3_refuses_a_run_without_a_record_of_its_input(tmp_path, monkeypatch, content):
    monkeypatch.chdir(tmp_path)
    fake_run(Path("a"), REP)
    fake_run(Path("b"), REP)
    record_file = Path("b/stages/m0.json")
    record_file.unlink() if content is None else record_file.write_text(content, encoding="utf-8")
    prepare(tmp_path, v3=_pairs(("p", "a", "b")))
    result = validate("v3")
    assert result.exit_code == 2, result.output
    assert "stages/m0.json" in result.stderr


def test_v3_notes_name_the_runs_and_their_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    fake_run(Path("a"), REP, input_hash="0123456789abcdef" * 4)
    fake_run(Path("b"), REP, input_hash="f" * 64)
    prepare(tmp_path, v3=_pairs(("p", "./a", "b")))
    result = validate("v3")
    assert result.exit_code == 0, result.stderr
    notes = dict(table("v3_notes").iter_rows())
    assert (notes["p run_a: directory"], notes["p run_b: directory"]) == ("a", "b")
    assert notes["p run_a: input file"] == "s.tsv"
    assert (notes["p run_a: input SHA-256"], notes["p run_b: input SHA-256"]) == ("0123456789ab", "f" * 12)


@pytest.mark.parametrize("below", [True, False])
def test_v3_notes_hold_no_absolute_path_of_a_run(tmp_path, monkeypatch, below):
    """The runs are written relative to the spec file, wherever they lie."""
    work = tmp_path / "work"
    work.mkdir()
    monkeypatch.chdir(work)
    place = work / "runs" if below else tmp_path / "elsewhere"
    a, b = (fake_run(place / name, REP, input_hash=name * 64) for name in "ab")
    assert a.is_absolute() and b.is_absolute()
    prepare(work, v3=_pairs(("p", str(a), str(b))))
    result = validate("v3")
    assert result.exit_code == 0, result.stderr
    notes = dict(table("v3_notes").iter_rows())
    start = "runs" if below else "../elsewhere"
    assert [notes[f"p run_{x}: directory"] for x in "ab"] == [f"{start}/a", f"{start}/b"]
    for path in Path("out").iterdir():
        text = path.read_text(encoding="utf-8")
        assert str(tmp_path) not in text and tmp_path.as_posix() not in text, path.name


def test_v3_refuses_a_run_whose_bundle_differs_from_the_pre_registered_files(pair):
    Path("ag_transform.json").write_bytes(b'{"schema": 2}\n')
    result = validate("v3")
    assert result.exit_code == 2, result.output
    assert "v3: ag_transform.json of the bundle differs" in result.stderr


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        ("no section", "v3: the spec file has no section v3"),
        ("no directory", "v3: no such run directory"),
        ("no table", "lacks m5_posterior.parquet"),
        ("mode", "differ in prior.mode"),
        ("weights", "differ in the prior weights"),
        ("method", "differ in finemap.method"),
        ("level", "finemap.credible_level"),
        ("pooled", "pooled"),
    ],
)
def test_v3_refuses(tmp_path, monkeypatch, damage, message):
    run_a, run_b = fake_run(tmp_path / "a", REP), fake_run(tmp_path / "b", REP)
    monkeypatch.chdir(tmp_path)
    name = "pooled" if damage == "pooled" else "p"
    if damage == "no table":
        (run_b / "m5_posterior.parquet").unlink()
    if damage == "weights":
        (run_b / "m5_theta.json").write_text(json.dumps({"theta": {"ctx_active": 2.0}}), encoding="utf-8")
    cfg = load_config(run_b / "config.resolved.yaml")
    patches = {
        "mode": {"prior": {"mode": "uniform"}},
        "method": {"finemap": {"method": "susie_rss"}},
        "level": {"finemap": {"credible_level": 0.9}},
    }
    if damage in patches:
        (run_b / "config.resolved.yaml").write_text(resolved_yaml(with_patch(cfg, **patches[damage])), encoding="utf-8")
    second = "nowhere" if damage == "no directory" else str(run_b)
    sections: dict[str, Any] = {} if damage == "no section" else {"v3": {"pairs": [{"name": name, "run_a": str(run_a), "run_b": second}]}}
    prepare(tmp_path, **sections)
    result = validate("v3")
    assert result.exit_code == 2, result.output
    assert message in result.stderr
    assert not Path("out").exists()
