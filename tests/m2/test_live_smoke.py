# pyright: reportMissingParameterType=false, reportUnknownParameterType=false
# pyright: reportUnknownArgumentType=false, reportUnknownVariableType=false
"""The real AlphaGenome service. Needs ``ALPHAGENOME_API_KEY`` and the network; not run in CI.

Run with ``uv run pytest -m live tests/m2/test_live_smoke.py -q -s``. The second test only
prints what it finds, for the author to read: the points that cannot be known without the
service (see ``task-28a-report.md``, "to check on the desktop").
"""

import time
from collections.abc import Callable
from typing import Any

import polars as pl
import pytest
from alphagenome.data import genome
from alphagenome.models.v1 import organism, variant_scorers

from epispectra.m2.atlas import AtlasBackend, parse_variant_id
from epispectra.m2.live import LiveBackend, conform
from tests.m2.contract import check_backend_contract
from tests.m2.test_atlas_live import LIVE_SNVS


@pytest.mark.live
def test_live_one_variant():
    be = LiveBackend.from_env()
    v = LIVE_SNVS[0]
    check_backend_contract(be, [v])
    tt = be.track_table().frame.filter(pl.col("output_type") == "accessibility").row(0, named=True)
    assert be.ism(v, tt["scorer"], tt["track_index"]).shape == (21, 4)


def _timed(call: Callable[[], Any]) -> tuple[Any, float, str | None]:
    """``(result, seconds, failure)``; a failure is its class only."""
    started = time.perf_counter()
    try:
        return call(), time.perf_counter() - started, None
    except Exception as error:
        return None, time.perf_counter() - started, type(error).__name__


@pytest.mark.live
def test_live_response_shapes(capsys: pytest.CaptureFixture[str]) -> None:  # noqa: PLR0915
    """Prints what the service does for the points that the adapter could only assume."""
    be = LiveBackend.from_env()
    out: list[str] = []
    table = be.track_table().frame
    out.append("tracks per scorer (from output_metadata):")
    for scorer in table["scorer"].unique(maintain_order=True):
        out.append(f"  {scorer}: {table.filter(pl.col('scorer') == scorer).height}")
    out.append(
        f"model_version {be.model_version}; scorers not in the table: "
        f"{[n for n in be.scorers if n not in set(table['scorer'])]}"
    )

    variant_id = LIVE_SNVS[0]
    variant = genome.Variant(*parse_variant_id(variant_id))
    interval = variant.reference_interval.resize(be.sequence_length)
    names = list(table["scorer"].unique(maintain_order=True))

    # Which scorers the API accepts together, and what a response holds.
    everything = variant_scorers.get_recommended_scorers(organism.Organism.HOMO_SAPIENS)
    for label, scorers in (
        ("the scorers of the adapter", [be.scorers[n] for n in names]),
        (f"all {len(everything)} recommended scorers", everything),
    ):
        got, seconds, failure = _timed(
            lambda scorers=scorers: be.client.score_variant(  # pyright: ignore[reportUnknownLambdaType]
                interval, variant, scorers, merge_stranded_gene_tracks=False
            )
        )
        out.append(f"one request with {label}: {failure or 'accepted'} in {seconds:.1f} s")
        if label == "the scorers of the adapter" and got is not None:
            for name, data in zip(names, got, strict=True):
                layer = "yes" if "quantiles" in data.layers else "no"
                strands = sorted(set(data.var["strand"])) if "strand" in data.var else "none"
                gene = sorted(set(data.obs["strand"])) if "strand" in data.obs else "none"
                out.append(
                    f"  {name}: {data.n_obs} row(s), {data.n_vars} tracks, quantile layer: "
                    f"{layer}, track strands {strands}, gene strands {gene}"
                )

    # Does merging the stranded gene tracks change the tracks? (The adapter does not merge.)
    merged, _, failure = _timed(
        lambda: be.client.score_variant(
            interval, variant, [be.scorers["RNA_SEQ"]], merge_stranded_gene_tracks=True
        )
    )
    if merged is not None:
        out.append(
            f"RNA_SEQ tracks, merged {merged[0].n_vars} against {len(table.filter(pl.col('scorer') == 'RNA_SEQ'))} "
            "in the table"
        )
    else:
        out.append(f"RNA_SEQ with merged strands: {failure}")

    # Time per variant, as the scoring is done.
    _, seconds, failure = _timed(lambda: list(be.score_variants(LIVE_SNVS[:1])))
    out.append(f"score_variants of one variant: {failure or 'ok'} in {seconds:.1f} s")

    # ISM: the request limits, the time, and whether the centre agrees with the variant's score.
    access = table.filter(pl.col("output_type") == "accessibility").row(0, named=True)
    ism, seconds, failure = _timed(
        lambda: be.ism(variant_id, access["scorer"], access["track_index"])
    )
    out.append(f"ism of 21 bp, scorer {access['scorer']}: {failure or 'ok'} in {seconds:.1f} s")
    for flank in (25, 50):
        _, seconds, failure = _timed(
            lambda flank=flank: be.ism(variant_id, access["scorer"], access["track_index"], flank)
        )
        out.append(f"ism of {2 * flank + 1} bp: {failure or 'ok'} in {seconds:.1f} s")
    if ism is not None:
        scored = next(iter(be.score_variants([variant_id])))
        block = next(b for b in scored.blocks if b.scorer == access["scorer"])
        alt = "ACGT".index(variant.alternate_bases)
        out.append(
            f"ism at the variant for its alt base {ism[10, alt]:.4f} against the variant score "
            f"{block.raw[access['track_index']]:.4f} (they agree if the model is deterministic)"
        )

    # Reference prediction: resolution, tracks, size.
    curies = [c for c in table["ontology_curie"].drop_nulls().unique().to_list()][:3]
    pred, seconds, failure = _timed(lambda: be.predict_reference("chr19", variant.position, curies))
    if pred is not None:
        out.append(
            f"predict_reference for {curies}: {pred.tracks.height} tracks, resolution "
            f"{pred.resolution}, values {pred.values.shape} ({pred.values.nbytes / 1e6:.0f} MB) "
            f"in {seconds:.1f} s"
        )
    else:
        out.append(f"predict_reference: {failure} in {seconds:.1f} s")
    _, _, failure = _timed(lambda: be.predict_reference("chr1", 100, curies[:1], width=2**17))
    out.append(f"predict_reference at the start of a chromosome: {failure or 'ok'}")

    # The track table against the Atlas one: does live fill work?
    try:
        atlas = AtlasBackend.from_env(max_workers=2)
        conform(be.track_table(), atlas.track_table())
        out.append("conform against the Atlas track table: the shared scorers agree")
    except Exception as error:  # prints, does not assert
        out.append(f"conform against the Atlas track table: {type(error).__name__}: {error}")
    with capsys.disabled():
        print("\n".join(["", *out]))
