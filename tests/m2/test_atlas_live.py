"""The real Atlas service. Needs ``ALPHAGENOME_API_KEY`` and the network; not run in CI.

Run with ``uv run pytest -m live tests/m2/test_atlas_live.py -q``.
"""

from collections.abc import Sequence

import numpy as np
import pytest
from alphagenome.data import genome

from epispectra.m2.atlas import AVI_SCORER, AtlasBackend, parse_variant_id
from tests.m2.contract import check_backend_contract

# Well-known SNVs in hg38, written from memory: a run of these tests against the
# service is what verifies the positions and alleles.
LIVE_SNVS = [
    "chr19:44908822:C:T",
    "chr19:44908684:T:C",
    "chr1:11796321:G:A",
    "chr11:5227002:T:A",
    "chr1:169549811:C:T",
]


def describe_responses(backend: AtlasBackend, variant_ids: Sequence[str]) -> list[str]:
    """What the responses hold, which the blocks of the adapter no longer show."""
    scorers = backend.track_table().frame["scorer"].unique(maintain_order=True).to_list()
    if backend.has_avi:
        scorers.append(AVI_SCORER)
    lines: list[str] = []
    for variant_id in variant_ids:
        lines.append(variant_id)
        variant = genome.Variant(*parse_variant_id(variant_id))
        response = backend.client.query_variant(variant, requested_scorers=scorers)
        for scorer in scorers:
            data = response.get(scorer)
            if data is None:
                lines.append(f"  {scorer}: not in the response")
                continue
            layer = "yes" if "quantiles" in data.layers else "no"
            lines.append(
                f"  {scorer}: {data.n_obs} row(s), {data.n_vars} tracks, quantile layer: {layer}"
            )
        avi = response.get(AVI_SCORER)
        if avi is not None:
            quantile = avi.layers.get("quantiles")
            shown = "none" if quantile is None else np.asarray(quantile).ravel().tolist()
            raw = np.asarray(avi.X).ravel().tolist()
            lines.append(f"  {AVI_SCORER} values: raw {raw}, quantile {shown}")
    return lines


@pytest.mark.live
def test_live_response_shapes(capsys: pytest.CaptureFixture[str]) -> None:
    """Prints, for the author to read, what the service sends for the five SNVs."""
    lines = describe_responses(AtlasBackend.from_env(max_workers=4), LIVE_SNVS)
    with capsys.disabled():
        print("\n".join(["", *lines]))


@pytest.mark.live
def test_live_atlas_contract():
    be = AtlasBackend.from_env(max_workers=4)
    check_backend_contract(be, LIVE_SNVS)


@pytest.mark.live
def test_live_snvs_are_found_with_scores() -> None:
    backend = AtlasBackend.from_env(max_workers=4)
    results = list(backend.score_variants(LIVE_SNVS))
    # The contract also accepts errors and missing variants; these five must be there.
    assert {r.variant_id: (r.status, r.error) for r in results} == dict.fromkeys(
        LIVE_SNVS, ("ok", None)
    )
