"""The real Atlas service. Needs ``ALPHAGENOME_API_KEY`` and the network; not run in CI.

Run with ``uv run pytest -m live tests/m2/test_atlas_live.py -q``.
"""

import pytest

from epispectra.m2.atlas import AtlasBackend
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
