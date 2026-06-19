"""Every public sub-package imports without side effects.

This is the smoke barrier: if `pyright` passes but a sub-package has a circular
import or a missing dep, this test catches it first.
"""

from __future__ import annotations

import importlib


def test_top_level_import() -> None:
    import epispectra

    assert epispectra.__version__ == "0.1.0"
    assert hasattr(epispectra, "EpiSpectra")


def test_facade_class_is_exported() -> None:
    from epispectra import EpiSpectra

    assert EpiSpectra is not None
    assert callable(EpiSpectra)


def test_all_subpackages_importable() -> None:
    expected = (
        "epispectra.data",
        "epispectra.ingest",
        "epispectra.alphagenome",
        "epispectra.spectral",
        "epispectra.graph",
        "epispectra.finemap",
        "epispectra.wavelet",
        "epispectra.features",
        "epispectra.cv",
        "epispectra.models",
        "epispectra.conformal",
        "epispectra.stats",
        "epispectra.ablation",
        "epispectra.shell",
        "epispectra.util",
        "epispectra.cli",
        "epispectra.facade",
    )
    for name in expected:
        importlib.import_module(name)
