"""EpiSpectra — non-coding variant interpretation with spectral lenses and conformal UQ.

Public API surface for end-users (biologists running notebooks / scripts):

    >>> from epispectra import EpiSpectra
    >>> es = EpiSpectra()
    >>> es.validate_data()           # check user-placed raw files
    >>> es.score("chr1_12345_A_G", tissue="cortex", disease="AD")  # after M3
"""

from __future__ import annotations

from epispectra.facade import EpiSpectra

__all__: list[str] = ["EpiSpectra", "__version__"]
__version__: str = "0.1.0"
