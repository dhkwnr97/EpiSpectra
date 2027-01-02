"""From a variant's raw AlphaGenome score to the annotation value ``ag_impact``.

The transform makes a new value for the prior; the scores themselves are stored
unchanged. Its cut is frozen in the bundle's ``ag_transform.json``.
"""

from dataclasses import dataclass
from typing import Literal, cast, get_args

import numpy as np
from numpy.typing import NDArray

from epispectra.bundle.manifest import BundleError
from epispectra.bundle.reader import Bundle

_FILE = "ag_transform.json"
_SCHEMA = 1
Source = Literal["avi", "context_max"]
InputScale = Literal["quantile", "phred"]


@dataclass(frozen=True)
class AgTransform:
    """The frozen definition of ``ag_impact``.

    ``source`` says which raw score goes in, ``input_scale`` how it is scaled.
    """

    version: str
    source: Source
    input_scale: InputScale
    cut: float = 0.9

    def __post_init__(self) -> None:
        if self.source not in get_args(Source):
            raise ValueError(f"source is {self.source!r}, not one of {get_args(Source)}")
        if self.input_scale not in get_args(InputScale):
            raise ValueError(
                f"input_scale is {self.input_scale!r}, not one of {get_args(InputScale)}"
            )
        if not 0.0 <= self.cut < 1.0:
            raise ValueError(f"cut is {self.cut!r}, not at least 0 and below 1")

    def to_quantile(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """The score as a quantile from 0 to 1; NaN stays NaN."""
        # The cache hands out float32, in which 1 - cut is rounded enough to pass 1.
        x = np.asarray(x, dtype=np.float64)
        if self.input_scale == "phred":
            return 1.0 - np.power(10.0, -x / 10.0)
        return np.clip(np.abs(x), 0.0, 1.0)

    def impact(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        """0 for a quantile below ``cut``, rising to 1 at quantile 1; NaN stays NaN."""
        q = self.to_quantile(x)
        return np.where(q < self.cut, 0.0, (q - self.cut) / (1.0 - self.cut))


def load_ag_transform(bundle: Bundle) -> AgTransform:
    """The transform of the bundle's ``ag_transform.json``; a ``BundleError`` if it is wrong."""
    data = bundle.read_json(_FILE)
    missing = [k for k in ("schema", "version", "source", "input_scale", "cut") if k not in data]
    if missing:
        raise BundleError(f"{_FILE}: lacks {', '.join(missing)}")
    schema, version, cut = data["schema"], data["version"], data["cut"]
    # type(), not isinstance(): true is an int to Python.
    if type(schema) is not int or schema != _SCHEMA:
        raise BundleError(f"{_FILE}: schema is {schema!r}; this program reads {_SCHEMA}")
    if not isinstance(version, str) or not version:
        raise BundleError(f"{_FILE}: version is {version!r}, not a text")
    if type(cut) not in (int, float):
        raise BundleError(f"{_FILE}: cut is {cut!r}, not a number")
    try:
        return AgTransform(
            version,
            cast(Source, data["source"]),
            cast(InputScale, data["input_scale"]),
            float(cast(float, cut)),
        )
    except ValueError as error:
        raise BundleError(f"{_FILE}: {error}") from error
