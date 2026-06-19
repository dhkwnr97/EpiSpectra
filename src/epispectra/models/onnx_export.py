"""Export LightGBM booster to ONNX for CPU deployment (`docs/v2_03 §11 artifacts`).

ONNX serves as the cross-language deployment artifact: the M5 FastMCP server
loads it via `onnxruntime` and produces predictions without requiring LightGBM
at runtime. This decouples deployment from training-time dependencies.

We use `onnxmltools.convert_lightgbm` which is the canonical converter. ONNX
opset version is pinned to 18 (a stable choice supported by `onnxruntime>=1.18`).

§0.5 cross-check: after export, predicting on a small batch via `onnxruntime`
must match `booster.predict(...)` to `rtol = 1e-6`. This is asserted in
`tests/test_onnx_export.py`.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from epispectra.util.logging import get_logger

_LOG = get_logger(__name__)

FloatArray = npt.NDArray[np.float32 | np.float64]


def export_onnx(
    booster: Any,
    onnx_path: Path,
    n_features: int,
    initial_type_name: str = "input",
    opset: int = 18,
) -> Path:
    """Convert a LightGBM booster to ONNX and save to disk.

    Parameters
    ----------
    booster:
        A LightGBM Booster or `LGBMClassifier`. We accept both; `onnxmltools`
        dispatches by type.
    onnx_path:
        Output path; parent directories are created.
    n_features:
        Number of input features. Required for the initial-type declaration.
    initial_type_name:
        Name of the input tensor in the ONNX graph. Default `"input"`.
    opset:
        ONNX opset version. Default 18 — compatible with `onnxruntime>=1.18`.

    Returns
    -------
    Path
        The output path (same as `onnx_path`).

    Notes
    -----
    `onnxmltools` is a soft dependency in this project. If it's not installed,
    `uv add onnxmltools` and re-run. The lazy import keeps M3 startup cost
    unaffected for users who only run inference (not export).
    """
    try:
        from onnxmltools.convert import convert_lightgbm
        from skl2onnx.common.data_types import FloatTensorType
    except ImportError as exc:
        raise ImportError(
            "ONNX export requires `onnxmltools` and `skl2onnx`. Install via "
            "`uv add onnxmltools skl2onnx` to enable."
        ) from exc

    initial_type = [(initial_type_name, FloatTensorType([None, n_features]))]

    _LOG.info(
        "Exporting LightGBM → ONNX (n_features=%d, opset=%d, path=%s)",
        n_features,
        opset,
        onnx_path,
    )
    onnx_model = convert_lightgbm(
        booster,
        initial_types=initial_type,
        target_opset=opset,
    )
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    onnx_path.write_bytes(onnx_model.SerializeToString())
    return onnx_path


def parity_check_against_booster(
    booster: Any,
    onnx_path: Path,
    X_sample: FloatArray,
    rtol: float = 1e-6,
    atol: float = 1e-7,
) -> dict[str, float]:
    """Numerical-parity check between native LightGBM and ONNX runtime.

    Predicts the positive-class probability for `X_sample` via:
    1. The booster's native `predict_proba` (or `predict` if Booster).
    2. `onnxruntime.InferenceSession(onnx_path).run(...)`.

    The two must agree to `(rtol, atol)`. Returns a diagnostics dict.

    Raises
    ------
    AssertionError
        If predictions diverge beyond the tolerance.
    ImportError
        If `onnxruntime` is not installed.
    """
    import onnxruntime as ort

    X = np.asarray(X_sample, dtype=np.float32)
    if X.ndim != 2:
        raise ValueError(f"X_sample must be 2-D, got {X.shape}")

    # Native LightGBM prediction
    if hasattr(booster, "predict_proba"):
        native = np.asarray(booster.predict_proba(X), dtype=np.float64)
        # LGBMClassifier returns (n, 2); take positive class
        native_pos = native[:, 1] if native.ndim == 2 else native
    else:
        native_pos = np.asarray(booster.predict(X), dtype=np.float64)

    # ONNX runtime prediction
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_name = sess.get_inputs()[0].name
    output_names = [o.name for o in sess.get_outputs()]
    outputs = sess.run(output_names, {input_name: X})

    # onnxmltools-converted LightGBM exposes probabilities as one of the outputs;
    # convention is (label, probabilities[dict-per-row]).
    onnx_pos = None
    for out in outputs:
        if isinstance(out, np.ndarray) and np.issubdtype(out.dtype, np.floating):
            if out.ndim == 2 and out.shape[1] == 2:
                onnx_pos = out[:, 1].astype(np.float64)
                break
            if out.ndim == 1:
                onnx_pos = out.astype(np.float64)
                break
    if onnx_pos is None:
        # Fall back: ZipMap often returns a list of class-probability mappings.
        zipmap_output = outputs[1] if len(outputs) > 1 else None
        if not isinstance(zipmap_output, (list, tuple)):
            raise AssertionError(
                f"ONNX parity check could not find probability output among {output_names}"
            )
        probabilities: list[float] = []
        for item in zipmap_output:
            if not isinstance(item, Mapping):
                raise AssertionError(
                    f"ONNX ZipMap output item is {type(item).__name__}, expected mapping"
                )
            probabilities.append(float(item[1]))
        onnx_pos = np.asarray(probabilities, dtype=np.float64)

    max_abs = float(np.max(np.abs(native_pos - onnx_pos)))
    max_rel = float(np.max(np.abs(native_pos - onnx_pos) / (np.abs(native_pos) + atol)))
    ok = bool(np.allclose(native_pos, onnx_pos, rtol=rtol, atol=atol))
    if not ok:
        raise AssertionError(
            f"ONNX parity check failed: max_abs={max_abs:.4g}, max_rel={max_rel:.4g} "
            f"(rtol={rtol}, atol={atol})"
        )
    return {"max_abs": max_abs, "max_rel": max_rel, "rtol": rtol, "atol": atol}
