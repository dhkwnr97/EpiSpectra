"""Global seed control.

Project-wide convention (`docs/v2_07 §2`): every entry point calls
`set_global_seed(SEED)` before any stochastic operation. SEED = 42.

`set_global_seed` lazy-imports `torch` so that scripts that never touch the
graph lens (L4) do not pay the heavy torch import cost.
"""

from __future__ import annotations

import os
import random

import numpy as np

SEED: int = 42


def set_global_seed(seed: int = SEED) -> None:
    """Seed `random`, `numpy`, `torch` (CPU+CUDA if available), and `PYTHONHASHSEED`.

    Notes
    -----
    - Setting `PYTHONHASHSEED` after interpreter startup only affects child
      processes; we set it for completeness and document the caveat.
    - `torch.use_deterministic_algorithms(True)` is NOT toggled here because it
      makes some CUDA kernels raise; opt in per-script when needed.
    - FLAML's parallel search has residual non-determinism (`docs/v2_07 §2`);
      log it in `manifests/run_log.md` rather than pretend otherwise.
    """
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import torch  # noqa: PLC0415  (lazy import is intentional)
    except ImportError:
        return

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
