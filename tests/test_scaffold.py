import importlib
import subprocess
import sys

import pytest


def test_version():
    import epispectra
    assert epispectra.__version__ == "2.0.0"


def test_core_import_is_light():
    code = (
        "import sys, epispectra, epispectra.cli;"
        "print([m for m in ('torch','lightgbm','pywt','fastmcp','alphagenome') if m in sys.modules])"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "[]"


def test_shell_is_guarded():
    with pytest.raises(ImportError, match="v1-final"):
        importlib.import_module("epispectra.shell")
