"""The bridge to R: what is exchanged with the program it runs, and its errors.

A Python script stands in for ``Rscript``; R is not needed.
"""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from epispectra.susie import bridge
from epispectra.susie.bridge import SusieError, SusieFit, susie_rss

# Copies what it is given next to itself and writes a fit of L = 2 effects, whose alpha
# and lbf count up along the rows.
_PROGRAM = """
import json, shutil, sys
from pathlib import Path
import numpy as np

here, work = Path(__file__).parent, Path(sys.argv[-1])
sent = json.loads((work / "input.json").read_text(encoding="utf-8"))
shutil.copy(work / "input.json", here / "input.json")
shutil.copy(work / "r.bin", here / "r.bin")
(here / "workdir.txt").write_text(str(work), encoding="utf-8")
m, L = sent["m"], sent["L"]
(np.arange(L * m) / 100).astype("<f8").tofile(work / "alpha.bin")
(np.arange(L * m) * 1.0).astype("<f8").tofile(work / "lbf.bin")
result = {"V": [0.5] * L, "converged": True, "ld_z_lambda": None, "version": "2.0.0"}
(work / "output.json").write_text(json.dumps(result), encoding="utf-8")
"""


def _command(tmp_path: Path, program: str) -> list[str]:
    script = tmp_path / "stand_in.py"
    script.write_text(program, encoding="utf-8")
    return [sys.executable, str(script)]


def test_the_files_of_the_exchange(tmp_path: Path):
    z = np.array([5.0, -1.0, 0.25])
    r = np.array([[1, 0.5, -0.25], [0.5, 1, 0], [-0.25, 0, 1]], dtype=np.float32)
    weights = np.array([0.2, 0.3, 0.5])
    fit = susie_rss(z, r, 1234, weights, n_effects=2, command=_command(tmp_path, _PROGRAM))

    sent = json.loads((tmp_path / "input.json").read_text(encoding="utf-8"))
    assert sent == {"z": z.tolist(), "prior_weights": weights.tolist(), "n": 1234, "L": 2, "m": 3, "mismatch": False}
    # Raw little-endian float64, not JSON text.
    assert (tmp_path / "r.bin").read_bytes() == r.astype("<f8").tobytes()
    assert isinstance(fit, SusieFit)
    assert fit.alpha.tolist() == [[0.0, 0.01, 0.02], [0.03, 0.04, 0.05]]
    assert fit.lbf.tolist() == [[0.0, 1.0, 2.0], [3.0, 4.0, 5.0]]
    assert fit.prior_var.tolist() == [0.5, 0.5] and fit.converged and fit.ld_z_lambda is None
    assert fit.version == "2.0.0"
    assert not Path((tmp_path / "workdir.txt").read_text(encoding="utf-8")).exists()


def test_the_mismatch_is_asked_for(tmp_path: Path):
    susie_rss(
        np.zeros(2), np.eye(2), 100, np.full(2, 0.5), command=_command(tmp_path, _PROGRAM),
        mismatch=True,
    )
    assert json.loads((tmp_path / "input.json").read_text(encoding="utf-8"))["mismatch"] is True


def test_no_more_effects_than_variants(tmp_path: Path):
    fit = susie_rss(
        np.zeros(3), np.eye(3), 100, np.full(3, 1 / 3), command=_command(tmp_path, _PROGRAM)
    )
    assert fit.alpha.shape == (3, 3)


def test_shapes_that_do_not_agree():
    with pytest.raises(ValueError, match="do not agree"):
        susie_rss(np.zeros(3), np.eye(2), 100, np.full(3, 1 / 3))


def test_a_failing_program_shows_the_end_of_its_error_output(tmp_path: Path):
    program = "import sys\nprint('x' * 5000 + ' there is no package called susieR', file=sys.stderr)\nsys.exit(3)"
    with pytest.raises(SusieError, match="there is no package called susieR") as raised:
        susie_rss(np.zeros(2), np.eye(2), 100, np.full(2, 0.5), command=_command(tmp_path, program))
    assert "exit code 3" in str(raised.value) and len(str(raised.value)) < 2500


def test_a_program_without_output(tmp_path: Path):
    with pytest.raises(SusieError, match="no result"):
        susie_rss(np.zeros(2), np.eye(2), 100, np.full(2, 0.5), command=_command(tmp_path, "pass"))


def test_a_program_that_runs_too_long(tmp_path: Path):
    command = _command(tmp_path, "import time\ntime.sleep(30)")
    with pytest.raises(SusieError, match="did not finish within"):
        susie_rss(np.zeros(2), np.eye(2), 100, np.full(2, 0.5), command=command, timeout_s=0.5)


def test_without_rscript(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(shutil, "which", lambda name: None)  # pyright: ignore[reportUnknownLambdaType]
    with pytest.raises(SusieError, match=r"Rscript .*install R.*susieR.*jsonlite"):
        susie_rss(np.zeros(2), np.eye(2), 100, np.full(2, 0.5))


def test_the_r_script_ships_with_the_package_and_is_run_without_a_shell(
    monkeypatch: pytest.MonkeyPatch,
):
    seen: dict[str, object] = {}

    def run(argv: list[str], **options: object) -> object:
        seen["argv"], seen["options"] = argv, options
        seen["script"] = Path(argv[2]).read_text(encoding="utf-8")
        raise OSError("not run")

    monkeypatch.setattr(shutil, "which", lambda name: "/opt/R/bin/Rscript")  # pyright: ignore[reportUnknownLambdaType]
    monkeypatch.setattr(bridge.subprocess, "run", run)
    with pytest.raises(SusieError, match="not run"):
        susie_rss(np.zeros(2), np.eye(2), 100, np.full(2, 0.5))
    argv = seen["argv"]
    assert isinstance(argv, list) and argv[:2] == ["/opt/R/bin/Rscript", "--vanilla"]
    assert Path(str(argv[2])).name == "fit_susie_rss.R" and len(argv) == 4  # pyright: ignore[reportUnknownArgumentType]
    assert "susieR::susie_rss" in str(seen["script"])
    assert not seen["options"].get("shell")  # pyright: ignore[reportAttributeAccessIssue, reportUnknownMemberType]
