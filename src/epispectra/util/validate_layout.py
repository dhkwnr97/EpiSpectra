"""Raw-data layout validator.

EpiSpectra never auto-downloads raw data. The user collects files manually per
`docs/v2_03 §11 + §13` and places them under `epispectra_data/raw/...`.
`validate_raw_layout()` returns a structured report (present / missing /
remediation hints) for the CLI and the `EpiSpectra.validate_data()` API.

`REQUIRED_FILES` is empty in M0 and populated in M1 once the variant universe
is frozen (per `docs/implementation_roadmap.md §2.4 D1.2`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from epispectra.util.paths import DATA_ROOT


@dataclass(frozen=True)
class RequiredFile:
    """One row of the data-availability manifest.

    Attributes
    ----------
    relative_path:
        Path relative to `data_root/raw/`, e.g.
        `"variant/clinvar/2026-05-15/clinvar.vcf.gz"`.
    source:
        Source label, matching `epispectra.data.sources.Source`.
    download_url_hint:
        Human-readable URL printed in the remediation message.
    required_for_phase:
        Phase label, e.g. `"M1"`. Used by the CLI to filter the report.
    optional:
        If True, listed in the report but the run can proceed without it.
    """

    relative_path: str
    source: str
    download_url_hint: str
    required_for_phase: str
    optional: bool = False


# Populated in M1; left empty in M0 so `validate_data` returns an empty report
# rather than failing on a freshly cloned repo with no data placed yet.
REQUIRED_FILES: tuple[RequiredFile, ...] = ()


def validate_raw_layout(
    data_root: Path = DATA_ROOT,
    required: tuple[RequiredFile, ...] = REQUIRED_FILES,
) -> dict[str, list[str]]:
    """Audit user-placed raw files.

    Parameters
    ----------
    data_root:
        Project data root (default `epispectra_data/`).
    required:
        Manifest to check against. Defaults to `REQUIRED_FILES`.

    Returns
    -------
    dict
        Keys: ``present``, ``missing``, ``remediation``. Lists of strings each.
        Never raises; missing-root is reported as remediation rather than an error.
    """
    raw_root = data_root / "raw"
    present: list[str] = []
    missing: list[str] = []
    remediation: list[str] = []

    if not raw_root.exists():
        remediation.append(
            f"Create the raw-data root: mkdir -p {raw_root.as_posix()}  "
            "(then place files per docs/v2_03 §11.)"
        )

    for entry in required:
        target = raw_root / entry.relative_path
        if target.exists():
            present.append(str(target))
        else:
            missing.append(str(target))
            tag = " [OPTIONAL]" if entry.optional else ""
            remediation.append(
                f"[{entry.required_for_phase}]{tag} {entry.source}: download from "
                f"{entry.download_url_hint} and place at {target.as_posix()}"
            )

    return {"present": present, "missing": missing, "remediation": remediation}
