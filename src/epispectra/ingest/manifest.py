"""Provenance README writer + SHA256 checksum manager.

Every leaf folder under `epispectra_data/raw/<source>/<accession>/` gets a
README.md following the template in `docs/v2_03 §11.5`. Every raw file and
every Zarr cache store gets a line in `manifests/checksums.sha256`.

These are pure I/O utilities — they never download data, only register what
the user has placed manually.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from epispectra.data.sources import AccessTier, Source, tier_for
from epispectra.util.paths import MANIFESTS_ROOT

CHECKSUMS_PATH: Path = MANIFESTS_ROOT / "checksums.sha256"

_README_TEMPLATE = """\
# {accession}

- Source: {url}
- Download date (ISO): {date_iso}
- Downloader: {downloader}
- Original filename(s): {filenames}
- File format: {file_format}
- Genome build: {genome_build}
- License: {license_string}
- Access tier: {access_tier}
- Pre-processing: {preprocessing}
- SHA256: see `manifests/checksums.sha256`

{notes}
"""


def write_provenance_readme(
    leaf_dir: Path,
    accession: str,
    source: Source,
    url: str,
    date_iso: str,
    downloader: str,
    file_format: str,
    license_string: str,
    filenames: Iterable[str] = (),
    genome_build: str = "GRCh38",
    preprocessing: str = "none",
    notes: str = "",
    access_tier: AccessTier | None = None,
) -> Path:
    """Write `<leaf_dir>/README.md` per `docs/v2_03 §11.5`.

    Parameters
    ----------
    leaf_dir:
        Folder, e.g. `epispectra_data/raw/variant/clinvar/2026-05-15/`.
    accession:
        Accession or ISO date label, e.g. `"2026-05-15"` or `"GSE130306"`.
    source:
        `Source` enum value — provenance tag.
    url:
        Original download URL.
    date_iso:
        ISO 8601 download date (the date the *user* downloaded it).
    downloader:
        Initials or username, recorded for auditability.
    file_format:
        Human-readable format, e.g. `"VCF (bgzipped)"` or `"BigWig"`.
    license_string:
        License identifier (CC-BY-4.0, NIH GDS, ENCODE DUA, …).
    filenames:
        Iterable of file basenames present in `leaf_dir`.
    genome_build:
        Default `"GRCh38"`. Use `"GRCh37 (lifted to GRCh38)"` for hg19 sources.
    preprocessing:
        What was done after download (`"none"`, `"decompressed"`, `"liftOver-ed"`).
    notes:
        Free-text appendix (e.g. tissue-mismatch caveats).
    access_tier:
        Override the per-source default; otherwise looked up via `tier_for`.

    Returns
    -------
    Path
        Path to the written README.
    """
    leaf_dir.mkdir(parents=True, exist_ok=True)
    tier = access_tier if access_tier is not None else tier_for(source)
    filenames_str = ", ".join(filenames) if filenames else "(see directory listing)"

    content = _README_TEMPLATE.format(
        accession=accession,
        url=url,
        date_iso=date_iso,
        downloader=downloader,
        filenames=filenames_str,
        file_format=file_format,
        genome_build=genome_build,
        license_string=license_string,
        access_tier=tier.value,
        preprocessing=preprocessing,
        notes=notes,
    )

    readme = leaf_dir / "README.md"
    readme.write_text(content, encoding="utf-8")
    return readme


def compute_sha256(path: Path, chunk_size: int = 1 << 20) -> str:
    """Streaming SHA256 over a file (chunked, never loads to RAM)."""
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def update_checksums(
    target_paths: Iterable[Path],
    checksum_file: Path = CHECKSUMS_PATH,
    repo_root: Path | None = None,
) -> dict[str, str]:
    """Append SHA256 lines for `target_paths` to `checksum_file`.

    Existing lines for the same relative path are replaced (not duplicated).

    Parameters
    ----------
    target_paths:
        Files to checksum. Each must exist and be a regular file.
    checksum_file:
        Output file, default `manifests/checksums.sha256`.
    repo_root:
        Anchor for `relative_to`. Defaults to CWD.

    Returns
    -------
    dict
        `{relative_path: sha256_hex}` for the files that were processed.

    Notes
    -----
    Line format mirrors GNU `sha256sum`:
        `<sha256>  <relative_path_from_repo_root>`

    Anchored on two-space separator so `sha256sum --check` accepts the file.
    """
    repo_root = repo_root if repo_root is not None else Path.cwd()
    checksum_file.parent.mkdir(parents=True, exist_ok=True)

    # Read existing entries, keep header comments
    existing: dict[str, str] = {}
    header_lines: list[str] = []
    if checksum_file.exists():
        for line in checksum_file.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith("#"):
                header_lines.append(line)
                continue
            parts = line.split("  ", maxsplit=1)
            if len(parts) == 2:
                digest, rel = parts
                existing[rel] = digest

    updated: dict[str, str] = {}
    for path in target_paths:
        if not path.is_file():
            raise FileNotFoundError(f"checksum target not a file: {path}")
        digest = compute_sha256(path)
        try:
            rel = path.resolve().relative_to(repo_root.resolve()).as_posix()
        except ValueError:
            rel = path.as_posix()
        existing[rel] = digest
        updated[rel] = digest

    # Re-emit deterministically (sorted)
    lines: list[str] = list(header_lines)
    if lines and lines[-1] != "":
        lines.append("")
    for rel in sorted(existing):
        lines.append(f"{existing[rel]}  {rel}")
    checksum_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return updated
