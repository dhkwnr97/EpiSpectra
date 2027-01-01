"""Run the builders of the bundle, step by step, and build components from their sources.

``build_bundle`` is the author's build. Its work directory holds ``downloads/`` (source
files by component), ``scratch/`` (temporary files), ``stage/`` (finished files under
their names in the bundle), ``state/`` (one JSON per finished step), ``bundle/`` and
``build.log``. ``build_from_source`` runs the same steps on a user's machine for the
components that a bundle does not ship, and moves the results into the bundle. Its work
directory also holds ``user_build.json``, which names that bundle; the two kinds of build
do not take each other's directories.

A step writes into ``scratch/`` and its files are moved into ``stage/`` when all of them
are there; its state is written after that. ``state/downloads.json`` holds the sha256 of
the downloaded source files, which ``assemble`` writes into the source list it ships. A step without a state is not finished,
whatever ``stage/`` holds, and no later step takes its files.
"""

import errno
import gzip
import hashlib
import json
import logging
import os
import shutil
import sys
import time
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any, NamedTuple, cast

import httpx
import numpy as np
import polars as pl
from numpy.typing import NDArray

from epispectra import __version__
from epispectra.bundle.download import FetchError
from epispectra.bundle.fetch import files_below, source_bytes, unbuilt_components
from epispectra.bundle.manifest import (
    LOCAL_FILES_NAME,
    MANIFEST_NAME,
    RECIPE_NAME,
    BundleError,
    BundleFile,
    BundleManifest,
    covers,
    load_local_files,
    load_manifest,
    verify_bundle,
)
from epispectra.bundle_build.assemble import COMPONENT_PATHS, assemble, write_prespecified_theta
from epispectra.bundle_build.ccre import build_ccre
from epispectra.bundle_build.config import (
    BUILT_COMPONENTS,
    BuildPlan,
    ConfigError,
    MatrixRecipe,
    Recipe,
    library_versions,
    load_plan,
    load_recipe,
)
from epispectra.bundle_build.e2g import build_e2g_report
from epispectra.bundle_build.gencode import build_gene_tables
from epispectra.bundle_build.motifs import build_motifs
from epispectra.bundle_build.signals import (
    MatrixSignalSource,
    SignalMatrix,
    build_biosample_signals,
    build_group_signal,
    build_top_biosamples,
)
from epispectra.bundle_build.sources import (
    Source,
    fetch,
    file_name,
    fill_checksums,
    load_sources,
    sources_hash,
)
from epispectra.core.theta import load_theta_frozen
from epispectra.provenance import RedactingFormatter, sha256_file

STEPS = ("ccre", "genes", "motifs", "biosamples", "signals", "e2g", "theta", "assemble")
_THETA = "theta_frozen.json"
# Step -> the paths it makes. The steps of a component make what the component does.
_STEP_PATHS: dict[str, tuple[str, ...]] = {
    **{step: COMPONENT_PATHS[step] for step in ("ccre", "genes", "motifs", "signals", "e2g")},
    "biosamples": ("biosamples.parquet", "groups.parquet"),
    "theta": (_THETA,),
}
# Step -> the files it reads, each with the step that makes it.
_INPUTS: dict[str, dict[str, str]] = {
    "signals": {"ccre.parquet": "ccre", "biosamples.parquet": "biosamples"},
    "e2g": {"genes.parquet": "genes", "biosamples.parquet": "biosamples"},
}
_COMPONENTS = tuple(step for step in STEPS if step in BUILT_COMPONENTS)
_LOG_NAME = "build.log"
_DOWNLOADS = "downloads.json"  # in ``state/``
_VERSIONS = "versions.json"  # in ``scratch/signals/``, for the files that are kept there
# Only a build on a user's machine writes this, before anything else, into its work directory.
_MARKER = "user_build.json"
_USER_WORK = (_LOG_NAME, "downloads", "scratch", "stage", "state")
_LOG = logging.getLogger(__name__)


class BuildError(ValueError):
    """A step cannot run, or what it made cannot be used."""


def select_steps(names: Iterable[str] | None) -> list[str]:
    """The named steps in the order of ``STEPS``, or all of them."""
    if names is None:
        return list(STEPS)
    wanted = {name.strip() for name in names}
    unknown = sorted(wanted - set(STEPS))
    if unknown or not wanted:
        listed = ", ".join(map(repr, unknown)) or "no step"
        raise ConfigError(f"unknown step: {listed}; the steps are {', '.join(STEPS)}")
    return [step for step in STEPS if step in wanted]


# --- small file helpers ---------------------------------------------------------------


@contextmanager
def _logging_to(work: Path) -> Generator[None]:
    """Send the INFO messages of the package to stderr and to ``build.log``."""
    work.mkdir(parents=True, exist_ok=True)
    formatter = RedactingFormatter("%(asctime)s UTC %(levelname)s %(message)s")
    formatter.converter = time.gmtime
    package = logging.getLogger("epispectra")
    level = package.level
    with (work / _LOG_NAME).open("a", encoding="utf-8", newline="\n") as file:
        handlers = [logging.StreamHandler(stream) for stream in (file, sys.stderr)]
        for handler in handlers:
            handler.setFormatter(formatter)
            package.addHandler(handler)
        package.setLevel(logging.INFO)
        try:
            yield
        finally:
            package.setLevel(level)
            for handler in handlers:
                package.removeHandler(handler)


@contextmanager
def _client_or_new(client: httpx.Client | None) -> Generator[httpx.Client]:
    if client is not None:
        yield client
    else:
        with httpx.Client() as own:
            yield own


def _remove(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _write_atomic(path: Path, text: str, temporary: Path) -> None:
    temporary.parent.mkdir(parents=True, exist_ok=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def _holds_text(path: Path, text: str) -> bool:
    try:
        return path.read_text(encoding="utf-8") == text
    except (OSError, UnicodeError):
        return False


def _reason(error: BaseException) -> str:
    """The error for the log, without the full path that an ``OSError`` carries."""
    text = error.strerror if isinstance(error, OSError) else str(error)
    return f"{type(error).__name__}: {text}" if text else type(error).__name__


def _digest(value: object) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


def _write_table(out: Path, name: str, table: pl.DataFrame, *, rechunk: bool = True) -> None:
    """Write a table of the bundle; one without rows is an error."""
    if table.is_empty():
        raise BuildError(f"{name}: no row; the source files are probably not of the expected kind")
    out.mkdir(parents=True, exist_ok=True)
    # One chunk, so that the number of threads does not show in the file.
    (table.rechunk() if rechunk else table).write_parquet(out / name)
    _LOG.info("%s: %d rows", name, table.height)


# --- the steps ------------------------------------------------------------------------


class _State(NamedTuple):
    hash: str
    outputs: dict[str, BundleFile]
    versions: dict[str, str] | None  # the libraries that wrote the outputs, if recorded


class _Steps:
    """The steps that make the files of a bundle, in one work directory.

    ``bundle`` is the bundle that a build from the sources completes. Files that
    ``stage/`` does not hold are then read from it, and the steps that are not in
    ``local`` count as done there.
    """

    def __init__(
        self,
        work: Path,
        recipe: Recipe,
        sources: Mapping[str, Sequence[Source]],
        client: httpx.Client,
        *,
        plan: BuildPlan | None = None,
        bundle: Path | None = None,
        local: Sequence[str] = STEPS,
    ) -> None:
        self.stage = work / "stage"
        self._downloads = work / "downloads"
        self._scratch = work / "scratch"
        self._state = work / "state"
        self._recipe = recipe
        self._sources = sources
        self._client = client
        self._plan = plan
        self._bundle = bundle
        self._local = local
        self._make: dict[str, Callable[[Path], None]] = {
            "ccre": self._ccre,
            "genes": self._genes,
            "motifs": self._motifs,
            "biosamples": self._biosamples,
            "signals": self._signals,
            "e2g": self._e2g,
        }

    # What is finished.

    def state(self, step: str) -> _State | None:
        try:
            data = json.loads((self._state / f"{step}.json").read_text(encoding="utf-8"))
            outputs = {n: BundleFile.model_validate(e) for n, e in data["outputs"].items()}
            return _State(data["hash"], outputs, data.get("versions"))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            return None

    def forget(self, step: str) -> None:
        (self._state / f"{step}.json").unlink(missing_ok=True)

    def save_state(
        self,
        step: str,
        digest: str,
        outputs: Mapping[str, BundleFile],
        versions: Mapping[str, str] | None = None,
    ) -> None:
        data = {
            "step": step,
            "hash": digest,
            "versions": versions,
            "outputs": {name: entry.model_dump() for name, entry in outputs.items()},
        }
        text = json.dumps(data, indent=2, sort_keys=True) + "\n"
        _write_atomic(self._state / f"{step}.json", text, self._scratch / f"{step}.state")

    def built_with(self) -> dict[str, str]:
        """The library versions that wrote the files of all steps, which have to agree.

        ``theta`` does not count: its file is JSON, which none of the libraries writes.
        """
        here = library_versions()
        by_versions: dict[str, list[str]] = {}
        again: list[str] = []
        found: dict[str, str] = {}
        for step in STEPS:
            if step in ("theta", "assemble"):
                continue
            state = self.state(step)
            versions = None if state is None else state.versions
            text = ", ".join(f"{n} {v}" for n, v in sorted((versions or {}).items()))
            by_versions.setdefault(text or "not recorded", []).append(step)
            if versions != here:
                again.append(step)
            found = versions or found
        if len(by_versions) > 1 or not found:
            listed = "; ".join(f"{', '.join(s)}: {text}" for text, s in by_versions.items())
            raise BuildError(
                f"assemble: the steps were not run with the same library versions ({listed}); "
                f"run them again with the installed ones: --only {','.join(again)} --force"
            )
        return found

    # The checksums of the source files.

    def _recorded(self) -> dict[str, dict[str, BundleFile]]:
        """The downloaded files by component and URL."""
        try:
            data = json.loads((self._state / _DOWNLOADS).read_text(encoding="utf-8"))
            return {
                component: {url: BundleFile.model_validate(e) for url, e in files.items()}
                for component, files in data.items()
            }
        except (OSError, ValueError, TypeError, AttributeError):
            return {}

    def _record(self, component: str, files: Mapping[str, BundleFile]) -> None:
        recorded = self._recorded()
        recorded[component] = recorded.get(component, {}) | dict(files)
        data = {c: {u: e.model_dump() for u, e in rows.items()} for c, rows in recorded.items()}
        text = json.dumps(data, indent=2, sort_keys=True) + "\n"
        _write_atomic(self._state / _DOWNLOADS, text, self._scratch / _DOWNLOADS)

    def _checksum(self, row: Source) -> str | None:
        """The stated sha256 of a source file, or else the recorded one."""
        if row.sha256 is not None:
            return row.sha256
        entry = self._recorded().get(row.component, {}).get(row.accession_or_url)
        return entry.sha256 if entry is not None and entry.bytes == row.bytes else None

    def checksums(self) -> dict[tuple[str, str], str]:
        """The sha256 of every source file that the steps download, by component and URL.

        A file without a record, as in a work directory of an earlier version, is hashed
        if it is still in ``downloads/``.
        """
        found: dict[tuple[str, str], str] = {}
        recorded = self._recorded()
        for component in _COMPONENTS:
            rows = self._signal_rows() if component == "signals" else self._sources[component]
            hashed: dict[str, BundleFile] = {}
            for row in rows:
                url = row.accession_or_url
                entry = recorded.get(component, {}).get(url)
                if row.sha256 is not None:
                    found[component, url] = row.sha256
                    continue
                if entry is None or entry.bytes != row.bytes:
                    path = self._downloads / component / file_name(url)
                    if not path.is_file() or path.stat().st_size != row.bytes:
                        raise BuildError(
                            f"assemble: no checksum is recorded for {url}, and its file is not "
                            f"in downloads; run the step {component} again, with --force"
                        )
                    entry = hashed[url] = BundleFile(sha256=sha256_file(path), bytes=row.bytes)
                found[component, url] = entry.sha256
            if hashed:
                self._record(component, hashed)
        return found

    def _find(self, name: str) -> Path | None:
        """A file of the bundle, in ``stage/`` or else in the bundle to complete."""
        for root in (self.stage, self._bundle):
            if root is not None and (root / name).is_file():
                return root / name
        return None

    def _is_there(self, name: str, entry: BundleFile) -> bool:
        path = self._find(name)
        if path is None or path.stat().st_size != entry.bytes:
            return False
        # A file that a build moved into the bundle before an interruption is looked at
        # closely: anything may have happened to it since.
        return path.is_relative_to(self.stage) or sha256_file(path) == entry.sha256

    def is_current(self, step: str) -> bool:
        """Whether the step is finished and nothing that it depends on has changed."""
        if step not in self._local:
            return all(self._find(n) for n in _STEP_PATHS[step] if not n.endswith("/"))
        if step == "theta":  # its file may come from elsewhere, and is then right as it is
            return (self.stage / _THETA).is_file()
        state = self.state(step)
        return (
            state is not None
            and all(self.is_current(needed) for needed in _INPUTS.get(step, {}).values())
            and state.hash == self._hash(step)
            and all(self._is_there(name, entry) for name, entry in state.outputs.items())
        )

    def require(self, step: str, needed: Iterable[str]) -> None:
        for other in needed:
            if not self.is_current(other):
                raise BuildError(
                    f"{step}: the files of the step {other} are missing or out of date; "
                    f"run the step {other} first"
                )

    def _hash(self, step: str) -> str:
        """Hash of all that the step depends on. Its input files are there."""
        recipe = self._recipe.model_dump(mode="json")
        own: dict[str, object] = {
            "motifs": recipe["motifs"],
            "signals": recipe["signals"],
            "e2g": recipe["e2g"],
            "biosamples": None if self._plan is None else self._plan.biosamples_hash,
        }
        rows = [*self._sources.get(step, ())]
        if step == "signals" and _needs_bed(self._recipe):
            rows += self._sources["ccre"]
        inputs = {name: self._find(name) for name in _INPUTS.get(step, {})}
        return _digest(
            {
                "step": step,
                "version": __version__,
                "config": own.get(step),
                "sources": sources_hash(rows),
                "inputs": {n: None if p is None else sha256_file(p) for n, p in inputs.items()},
            }
        )

    # Running a step.

    def run(self, step: str, *, force: bool = False) -> bool:
        """Run one step unless it is up to date; return whether it ran."""
        self.require(step, _INPUTS.get(step, {}).values())
        if step == "theta":
            return self._theta()
        if not force and self.is_current(step):
            _LOG.info("%s: skipped, up to date", step)
            self._clean(step)
            return False
        _LOG.info("%s: started", step)
        started = time.monotonic()
        digest = self._hash(step)
        # From here on the step counts as not run, and its old files are not shipped.
        self.forget(step)
        self._clear_stage(step)
        out = self._out_dir(step, digest, force)
        self._make[step](out)
        self._install(step, digest, out)
        self._clean(step)
        _LOG.info("%s: finished in %.1f s", step, time.monotonic() - started)
        return True

    def _out_dir(self, step: str, digest: str, force: bool) -> Path:
        """The scratch directory for the outputs of a step.

        The signal files of an interrupted run are kept for the next one, which takes
        them only if it depends on the same things and has the same library versions.
        """
        base = self._scratch / step
        versions = json.dumps(library_versions(), sort_keys=True)
        out = base / f"out-{digest[:12]}"
        if step != "signals" or force or not _holds_text(base / _VERSIONS, versions):
            _remove(base)
        elif base.is_dir():
            for other in base.glob("out-*"):
                if other != out:
                    _remove(other)
        if step == "signals":
            _write_atomic(base / _VERSIONS, versions, base / f"{_VERSIONS}.part")
        out.mkdir(parents=True, exist_ok=True)
        return out

    def _clear_stage(self, step: str) -> None:
        for path in _STEP_PATHS[step]:
            _remove(self.stage / path)

    def _install(self, step: str, digest: str, out: Path) -> None:
        """Move the files of a step into ``stage/``, all or none, and write its state."""
        names = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        outputs = {
            name: BundleFile(sha256=sha256_file(out / name), bytes=(out / name).stat().st_size)
            for name in names
        }
        try:
            for name in names:
                target = self.stage / name
                target.parent.mkdir(parents=True, exist_ok=True)
                (out / name).replace(target)
            self.save_state(step, digest, outputs, library_versions())
        except BaseException:
            self._clear_stage(step)
            raise

    def _clean(self, step: str) -> None:
        """Remove what only an unfinished step needs; also after an interrupted clean-up."""
        _remove(self._scratch / step)
        if step == "signals" and self._plan is not None and self._plan.delete_matrices:
            for mark, row in self._matrix_rows().items():
                path = self._downloads / "signals" / file_name(row.accession_or_url)
                if path.is_file():
                    path.unlink()
                    _LOG.info("signals: deleted the matrix file of %s", mark)

    def _download(self, component: str, rows: Sequence[Source]) -> list[Path]:
        total = sum(row.bytes for row in rows)
        _LOG.info("%s: %d source files, %s bytes", component, len(rows), f"{total:,}")
        paths: list[Path] = []
        for row in rows:
            try:
                paths.append(fetch(row, self._downloads / component, self._client))
            except httpx.HTTPError as error:
                raise FetchError(
                    f"{row.accession_or_url}: {type(error).__name__}: {error}"
                ) from error
        if self._plan is not None:  # a user's rows come with the author's checksums
            files = {
                row.accession_or_url: BundleFile(
                    sha256=row.sha256 or sha256_file(path), bytes=row.bytes
                )
                for row, path in zip(rows, paths, strict=True)
            }
            self._record(component, files)
        return paths

    def _single(self, component: str, *, recorded: bool = False) -> Path:
        """Download the one source file; ``recorded`` asks for the one recorded before."""
        rows = self._sources.get(component, ())
        if len(rows) != 1:
            raise BuildError(f"{component}: {len(rows)} source files, expected 1")
        row = rows[0]
        if recorded:
            row = replace(row, sha256=self._checksum(row))
        return self._download(component, [row])[0]

    def _read(self, name: str) -> pl.DataFrame:
        path = self._find(name)
        assert path is not None  # ``run`` has checked it
        return pl.read_parquet(path, glob=False)

    # One method per step; each writes its files below ``out``.

    def _ccre(self, out: Path) -> None:
        bed = self._single("ccre")
        table = build_ccre(bed)
        _write_table(out, "ccre.parquet", table)
        opener = gzip.open if bed.suffix == ".gz" else open
        with opener(bed, "rb") as handle:
            lines = sum(1 for line in handle if line.strip() and not line.startswith(b"#"))
        _LOG.info("ccre: %d rows dropped, not on an autosome", lines - table.height)

    def _genes(self, out: Path) -> None:
        for name, table in build_gene_tables(self._single("genes")).items():
            _write_table(out, f"{name}.parquet", table)

    def _motifs(self, out: Path) -> None:
        table = build_motifs(self._single("motifs"), out / "motifs", self._recipe.motifs.release)
        if table.is_empty():
            raise BuildError("motifs/motifs.parquet: no row")
        excluded = int(table["excluded"].sum())
        _LOG.info("motifs: %d matrices, %d of them not scanned", table.height, excluded)

    def _biosamples(self, out: Path) -> None:
        assert self._plan is not None  # only the author's build has this step
        _write_table(out, "biosamples.parquet", self._plan.biosamples)
        _write_table(out, "groups.parquet", self._plan.groups)

    def _matrix_rows(self) -> dict[str, Source]:
        by_url = {row.accession_or_url: row for row in self._sources.get("signals", ())}
        return {
            mark: _named_row(by_url, matrix.source)
            for mark, matrix in self._recipe.signals.matrices.items()
        }

    def _signal_rows(self) -> list[Source]:
        """The source rows that the matrices name, each once; others are not downloaded."""
        by_url = {row.accession_or_url: row for row in self._sources.get("signals", ())}
        matrices = self._recipe.signals.matrices.values()
        return [
            _named_row(by_url, u) for u in sorted({u for m in matrices for u in m.named_sources()})
        ]

    def _signals(self, out: Path) -> None:
        recipe = self._recipe.signals
        rows = self._signal_rows()
        urls = [row.accession_or_url for row in rows]
        paths = dict(zip(urls, self._download("signals", rows), strict=True))
        bed = self._single("ccre", recorded=True) if _needs_bed(self._recipe) else None
        # The matrices are neither released nor deleted before the state is written.
        source = MatrixSignalSource(
            [_signal_matrix(mark, m, paths) for mark, m in recipe.matrices.items()],
            self._scratch / "signals" / "pass",
            bed,
        )
        _check_labels(source, recipe.matrices)
        ccre, biosamples = self._read("ccre.parquet"), self._read("biosamples.parquet")
        made = build_biosample_signals(_KeptSource(source), ccre, out)
        _LOG.info("signals: %d signal files written", made)
        for mark, matrix in recipe.matrices.items():
            report = source.report(mark)
            _LOG.info(
                "signals: %s: %d matrix columns matched, %d unmatched; %d rows matched, "
                "%d rows dropped (not in the cCRE table), %d cCREs without a row",
                mark,
                len(matrix.columns),
                report.unmapped_columns,
                report.matched_rows,
                report.rows_not_in_ccre,
                report.ccre_without_row,
            )
        # The tables are large, so only one is held at a time and none is copied.
        signal_dir, n_ccre = out / "ccre_signal", ccre.height
        _write_table(
            out,
            "ccre_group_signal.parquet",
            build_group_signal(signal_dir, biosamples, n_ccre),
            rechunk=False,
        )
        _write_table(
            out,
            "ccre_top_biosamples.parquet",
            build_top_biosamples(signal_dir, biosamples, n_ccre, recipe.top_k),
        )

    def _e2g(self, out: Path) -> None:
        recipe = self._recipe.e2g
        rows = self._sources.get("e2g", ())
        unknown = [r.accession_or_url for r in rows if r.accession_or_url not in recipe.files]
        if unknown:
            raise BuildError(f"e2g: {RECIPE_NAME} has no biosample for {unknown[0]}")
        paths = self._download("e2g", rows)
        report = build_e2g_report(
            [(recipe.files[r.accession_or_url], p) for r, p in zip(rows, paths, strict=True)],
            self._read("biosamples.parquet"),
            self._read("genes.parquet"),
            recipe.threshold,
            out / "e2g_links",
            layout=recipe.layout.layout(),
        )
        _LOG.info(
            "e2g: %d rows written for %d chromosomes; dropped: %s",
            sum(report.rows.values()),
            len(report.rows),
            ", ".join(f"{reason} {count}" for reason, count in report.dropped.items()),
        )

    def _theta(self) -> bool:
        """Put the pre-specified weights in place unless there are weights already."""
        target = self.stage / _THETA
        made = write_prespecified_theta(self._scratch / "theta")
        created = not target.exists()
        if created:
            self.stage.mkdir(parents=True, exist_ok=True)
            made.replace(target)
            _LOG.info("theta: wrote the pre-specified weights")
        else:
            theta = load_theta_frozen(target)  # a broken file must not be shipped
            same = target.read_bytes() == made.read_bytes()
            kind = "the pre-specified weights" if same else f"other weights ({theta.version!r})"
            _LOG.info("theta: kept the existing %s, which holds %s", _THETA, kind)
        entry = BundleFile(sha256=sha256_file(target), bytes=target.stat().st_size)
        self.save_state("theta", _digest(["theta", __version__]), {_THETA: entry})
        self._clean("theta")
        return created


def _needs_bed(recipe: Recipe) -> bool:
    """Whether the signals need the cCRE source file, which holds the rDHS accessions."""
    return any(m.layout.key_kind == "rdhs" for m in recipe.signals.matrices.values())


class _KeptSource:
    """A matrix source without ``release``: its scratch files stay until the step is done."""

    def __init__(self, source: MatrixSignalSource) -> None:
        self._source = source

    def biosample_marks(self) -> list[tuple[str, str]]:
        return self._source.biosample_marks()

    def signal(self, biosample_id: str, mark: str, ccre: pl.DataFrame) -> NDArray[np.float32]:
        return self._source.signal(biosample_id, mark, ccre)


def _named_row(rows: Mapping[str, Source], url: str) -> Source:
    if url not in rows:
        raise BuildError(f"signals: {url} is not among the source files")
    return rows[url]


def _signal_matrix(mark: str, matrix: MatrixRecipe, paths: Mapping[str, Path]) -> SignalMatrix:
    keys = None if matrix.keys_file is None else paths[matrix.keys_file]
    labels = None if matrix.labels_file is None else paths[matrix.labels_file]
    layout = matrix.layout.layout(keys, labels)
    return SignalMatrix(mark, paths[matrix.source], layout, matrix.columns)


def _check_labels(source: MatrixSignalSource, matrices: Mapping[str, MatrixRecipe]) -> None:
    """Every label of a column map is in its matrix; otherwise a signal would be missing."""
    found = set(source.biosample_marks())
    for mark, matrix in matrices.items():
        absent = [label for label, b in matrix.columns.items() if (b, mark) not in found]
        if absent:
            raise BuildError(
                f"signals: {len(absent)} labels of the column map of {mark!r} are not in the "
                f"matrix: {', '.join(map(repr, absent[:3]))}"
            )


# --- the author's build ---------------------------------------------------------------


def build_bundle(
    sources: Path,
    work: Path,
    *,
    config: Path | None = None,
    only: Iterable[str] | None = None,
    version: str | None = None,
    force: bool = False,
    client: httpx.Client | None = None,
) -> list[str]:
    """Run the steps of the bundle build in ``work`` and return those that ran.

    ``config`` is ``build.yaml`` beside ``sources`` by default, ``only`` names a subset
    of the steps, and ``force`` runs the selected steps also when they are up to date.
    Raises ``ConfigError`` for a wrong call or configuration, before any download.
    """
    selected = select_steps(only)
    if work.exists() and not work.is_dir():
        raise ConfigError(f"{work.name}: exists and is not a directory")
    if (work / _MARKER).exists():
        raise ConfigError(
            f"{work.name}: is a work directory of bundle fetch --build-from-source; "
            "name another directory"
        )
    with _logging_to(work), _client_or_new(client) as shared:
        plan = load_plan(config or sources.parent / "build.yaml", sources, version)
        for message in plan.messages:
            _LOG.info("%s", message)
        steps = _Steps(work, plan.recipe, plan.sources, shared, plan=plan)
        ran: list[str] = []
        for step in selected:
            try:
                if step == "assemble":
                    done = _assemble(steps, work, plan, sources, force)
                else:
                    done = steps.run(step, force=force)
            except BaseException as error:
                _LOG.error("%s: failed: %s", step, _reason(error))
                raise
            if done:
                ran.append(step)
        return ran


def _stage_hashes(steps: _Steps) -> dict[str, str]:
    """The sha256 of every file in ``stage/`` but the recipe, from the states if possible."""
    known: dict[str, BundleFile] = {}
    for step in _STEP_PATHS:
        state = steps.state(step)
        if step != "theta" and state is not None:
            known |= state.outputs
    names = (p.relative_to(steps.stage).as_posix() for p in steps.stage.rglob("*") if p.is_file())
    return {
        name: known[name].sha256 if name in known else sha256_file(steps.stage / name)
        for name in sorted(names)
        if name != RECIPE_NAME
    }


def _assemble(steps: _Steps, work: Path, plan: BuildPlan, sources: Path, force: bool) -> bool:
    """The last step: write the recipe and assemble ``stage/`` into ``bundle/``."""
    steps.require("assemble", STEPS[:-1])
    bundle, scratch = work / "bundle", work / "scratch"
    recipe = plan.recipe.model_copy(update={"built_with": steps.built_with()}).text()
    listed_sources = fill_checksums(sources, steps.checksums())
    digest = _digest(
        {
            "version": plan.version,
            "optional": plan.optional,
            "package": __version__,
            "recipe": recipe,
            "sources": listed_sources,
            "stage": _stage_hashes(steps),
        }
    )
    state = steps.state("assemble")
    manifest = bundle / MANIFEST_NAME
    if (
        not force
        and state is not None
        and state.hash == digest
        and manifest.is_file()
        and sha256_file(manifest) == state.outputs[MANIFEST_NAME].sha256
        and not verify_bundle(bundle, checksums=False, complete=False)
    ):
        _LOG.info("assemble: skipped, up to date")
        return False
    _LOG.info("assemble: started")
    replaced = bundle.is_symlink() or (
        bundle.exists() and (not bundle.is_dir() or any(bundle.iterdir()))
    )
    if replaced and not force:
        raise BuildError(
            "the work directory holds an assembled bundle already; to replace it, add "
            "--force (with --only assemble, or the other steps run again too)"
        )
    if replaced and (bundle.is_symlink() or not manifest.is_file()):
        raise BuildError(f"bundle: holds no {MANIFEST_NAME}, so it is not removed")
    steps.forget("assemble")
    for left in work.glob(".bundle.partial-*"):  # of an assembly that was killed
        _remove(left)
    _write_atomic(steps.stage / RECIPE_NAME, recipe, scratch / RECIPE_NAME)
    filled = scratch / "SOURCES.tsv"
    filled.write_text(listed_sources, encoding="utf-8", newline="\n")
    old = scratch / "replaced-bundle"
    _remove(old)
    if replaced:
        bundle.rename(old)
    try:
        assemble(steps.stage, bundle, plan.version, filled, plan.optional)
    except BaseException:
        if replaced and not bundle.exists():
            old.rename(bundle)
        raise
    finally:
        filled.unlink()
    _remove(old)
    listed = load_manifest(bundle)
    total = sum(entry.bytes for entry in listed.files.values())
    needed = sum(e.bytes for name, e in listed.files.items() if not listed.is_optional(name))
    _LOG.info(
        "assemble: version %s, %d files, %s bytes, %s bytes without the optional files",
        plan.version,
        len(listed.files),
        f"{total:,}",
        f"{needed:,}",
    )
    if listed.fetch_from_source:
        names = ", ".join(c.component for c in listed.fetch_from_source)
        _LOG.info("assemble: not shipped, to be built from the sources: %s", names)
    entry = BundleFile(sha256=sha256_file(manifest), bytes=manifest.stat().st_size)
    steps.save_state("assemble", digest, {MANIFEST_NAME: entry})
    return True


# --- building from the sources on a user's machine ------------------------------------


def _source_rows(bundle: Path, manifest: BundleManifest, recipe: Recipe) -> dict[str, list[Source]]:
    """The source rows of the components to build, as the manifest states them."""
    rows = {
        component.component: [
            Source(
                component=component.component,
                source=row.source,
                accession_or_url=row.url,
                assembly=row.assembly,
                file_format=row.file_format,
                bytes=row.bytes,
                license="",
                redistribution="unknown",
                citation="",
                sha256=row.sha256,
            )
            for row in component.sources
        ]
        for component in manifest.fetch_from_source
    }
    if "ccre" not in rows and _needs_bed(recipe):
        # The cCRE table is shipped, but the rDHS accessions are only in its source file.
        try:
            listed = load_sources(bundle / "SOURCES.tsv")
        except (OSError, ValueError) as error:
            raise BundleError(f"SOURCES.tsv: cannot read ({type(error).__name__})") from error
        rows["ccre"] = [row for row in listed if row.component == "ccre"]
    return rows


def missing_components(bundle: Path) -> tuple[list[str], list[str]]:
    """The components that a fetched bundle still lacks and this version can build, and
    those that it lacks and this version has no step for, whether optional or not."""
    unbuilt = unbuilt_components(bundle)
    recorded = load_local_files(bundle)
    other = [
        c.component
        for c in load_manifest(bundle).fetch_from_source
        if c.component not in _COMPONENTS
        and (c.component in unbuilt or not any(covers(c.paths, name) for name in recorded))
    ]
    return [component for component in unbuilt if component in _COMPONENTS], other


def download_bytes(bundle: Path, components: Sequence[str]) -> int:
    """The size of the source files that building these components downloads."""
    total = source_bytes(bundle, components)
    if "signals" in components and "ccre" not in components:
        recipe = load_recipe(bundle)
        if _needs_bed(recipe):
            rows = _source_rows(bundle, load_manifest(bundle), recipe)["ccre"]
            total += sum(row.bytes for row in rows)
    return total


def _to_build(
    bundle: Path, manifest: BundleManifest, components: Sequence[str] | None
) -> list[str]:
    """The wanted components that are missing or damaged, in the order of the steps."""
    declared = {component.component: component.paths for component in manifest.fetch_from_source}
    wanted = list(declared) if components is None else list(components)
    unknown = sorted(set(wanted) - set(declared))
    if unknown:
        raise ConfigError(
            f"not a component to build for this bundle: {', '.join(unknown)}; "
            f"these are: {', '.join(declared) or 'none'}"
        )
    without_step = sorted(set(wanted) - set(_COMPONENTS))
    if components is not None and without_step:
        raise ConfigError(f"this version cannot build: {', '.join(without_step)}")
    missing = set(unbuilt_components(bundle))
    local = load_local_files(bundle)
    fatal: list[str] = []
    for problem in verify_bundle(bundle, complete=False):
        name = problem.partition(": ")[0]
        owners = {c for c, paths in declared.items() if covers(paths, name)}
        if name in local and name not in manifest.files and owners:
            missing |= owners  # a damaged local file is made again
        else:
            fatal.append(problem)
    if fatal:
        raise BundleError(f"the bundle does not verify: {'; '.join(fatal)}")
    todo = [step for step in _COMPONENTS if step in wanted and step in missing]
    for step in todo:
        for needed in _INPUTS.get(step, {}).values():
            if needed in missing and needed not in todo:
                raise BuildError(f"{step}: the component {needed} has to be built first")
    return todo


def build_from_source(
    bundle_dir: Path,
    work_dir: Path,
    *,
    components: Sequence[str] | None = None,
    client: httpx.Client | None = None,
) -> list[str]:
    """Build the components that a fetched bundle does not ship; return their names.

    ``components`` restricts the build; by default every missing one is built. The
    source files are downloaded into ``work_dir``, the results are moved into
    ``bundle_dir`` and recorded in ``local_files.json``. A call after an interruption
    continues; one on a complete bundle does nothing. ``work_dir`` is not removed.
    Components that only a later version can build are left out, with a warning.
    """
    check_work_dir(work_dir, bundle_dir)
    manifest = load_manifest(bundle_dir)
    todo = _to_build(bundle_dir, manifest, components)
    _, without_step = missing_components(bundle_dir)

    def warn_left_out() -> None:
        if components is None and without_step:
            _LOG.warning("skipped, this version cannot build: %s", ", ".join(without_step))

    if not todo:
        warn_left_out()
    else:
        recipe = load_recipe(bundle_dir)
        rows = _source_rows(bundle_dir, manifest, recipe)
        _mark_work_dir(work_dir, bundle_dir)
        with _logging_to(work_dir), _client_or_new(client) as shared:
            warn_left_out()  # here, so that build.log has it too
            if recipe.epispectra_version != __version__:
                _LOG.warning(
                    "the bundle was built with EpiSpectra %s and this is %s; the files built "
                    "here may differ from the author's",
                    recipe.epispectra_version,
                    __version__,
                )
            here = library_versions()
            differing = [
                f"{name} {version} (here {here.get(name, 'unknown')})"
                for name, version in sorted(recipe.built_with.items())
                if here.get(name) != version
            ]
            if differing:
                _LOG.warning(
                    "the bundle was built with %s; the files built here may differ from the "
                    "author's",
                    ", ".join(differing),
                )
            steps = _Steps(work_dir, recipe, rows, shared, bundle=bundle_dir, local=todo)
            for step in todo:
                try:
                    steps.run(step)
                except BaseException as error:
                    _LOG.error("%s: failed: %s", step, _reason(error))
                    raise
            _publish(steps, bundle_dir, manifest, todo)
    # A component that was not asked for, or has no step here, may still be missing.
    unbuilt = set(unbuilt_components(bundle_dir))
    complete = not unbuilt or (components is None and unbuilt <= set(_COMPONENTS))
    problems = verify_bundle(bundle_dir, complete=complete)
    if problems:
        raise BundleError(f"the bundle does not verify: {'; '.join(problems)}")
    return todo


def _publish(steps: _Steps, bundle: Path, manifest: BundleManifest, built: Sequence[str]) -> None:
    """Move the files of the steps into the bundle and record them, the record last."""
    made: dict[str, BundleFile] = {}
    for step in built:
        state = steps.state(step)
        assert state is not None  # the step has just run
        made |= state.outputs
    paths = [p for c in manifest.fetch_from_source if c.component in built for p in c.paths]
    listed = [name for name in made if name in manifest.files or not covers(paths, name)]
    if listed:
        raise BundleError(f"{MANIFEST_NAME}: {listed[0]} is not declared as built locally")
    _refuse_links(bundle, made)

    recorded = load_local_files(bundle)
    earlier = {name for name in recorded if covers(paths, name)}
    halves = {f"{name}.part" for name in made}
    other = files_below(bundle, paths) - set(made) - earlier - halves
    if other:
        raise BundleError(
            f"files that this build did not make are in the way; move them away: "
            f"{', '.join(sorted(other)[:5])}"
        )
    kept = {name: entry for name, entry in recorded.items() if name not in earlier}
    if earlier:
        _write_local_files(bundle, kept)
    for name in sorted(made):
        if (steps.stage / name).is_file():  # otherwise an interrupted call has moved it
            _move(steps.stage / name, bundle / name)
    for name in (earlier - set(made)) | halves:
        (bundle / name).unlink(missing_ok=True)
    _write_local_files(bundle, kept | made)
    _LOG.info("moved %d files into the bundle", len(made))


def _refuse_links(bundle: Path, names: Iterable[str]) -> None:
    """Nothing is written through a link, or a Windows junction, out of the bundle."""
    root = os.path.realpath(bundle)
    for parent in {name.rpartition("/")[0] for name in names}:
        expected = os.path.normcase(os.path.normpath(os.path.join(root, parent)))
        if os.path.normcase(os.path.realpath(bundle / parent)) != expected:
            raise BundleError(f"{parent}: is a link; nothing was written")


def _move(source: Path, target: Path) -> None:
    """Move a file, also to another disk; ``target`` is the whole file or is not there."""
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        source.replace(target)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        part = target.with_name(f"{target.name}.part")
        part.unlink(missing_ok=True)
        shutil.copyfile(source, part)
        part.replace(target)
        source.unlink()


def _write_local_files(bundle: Path, files: Mapping[str, BundleFile]) -> None:
    data = {name: entry.model_dump() for name, entry in files.items()}
    path = bundle / LOCAL_FILES_NAME
    part = path.with_name(f"{path.name}.part")
    part.unlink(missing_ok=True)
    _write_atomic(path, json.dumps(data, indent=2, sort_keys=True) + "\n", part)


# --- the work directory of a build from the sources -----------------------------------


def _bundle_path(bundle: Path) -> str:
    return os.path.normcase(bundle.resolve())


def _is_marked(work: Path, bundle: Path) -> bool:
    """Whether ``work`` carries the marker of ``bundle``; False if there is nothing in it.

    Anything else is a ``ConfigError``: the directory is not ours to use or to remove.
    """
    # The unfinished marker is the first file of a build that was killed at its start.
    if not work.exists() or not {path.name for path in work.iterdir()} - {f"{_MARKER}.part"}:
        return False
    try:
        data: object = json.loads((work / _MARKER).read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ConfigError(
            f"{work.name}: not empty and not the work directory of an earlier "
            "--build-from-source; name another directory with --work"
        ) from error
    except (OSError, ValueError) as error:
        raise ConfigError(f"{work.name}: {_MARKER} cannot be read") from error
    named = cast(dict[str, Any], data).get("bundle") if isinstance(data, dict) else None
    if not isinstance(named, str):
        raise ConfigError(f"{work.name}: {_MARKER} names no bundle directory")
    if named != _bundle_path(bundle):
        raise ConfigError(
            f"{work.name}: is the work directory for another bundle directory, {named}; "
            "name another one with --work"
        )
    return True


def _mark_work_dir(work: Path, bundle: Path) -> None:
    """Make ``work`` the work directory of ``bundle``, unless it is that already."""
    if not _is_marked(work, bundle):
        text = json.dumps({"bundle": _bundle_path(bundle)}, indent=2) + "\n"
        _write_atomic(work / _MARKER, text, work / f"{_MARKER}.part")


def check_work_dir(work: Path, bundle: Path, *, to_remove: bool = False) -> None:
    """Refuse a work directory that cannot be used beside ``bundle``.

    It has to be absent, empty or marked by an earlier build for the same bundle. With
    ``to_remove`` also one that holds anything a build did not put there is refused.
    """
    inner, outer = work.resolve(), bundle.resolve()
    if inner.is_relative_to(outer) or outer.is_relative_to(inner):
        raise ConfigError("the work directory and the bundle must not lie inside each other")
    if work.is_symlink() or (work.exists() and not work.is_dir()):
        raise ConfigError(f"{work.name}: exists and is not a directory")
    if not _is_marked(work, bundle) or not to_remove:
        return
    known = {*_USER_WORK, _MARKER, f"{_MARKER}.part"}
    other = sorted({path.name for path in work.iterdir()} - known)
    if other:
        raise ConfigError(
            f"{work.name}: holds other files ({', '.join(other[:3])}) and would be removed "
            "after the build; move them away, or add --keep-work"
        )


def remove_work(work: Path, bundle: Path) -> None:
    """Remove the work directory of ``bundle``; one without its marker is left alone.

    The marker goes last, so that the next call can finish an interrupted removal.
    """
    check_work_dir(work, bundle, to_remove=True)
    if not _is_marked(work, bundle):
        return
    for name in _USER_WORK:
        _remove(work / name)
    (work / f"{_MARKER}.part").unlink(missing_ok=True)
    (work / _MARKER).unlink()
    work.rmdir()
