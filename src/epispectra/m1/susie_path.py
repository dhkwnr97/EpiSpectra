"""The optional ``finemap.method: susie_rss`` path: several signals per locus.

The user supplies one LD matrix per locus, ``<ld_dir>/<locus_id>.npz``. SuSiE-RSS of the R
package susieR gives, for each of up to ``N_EFFECTS`` single effects, the log Bayes factor of
every variant. The posterior of an effect is then formed here on the log scale, as the
single-signal path forms that of a locus: ``log_alpha = log_bf + prior_score - log_z``.

Arrays of a fitted locus are in the order of its LD file. ``AlignedLocus.rows`` gives the
row of each variant in the locus window.
"""

import zipfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import polars as pl
from numpy.typing import NDArray
from scipy.special import logsumexp

from epispectra.core.posterior import credible_set
from epispectra.provenance import sha256_file
from epispectra.susie import bridge

N_EFFECTS = 10
# An effect with a smaller prior variance is one that susieR found no signal for.
MIN_PRIOR_VAR = 1e-9
MIN_ABS_CORR = 0.5
MAX_DROP_FRAC = 0.1
# The largest difference between susieR's alpha and the one computed here from its Bayes
# factors, by the formula of the version of susieR.
ALPHA_TOLERANCE = 1e-6
# Releases up to this one use the prior weights as they are. Later ones add
# sqrt(double epsilon) to each before the log: read in ``single_effect_regression.R`` of
# v0.12.35, and in ``lbf_stabilization`` of v0.14.2, 0.16.1 and 2.0.0. The releases between
# 0.12.35 and 0.14.2 were not read.
_LAST_EXACT_VERSION = (0, 12, 35)
_ADDED_TO_PRIOR = float(np.sqrt(np.finfo(np.float64).eps))
_LD_TOLERANCE = 1e-4
_BLOCK = 1024  # rows of an LD matrix that are checked at a time

_Floats = NDArray[np.float64]


class LdCoverageError(ValueError):
    """The LD file of a locus is missing or does not cover enough of it."""


def ld_path(ld_dir: Path, locus_id: str) -> Path:
    """Where the LD matrix of a locus is looked for."""
    return ld_dir / f"{locus_id}.npz"


def load_ld(ld_dir: Path, locus_id: str) -> tuple[list[str], NDArray[np.float32]]:
    """``variant_id`` and ``r`` of ``<ld_dir>/<locus_id>.npz``.

    ``variant_id`` is a string array and ``r`` a float32 matrix of the signed correlations
    of the ALT allele counts, in the same order. ``LdCoverageError`` if there is no file;
    ``ValueError`` naming the file if it is not of this form. Pickled data is not read.

    Messages name the file without its directory: they go into the records of the run, which
    hold no absolute path.
    """
    path = ld_path(ld_dir, locus_id)
    if not path.is_file():
        raise LdCoverageError(f"there is no LD file {path.name}")
    try:
        data = np.load(path, allow_pickle=False)
        if not isinstance(data, np.lib.npyio.NpzFile):  # an .npy array under this name
            raise ValueError("it is not an npz archive")
        with data:
            arrays = {name: data[name] for name in ("variant_id", "r") if name in data.files}
    # ValueError: pickled data, which numpy refuses, and what is no npz file at all.
    except (OSError, EOFError, ValueError, zipfile.BadZipFile) as error:
        # The text of an OSError holds the whole path, and so would the traceback of it.
        reason = type(error).__name__ if isinstance(error, OSError) else error
        raise ValueError(f"LD file {path.name}: {_unread(reason)}") from None
    problem = next(_ld_problems(arrays), None)
    if problem is not None:
        raise ValueError(f"LD file {path.name}: {problem}")
    names: list[str] = arrays["variant_id"].tolist()
    return names, arrays["r"]


def _unread(reason: object) -> str:
    text = str(reason)
    return text if text == "it is not an npz archive" else f"it cannot be read: {text}"


def _ld_problems(arrays: Mapping[str, NDArray[Any]]) -> Iterator[str]:
    """Why the arrays of an LD file are not of its form. Only the first reason is to be taken:
    a later check may need what an earlier one found wanting."""
    missing = sorted({"variant_id", "r"} - set(arrays))
    if missing:
        yield f"it lacks {' and '.join(missing)}"
    ids, r = arrays["variant_id"], arrays["r"]
    if ids.ndim != 1 or ids.dtype.kind != "U":
        yield "variant_id is not a one-dimensional string array"
    if r.dtype != np.float32:
        yield f"r is {r.dtype}, not float32"
    if r.ndim != 2 or r.shape[0] != r.shape[1]:
        yield f"r is not a square matrix: its shape is {r.shape}"
    if r.shape[0] != ids.size:
        yield f"r has {r.shape[0]} rows and variant_id {ids.size} values"
    if np.unique(ids).size != ids.size:
        yield "variant_id has repeated values"
    # In blocks, so that the checks need no second matrix.
    for start in range(0, ids.size, _BLOCK):
        rows = r[start : start + _BLOCK]
        if not np.isfinite(rows).all():
            yield "r holds NaN or an infinity"
        if np.abs(rows).max() > 1.0 + _LD_TOLERANCE:
            yield "r holds a value above 1 in absolute value"
        if np.abs(rows - r[:, start : start + _BLOCK].T).max() > _LD_TOLERANCE:
            yield "r is not symmetric"
    if ids.size and np.abs(np.diagonal(r) - 1.0).max() > _LD_TOLERANCE:
        yield "the diagonal of r is not 1"


def align_to_ld(
    variants: pl.DataFrame,
    ld_ids: Sequence[str],
    r: NDArray[np.float32],
    lead_variant: str,
    max_drop_frac: float = MAX_DROP_FRAC,
) -> tuple[pl.DataFrame, NDArray[np.float32], dict[str, int]]:
    """The variants of a window that the LD matrix covers, in LD order, with ``z_alt``.

    ``variants`` needs ``variant_id``, ``z`` (of the effect allele) and ``ea_is_alt``.
    ``z_alt`` is ``z`` of the ALT allele. A variant that the LD file lacks (``no_ld``) or
    whose ``ea_is_alt`` is null (``no_direction``) is dropped and counted; LD variants that
    are not in the window are ignored. Returns the table, the submatrix of ``r`` that
    belongs to it and the two counts. ``LdCoverageError`` if the lead variant is dropped or
    more than ``max_drop_frac`` of the window variants are.
    """
    place = {variant_id: i for i, variant_id in enumerate(ld_ids)}
    at = [place.get(variant_id) for variant_id in variants["variant_id"].to_list()]
    covered = variants.with_columns(ld_row=pl.Series(at, dtype=pl.Int64)).filter(
        pl.col("ld_row").is_not_null()
    )
    kept = covered.filter(pl.col("ea_is_alt").is_not_null()).sort("ld_row")
    counts = {"no_ld": variants.height - covered.height, "no_direction": covered.height - kept.height}
    if lead_variant not in kept["variant_id"]:
        raise LdCoverageError(
            f"the lead variant {lead_variant} is not in the LD file or its effect allele is unknown"
        )
    dropped = variants.height - kept.height
    if dropped > max_drop_frac * variants.height:
        raise LdCoverageError(
            f"{dropped} of {variants.height} window variants are not in the LD file or have no "
            f"effect direction, more than {max_drop_frac:.0%}"
        )
    index = kept["ld_row"].to_numpy()
    out = kept.with_columns(
        z_alt=pl.when(pl.col("ea_is_alt")).then(pl.col("z")).otherwise(-pl.col("z"))
    ).drop("ld_row")
    whole = index.size == r.shape[0] and np.array_equal(index, np.arange(index.size))
    return out, r if whole else r[np.ix_(index, index)], counts


def effect_ledger(lbf: _Floats, s: _Floats) -> tuple[_Floats, _Floats]:
    """``(log_alpha (L, m), log_z (L,))`` from the Bayes factors of the effects and the scores."""
    unnormalized = lbf + s
    log_z = np.asarray(logsumexp(unnormalized, axis=1), dtype=np.float64)
    return unnormalized - log_z[:, None], log_z


def pip_from_alpha(alpha: _Floats, keep: NDArray[np.bool_]) -> _Floats:
    """``1 - prod(1 - alpha[e])`` over the effects in ``keep``; 0 with none."""
    with np.errstate(divide="ignore"):  # an alpha of 1 gives a PIP of 1
        none_of_them = np.log1p(-np.clip(alpha[keep], 0.0, 1.0)).sum(axis=0)
    return -np.expm1(none_of_them) + 0.0


def effect_credible_sets(
    alpha: _Floats,
    r: NDArray[Any],
    level: float = 0.95,
    min_abs_corr: float = MIN_ABS_CORR,
) -> list[dict[str, Any]]:
    """The credible set of each row of ``alpha``.

    ``effect`` is the row, ``members`` are the indices of the set in rising order, ``purity``
    is the smallest absolute correlation between two of them (1 for a single member) and
    ``kept`` is whether the purity reaches ``min_abs_corr``.
    """
    sets: list[dict[str, Any]] = []
    for effect, row in enumerate(alpha):
        members = np.flatnonzero(credible_set(row, level))
        purity = min(1.0, float(np.abs(r[np.ix_(members, members)]).min()))
        sets.append(
            {
                "effect": effect,
                "members": members.tolist(),
                "purity": purity,
                "kept": purity >= min_abs_corr,
            }
        )
    return sets


def locus_sample_size(n: pl.Series, n_total: float | None) -> int | None:
    """The median of the sample sizes of a locus, else ``input.n_total``; None with neither."""
    median = cast("float | None", n.drop_nulls().median())
    size = median if median is not None else n_total
    return None if size is None else round(size)


def ld_inputs(ld_dir: Path, locus_ids: Sequence[str]) -> dict[str, Path]:
    """The LD files that there are, by the name under which a stage record holds their hash.

    They are hashed whole, as the other large input files of a run are, so that ``--resume``
    sees a file that was added, changed or removed.
    """
    paths = {locus_id: ld_path(ld_dir, locus_id) for locus_id in locus_ids}
    return {f"ld/{locus_id}": path for locus_id, path in paths.items() if path.is_file()}


def hash_inputs(files: Mapping[str, Path]) -> dict[str, str]:
    """``sha256_file`` of each input of a stage. An LD file that cannot be read is named
    without its directory, as by ``load_ld``."""
    hashes: dict[str, str] = {}
    for name, path in files.items():
        try:
            hashes[name] = sha256_file(path)
        except OSError as error:
            if not name.startswith("ld/"):
                raise
            reason = type(error).__name__
            raise ValueError(f"LD file {path.name}: it cannot be read: {reason}") from None
    return hashes


@dataclass(frozen=True)
class AlignedLocus:
    """One locus as susieR sees it, in the order of its LD file."""

    rows: NDArray[np.int64]  # the row of each variant in the locus window
    z: _Floats  # of the ALT allele
    r: NDArray[np.float32]
    n: int
    n_no_ld: int
    n_no_direction: int


def load_aligned(
    ld_dir: Path, locus_id: str, window: pl.DataFrame, lead_variant: str, n_total: float | None
) -> AlignedLocus:
    """Read the LD file of a locus and align it with its window variants.

    ``window`` holds ``variant_id``, ``z``, ``ea_is_alt``, ``n`` and ``flags`` of M0, in
    window order. The sign of ``z`` is unknown for ``direction_unknown`` too.
    """
    size = locus_sample_size(window["n"], n_total)
    if size is None:
        raise ValueError(f"locus {locus_id} has no sample size")
    ids, r = load_ld(ld_dir, locus_id)
    unknown = pl.col("flags").cast(pl.List(pl.String)).list.contains("direction_unknown")
    table = window.with_row_index("window_row").with_columns(
        ea_is_alt=pl.when(unknown).then(None).otherwise("ea_is_alt")
    )
    aligned, sub, counts = align_to_ld(table, ids, r, lead_variant)
    return AlignedLocus(
        rows=aligned["window_row"].cast(pl.Int64).to_numpy(),
        z=aligned["z_alt"].cast(pl.Float64).to_numpy(),
        r=sub,
        n=size,
        n_no_ld=counts["no_ld"],
        n_no_direction=counts["no_direction"],
    )


@dataclass(frozen=True)
class LocusFit:
    """A SuSiE fit of one locus with the posterior of its effects, ``(L, m)`` or ``(L,)``."""

    lbf: _Floats
    log_alpha: _Floats  # by ``effect_ledger``, without the constant that susieR may add
    log_z: _Floats
    keep: NDArray[np.bool_]
    converged: bool
    ld_z_lambda: float | None
    alpha_max_abs_diff: float  # against susieR's alpha, over the kept effects; 0 with none


def _adds_constant(version: str | None) -> bool:
    """Whether this version of susieR adds ``sqrt(eps)`` to the prior weights.

    None, a fit that names no version, means the exact formula.
    """
    if version is None:
        return False
    parts = tuple(int(part) for part in version.replace("-", ".").split(".")[:3])
    return parts > _LAST_EXACT_VERSION


def fit_locus(
    locus: AlignedLocus, score: _Floats, locus_id: str, *, mismatch: bool = False
) -> LocusFit:
    """SuSiE on an aligned locus with prior weights proportional to ``exp(score)``.

    ``ld_z_lambda`` is computed with ``mismatch`` only.

    ``RuntimeError`` if the posterior computed here from susieR's Bayes factors is not the
    one that susieR reports, by more than ``ALPHA_TOLERANCE``.
    """
    weights = np.exp(score - np.asarray(logsumexp(score), dtype=np.float64))
    fit = bridge.susie_rss(
        locus.z, locus.r, locus.n, weights, N_EFFECTS, mismatch=mismatch
    )
    log_alpha, log_z = effect_ledger(fit.lbf, score)
    as_susier = log_alpha
    if _adds_constant(fit.version):
        as_susier, _ = effect_ledger(fit.lbf, np.log(weights + _ADDED_TO_PRIOR))
    error = float(np.abs(np.exp(as_susier) - fit.alpha).max())
    if not error <= ALPHA_TOLERANCE:  # also a NaN
        raise RuntimeError(
            f"locus {locus_id}: the alpha of susieR {fit.version or '(no version)'} differs by "
            f"{error:.3e} from the one computed from its Bayes factors and the prior weights, "
            f"allowed {ALPHA_TOLERANCE:.0e}. finemap.method: abf does not use susieR and "
            "avoids this path"
        )
    keep = fit.prior_var > MIN_PRIOR_VAR
    difference = np.abs(np.exp(log_alpha[keep]) - fit.alpha[keep])
    return LocusFit(
        lbf=fit.lbf,
        log_alpha=log_alpha,
        log_z=log_z,
        keep=keep,
        converged=fit.converged,
        ld_z_lambda=fit.ld_z_lambda,
        alpha_max_abs_diff=float(difference.max(initial=0.0)),
    )
