r"""
uv run python scripts/ldmatrix/dprocessing_locusmapparquet2perlocus_ldmtx.py \
  --locus-path epispectra_data/processed/loci/locus_mapping.parquet \
  --out-dir epispectra_data/processed/ld_matrices/sle_1000g_eas_mac5_main_non_mhc \
  --threads 60 \
  --plink-threads 1 \
  --max-memory-gb 240 \
  --mac-min 5 \
  --max-variants-per-locus 10000 \
  --force-candidate-ref

"""

from __future__ import annotations

import os

# Hard cap inner native thread pools before importing numpy/polars.
# This prevents ProcessPool workers from multiplying BLAS/OpenMP/Polars threads.
INNER_THREADS = "1"
for _var in [
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "RAYON_NUM_THREADS",
    "ARROW_NUM_THREADS",
]:
    os.environ[_var] = INNER_THREADS

import datetime as dt
import json
import shutil
import subprocess
import time
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl
import psutil
import typer
from tqdm import tqdm

LD_ANCESTRY = "eas"

LOCUS = Path("epispectra_data/processed/loci/locus_mapping.main_non_mhc.parquet")
LD_PFILE = Path(f"epispectra_data/raw/reference/ld_reference/1000g_phase3/1000g_{LD_ANCESTRY}.snps")
DEFAULT_OUT_DIR = Path(f"epispectra_data/processed/ld_matrices/sle_1000g_{LD_ANCESTRY}_mac5_main_non_mhc")
TMP_DIR = Path("tmp/epispectra_plink2_ld")

TMP_DIR.mkdir(parents=True, exist_ok=True)

app = typer.Typer(no_args_is_help=True)


@dataclass(frozen=True)
class LocusJob:
    locus_id: str
    variant_ids: list[str]
    plink2_ids: list[str]
    z: list[float]
    positions: list[int]
    p_values: list[float]


@dataclass(frozen=True)
class WorkerResult:
    locus_id: str
    status: str
    n_input: int
    n_ld: int
    n_kept: int
    cond: float | None
    message: str


def _run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def _count_psam_founders(pfile: Path) -> int:
    """Count founders in .psam.

    PLINK2 LD calculations use founders. If PAT/MAT columns are present,
    count samples with both parents missing/0. Otherwise, fall back to all samples.
    """
    psam = Path(str(pfile) + ".psam")

    with psam.open() as f:
        header = None
        rows = []
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("#"):
                header = line.lstrip("#").split()
                continue
            rows.append(line.split())

    if not rows:
        return 0

    if header and "PAT" in header and "MAT" in header:
        pat_i = header.index("PAT")
        mat_i = header.index("MAT")

        missing_parent = {"0", ".", "NA", "nan", ""}
        n_founders = 0
        for r in rows:
            if len(r) <= max(pat_i, mat_i):
                continue
            if r[pat_i] in missing_parent and r[mat_i] in missing_parent:
                n_founders += 1

        if n_founders > 0:
            return n_founders

    # Fallback when no parent columns exist.
    return len(rows)


def _read_ld_square_matrix(ld_path: Path) -> np.ndarray:
    # PLINK2 square output is whitespace-separated. np.loadtxt is faster and
    # more predictable than CSV parsing for dense numeric matrix text files.
    arr = np.loadtxt(ld_path, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr


def _find_ld_output(out_prefix: Path) -> Path | None:
    candidates = [
        Path(str(out_prefix) + ".unphased.vcor"),
        Path(str(out_prefix) + ".vcor"),
        Path(str(out_prefix) + ".unphased.vcor1"),
        Path(str(out_prefix) + ".vcor1"),
        Path(str(out_prefix) + ".unphased.vcor2"),
        Path(str(out_prefix) + ".vcor2"),
        Path(str(out_prefix) + ".ld"),
    ]
    return next((p for p in candidates if p.exists() and p.stat().st_size > 0), None)


def _write_extract_file(path: Path, ids: list[str]) -> None:
    path.write_text("\n".join(ids) + "\n")


def _read_pvar_ids(pfile: Path) -> set[str]:
    """Read the variant IDs actually present in a PLINK2 .pvar file.

    Used after _build_candidate_reference to find the true intersection of
    requested IDs and what exists in the 1000G panel.  PLINK2 silently skips
    IDs not in the source pfile, so the pvar is the ground truth.
    """
    pvar = Path(str(pfile) + ".pvar")
    ids: set[str] = set()
    for line in pvar.open():
        if line.startswith("#"):
            continue
        # pvar columns: CHROM  POS  ID  REF  ALT  ...
        parts = line.split("\t")
        if len(parts) >= 3:
            ids.add(parts[2].strip())
    return ids


def _position_uniform_thin(n: int, target: int) -> np.ndarray:
    if n <= target:
        return np.arange(n, dtype=np.int64)
    return np.unique(np.linspace(0, n - 1, target).round().astype(np.int64))


def _greedy_ld_collapse(R: np.ndarray, r2_threshold: float) -> np.ndarray:
    """Greedy r² > threshold collapse.

    Walks the upper triangle row-by-row and drops any later variant whose
    squared correlation with the current representative exceeds the threshold.
    Vectorized per row so cost is O(n²) ops but only n Python iterations.
    The default 0.99 removes near-perfect duplicates without affecting SuSiE's
    ability to redistribute PIP across distinct LD haplotypes.
    """
    n = R.shape[0]
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        tail = R[i, i + 1 :]
        # squared correlation, computed per row to avoid allocating the full R²
        mask = (tail * tail) > r2_threshold
        np.logical_and(keep[i + 1 :], ~mask, out=keep[i + 1 :])
    return np.flatnonzero(keep)


def _prepare_candidate_df(
    df: pl.DataFrame,
    effective_min_eaf: float,
) -> pl.DataFrame:
    """Prepare candidate variants for LD extraction.

    Rules:
      - Always require z, plink2_id, and p_value.
      - If GWAS-side EAF is mostly available, apply a GWAS-side MAF floor.
      - If GWAS-side EAF is absent or sparse, skip the GWAS EAF filter.
      - Always rely on PLINK2 --mac + --ac-founders later for LD-panel MAC stability.
    """
    required = {
        "variant_id",
        "plink2_id",
        "locus_id",
        "position",
        "z",
        "p_value",
    }
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {LOCUS}: {sorted(missing)}")

    out = (
        df.filter(pl.col("z").is_not_null() & pl.col("z").is_finite())
        .filter(pl.col("plink2_id").is_not_null())
        .filter(pl.col("p_value").is_not_null() & pl.col("p_value").is_finite())
    )

    if "eaf" in out.columns and out.height > 0:
        eaf_finite_n = out.filter(pl.col("eaf").is_not_null() & pl.col("eaf").is_finite()).height
        eaf_finite_frac = eaf_finite_n / out.height

        if eaf_finite_frac >= 0.95:
            before = out.height
            out = out.filter(
                pl.col("eaf").is_not_null()
                & pl.col("eaf").is_finite()
                & (pl.col("eaf") >= effective_min_eaf)
                & (pl.col("eaf") <= (1.0 - effective_min_eaf))
            )
            print(
                "GWAS-side EAF filter: applied "
                f"finite_frac={eaf_finite_frac:.3f}, "
                f"threshold=[{effective_min_eaf:.5f}, {1.0 - effective_min_eaf:.5f}], "
                f"rows {before} -> {out.height}"
            )
        else:
            print(
                "GWAS-side EAF filter: skipped "
                f"finite_frac={eaf_finite_frac:.3f}; "
                "LD-panel MAC filtering will use PLINK2 --mac with --ac-founders."
            )
    else:
        print("GWAS-side EAF filter: skipped because no eaf column is present.")

    return out.sort(["locus_id", "position"])


def _run_streaming(cmd: list[str], desc: str) -> None:
    """Run cmd and stream merged stdout+stderr to console with a tqdm elapsed bar."""
    t0 = time.time()
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    assert proc.stdout is not None
    with tqdm(desc=desc, unit="s", bar_format="{desc}: {n:.0f}s elapsed", leave=True) as pbar:
        last_tick = t0
        for line in proc.stdout:
            now = time.time()
            if now - last_tick >= 1.0:
                pbar.update(int(now - last_tick))
                last_tick = now
            tqdm.write(f"  plink2: {line.rstrip()}")
        proc.wait()
    if proc.returncode != 0:
        raise subprocess.CalledProcessError(proc.returncode, cmd)


def _build_candidate_reference(
    candidate_ids: list[str],
    source_pfile: Path,
    out_pfile: Path,
    threads: int,
    force: bool,
    mac_min: int,
) -> Path:
    if (
        not force
        and Path(str(out_pfile) + ".pgen").exists()
        and Path(str(out_pfile) + ".pvar").exists()
        and Path(str(out_pfile) + ".psam").exists()
    ):
        return out_pfile

    extract_path = TMP_DIR / "all_candidate_plink2_ids.txt"
    _write_extract_file(extract_path, candidate_ids)

    cmd = [
        "plink2",
        "--pfile",
        str(source_pfile),
        "--extract",
        str(extract_path),
        "--mac",
        str(mac_min),
        "--ac-founders",
        "--make-pgen",
        "--threads",
        str(threads),
        "--out",
        str(out_pfile),
    ]
    _run_streaming(cmd, desc="building candidate reference")
    return out_pfile


def _make_jobs(df: pl.DataFrame, safety_max_per_locus: int) -> list[LocusJob]:
    jobs: list[LocusJob] = []

    for sub in df.partition_by("locus_id", include_key=True):
        sub = sub.sort("position")
        # Deduplicate by plink2_id: the same variant can appear multiple times
        # in locus_mapping (e.g. from overlapping GWAS hits).  PLINK --extract
        # returns each unique variant once, so keeping duplicates inflates
        # n_input and triggers shape_mismatch.
        sub = sub.unique(subset=["plink2_id"], keep="first", maintain_order=True)
        if sub.height < 2:
            continue

        # Hard pre-PLINK safety cap (HLA/MHC etc. — 30k+ variants would crash
        # PLINK r² computation). Position-uniform thinning is unbiased; the
        # worker still applies r²-collapse on the resulting matrix to reach
        # max_variants_per_locus.
        if sub.height > safety_max_per_locus:
            idx = _position_uniform_thin(sub.height, safety_max_per_locus)
            sub = sub[idx]

        jobs.append(
            LocusJob(
                locus_id=str(sub["locus_id"][0]),
                variant_ids=sub["variant_id"].to_list(),
                plink2_ids=sub["plink2_id"].to_list(),
                z=[float(x) for x in sub["z"].to_list()],
                positions=[int(x) for x in sub["position"].to_list()],
                p_values=[float(x) for x in sub["p_value"].to_list()],
            )
        )

    return jobs


def process_single_locus_worker(
    job: LocusJob,
    n_ref: int,
    ld_pfile: str,
    out_dir: str,
    plink_threads: int,
    min_variants_after_extract: int,
    max_variants_per_locus: int,
    r2_collapse_threshold: float,
    keep_tmp: bool,
) -> WorkerResult:
    locus_id = job.locus_id
    out_npz = Path(out_dir) / f"{locus_id}.npz"

    if out_npz.exists():
        return WorkerResult(
            locus_id=locus_id,
            status="skip_exists",
            n_input=len(job.plink2_ids),
            n_ld=0,
            n_kept=0,
            cond=None,
            message=f"skip existing: {out_npz}",
        )

    locus_tmp = TMP_DIR / locus_id
    locus_tmp.mkdir(parents=True, exist_ok=True)

    extract_path = locus_tmp / "extract.txt"
    _write_extract_file(extract_path, job.plink2_ids)

    out_prefix = locus_tmp / "ld"
    cmd = [
        "plink2",
        "--pfile",
        ld_pfile,
        "--extract",
        str(extract_path),
        "--r-unphased",
        "square",
        "--threads",
        str(plink_threads),
        "--out",
        str(out_prefix),
    ]

    try:
        result = _run(cmd)
    except subprocess.CalledProcessError as e:
        return WorkerResult(
            locus_id=locus_id,
            status="plink_failed",
            n_input=len(job.plink2_ids),
            n_ld=0,
            n_kept=0,
            cond=None,
            message=e.stderr[-1000:],
        )

    ld_path = _find_ld_output(out_prefix)
    if ld_path is None:
        log_path = Path(str(out_prefix) + ".log")
        log_tail = log_path.read_text()[-1000:] if log_path.exists() else result.stderr[-1000:]
        return WorkerResult(
            locus_id=locus_id,
            status="ld_missing",
            n_input=len(job.plink2_ids),
            n_ld=0,
            n_kept=0,
            cond=None,
            message=log_tail,
        )

    try:
        R = _read_ld_square_matrix(ld_path)
    except Exception as exc:
        return WorkerResult(
            locus_id=locus_id,
            status="read_failed",
            n_input=len(job.plink2_ids),
            n_ld=0,
            n_kept=0,
            cond=None,
            message=str(exc),
        )

    if R.ndim != 2 or R.shape[0] != R.shape[1]:
        return WorkerResult(
            locus_id=locus_id,
            status="bad_matrix_shape",
            n_input=len(job.plink2_ids),
            n_ld=int(R.shape[0]) if R.ndim >= 1 else 0,
            n_kept=0,
            cond=None,
            message=f"R shape={R.shape}",
        )

    if R.shape[0] < min_variants_after_extract:
        return WorkerResult(
            locus_id=locus_id,
            status="too_few_variants",
            n_input=len(job.plink2_ids),
            n_ld=int(R.shape[0]),
            n_kept=0,
            cond=None,
            message=f"Only {R.shape[0]} variants remain after extract.",
        )

    if R.shape[0] != len(job.plink2_ids):
        return WorkerResult(
            locus_id=locus_id,
            status="shape_mismatch",
            n_input=len(job.plink2_ids),
            n_ld=int(R.shape[0]),
            n_kept=0,
            cond=None,
            message=f"R shape={R.shape}; expected={len(job.plink2_ids)}",
        )

    n_ld = int(R.shape[0])

    # Use float64 only for eigvalsh stability; store R as float32 to save memory.
    R = np.asarray(R, dtype=np.float32)
    R = (R + R.T) / 2.0
    np.fill_diagonal(R, 1.0)

    variant_ids = list(job.variant_ids)
    plink2_ids = list(job.plink2_ids)
    positions = list(job.positions)
    p_values = list(job.p_values)
    z = np.asarray(job.z, dtype=np.float32)

    # Standard fine-mapping post-PLINK trimming: collapse near-duplicate
    # variants (r² > threshold) only when the matrix exceeds the cap.
    # SuSiE-RSS treats r² > 0.99 cliques as the same effect anyway, so
    # representative-keeping does not change credible-set composition.
    if R.shape[0] > max_variants_per_locus:
        keep_idx = _greedy_ld_collapse(R, r2_collapse_threshold)
        if len(keep_idx) > max_variants_per_locus:
            thin_idx = _position_uniform_thin(len(keep_idx), max_variants_per_locus)
            keep_idx = keep_idx[thin_idx]
        R = R[np.ix_(keep_idx, keep_idx)]
        z = z[keep_idx]
        variant_ids = [variant_ids[i] for i in keep_idx]
        plink2_ids = [plink2_ids[i] for i in keep_idx]
        positions = [positions[i] for i in keep_idx]
        p_values = [p_values[i] for i in keep_idx]

    # Drop monomorphic variants (zero variance in reference panel) whose off-diagonal
    # correlations are all NaN (PLINK2 outputs r = cov/0 = NaN for sd=0).
    #
    # Bug avoided: np.isfinite(R).all(axis=1) incorrectly drops valid variants whose
    # row contains a NaN only because a monomorphic variant's *column* is NaN.
    # One monomorphic variant would cause the entire locus to be discarded.
    #
    # Fix: mask the diagonal and check .any(axis=1).  A monomorphic variant has ZERO
    # finite off-diagonal values; a valid variant has at least one.
    R_tmp = R.copy()
    np.fill_diagonal(R_tmp, np.nan)  # expose off-diagonal NaN without diagonal bias
    nan_source = ~np.isfinite(R_tmp).any(axis=1)  # True ↔ all off-diag NaN → monomorphic
    del R_tmp

    nan_z = ~np.isfinite(z)
    bad = nan_source | nan_z
    n_dropped_nan = int(bad.sum())

    if bad.any():
        keep_idx_nan = np.flatnonzero(~bad)
        R = R[np.ix_(keep_idx_nan, keep_idx_nan)]
        z = z[keep_idx_nan]
        variant_ids = [variant_ids[i] for i in keep_idx_nan]
        plink2_ids = [plink2_ids[i] for i in keep_idx_nan]
        positions = [positions[i] for i in keep_idx_nan]
        p_values = [p_values[i] for i in keep_idx_nan]
        np.fill_diagonal(R, 1.0)  # re-enforce after slicing
        if R.shape[0] < min_variants_after_extract:
            return WorkerResult(
                locus_id=locus_id,
                status="too_few_after_nan_drop",
                n_input=len(job.plink2_ids),
                n_ld=n_ld,
                n_kept=int(R.shape[0]),
                cond=None,
                message=f"Only {R.shape[0]} finite variants remain after dropping {n_dropped_nan} NaN rows.",
            )
    
    # After dropping obvious NaN-source variants, verify that the retained
    # submatrix is fully finite. If residual NaNs remain, drop any variant
    # participating in residual non-finite entries.
    if not np.isfinite(R).all():
        residual_bad = ~np.isfinite(R).all(axis=0) | ~np.isfinite(R).all(axis=1)

        keep_idx_resid = np.flatnonzero(~residual_bad)
        R = R[np.ix_(keep_idx_resid, keep_idx_resid)]
        z = z[keep_idx_resid]
        variant_ids = [variant_ids[i] for i in keep_idx_resid]
        plink2_ids = [plink2_ids[i] for i in keep_idx_resid]
        positions = [positions[i] for i in keep_idx_resid]
        p_values = [p_values[i] for i in keep_idx_resid]

        if R.shape[0] < min_variants_after_extract:
            return WorkerResult(
                locus_id=locus_id,
                status="too_few_after_residual_nan_drop",
                n_input=len(job.plink2_ids),
                n_ld=n_ld,
                n_kept=int(R.shape[0]),
                message="Too few variants remain after residual NaN cleanup.",
            )

        np.fill_diagonal(R, 1.0)

    if not np.isfinite(R).all() or not np.isfinite(z).all():
        return WorkerResult(
            locus_id=locus_id,
            status="non_finite_after_cleanup",
            n_input=len(job.plink2_ids),
            n_ld=n_ld,
            n_kept=int(R.shape[0]),
            cond=None,
            message="Non-finite R or z remains after NaN cleanup.",
        )

    n_kept = int(R.shape[0])

    eig = np.linalg.eigvalsh(R.astype(np.float64, copy=False))
    eig_min = float(eig.min())
    eig_max = float(eig.max())
    cond = float(eig_max / max(eig_min, 1e-12))

    np.savez_compressed(
        out_npz,
        variant_ids=np.asarray(variant_ids, dtype=str),
        plink2_ids=np.asarray(plink2_ids, dtype=str),
        positions=np.asarray(positions, dtype=np.int64),
        p_values=np.asarray(p_values, dtype=np.float64),
        R=R,
        z=z,
        n_ref=np.asarray(n_ref, dtype=np.int64),
        eig_min=np.asarray(eig_min, dtype=np.float64),
        eig_max=np.asarray(eig_max, dtype=np.float64),
        cond=np.asarray(cond, dtype=np.float64),
    )

    if not keep_tmp:
        shutil.rmtree(locus_tmp, ignore_errors=True)

    return WorkerResult(
        locus_id=locus_id,
        status="wrote",
        n_input=len(job.plink2_ids),
        n_ld=n_ld,
        n_kept=n_kept,
        cond=cond,
        message=str(out_npz),
    )


@app.command()
def main(
    locus_path: Path = typer.Option(
        LOCUS,
        "--locus-path",
        help="Input locus_mapping parquet. Can be full, main_non_mhc, or special_mhc.",
    ),
    include_mhc: bool = typer.Option(
        False,
        "--include-mhc",
        help="Include is_mhc=True loci. Default False excludes MHC/HLA from main LD/SuSiE/GPW run.",
    ),
    only_mhc: bool = typer.Option(
        False,
        "--only-mhc",
        help="Use only is_mhc=True loci for HLA/MHC special-case run.",
    ),
    out_dir: Path = typer.Option(
        DEFAULT_OUT_DIR,
        "--out-dir",
        help="Output directory. Use a panel/filter-tagged name (e.g. ld_matrices_eas_mac5_cap10k) when running with non-default parameters.",
    ),
    threads: int = typer.Option(3, "--threads", help="Number of parallel loci."),
    plink_threads: int = typer.Option(
        1, "--plink-threads", help="Threads per PLINK2 process. Keep 1 to avoid oversubscription."
    ),
    max_memory_gb: float = typer.Option(
        12.0, "--max-memory-gb", help="Soft memory cap for parallel workers."
    ),
    mac_min: int = typer.Option(
        5,
        "--mac-min",
        help="Minimum minor allele count in the LD reference panel. Effective MAF cutoff is derived as mac_min/(2*n_ref). Researcher standard for LD stability is MAC>=5 (loose) or MAC>=10 (conservative); both translate to panel-appropriate MAF floors.",
    ),
    min_eaf: float = typer.Option(
        0.0,
        "--min-eaf",
        help="Explicit MAF floor override. Effective filter is max(min_eaf, mac_min/(2*n_ref)). Leave at 0.0 to use the MAC-derived value.",
    ),
    max_variants_per_locus: int = typer.Option(
        10000,
        "--max-variants-per-locus",
        help="Soft cap on per-locus LD matrix size. Matches SuSiEx routine processing (~6.5k) and Open Targets upper range (15k). When exceeded, r^2-collapse + position-thin reduce to this size.",
    ),
    r2_collapse_threshold: float = typer.Option(
        0.99,
        "--r2-collapse",
        help="Greedy r^2 LD-collapse threshold applied only when a locus exceeds max_variants_per_locus. 0.99 removes near-duplicate variants without harming SuSiE credible-set composition.",
    ),
    safety_max_factor: float = typer.Option(
        2.0,
        "--safety-max-factor",
        help="Pre-PLINK position-uniform hard cap = max_variants_per_locus * factor. Prevents PLINK r^2 crash on extreme dense loci (HLA/MHC).",
    ),
    min_variants_after_extract: int = typer.Option(
        2, "--min-variants-after-extract", help="Minimum variants required to save LD matrix."
    ),
    force_candidate_ref: bool = typer.Option(
        False, "--force-candidate-ref", help="Rebuild candidate-only PLINK2 reference."
    ),
    keep_tmp: bool = typer.Option(
        False, "--keep-tmp", help="Keep per-locus PLINK logs and matrix text files."
    ),
) -> None:
    started = time.time()

    out_dir.mkdir(parents=True, exist_ok=True)

    raw_df = pl.read_parquet(locus_path)

    if include_mhc and only_mhc:
        raise ValueError("Use only one of --include-mhc or --only-mhc, not both.")

    if "is_mhc" in raw_df.columns:
        if only_mhc:
            raw_df = raw_df.filter(pl.col("is_mhc") == True)
            run_group = "special_mhc_only"
        elif not include_mhc:
            raw_df = raw_df.filter(pl.col("is_mhc") == False)
            run_group = "main_non_mhc"
        else:
            run_group = "all_loci_including_mhc"
    else:
        run_group = "no_is_mhc_column"

    if raw_df.height == 0:
        raise SystemExit(
            f"No loci remain after MHC filtering. "
            f"locus_path={locus_path}, include_mhc={include_mhc}, only_mhc={only_mhc}"
        )

    print(f"locus_path: {locus_path}")
    print(f"run_group: {run_group}")

    n_ref = _count_psam_founders(LD_PFILE)
    mac_derived_min_eaf = mac_min / (2 * n_ref)
    effective_min_eaf = max(min_eaf, mac_derived_min_eaf)
    safety_max_per_locus = int(max_variants_per_locus * safety_max_factor)

    print(f"n_ref: {n_ref}")
    print(f"mac_min: {mac_min}  (applied to LD reference panel by PLINK2 --mac)")
    print("GWAS-side eaf is not required; missing eaf is allowed.")
    print(
        f"max_variants_per_locus: {max_variants_per_locus}  (pre-PLINK safety cap: {safety_max_per_locus})"
    )
    print(f"r2_collapse_threshold: {r2_collapse_threshold}")
    print(f"raw input variants: {raw_df.height}")
    print(f"raw n_loci: {raw_df['locus_id'].n_unique()}")

    candidate_df = _prepare_candidate_df(raw_df, effective_min_eaf=effective_min_eaf)

    print(f"candidate variants: {candidate_df.height}")
    print(f"candidate n_loci: {candidate_df['locus_id'].n_unique()}")
    print(
        "candidate variants/locus:",
        candidate_df.group_by("locus_id")
        .len()
        .select(
            [
                pl.col("len").min().alias("min"),
                pl.col("len").median().alias("median"),
                pl.col("len").max().alias("max"),
            ]
        )
        .to_dicts()[0],
    )

    all_candidate_ids = candidate_df.select("plink2_id").unique().get_column("plink2_id").to_list()

    candidate_pfile = TMP_DIR / f"1000g_{LD_ANCESTRY}.snps.candidate_ref"
    print(f"building/reusing candidate-only PLINK2 reference: {candidate_pfile}")

    _build_candidate_reference(
        candidate_ids=all_candidate_ids,
        source_pfile=LD_PFILE,
        out_pfile=candidate_pfile,
        threads=max(1, plink_threads),
        force=force_candidate_ref,
        mac_min=mac_min,
    )

    # Ground-truth intersection: PLINK2 silently skips IDs not in the source
    # pfile, so the candidate_ref .pvar is the authoritative set of IDs that
    # will actually produce rows in the LD matrix.  Filtering candidate_df
    # here prevents shape_mismatch errors in every locus worker.
    ref_ids = _read_pvar_ids(candidate_pfile)
    n_before_ref_filter = candidate_df.height
    candidate_df = candidate_df.filter(pl.col("plink2_id").is_in(ref_ids))
    n_dropped = n_before_ref_filter - candidate_df.height
    if n_dropped:
        print(
            f"dropped {n_dropped} variants absent from candidate reference panel "
            f"({n_before_ref_filter} → {candidate_df.height})"
        )

    jobs = _make_jobs(candidate_df, safety_max_per_locus=safety_max_per_locus)
    print(f"jobs: {len(jobs)}")
    print(f"parallel loci={threads}, plink_threads={plink_threads}, max_memory_gb={max_memory_gb}")

    manifest_path = out_dir / "ld_matrix_build_manifest.jsonl"
    build_config = {
        "record_type": "build_config",
        "timestamp": dt.datetime.now(dt.UTC).isoformat(),
        "git_sha": _git_sha(),
        "locus_path": str(locus_path),
        "run_group": run_group,
        "include_mhc": include_mhc,
        "only_mhc": only_mhc,
        "ld_panel_pfile": str(LD_PFILE),
        "candidate_ref_pfile": str(candidate_pfile),
        "n_ref": n_ref,
        "mac_min": mac_min,
        "user_min_eaf": min_eaf,
        "effective_min_eaf": effective_min_eaf,
        "p_value_threshold": None,
        "max_variants_per_locus": max_variants_per_locus,
        "safety_max_per_locus": safety_max_per_locus,
        "r2_collapse_threshold": r2_collapse_threshold,
        "cap_strategy": "ld_collapse_then_position_thin",
        "n_jobs": len(jobs),
    }

    status_counts: dict[str, int] = {}

    with ProcessPoolExecutor(max_workers=threads) as executor, manifest_path.open("a") as mf:
        mf.write(json.dumps(build_config, ensure_ascii=False) + "\n")
        mf.flush()

        futures: dict[Future[WorkerResult], LocusJob] = {}
        job_iter = iter(jobs)
        exhausted = False

        with tqdm(total=len(jobs), desc="LD matrices", unit="locus") as pbar:
            while futures or not exhausted:
                used_gb = psutil.virtual_memory().used / (1024**3)

                while len(futures) < threads and not exhausted and used_gb < max_memory_gb:
                    try:
                        job = next(job_iter)
                    except StopIteration:
                        exhausted = True
                        break

                    future = executor.submit(
                        process_single_locus_worker,
                        job,
                        n_ref,
                        str(candidate_pfile),
                        str(out_dir),
                        plink_threads,
                        min_variants_after_extract,
                        max_variants_per_locus,
                        r2_collapse_threshold,
                        keep_tmp,
                    )
                    futures[future] = job
                    used_gb = psutil.virtual_memory().used / (1024**3)

                done = [future for future in futures if future.done()]
                if not done:
                    time.sleep(0.2)
                    continue

                for future in done:
                    futures.pop(future)
                    try:
                        result = future.result()
                    except Exception as exc:
                        result = WorkerResult(
                            locus_id="unknown",
                            status="worker_exception",
                            n_input=0,
                            n_ld=0,
                            n_kept=0,
                            cond=None,
                            message=repr(exc),
                        )

                    status_counts[result.status] = status_counts.get(result.status, 0) + 1
                    mf.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                    mf.flush()

                    if result.status in {"wrote", "skip_exists"}:
                        tqdm.write(
                            f"{result.status}: {result.locus_id} "
                            f"n_ld={result.n_ld} n_kept={result.n_kept} cond={result.cond}"
                        )
                    else:
                        tqdm.write(
                            f"{result.status}: {result.locus_id} "
                            f"n_input={result.n_input} n_ld={result.n_ld} :: {result.message[:200]}"
                        )

                    pbar.update(1)
                    pbar.set_postfix(status_counts)

    elapsed_min = (time.time() - started) / 60
    print("done")
    print(f"status_counts: {status_counts}")
    print(f"elapsed_min: {elapsed_min:.2f}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    app()
