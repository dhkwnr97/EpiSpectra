r"""Pre-compute AlphaGenome inferences for the M1 variant universe.

Reads the variant universe parquet, loops over (variant, tissue, modality),
calls the AlphaGenome API once per (variant, tissue) (4 modalities per call),
and caches each modality's logFC array to a Zarr store. Resumable: existing
cached entries are skipped (`skip_existing=True` in `precompute_batch`).

Requires `$ALPHAGENOME_API_KEY` to be set. Run via:

uv run python scripts/alphagenome/precompute_alphagenome.py \
  --variants-universe epispectra_data/interim/parquet/variants/universe.parquet \
  --biosample GM12878 \
  --modalities rna_seq,atac,chip_histone,contact_maps \
  --out-zarr epispectra_data/interim/zarr/alphagenome_cache/alphagenome-0.6.1_refalt \
  --n-workers 7 \
  --model-version alphagenome-0.6.1

"""

from __future__ import annotations

import inspect
import logging
import os
import sys
import time
from pathlib import Path

import polars as pl
import typer
from dotenv import load_dotenv

from epispectra.alphagenome.batch import precompute_batch, precompute_scores_batch
from epispectra.alphagenome.client import AlphaGenomeClient
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import AG_SCORES_CACHE_ROOT
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("precompute_alphagenome")
app = typer.Typer(no_args_is_help=True)


def configure_precompute_logging(
    log_file: Path | None,
    console_level: str = "WARNING",
    file_level: str = "INFO",
) -> None:
    """Configure logging so tqdm owns the terminal and INFO logs go to file only."""

    def _remove_handlers(logger: logging.Logger) -> None:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass

    # 1) Clear root handlers.
    root = logging.getLogger()
    _remove_handlers(root)
    root.setLevel(logging.DEBUG)

    # 2) Clear handlers that may have been attached by epispectra.util.logging.get_logger().
    #    This is the part that fixes INFO logs leaking to terminal.
    for name, obj in logging.root.manager.loggerDict.items():
        if not isinstance(obj, logging.Logger):
            continue
        if name == "precompute_alphagenome" or name.startswith("epispectra"):
            _remove_handlers(obj)
            obj.setLevel(logging.DEBUG)
            obj.propagate = True

    formatter = logging.Formatter(
        "%(asctime)sZ | %(levelname)-7s | %(name)s | %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
    )
    formatter.converter = time.gmtime  # type: ignore[attr-defined]

    # 3) Terminal: WARNING+ only by default.
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(getattr(logging, console_level.upper()))
    console_handler.setFormatter(formatter)
    root.addHandler(console_handler)

    # 4) File: INFO+ full detailed log.
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        file_handler.setLevel(getattr(logging, file_level.upper()))
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)


@app.command()
def precompute(
    variants_universe: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--variants-universe",
        help="Canonical variant universe parquet. Required columns: variant_id, chromosome, position, ref, alt.",
    ),
    biosample: str = typer.Option(
        "IMR90",
        "--biosample",
        help="Single AlphaGenome biosample/cell-line label, e.g. IMR90, GM12878, HepG2, HCT116, sigmoid colon.",
    ),
    modalities: str = typer.Option(
        "rna_seq,atac,chip_histone,contact_maps",
        "--modalities",
        help="Comma-separated AlphaGenome modalities to request.",
    ),
    out_zarr: Path = typer.Option(
        Path("epispectra_data/interim/zarr/alphagenome_cache/alphagenome-0.6.1_refalt"),
        "--out-zarr",
        help="Root output Zarr directory for Case A cache: REF, ALT, and delta/logFC.",
    ),
    n_workers: int = typer.Option(
        2, "--n-workers", help="ThreadPool size; keep small for rate limits."
    ),
    model_version: str = typer.Option("alphagenome-0.6.1", "--model-version"),
    sleep_between_s: float = typer.Option(
        0.0,
        "--sleep-between-s",
        help="Optional per-call throttle in seconds. Set > 0 if you hit 429s.",
    ),
    report_path: Path = typer.Option(
        Path("intfiles/phase_1_ag_batch_log.tsv"),
        "--report-path",
        help="Where to write the per-call status report.",
    ),
    log_file: Path | None = typer.Option(
        None,
        "--log-file",
        help="Write detailed INFO logs to this file. Terminal shows WARNING+ only.",
    ),
    console_log_level: str = typer.Option(
        "WARNING",
        "--console-log-level",
        help="Terminal log level: DEBUG, INFO, WARNING, ERROR.",
    ),
    file_log_level: str = typer.Option(
        "INFO",
        "--file-log-level",
        help="File log level: DEBUG, INFO, WARNING, ERROR.",
    ),
    progress: bool = typer.Option(
        True,
        "--progress/--no-progress",
        help="Show tqdm progress bar.",
    ),
    target: str = typer.Option(
        "tracks",
        "--target",
        help=(
            "What to precompute: 'tracks' (ref/alt/delta Zarr for AGW + graph; "
            "default), 'scores' (v0.3.3 Tier S score_variant scalars for the "
            "L5 ag__* block), or 'both'."
        ),
    ),
    scores_out: Path = typer.Option(
        AG_SCORES_CACHE_ROOT,
        "--scores-out",
        help="Root output dir for the Tier S score cache (used when --target includes scores).",
    ),
    cache_schema: str = typer.Option(
        "ref_alt_delta",
        "--cache-schema",
        help="Track cache schema: ref_alt_delta or delta_only.",
    ),

    store_ref_alt: bool = typer.Option(
        True,
        "--store-ref-alt/--no-store-ref-alt",
        help="Whether to store REF and ALT tracks. Use --no-store-ref-alt for delta-only cache.",
    ),
) -> None:
    r"""Run AlphaGenome precompute: REF/ALT/delta tracks and/or Tier S scores."""
    if target not in ("tracks", "scores", "both"):
        raise typer.BadParameter(
            f"--target must be 'tracks', 'scores', or 'both', got {target!r}",
            param_hint="--target",
    )

    if cache_schema not in ("ref_alt_delta", "delta_only"):
        raise typer.BadParameter(
            f"--cache-schema must be 'ref_alt_delta' or 'delta_only', got {cache_schema!r}",
            param_hint="--cache-schema",
        )

    if target in ("tracks", "both"):
        if cache_schema == "delta_only" and store_ref_alt:
            raise typer.BadParameter(
                "Use --no-store-ref-alt with --cache-schema delta_only.",
                param_hint="--no-store-ref-alt",
            )

        if cache_schema == "ref_alt_delta" and not store_ref_alt:
            raise typer.BadParameter(
                "Use --store-ref-alt with --cache-schema ref_alt_delta, "
                "or switch to --cache-schema delta_only.",
                param_hint="--store-ref-alt",
            )

    configure_precompute_logging(
        log_file=log_file,
        console_level=console_log_level,
        file_level=file_log_level,
    )

    set_global_seed(SEED)
    load_dotenv()

    if not os.environ.get("ALPHAGENOME_API_KEY"):
        raise typer.BadParameter(
            "ALPHAGENOME_API_KEY env var is not set. "
            "Obtain a key from https://deepmind.google.com/science/alphagenome ."
        )

    df = pl.read_parquet(variants_universe)
    # ------------------------------------------------------------------
    # Canonicalize allele column names.
    # EpiSpectra v3 final uses:
    #   other_allele  -> REF
    #   effect_allele -> ALT
    rename_map = {}
    if "ref" not in df.columns and "other_allele" in df.columns:
        rename_map["other_allele"] = "ref"
    if "alt" not in df.columns and "effect_allele" in df.columns:
        rename_map["effect_allele"] = "alt"
    if rename_map:
        df = df.rename(rename_map)
    # ------------------------------------------------------------------
    _LOG.info("Variant universe: %d rows from %s", df.height, variants_universe)

    required_cols = {"variant_id", "chromosome", "position", "ref", "alt"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise typer.BadParameter(
            f"--variants-universe is missing required columns: {sorted(missing_cols)}"
        )

    biosample_tuple = (biosample.strip(),)
    modality_tuple = tuple(m.strip() for m in modalities.split(",") if m.strip())

    if not modality_tuple:
        raise typer.BadParameter("--modalities produced an empty modality list.")

    _LOG.info("Biosample: %s", biosample)
    _LOG.info("Modalities: %s", modality_tuple)
    _LOG.info("Target: %s", target)

    client = AlphaGenomeClient(model_version=model_version)

    # v0.3.3 Tier S scores-only path: score_variant scalars + schema manifest.
    if target == "scores":
        _run_scores_precompute(
            df=df,
            biosample_tuple=biosample_tuple,
            modality_tuple=modality_tuple,
            client=client,
            scores_out=scores_out,
            n_workers=n_workers,
            sleep_between_s=sleep_between_s,
            progress=progress,
            report_path=report_path,
            model_version=model_version,
        )
        return

    out_zarr.mkdir(parents=True, exist_ok=True)
    _LOG.info("Output Zarr root: %s", out_zarr)

    # Keep this script minimally invasive:
    # - call the existing precompute_batch positional API
    # - pass v3/Case-A options only if batch.py supports them
    sig = inspect.signature(precompute_batch)
    params = set(sig.parameters)

    batch_kwargs = {
        "n_workers": n_workers,
        "sleep_between_s": sleep_between_s,
        "progress": progress,
    }

    internal_cache_schema = (
        "case_a_ref_alt_delta"
        if cache_schema == "ref_alt_delta"
        else "delta_only"
    )

    optional_kwargs = {
        "modalities": modality_tuple,
        "out_zarr": out_zarr,
        "cache_root": out_zarr,
        "cache_schema": internal_cache_schema,
        "store_ref_alt": store_ref_alt,
        "save_ref_alt": store_ref_alt,
        "case_a": cache_schema == "ref_alt_delta",
    }

    for key, value in optional_kwargs.items():
        if key in params:
            batch_kwargs[key] = value

    if "modalities" not in params:
        raise typer.BadParameter(
            "precompute_batch(...) does not accept `modalities` yet. "
            "Patch src/epispectra/alphagenome/batch.py before running v3 Case A."
        )

    if not ({"out_zarr", "cache_root"} & params):
        raise typer.BadParameter(
            "precompute_batch(...) does not accept `out_zarr` or `cache_root` yet. "
            "Patch src/epispectra/alphagenome/batch.py so the output cache root is explicit."
        )

    if cache_schema == "delta_only":
        required_delta_params = {"cache_schema"}
        missing_delta_params = required_delta_params - params
        if missing_delta_params:
            raise typer.BadParameter(
                "precompute_batch(...) does not support delta-only cache yet. "
                f"Missing parameters: {sorted(missing_delta_params)}. "
                "Patch src/epispectra/alphagenome/batch.py and the cache writer first."
            )

        if not ({"store_ref_alt", "save_ref_alt"} & params):
            raise typer.BadParameter(
                "precompute_batch(...) cannot disable REF/ALT storage yet. "
                "Patch src/epispectra/alphagenome/batch.py to accept store_ref_alt or save_ref_alt."
            )

    batch_report = precompute_batch(
        df,
        biosample_tuple,
        client,
        **batch_kwargs,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "variant_id": p.variant_id,
            "biosample": getattr(p, "biosample", getattr(p, "tissue", biosample)),
            "status": p.status,
            "elapsed_s": p.elapsed_s,
            "error": p.error or "",
        }
        for p in batch_report
    ]
    pl.DataFrame(rows).write_csv(report_path, separator="\t")
    _LOG.info("Per-call report → %s", report_path)

    append_run_log(
        {
            "phase": "M1",
            "step": "precompute_alphagenome",
            "cache_schema": cache_schema,
            "internal_cache_schema": internal_cache_schema,
            "store_ref_alt": store_ref_alt,
            "model_version": model_version,
            "biosample": biosample,
            "modalities": list(modality_tuple),
            "out_zarr": str(out_zarr),
            "n_variants": df.height,
            "n_pairs": df.height,
            "n_cached": sum(1 for p in batch_report if p.status == "cached"),
            "n_computed": sum(1 for p in batch_report if p.status == "computed"),
            "n_failed": sum(1 for p in batch_report if p.status == "failed"),
            "report_path": str(report_path),
        }
    )

    if target == "both":
        _run_scores_precompute(
            df=df,
            biosample_tuple=biosample_tuple,
            modality_tuple=modality_tuple,
            client=client,
            scores_out=scores_out,
            n_workers=n_workers,
            sleep_between_s=sleep_between_s,
            progress=progress,
            report_path=report_path.with_name(report_path.stem + "_scores.tsv"),
            model_version=model_version,
        )


def _run_scores_precompute(
    *,
    df: pl.DataFrame,
    biosample_tuple: tuple[str, ...],
    modality_tuple: tuple[str, ...],
    client: AlphaGenomeClient,
    scores_out: Path,
    n_workers: int,
    sleep_between_s: float,
    progress: bool,
    report_path: Path,
    model_version: str,
) -> None:
    r"""Run the v0.3.3 Tier S ``score_variant`` precompute + write the report."""
    scores_out.mkdir(parents=True, exist_ok=True)
    _LOG.info("Tier S score cache root: %s", scores_out)

    batch_report = precompute_scores_batch(
        df,
        biosample_tuple,
        client,
        modalities=modality_tuple,
        n_workers=n_workers,
        sleep_between_s=sleep_between_s,
        progress=progress,
        root=scores_out,
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "variant_id": p.variant_id,
            "biosample": p.tissue,
            "status": p.status,
            "elapsed_s": p.elapsed_s,
            "error": p.error or "",
        }
        for p in batch_report
    ]
    pl.DataFrame(rows).write_csv(report_path, separator="\t")
    _LOG.info("Tier S per-call report → %s", report_path)

    append_run_log(
        {
            "phase": "M1",
            "step": "precompute_alphagenome_scores",
            "cache_schema": "tier_s_scores",
            "model_version": model_version,
            "biosample": list(biosample_tuple),
            "modalities": list(modality_tuple),
            "scores_out": str(scores_out),
            "n_variants": df.height,
            "n_pairs": len(batch_report),
            "n_cached": sum(1 for p in batch_report if p.status == "cached"),
            "n_computed": sum(1 for p in batch_report if p.status == "computed"),
            "n_failed": sum(1 for p in batch_report if p.status == "failed"),
            "report_path": str(report_path),
        }
    )


if __name__ == "__main__":
    app(prog_name="precompute")
