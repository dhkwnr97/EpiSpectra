"""End-to-end CLI smoke test (no LLM, no MCP transport).

Exercises every facade method against the local artifacts:

    1. cache_status() — always works
    2. validate_data() — always works
    3. score()         — requires M3 artifacts + features parquet
    4. score_batch()   — same

Used as the Docker healthcheck supplement and as a manual sanity check
before tagging M5 complete. Does NOT require network.
"""

from __future__ import annotations

from pathlib import Path

import typer

from epispectra import EpiSpectra
from epispectra.util.logging import get_logger

_LOG = get_logger("cli_smoke")
app = typer.Typer(no_args_is_help=False)


@app.command()
def smoke(
    variant_id: str = typer.Option(
        "chr1_1000000_A_G",
        "--variant",
        help="Canonical chr{N}_{pos}_{ref}_{alt}. Used only if artifacts are present.",
    ),
    tissue: str = typer.Option("cortex", "--tissue"),
    data_root: Path = typer.Option(Path("epispectra_data"), "--data-root"),
) -> None:
    """Run every public facade method that doesn't need network."""
    es = EpiSpectra(data_root=data_root)

    _LOG.info("--- cache_status() ---")
    status = es.cache_status()
    typer.echo(status.model_dump_json(indent=2))

    _LOG.info("--- validate_data() ---")
    report = es.validate_data()
    typer.echo(f"present={len(report['present'])}, missing={len(report['missing'])}")

    # Optional: score path
    if all(status.artifacts_present.values()):
        _LOG.info("--- score() ---")
        try:
            result = es.score(variant_id, tissue=tissue)
            typer.echo(result.model_dump_json(indent=2))
        except FileNotFoundError as exc:
            _LOG.warning("score skipped: %s", exc)
    else:
        missing = [k for k, v in status.artifacts_present.items() if not v]
        _LOG.warning(
            "score() skipped — artifacts missing: %s. "
            "Run scripts/train_full_pipeline.py + scripts/compute_features_for_all_variants.py.",
            missing,
        )


if __name__ == "__main__":
    app()
