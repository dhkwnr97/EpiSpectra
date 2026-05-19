"""Assemble the L5 feature matrix for every (variant, tissue) in the M1 universe.

For each (variant, tissue):
1. Pull AlphaGenome cached logFC arrays from Zarr (M1 deliverable).
2. Extract per-modality 1 Mb binned signal from user-placed BigWig and compute
   the 8 DFT features (`epispectra.spectral.features`).
3. Build the E-P contact graph for the tissue (`epispectra.graph.laplacian`)
   and compute the 4 graph-spectral features (`epispectra.graph.features`).
4. (Optional) attach the locus-level fSuSiE result if a per-locus fit exists.
5. Concatenate via `epispectra.features.assemble.assemble_feature_vector`.

Output: a single Parquet at `epispectra_data/processed/features/all.parquet`,
ready for M3's CV splitter + LightGBM training.

Run:
    uv run python scripts/compute_features_for_all_variants.py \\
        --universe epispectra_data/interim/parquet/variants/universe.parquet \\
        --tissue cortex \\
        --bigwig epispectra_data/raw/epigenome/encode/ENCSR_cortex_atac/signal.bigWig \\
        --hic    epispectra_data/raw/contact/4dn/4DNES_cortex_hic/contact_map.mcool
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
import typer

from epispectra.alphagenome.cache import read_zarr_array
from epispectra.data.encode import bigwig_to_binned_signal
from epispectra.data.hic import load_mcool_to_edges
from epispectra.features.assemble import assemble_feature_vector
from epispectra.graph.features import compute_graph_features
from epispectra.graph.laplacian import build_ep_graph
from epispectra.ingest.parquet_writer import write_parquet_atomic
from epispectra.spectral.features import compute_all_dft_features
from epispectra.util.logging import append_run_log, get_logger
from epispectra.util.paths import ALPHAGENOME_CACHE_ROOT, PROCESSED_ROOT
from epispectra.util.seeds import SEED, set_global_seed

_LOG = get_logger("compute_features")
app = typer.Typer(no_args_is_help=True)


def _parse_variant_id(variant_id: str) -> tuple[str, int, str, str]:
    parts = variant_id.split("_")
    if len(parts) != 4:
        raise ValueError(f"malformed variant_id: {variant_id!r}")
    return parts[0], int(parts[1]), parts[2], parts[3]


def _ag_modalities_for_variant(
    variant_id: str, tissue: str, model_version: str,
    cache_root: Path,
) -> dict[str, np.ndarray]:
    """Load every available cached AG modality for one (variant, tissue)."""
    out: dict[str, np.ndarray] = {}
    for modality in ("rna", "atac", "h3k27ac", "contact"):
        try:
            out[modality] = read_zarr_array(
                variant_id, tissue, model_version, modality, root=cache_root,
            )
        except FileNotFoundError:
            _LOG.warning("AG cache miss: %s @ %s @ %s — skipping modality",
                         variant_id, tissue, modality)
    return out


@app.command()
def compute(
    universe: Path = typer.Option(
        Path("epispectra_data/interim/parquet/variants/universe.parquet"),
        "--universe",
    ),
    tissue: str = typer.Option(..., "--tissue", help="EpiSpectra tissue label, e.g. cortex"),
    bigwig: Path | None = typer.Option(
        None, "--bigwig",
        help="BigWig for the DFT lens. Required if --skip-dft is False.",
    ),
    hic: Path | None = typer.Option(
        None, "--hic",
        help=".mcool for the graph lens. Required if --skip-graph is False.",
    ),
    bigwig_modality: str = typer.Option(
        "atac", "--bigwig-modality",
        help="Modality label for the DFT features (e.g. 'atac', 'h3k27ac').",
    ),
    window_bp: int = typer.Option(
        1_000_000, "--window-bp", help="Width of the DFT window (default 1 Mb).",
    ),
    bin_size_bp: int = typer.Option(
        1000, "--bin-size-bp", help="DFT bin width (default 1 kb).",
    ),
    hic_resolution_bp: int = typer.Option(10_000, "--hic-resolution-bp"),
    model_version: str = typer.Option("alphagenome-1.0.2", "--model-version"),
    cache_root: Path = typer.Option(ALPHAGENOME_CACHE_ROOT, "--cache-root"),
    out: Path = typer.Option(
        PROCESSED_ROOT / "features" / "all.parquet", "--out",
    ),
    skip_dft: bool = typer.Option(False, "--skip-dft"),
    skip_graph: bool = typer.Option(False, "--skip-graph"),
) -> None:
    """Compute the assembled feature parquet for one tissue."""
    set_global_seed(SEED)
    _LOG.info("Computing features: tissue=%s, universe=%s, out=%s",
              tissue, universe, out)

    variants_df = pl.read_parquet(universe)
    _LOG.info("Universe: %d variants", variants_df.height)

    if not skip_dft and bigwig is None:
        raise typer.BadParameter("--bigwig is required unless --skip-dft is set")
    if not skip_graph and hic is None:
        raise typer.BadParameter("--hic is required unless --skip-graph is set")

    # Build the contact graph once for the tissue (re-used per variant).
    graph = None
    if not skip_graph and hic is not None:
        edges = load_mcool_to_edges(hic, tissue=tissue, resolution_bp=hic_resolution_bp)
        graph = build_ep_graph(edges, tissue=tissue, resolution_bp=hic_resolution_bp)
        _LOG.info("Built E-P graph: |V|=%d", graph.n_nodes)

    rows: list[pl.DataFrame] = []
    for variant_id in variants_df["variant_id"].to_list():
        try:
            ag = _ag_modalities_for_variant(
                variant_id, tissue, model_version, cache_root,
            )
            if not ag:
                _LOG.warning("Skipping %s @ %s — no AG modalities cached", variant_id, tissue)
                continue

            # DFT lens on user-placed BigWig
            dft_per_modality: dict[str, dict[str, float]] = {}
            if not skip_dft and bigwig is not None:
                chrom, pos, _ref, _alt = _parse_variant_id(variant_id)
                half = window_bp // 2
                start = max(0, pos - half)
                end = start + window_bp
                try:
                    signal = bigwig_to_binned_signal(
                        bigwig, chrom=chrom, start=start, end=end, bin_size_bp=bin_size_bp,
                    )
                    dft_per_modality[bigwig_modality] = compute_all_dft_features(signal)
                except ValueError as exc:
                    _LOG.warning("DFT skipped for %s: %s", variant_id, exc)

            # Graph lens: variant node = nearest Hi-C bin (chrom:start_bp)
            graph_features: dict[str, float] = {}
            if not skip_graph and graph is not None:
                chrom, pos, _ref, _alt = _parse_variant_id(variant_id)
                bin_start = (pos // hic_resolution_bp) * hic_resolution_bp
                variant_node = f"{chrom}:{bin_start}"
                if variant_node in graph.node_ids:
                    # Use ATAC track if available as the signal over nodes;
                    # otherwise zero (degenerate, but well-defined).
                    sig_per_node: dict[str, float] = {}
                    if "atac" in ag:
                        # Map AG positional bins to graph nodes by linear interpolation.
                        # M2 keeps this simple — M3 can refine the binning if needed.
                        atac_flat = np.asarray(ag["atac"]).reshape(-1)
                        for i, nid in enumerate(graph.node_ids):
                            if i < atac_flat.size:
                                sig_per_node[nid] = float(atac_flat[i])
                    graph_features = compute_graph_features(
                        variant_node, sig_per_node, graph,
                    )
                else:
                    _LOG.debug("variant %s bin %s not in graph", variant_id, variant_node)
                    graph_features = {
                        "dirichlet_energy": 0.0,
                        "smoothed_2hop": 0.0,
                        "smoothed_3hop": 0.0,
                        "local_clustering_coef": 0.0,
                    }

            row = assemble_feature_vector(
                variant_id=variant_id,
                tissue=tissue,
                ag_per_modality=ag,
                dft_per_modality=dft_per_modality,
                graph_features=graph_features,
                fsusie_result=None,  # M2: locus-level fSuSiE fits land in M3
            )
            rows.append(row)
        except Exception as exc:
            _LOG.error("Feature assembly failed for %s @ %s: %s", variant_id, tissue, exc)

    if not rows:
        raise RuntimeError(
            "No feature rows assembled. Check that the AlphaGenome cache is populated "
            "for the requested tissue (run scripts/precompute_alphagenome.py first)."
        )

    out_df = pl.concat(rows, how="diagonal_relaxed")
    write_parquet_atomic(out_df, out)
    _LOG.info("Wrote %d feature rows → %s", out_df.height, out)

    append_run_log({
        "phase": "M2",
        "step": "compute_features_for_all_variants",
        "tissue": tissue,
        "n_variants_input": variants_df.height,
        "n_variants_with_features": out_df.height,
        "out_path": str(out),
        "skip_dft": skip_dft,
        "skip_graph": skip_graph,
    })


if __name__ == "__main__":
    app()
