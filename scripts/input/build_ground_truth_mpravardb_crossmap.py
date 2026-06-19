#!/usr/bin/env python3
"""
Build an EpiSpectra-compatible ground-truth parquet from MPRAVarDB All_MPRA_Data.csv,
including optional hg19 -> hg38 liftover via CrossMap VCF.

Input schema observed in MPRAVarDB download:
  chr,pos,ref,alt,genome,rsid,disease,cellline,Description,log2FC,pvalue,fdr,MPRA_study

Recommended for EpiSpectra:
  --genome-strategy hg38_plus_lifted_hg19
  --chain hg19ToHg38.over.chain.gz
  --ref-fasta hg38.fa.gz

CrossMap VCF command used internally:
  CrossMap vcf <chain> <input.vcf> <hg38.fa.gz> <output.vcf>

Notes:
  - VCF uses 1-based POS, same as MPRAVarDB `pos`.
  - CrossMap emits lifted hg38 coordinates and validates REF/ALT against hg38 reference.
  - Final variant_id is always chr_position_REF_ALT in hg38/GRCh38 coordinate space.
  - SNV-only is default because current EpiSpectra LD/SuSiE path is SNP-oriented.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import subprocess
import tempfile
import urllib.request
from pathlib import Path
from typing import Literal

import polars as pl

SOURCE_DATASET = "MPRAVarDB"
SOURCE_URL = "https://mpravardb.rc.ufl.edu/"
DEFAULT_ALPHA = 0.05
DEFAULT_FOLD_CHANGE = 1.2

UCSC_HG19_TO_HG38_CHAIN_URL = (
    "https://hgdownload.cse.ucsc.edu/goldenpath/hg19/liftOver/hg19ToHg38.over.chain.gz"
)
UCSC_HG38_FASTA_URL = (
    "https://hgdownload.soe.ucsc.edu/goldenpath/hg38/bigZips/latest/hg38.fa.gz"
)

CANONICAL_OUTPUT_COLUMNS = [
    "variant_id",
    "label",
    "chromosome",
    "position",
    "ref",
    "alt",
    "rsid",
    "disease",
    "ancestry",
    "tissue",
    "biosample",
    "assay",
    "mpra_log2_alt_over_ref",
    "mpra_alt_over_ref",
    "abs_mpra_log2_alt_over_ref",
    "p_value",
    "pFDR",
    "effect_direction",
    "label_type",
    "label_rule",
    "source_dataset",
    "source_url",
    "source_table",
    "coordinate_build",
    "source_build",
    "liftover_status",
    "liftover_tool",
    "original_chromosome",
    "original_position",
    "original_ref",
    "original_alt",
    "description",
    "MPRA_study",
]


def _download_if_missing(url: str, path: Path) -> None:
    """Download a URL only when the target file does not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    print(f"Downloading {url} -> {path}")
    urllib.request.urlretrieve(url, path)


def _split_csv_values(values: list[str] | None) -> list[str] | None:
    """Allow both '--x A B' and '--x A,B' CLI styles."""
    if not values:
        return None
    out: list[str] = []
    for value in values:
        out.extend([x.strip() for x in str(value).split(",") if x.strip()])
    return out or None


def _regex_any_expr(column: str, patterns: list[str] | None) -> pl.Expr:
    """Return a boolean expression matching any regex pattern, case-insensitive."""
    if not patterns:
        return pl.lit(True)
    expr = pl.lit(False)
    for pattern in patterns:
        pat = pattern if pattern.startswith("(?i)") else f"(?i){pattern}"
        expr = expr | pl.col(column).cast(pl.Utf8).str.contains(pat, literal=False, strict=False)
    return expr


def _normalize_chr_expr(column: str) -> pl.Expr:
    """Normalize chromosome strings to UCSC chr-prefixed names."""
    c = pl.col(column).cast(pl.Utf8)
    return (
        pl.when(c.str.starts_with("chr"))
        .then(c)
        .otherwise(pl.concat_str([pl.lit("chr"), c]))
    )


def _is_snv_expr() -> pl.Expr:
    """SNV-only validity expression on normalized ref/alt columns."""
    return (
        (pl.col("ref").str.len_chars() == 1)
        & (pl.col("alt").str.len_chars() == 1)
        & pl.col("ref").is_in(["A", "C", "G", "T"])
        & pl.col("alt").is_in(["A", "C", "G", "T"])
    )


def read_mpravardb_csv(path: Path) -> pl.DataFrame:
    """Read MPRAVarDB CSV with stable dtypes and row IDs."""
    required = {
        "chr", "pos", "ref", "alt", "genome", "rsid", "disease", "cellline",
        "Description", "log2FC", "pvalue", "fdr", "MPRA_study",
    }
    df = pl.read_csv(
        path,
        infer_schema_length=10000,
        null_values=["NA", "NaN", "nan", "", "null", "None"],
        schema_overrides={
            "chr": pl.Utf8,
            "pos": pl.Int64,
            "ref": pl.Utf8,
            "alt": pl.Utf8,
            "genome": pl.Utf8,
            "rsid": pl.Utf8,
            "disease": pl.Utf8,
            "cellline": pl.Utf8,
            "Description": pl.Utf8,
            "log2FC": pl.Float64,
            "pvalue": pl.Float64,
            "fdr": pl.Float64,
            "MPRA_study": pl.Utf8,
        },
    )
    missing = sorted(required - set(df.columns))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {missing}")
    return df.with_row_index("_row_id")


def _normalize_build_expr(column: str) -> pl.Expr:
    """Normalize genome build labels to hg19/hg38 when possible."""
    g = pl.col(column).cast(pl.Utf8).str.strip_chars().str.to_lowercase()
    return (
        pl.when(g.str.contains("hg38|grch38", literal=False))
        .then(pl.lit("hg38"))
        .when(g.str.contains("hg19|grch37", literal=False))
        .then(pl.lit("hg19"))
        .otherwise(g)
    )


def _prepare_base_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize common columns before genome filtering/liftover."""
    return df.with_columns([
        _normalize_chr_expr("chr").alias("chromosome"),
        pl.col("pos").cast(pl.Int64).alias("position"),
        pl.col("ref").str.to_uppercase().alias("ref"),
        pl.col("alt").str.to_uppercase().alias("alt"),
        pl.col("genome").alias("source_build"),
        _normalize_build_expr("genome").alias("coordinate_build"),
        pl.col("cellline").alias("biosample"),
        pl.col("cellline").alias("tissue"),
        pl.col("Description").alias("description"),
        pl.col("pvalue").cast(pl.Float64).alias("p_value"),
        pl.col("fdr").cast(pl.Float64).alias("pFDR"),
        pl.col("log2FC").cast(pl.Float64).alias("mpra_log2_alt_over_ref"),
        _normalize_chr_expr("chr").alias("original_chromosome"),
        pl.col("pos").cast(pl.Int64).alias("original_position"),
        pl.col("ref").str.to_uppercase().alias("original_ref"),
        pl.col("alt").str.to_uppercase().alias("original_alt"),
    ])


def _write_crossmap_input_vcf(df_hg19: pl.DataFrame, input_vcf: Path) -> None:
    """Write minimal VCF for CrossMap. IDs preserve MPRAVarDB row IDs."""
    with input_vcf.open("w", encoding="utf-8") as fh:
        fh.write("##fileformat=VCFv4.2\n")
        fh.write("##source=MPRAVarDB_to_EpiSpectra\n")
        fh.write("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
        for rec in df_hg19.select(["_row_id", "chromosome", "position", "ref", "alt"]).iter_rows(named=True):
            fh.write(
                f"{rec['chromosome']}\t{int(rec['position'])}\trow_{int(rec['_row_id'])}\t"
                f"{rec['ref']}\t{rec['alt']}\t.\t.\t.\n"
            )


def _parse_crossmap_output_vcf(output_vcf: Path) -> pl.DataFrame:
    """Parse CrossMap VCF output into row_id -> lifted coordinate/allele mapping."""
    rows: list[dict[str, object]] = []
    if not output_vcf.exists():
        return pl.DataFrame(
            schema={
                "_row_id": pl.UInt32,
                "lifted_chromosome": pl.Utf8,
                "lifted_position": pl.Int64,
                "lifted_ref": pl.Utf8,
                "lifted_alt": pl.Utf8,
            }
        )
    with output_vcf.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip() or line.startswith("#"):
                continue
            fields = line.rstrip("\n").split("\t")
            if len(fields) < 5:
                continue
            chrom, pos, vid, ref, alt = fields[:5]
            m = re.match(r"^row_(\d+)$", vid)
            if not m:
                continue
            rows.append({
                "_row_id": int(m.group(1)),
                "lifted_chromosome": chrom,
                "lifted_position": int(pos),
                "lifted_ref": ref.upper(),
                "lifted_alt": alt.upper(),
            })
    if not rows:
        return pl.DataFrame(
            schema={
                "_row_id": pl.UInt32,
                "lifted_chromosome": pl.Utf8,
                "lifted_position": pl.Int64,
                "lifted_ref": pl.Utf8,
                "lifted_alt": pl.Utf8,
            }
        )
    return pl.DataFrame(rows).with_columns(pl.col("_row_id").cast(pl.UInt32))


def liftover_hg19_rows_with_crossmap(
    df_hg19: pl.DataFrame,
    chain: Path,
    ref_fasta: Path,
    crossmap_bin: str = "CrossMap",
    work_dir: Path | None = None,
    keep_temp: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Lift hg19 rows to hg38 through CrossMap VCF and return lifted/failed frames."""
    if df_hg19.is_empty():
        return df_hg19, df_hg19, {"liftover_input_rows": 0, "liftover_lifted_rows": 0, "liftover_failed_rows": 0}
    if shutil.which(crossmap_bin) is None:
        raise FileNotFoundError(
            f"CrossMap executable not found: {crossmap_bin!r}. Install with: conda install -c bioconda crossmap"
        )
    if not chain.exists():
        raise FileNotFoundError(f"Chain file not found: {chain}")
    if not ref_fasta.exists():
        raise FileNotFoundError(f"hg38 reference FASTA not found: {ref_fasta}")

    tmp_ctx = None
    if work_dir is None:
        tmp_ctx = tempfile.TemporaryDirectory(prefix="mpravardb_crossmap_")
        tmp_path = Path(tmp_ctx.name)
    else:
        tmp_path = work_dir
        tmp_path.mkdir(parents=True, exist_ok=True)

    input_vcf = tmp_path / "mpravardb_hg19.input.vcf"
    output_vcf = tmp_path / "mpravardb_hg19.lifted.hg38.vcf"
    _write_crossmap_input_vcf(df_hg19, input_vcf)

    cmd = [crossmap_bin, "vcf", str(chain), str(input_vcf), str(ref_fasta), str(output_vcf)]
    proc = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            "CrossMap failed.\n"
            f"Command: {' '.join(cmd)}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}\n"
        )

    mapped = _parse_crossmap_output_vcf(output_vcf)
    lifted = df_hg19.join(mapped, on="_row_id", how="inner")
    lifted = lifted.with_columns([
        pl.col("lifted_chromosome").alias("chromosome"),
        pl.col("lifted_position").alias("position"),
        pl.col("lifted_ref").alias("ref"),
        pl.col("lifted_alt").alias("alt"),
        pl.lit("hg38").alias("coordinate_build"),
        pl.lit("lifted_from_hg19").alias("liftover_status"),
        pl.lit("CrossMap").alias("liftover_tool"),
    ]).drop(["lifted_chromosome", "lifted_position", "lifted_ref", "lifted_alt"])

    failed = df_hg19.join(mapped.select("_row_id"), on="_row_id", how="anti")
    failed = failed.with_columns([
        pl.lit("failed_hg19_to_hg38").alias("liftover_status"),
        pl.lit("CrossMap").alias("liftover_tool"),
    ])

    summary = {
        "liftover_input_rows": df_hg19.height,
        "liftover_lifted_rows": lifted.height,
        "liftover_failed_rows": failed.height,
        "crossmap_command": " ".join(cmd),
        "crossmap_stdout_tail": proc.stdout[-2000:],
        "crossmap_stderr_tail": proc.stderr[-2000:],
        "work_dir": str(tmp_path),
    }

    if tmp_ctx is not None and keep_temp:
        # Keep files by copying to current working directory-ish temporary path before cleanup is impossible.
        # If users need persistent files, pass --liftover-work-dir.
        print(f"Temporary files are in {tmp_path}; they will be removed unless --liftover-work-dir is used.")
    if tmp_ctx is not None and not keep_temp:
        tmp_ctx.cleanup()

    return lifted, failed, summary


def _apply_context_filters(
    df: pl.DataFrame,
    diseases: list[str] | None,
    celllines: list[str] | None,
    studies: list[str] | None,
) -> pl.DataFrame:
    disease_patterns = _split_csv_values(diseases)
    cellline_values = _split_csv_values(celllines)
    study_patterns = _split_csv_values(studies)
    if disease_patterns:
        df = df.filter(_regex_any_expr("disease", disease_patterns))
    if cellline_values:
        df = df.filter(pl.col("biosample").is_in(cellline_values))
    if study_patterns:
        df = df.filter(_regex_any_expr("MPRA_study", study_patterns))
    return df


def build_ground_truth(
    input_csv: Path,
    genome_strategy: Literal[
        "hg38_only",
        "hg38_plus_lifted_hg19",
        "hg19_only_lifted",
        "all_no_liftover",
    ] = "hg38_only",
    chain: Path | None = None,
    ref_fasta: Path | None = None,
    crossmap_bin: str = "CrossMap",
    liftover_work_dir: Path | None = None,
    diseases: list[str] | None = None,
    celllines: list[str] | None = None,
    studies: list[str] | None = None,
    alpha: float = DEFAULT_ALPHA,
    fold_change: float = DEFAULT_FOLD_CHANGE,
    label_rule: Literal["fdr", "fdr_and_fc"] = "fdr",
    keep_missing_fdr: bool = False,
    variant_type: Literal["snv", "all"] = "snv",
) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Transform MPRAVarDB rows into EpiSpectra-compatible binary ground truth."""
    df0 = _prepare_base_columns(read_mpravardb_csv(input_csv))
    n_input = df0.height

    # Optional early SNV restriction before CrossMap. CrossMap can handle more, but current EpiSpectra path is SNP-oriented.
    if variant_type == "snv":
        df0 = df0.filter(_is_snv_expr())

    # Optional context filtering before liftover to reduce CrossMap work.
    df0 = _apply_context_filters(df0, diseases=diseases, celllines=celllines, studies=studies)
    rows_after_context_filter = df0.height

    direct_hg38 = df0.filter(pl.col("coordinate_build") == "hg38").with_columns([
        pl.lit("native_hg38").alias("liftover_status"),
        pl.lit(None, dtype=pl.Utf8).alias("liftover_tool"),
    ])
    hg19 = df0.filter(pl.col("coordinate_build") == "hg19")

    lifted_failed = pl.DataFrame()
    liftover_summary: dict[str, object] = {
        "liftover_input_rows": 0,
        "liftover_lifted_rows": 0,
        "liftover_failed_rows": 0,
    }

    if genome_strategy == "hg38_only":
        df = direct_hg38
    elif genome_strategy == "all_no_liftover":
        df = df0.with_columns([
            pl.lit("not_lifted_mixed_build").alias("liftover_status"),
            pl.lit(None, dtype=pl.Utf8).alias("liftover_tool"),
        ])
    elif genome_strategy in {"hg38_plus_lifted_hg19", "hg19_only_lifted"}:
        if chain is None or ref_fasta is None:
            raise ValueError("--chain and --ref-fasta are required for hg19 liftover strategies")
        lifted, lifted_failed, liftover_summary = liftover_hg19_rows_with_crossmap(
            df_hg19=hg19,
            chain=chain,
            ref_fasta=ref_fasta,
            crossmap_bin=crossmap_bin,
            work_dir=liftover_work_dir,
        )
        df = lifted if genome_strategy == "hg19_only_lifted" else pl.concat([direct_hg38, lifted], how="diagonal_relaxed")
    else:
        raise ValueError(f"Unsupported genome strategy: {genome_strategy}")

    before_label_filter = df.height
    if not keep_missing_fdr:
        df = df.filter(pl.col("pFDR").is_not_null())

    log2_fc_cutoff = math.log2(fold_change)
    positive_expr = pl.col("pFDR").is_not_null() & (pl.col("pFDR") < alpha)
    if label_rule == "fdr_and_fc":
        positive_expr = (
            positive_expr
            & pl.col("mpra_log2_alt_over_ref").is_not_null()
            & (pl.col("mpra_log2_alt_over_ref").abs() >= log2_fc_cutoff)
        )

    df = df.with_columns([
        pl.when(positive_expr)
        .then(pl.lit(1))
        .when(pl.col("pFDR").is_not_null())
        .then(pl.lit(0))
        .otherwise(None)
        .cast(pl.Int8)
        .alias("label"),
        pl.when(pl.col("mpra_log2_alt_over_ref").is_not_null())
        .then(2.0 ** pl.col("mpra_log2_alt_over_ref"))
        .otherwise(None)
        .alias("mpra_alt_over_ref"),
        pl.col("mpra_log2_alt_over_ref").abs().alias("abs_mpra_log2_alt_over_ref"),
        pl.concat_str([
            pl.col("chromosome"),
            pl.col("position").cast(pl.Utf8),
            pl.col("ref"),
            pl.col("alt"),
        ], separator="_").alias("variant_id"),
    ])

    df = df.with_columns([
        pl.when((pl.col("label") == 1) & (pl.col("mpra_log2_alt_over_ref") > 0))
        .then(pl.lit("alt_increases_mpra_activity"))
        .when((pl.col("label") == 1) & (pl.col("mpra_log2_alt_over_ref") < 0))
        .then(pl.lit("alt_decreases_mpra_activity"))
        .when((pl.col("label") == 1) & pl.col("mpra_log2_alt_over_ref").is_null())
        .then(pl.lit("significant_fdr_direction_unavailable"))
        .otherwise(pl.lit("non_significant_or_below_effect_threshold"))
        .alias("effect_direction"),
        pl.lit("mixed_or_unspecified").alias("ancestry"),
        pl.lit("MPRA").alias("assay"),
        pl.lit("binary_allelic_regulatory_effect_mpravardb").alias("label_type"),
        pl.lit(
            f"pFDR < {alpha}" if label_rule == "fdr"
            else f"pFDR < {alpha} and abs(log2_alt_over_ref) >= log2({fold_change})"
        ).alias("label_rule"),
        pl.lit(SOURCE_DATASET).alias("source_dataset"),
        pl.lit(SOURCE_URL).alias("source_url"),
        pl.lit("All_MPRA_Data.csv").alias("source_table"),
        pl.lit("hg38").alias("coordinate_build"),
    ])

    valid_expr = (
        pl.col("chromosome").is_not_null()
        & pl.col("position").is_not_null()
        & pl.col("ref").is_not_null()
        & pl.col("alt").is_not_null()
        & pl.col("label").is_not_null()
    )
    if variant_type == "snv":
        valid_expr = valid_expr & _is_snv_expr()
    df = df.filter(valid_expr)

    df = df.unique(
        subset=["variant_id", "biosample", "disease", "MPRA_study", "label", "pFDR"],
        keep="first",
    ).sort(["chromosome", "position", "ref", "alt", "biosample", "disease"])

    out = df.select([c for c in CANONICAL_OUTPUT_COLUMNS if c in df.columns])

    summary = {
        "source_dataset": SOURCE_DATASET,
        "source_url": SOURCE_URL,
        "input_csv": str(input_csv),
        "input_rows": n_input,
        "rows_after_context_and_variant_type_filter": rows_after_context_filter,
        "genome_strategy": genome_strategy,
        "variant_type_filter": variant_type,
        "disease_filters_regex": _split_csv_values(diseases),
        "cellline_filters": _split_csv_values(celllines),
        "study_filters_regex": _split_csv_values(studies),
        "native_hg38_rows_after_filters": direct_hg38.height,
        "hg19_rows_after_filters": hg19.height,
        "liftover": liftover_summary,
        "rows_after_genome_strategy_before_label_filter": before_label_filter,
        "rows_output": out.height,
        "positive_labels": int(out.get_column("label").sum()) if out.height else 0,
        "negative_labels": int((out.get_column("label") == 0).sum()) if out.height else 0,
        "label_rule": label_rule,
        "thresholds": {
            "pFDR": alpha,
            "fold_change": fold_change,
            "log2_fold_change": log2_fc_cutoff,
        },
        "coordinate_contract": (
            "Final output coordinates are hg38. Native hg38 rows are retained; hg19 rows are included only "
            "when lifted by CrossMap VCF using hg19ToHg38.over.chain.gz and hg38.fa.gz."
        ),
        "scope_warning": (
            "MPRAVarDB rows are heterogeneous across diseases, cell lines, and MPRA studies. "
            "Use this as a general MPRA functional-label source or external benchmark, not as a pure "
            "MS-B-cell-EUR ground truth unless further filtered."
        ),
    }
    return out, lifted_failed, summary


def write_df(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        df.write_parquet(path)
    elif suffix in {".tsv", ".tab"}:
        df.write_csv(path, separator="\t")
    elif suffix == ".csv":
        df.write_csv(path)
    else:
        raise ValueError(f"Unsupported output suffix {suffix!r}; use .parquet, .tsv, or .csv")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="MPRAVarDB All_MPRA_Data.csv path")
    parser.add_argument(
        "--genome-strategy",
        default="hg38_only",
        choices=["hg38_only", "hg38_plus_lifted_hg19", "hg19_only_lifted", "all_no_liftover"],
        help="Coordinate strategy. Recommended: hg38_plus_lifted_hg19.",
    )
    parser.add_argument("--chain", type=Path, default=None, help="hg19ToHg38.over.chain.gz path")
    parser.add_argument("--ref-fasta", type=Path, default=None, help="hg38.fa.gz path for CrossMap VCF")
    parser.add_argument("--crossmap-bin", default="CrossMap", help="CrossMap executable name/path")
    parser.add_argument("--liftover-work-dir", type=Path, default=None, help="Optional persistent directory for temporary VCF files")
    parser.add_argument("--download-ucsc-assets", action="store_true", help="Download hg19ToHg38 chain and hg38.fa.gz if missing. hg38.fa.gz is ~965 MB.")
    parser.add_argument("--disease", nargs="+", default=None, help="Optional disease regex filters. Supports space-separated or comma-separated values.")
    parser.add_argument("--cellline", nargs="+", default=None, help="Optional exact cellline filters, e.g. GM12878 Jurkat")
    parser.add_argument("--study", nargs="+", default=None, help="Optional MPRA_study regex filters.")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="FDR threshold for positive label")
    parser.add_argument("--fold-change", type=float, default=DEFAULT_FOLD_CHANGE, help="Fold-change threshold used only by --label-rule fdr_and_fc")
    parser.add_argument("--label-rule", choices=["fdr", "fdr_and_fc"], default="fdr", help="Binary label definition. Default: fdr")
    parser.add_argument("--variant-type", choices=["snv", "all"], default="snv", help="Variant type filter. Default: snv for LD/SuSiE compatibility")
    parser.add_argument("--keep-missing-fdr", action="store_true", help="Keep missing-FDR rows as unlabeled initially; final labeled output still drops null labels")
    parser.add_argument("--out", type=Path, required=True, help="Output .parquet/.tsv/.csv path")
    parser.add_argument("--liftover-failures", type=Path, default=None, help="Optional TSV/parquet path for hg19 liftover failures")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional run summary JSON path")
    parser.add_argument("--preview-tsv", type=Path, default=None, help="Optional first 100 rows as TSV")
    args = parser.parse_args()

    if args.download_ucsc_assets:
        if args.chain is None or args.ref_fasta is None:
            raise ValueError("--download-ucsc-assets requires both --chain and --ref-fasta target paths")
        _download_if_missing(UCSC_HG19_TO_HG38_CHAIN_URL, args.chain)
        _download_if_missing(UCSC_HG38_FASTA_URL, args.ref_fasta)

    out, failures, summary = build_ground_truth(
        input_csv=args.input,
        genome_strategy=args.genome_strategy,
        chain=args.chain,
        ref_fasta=args.ref_fasta,
        crossmap_bin=args.crossmap_bin,
        liftover_work_dir=args.liftover_work_dir,
        diseases=args.disease,
        celllines=args.cellline,
        studies=args.study,
        alpha=args.alpha,
        fold_change=args.fold_change,
        label_rule=args.label_rule,
        keep_missing_fdr=args.keep_missing_fdr,
        variant_type=args.variant_type,
    )

    write_df(out, args.out)
    if args.liftover_failures is not None and not failures.is_empty():
        write_df(failures, args.liftover_failures)
    if args.preview_tsv is not None:
        args.preview_tsv.parent.mkdir(parents=True, exist_ok=True)
        out.head(100).write_csv(args.preview_tsv, separator="\t")
    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote: {args.out}")
    if args.liftover_failures is not None and not failures.is_empty():
        print(f"Wrote liftover failures: {args.liftover_failures}")
    if args.preview_tsv is not None:
        print(f"Wrote preview TSV: {args.preview_tsv}")
    if args.summary_json is not None:
        print(f"Wrote summary: {args.summary_json}")


if __name__ == "__main__":
    main()
