#!/usr/bin/env python3
"""
Build an EpiSpectra-compatible MS/GM12878 ground-truth parquet from
Granitto et al. 2025 G3 Supplementary Tables 1, 2, and 7.

Expected inputs:
  - Supplementary Table 1: tag variants from GWAS Catalog
  - Supplementary Table 2: LD-expanded MS variants with hg38-like coordinates
  - Supplementary Table 7: allelic regulatory variant analysis by cell line

Default task:
  GM12878, MS, EUR-like ancestry, binary allelic regulatory effect label.

Important biological/statistical scope:
  Supplementary Table 7 contains allelic analysis for regulatory variants.
  Therefore label=0 means "not significant / below allelic-effect threshold among
  Table 7-tested regulatory variants", not "genome-wide non-regulatory variant".

uv run python scripts/input/build_ground_truth_granitto2025_ms.py \
    --table1 epispectra_data/raw/ground_truth/ms_Granitto_2025/Supplementary_Table_1_G3-2025-406100.xlsx \
    --table2 epispectra_data/raw/ground_truth/ms_Granitto_2025/Supplementary_Table_2_G3-2025-406100.xlsx \
    --table7 epispectra_data/raw/ground_truth/ms_Granitto_2025/Supplementary_Table_7_G3-2025-406100.xlsx \
    --biosamples GM12878 MS-1 MS-2 \
    --eur-mode broad \
    --out epispectra_data/processed/ground_truth/ms_bcell_eur_broad.parquet \
    --summary-json epispectra_data/processed/ground_truth/ms_bcell_eur_broad.summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

SOURCE_DATASET = "Granitto_2025_G3_jkaf192"
DOI = "10.1093/g3journal/jkaf192"
DEFAULT_ALPHA = 0.05
DEFAULT_FOLD_CHANGE = 1.2


def _snake(name: str) -> str:
    """Convert a spreadsheet column name to a stable snake_case name."""
    name = str(name).strip()
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^0-9A-Za-z_]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name.lower()


def _as_str_series(s: pd.Series) -> pd.Series:
    """Return a string series while preserving missing values as <NA>."""
    return s.astype("string").str.strip()


def _normalize_chr(s: pd.Series) -> pd.Series:
    """Normalize chromosome labels to chr-prefixed strings."""
    out = _as_str_series(s)
    out = out.str.replace(r"^chr", "", regex=True, case=False)
    return "chr" + out


def _split_alt_tokens(alt: object) -> set[str]:
    """Split comma-separated ALT alleles into a set of uppercase tokens."""
    if pd.isna(alt):
        return set()
    return {x.strip().upper() for x in str(alt).split(",") if x.strip()}


def _contains_eur_text(text: object, mode: Literal["broad", "strict", "none"]) -> bool:
    """Infer whether a GWAS row is compatible with European ancestry.

    broad: keep rows containing the token 'European', including
           'European and unknown ancestry'.
    strict: keep rows containing 'European ancestry' but not 'unknown ancestry'.
    none: no ancestry filtering.
    """
    if mode == "none":
        return True
    t = "" if pd.isna(text) else str(text).lower()
    if mode == "broad":
        return "european" in t
    if mode == "strict":
        return ("european ancestry" in t) and ("unknown ancestry" not in t)
    raise ValueError(f"Unsupported EUR mode: {mode}")


def read_table1_tag_metadata(table1_xlsx: Path) -> pd.DataFrame:
    """Read Supplementary Table 1 sheet B and build tag-variant metadata."""
    raw = pd.read_excel(table1_xlsx, sheet_name="B", header=1)
    raw = raw.dropna(axis=1, how="all")
    raw.columns = [_snake(c) for c in raw.columns]

    required = {"snps", "initial_sample_size", "replication_sample_size"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Table 1 sheet B missing required columns: {missing}")

    raw["tag_variant"] = _as_str_series(raw["snps"])
    raw["gwas_sample_text"] = (
        raw["initial_sample_size"].fillna("").astype(str)
        + " | "
        + raw["replication_sample_size"].fillna("").astype(str)
    )
    raw["gwas_has_european_text"] = raw["gwas_sample_text"].map(
        lambda x: _contains_eur_text(x, "broad")
    )
    raw["gwas_strict_eur_text"] = raw["gwas_sample_text"].map(
        lambda x: _contains_eur_text(x, "strict")
    )

    # Keep a compact but useful provenance subset. Missing columns are tolerated.
    wanted = [
        "tag_variant",
        "pubmedid",
        "first_author",
        "date",
        "journal",
        "link",
        "study",
        "initial_sample_size",
        "replication_sample_size",
        "gwas_sample_text",
        "gwas_has_european_text",
        "gwas_strict_eur_text",
        "region",
        "chr_id",
        "chr_pos",
        "p_value",
        "or_or_beta",
        "study_accession",
        "mapped_trait",
        "context",
    ]
    keep = [c for c in wanted if c in raw.columns]
    out = raw[keep].copy()
    out = out.dropna(subset=["tag_variant"]).drop_duplicates(subset=["tag_variant"], keep="first")
    return out


def read_table2_ld_expanded(table2_xlsx: Path, tag_meta: pd.DataFrame) -> pd.DataFrame:
    """Read Supplementary Table 2 and join tag-variant GWAS metadata."""
    raw = pd.read_excel(table2_xlsx, sheet_name="LD_expanded_MS_variants", dtype={"position": "Int64"})
    raw = raw.dropna(axis=1, how="all")
    raw.columns = [_snake(c) for c in raw.columns]

    required = {"chr", "position", "rsid", "ref", "alt", "location_id", "tag_variant"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Table 2 missing required columns: {missing}")

    raw["chromosome"] = _normalize_chr(raw["chr"])
    raw["position"] = pd.to_numeric(raw["position"], errors="coerce").astype("Int64")
    raw["rsid"] = _as_str_series(raw["rsid"])
    raw["ref"] = _as_str_series(raw["ref"]).str.upper()
    raw["alt_list"] = _as_str_series(raw["alt"]).str.upper()
    raw["tag_variant"] = _as_str_series(raw["tag_variant"])

    joined = raw.merge(tag_meta, on="tag_variant", how="left", suffixes=("", "_tag"))
    joined["tag_metadata_joined"] = joined["gwas_sample_text"].notna()
    return joined


def parse_compare_nrvsr(compare: object) -> tuple[str | None, str | None, str | None]:
    """Parse compare_nrvsr values.

    Observed uploaded schema:
      rs10048173_C_A_Non-Ref

    Empirically, first allele matches Table 2 ALT and second allele matches Table 2 REF.
    Therefore we treat it as: rsid, nonreference_allele, reference_allele.
    """
    if pd.isna(compare):
        return None, None, None
    s = str(compare).strip()
    m = re.match(r"^(rs\d+)_(.+?)_(.+?)_Non-Ref$", s, flags=re.IGNORECASE)
    if not m:
        return None, None, None
    rsid, nonref, ref = m.group(1), m.group(2), m.group(3)
    return rsid, nonref.upper(), ref.upper()


def read_table7_cell(table7_xlsx: Path, cell_line: str) -> pd.DataFrame:
    """Read one Supplementary Table 7 cell-line sheet."""
    raw = pd.read_excel(table7_xlsx, sheet_name=cell_line)
    raw = raw.dropna(axis=1, how="all")
    raw = raw.rename(columns={raw.columns[0]: "source_row_index"})

    required = {"snp", "compare_nrvsr", "p_value", "pFDR", "allelic_change", "log2_aver"}
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Table 7 sheet {cell_line!r} missing required columns: {missing}")

    parsed = raw["compare_nrvsr"].map(parse_compare_nrvsr)
    raw["parsed_rsid"] = parsed.map(lambda x: x[0])
    raw["nonref_allele"] = parsed.map(lambda x: x[1])
    raw["assay_ref_allele"] = parsed.map(lambda x: x[2])

    raw["snp"] = _as_str_series(raw["snp"])
    raw["p_value"] = pd.to_numeric(raw["p_value"], errors="coerce")
    raw["pFDR"] = pd.to_numeric(raw["pFDR"], errors="coerce")
    raw["log2_aver"] = pd.to_numeric(raw["log2_aver"], errors="coerce")
    raw["allelic_change"] = pd.to_numeric(raw["allelic_change"], errors="coerce")
    raw["cell_line"] = cell_line
    return raw


def build_ground_truth(
    table1_xlsx: Path,
    table2_xlsx: Path,
    table7_xlsx: Path,
    biosamples: list[str] | None = None,
    eur_mode: Literal["broad", "strict", "none"] = "broad",
    keep_unmatched_tags: bool = False,
    alpha: float = DEFAULT_ALPHA,
    fold_change: float = DEFAULT_FOLD_CHANGE,
    keep_replicates: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Build the final EpiSpectra ground-truth dataframe and summary."""
    if biosamples is None:
        biosamples = ["GM12878", "MS-1", "MS-2"]

    tag_meta = read_table1_tag_metadata(table1_xlsx)
    ld = read_table2_ld_expanded(table2_xlsx, tag_meta)
    t7 = pd.concat(
        [read_table7_cell(table7_xlsx, b) for b in biosamples],
        ignore_index=True,
    )

    # Join Table 7 allelic results to Table 2 coordinates by rsID.
    df = t7.merge(
        ld,
        left_on="snp",
        right_on="rsid",
        how="left",
        suffixes=("", "_ld"),
    )

    df["coordinate_join_status"] = np.where(df["chromosome"].notna(), "joined_table2", "missing_table2")
    df["parsed_rsid_matches_snp"] = df["parsed_rsid"].astype("string") == df["snp"].astype("string")
    df["assay_ref_matches_genome_ref"] = df["assay_ref_allele"].astype("string") == df["ref"].astype("string")
    df["nonref_in_table2_alt"] = [
        (str(nonref).upper() in _split_alt_tokens(alt_list))
        for nonref, alt_list in zip(df["nonref_allele"], df["alt_list"])
    ]
    df["allele_orientation_status"] = np.select(
        [
            df["assay_ref_matches_genome_ref"] & df["nonref_in_table2_alt"],
            df["chromosome"].isna(),
        ],
        ["ok_alt_vs_ref", "missing_coordinates"],
        default="allele_mismatch",
    )

    # EUR ancestry filtering is inferred from Table 1 GWAS sample text via the tag variant.
    if eur_mode == "none":
        df["ancestry_filter_pass"] = True
    else:
        flag_col = "gwas_has_european_text" if eur_mode == "broad" else "gwas_strict_eur_text"
        if keep_unmatched_tags:
            df["ancestry_filter_pass"] = df[flag_col].where(df[flag_col].notna(), True).astype(bool)
        else:
            df["ancestry_filter_pass"] = df[flag_col].where(df[flag_col].notna(), False).astype(bool)

    before_filter = len(df)
    df = df[df["ancestry_filter_pass"]].copy()

    # EpiSpectra canonical variant ID uses genomic REF and the assayed non-reference allele.
    df["ref"] = df["ref"].astype("string").str.upper()
    df["alt"] = df["nonref_allele"].astype("string").str.upper()
    df["position"] = pd.to_numeric(df["position"], errors="coerce").astype("Int64")
    df["variant_id"] = (
        df["chromosome"].astype("string")
        + "_"
        + df["position"].astype("string")
        + "_"
        + df["ref"].astype("string")
        + "_"
        + df["alt"].astype("string")
    )
    df.loc[df["chromosome"].isna() | df["position"].isna(), "variant_id"] = pd.NA

    log2_fc_cutoff = math.log2(fold_change)
    df["mpra_log2_nr_over_ref"] = df["log2_aver"]
    df["mpra_nr_over_ref"] = np.power(2.0, df["mpra_log2_nr_over_ref"])
    df["abs_mpra_log2_nr_over_ref"] = df["mpra_log2_nr_over_ref"].abs()

    df["label"] = (
        (df["pFDR"] < alpha)
        & (df["abs_mpra_log2_nr_over_ref"] >= log2_fc_cutoff)
        & (df["allele_orientation_status"] == "ok_alt_vs_ref")
    ).astype("Int64")

    df["effect_direction"] = np.select(
        [
            (df["label"] == 1) & (df["mpra_log2_nr_over_ref"] > 0),
            (df["label"] == 1) & (df["mpra_log2_nr_over_ref"] < 0),
        ],
        ["nonref_increases_mpra_activity", "nonref_decreases_mpra_activity"],
        default="non_significant_or_below_effect_threshold",
    )
    df["label_type"] = "binary_allelic_regulatory_effect_in_table7_regulatory_variants"
    df["disease"] = "MS"
    df["ancestry"] = "EUR" if eur_mode != "none" else "unspecified"
    df["ancestry_filter_mode"] = eur_mode
    df["tissue"] = df["cell_line"]
    df["biosample"] = df["cell_line"]
    df["assay"] = "MPRA"
    df["source_dataset"] = SOURCE_DATASET
    df["source_doi"] = DOI
    df["source_table"] = "Supplementary_Table_7"
    df["coordinate_source_table"] = "Supplementary_Table_2"
    df["tag_metadata_source_table"] = "Supplementary_Table_1B"
    df["label_rule"] = f"pFDR < {alpha} and abs(log2_nr_over_ref) >= log2({fold_change})"
    df["pFDR_threshold"] = alpha
    df["fold_change_threshold"] = fold_change
    df["log2_fold_change_threshold"] = log2_fc_cutoff

    replicate_cols = [
        c for c in df.columns
        if re.search(r"(_nr/r_ratio|_nr/r_ratio_log2)$", str(c))
    ]

    base_cols = [
        "variant_id",
        "label",
        "chromosome",
        "position",
        "ref",
        "alt",
        "rsid",
        "tag_variant",
        "disease",
        "ancestry",
        "tissue",
        "biosample",
        "assay",
        "mpra_log2_nr_over_ref",
        "mpra_nr_over_ref",
        "abs_mpra_log2_nr_over_ref",
        "allelic_change",
        "p_value",
        "pFDR",
        "effect_direction",
        "label_type",
        "label_rule",
        "source_dataset",
        "source_doi",
        "source_table",
        "coordinate_source_table",
        "tag_metadata_source_table",
        "compare_nrvsr",
        "nonref_allele",
        "assay_ref_allele",
        "coordinate_join_status",
        "allele_orientation_status",
        "parsed_rsid_matches_snp",
        "assay_ref_matches_genome_ref",
        "nonref_in_table2_alt",
        "ancestry_filter_mode",
        "gwas_has_european_text",
        "gwas_strict_eur_text",
        "gwas_sample_text",
        "study_accession",
        "pubmedid",
        "first_author",
        "journal",
        "study",
        "mapped_trait",
        "context",
        "pFDR_threshold",
        "fold_change_threshold",
        "log2_fold_change_threshold",
    ]
    if keep_replicates:
        base_cols += replicate_cols

    keep_cols = [c for c in base_cols if c in df.columns]
    out = df[keep_cols].copy()
    out = out.sort_values(["chromosome", "position", "ref", "alt", "variant_id"], na_position="last")
    out = out.drop_duplicates(subset=["variant_id", "tissue", "compare_nrvsr"], keep="first")

    summary = {
        "source_dataset": SOURCE_DATASET,
        "doi": DOI,
        "biosamples": biosamples,
        "eur_mode": eur_mode,
        "keep_unmatched_tags": keep_unmatched_tags,
        "table7_rows_before_ancestry_filter": before_filter,
        "rows_after_ancestry_filter": len(out),
        "positive_labels": int(out["label"].fillna(0).sum()),
        "negative_labels": int((out["label"] == 0).sum()),
        "missing_variant_id": int(out["variant_id"].isna().sum()),
        "allele_orientation_counts": out["allele_orientation_status"].value_counts(dropna=False).to_dict(),
        "coordinate_join_counts": out["coordinate_join_status"].value_counts(dropna=False).to_dict(),
        "thresholds": {
            "pFDR": alpha,
            "fold_change": fold_change,
            "log2_fold_change": log2_fc_cutoff,
        },
        "scope_warning": (
            "label=0 is non-significant/below-threshold among Supplementary Table 7 regulatory variants; "
            "it is not a genome-wide non-regulatory negative. Use Supplementary Table 5 for a separate "
            "regulatory-vs-nonregulatory task."
        ),
    }
    return out, summary



def write_dataframe(df: pd.DataFrame, out_path: Path) -> None:
    """Write output dataframe based on file suffix.

    Parquet requires pyarrow or fastparquet in the runtime environment.
    TSV/CSV are provided for lightweight smoke tests.
    """
    suffix = out_path.suffix.lower()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if suffix == ".parquet":
        try:
            df.to_parquet(out_path, index=False)
        except ImportError as exc:
            raise ImportError(
                "Parquet output requires pyarrow or fastparquet. Install one of:\n"
                "  pip install pyarrow\n"
                "  pip install fastparquet\n"
                "For a dependency-light smoke test, use --out <file>.tsv instead."
            ) from exc
    elif suffix in {".tsv", ".tab"}:
        df.to_csv(out_path, sep="\t", index=False)
    elif suffix == ".csv":
        df.to_csv(out_path, index=False)
    else:
        raise ValueError(f"Unsupported output suffix {suffix!r}; use .parquet, .tsv, or .csv")

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table1", type=Path, required=True, help="Supplementary Table 1 xlsx path")
    parser.add_argument("--table2", type=Path, required=True, help="Supplementary Table 2 xlsx path")
    parser.add_argument("--table7", type=Path, required=True, help="Supplementary Table 7 xlsx path")
    parser.add_argument("--biosamples", nargs="+", default=["GM12878", "MS-1", "MS-2"], choices=["GM12878", "MS-1", "MS-2"], help="Table 7 sheet to process")
    parser.add_argument("--eur-mode", default="broad", choices=["broad", "strict", "none"], help="EUR ancestry filter inferred from Table 1 sample-size text")
    parser.add_argument("--keep-unmatched-tags", action="store_true", help="Keep rows whose tag variant does not join to Table 1 ancestry metadata")
    parser.add_argument("--alpha", type=float, default=DEFAULT_ALPHA, help="FDR threshold for label=1")
    parser.add_argument("--fold-change", type=float, default=DEFAULT_FOLD_CHANGE, help="Minimum allelic fold-change threshold for label=1")
    parser.add_argument("--no-replicates", action="store_true", help="Drop replicate ratio/log2-ratio columns from output")
    parser.add_argument("--out", type=Path, required=True, help="Output parquet path")
    parser.add_argument("--summary-json", type=Path, default=None, help="Optional JSON run summary path")
    parser.add_argument("--tsv", type=Path, default=None, help="Optional TSV copy of output")
    args = parser.parse_args()

    out, summary = build_ground_truth(
        table1_xlsx=args.table1,
        table2_xlsx=args.table2,
        table7_xlsx=args.table7,
        biosamples=args.biosamples,
        eur_mode=args.eur_mode,
        keep_unmatched_tags=args.keep_unmatched_tags,
        alpha=args.alpha,
        fold_change=args.fold_change,
        keep_replicates=not args.no_replicates,
    )

    write_dataframe(out, args.out)

    if args.tsv is not None:
        args.tsv.parent.mkdir(parents=True, exist_ok=True)
        out.to_csv(args.tsv, sep="\t", index=False)

    if args.summary_json is not None:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        args.summary_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Wrote: {args.out}")
    if args.tsv is not None:
        print(f"Wrote TSV: {args.tsv}")
    if args.summary_json is not None:
        print(f"Wrote summary: {args.summary_json}")


if __name__ == "__main__":
    main()
