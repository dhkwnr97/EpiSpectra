import re
from pathlib import Path

import polars as pl

# -----------------------------
# User-editable run metadata
# -----------------------------
TRAIT_ID = "sle"
STUDY_ID = "Wang2021_SLE_EA"
ANCESTRY = "EAS"

GWAS = "epispectra_data/processed/gwas/sle_WangYF2021_EAS_harmonized.parquet"
CLUMP = "epispectra_data/processed/loci/plink_clump/sle_eas.clumps"
OUT = "epispectra_data/processed/loci/locus_mapping.parquet"

HALF_WINDOW_BP = 1_500_000
MERGE_GAP_BP = 0
MIN_VARIANTS_PER_LOCUS = 2

# Broad MHC/HLA interval on GRCh38.
# We flag this region because classical HLA alleles, multiallelic structure,
# and long-range LD can make SNP-only SuSiE-RSS/GPW unstable.
MHC_CHROM = "chr6"
MHC_START = 25_000_000
MHC_END = 34_000_000

def safe_token(x: str) -> str:
    """Make a string safe for locus_id and filenames."""
    x = str(x)
    x = re.sub(r"[^A-Za-z0-9_.-]+", "-", x)
    x = re.sub(r"-+", "-", x).strip("-")
    return x


def chrom_sort_key(chrom: str) -> tuple[int, str]:
    """Natural chromosome sort: chr1..chr22, chrX, chrY, chrM/chrMT."""
    c = chrom.replace("chr", "")
    if c.isdigit():
        return (int(c), "")
    if c == "X":
        return (23, "")
    if c == "Y":
        return (24, "")
    if c in {"M", "MT"}:
        return (25, "")
    return (99, c)


trait_id = safe_token(TRAIT_ID)
study_id = safe_token(STUDY_ID)
ancestry = safe_token(ANCESTRY)

gwas = pl.read_parquet(GWAS)

required_gwas_cols = {
    "variant_id",
    "plink2_id",
    "rsid",
    "chromosome",
    "position",
    "other_allele",
    "effect_allele",
    "beta",
    "se",
    "z",
    "eaf",
    "p_value",
}
missing = required_gwas_cols - set(gwas.columns)
if missing:
    raise ValueError(f"GWAS parquet is missing required columns: {sorted(missing)}")

clumped = pl.read_csv(
    CLUMP,
    separator="\t",
    has_header=False,
    comment_prefix="#",
    new_columns=[
        "CHR",
        "POS",
        "ID",
        "F",
        "P",
        "TOTAL",
        "NSIG",
        "S05",
        "S01",
        "S001",
        "SP2",
    ],
)

print("clumped head:")
print(clumped.head())
print("clumped columns:", clumped.columns)

lead = (
    clumped
    .select([
        pl.col("CHR").cast(pl.Utf8).alias("chromosome_raw"),
        pl.col("ID").cast(pl.Utf8).alias("lead_variant_id"),
        pl.col("POS").cast(pl.Int64).alias("lead_position"),
        pl.col("P").cast(pl.Float64).alias("lead_p"),
    ])
    .with_columns(
        pl.when(pl.col("chromosome_raw").str.starts_with("chr"))
        .then(pl.col("chromosome_raw"))
        .otherwise(pl.concat_str([pl.lit("chr"), pl.col("chromosome_raw")]))
        .alias("chromosome")
    )
    .select(["chromosome", "lead_variant_id", "lead_position", "lead_p"])
    .filter(
        pl.col("chromosome").is_not_null()
        & pl.col("lead_variant_id").is_not_null()
        & pl.col("lead_position").is_not_null()
        & pl.col("lead_p").is_not_null()
    )
)

if lead.height == 0:
    raise SystemExit("No PLINK2 clump leads found.")

# -----------------------------
# 1) Convert each lead to a broad candidate interval
# -----------------------------
windows = []
for rec in lead.iter_rows(named=True):
    chrom = rec["chromosome"]
    start = max(0, int(rec["lead_position"]) - HALF_WINDOW_BP)
    end = int(rec["lead_position"]) + HALF_WINDOW_BP

    windows.append({
        "chromosome": chrom,
        "locus_start": start,
        "locus_end": end,
        "lead_variant_id": rec["lead_variant_id"],
        "lead_position": int(rec["lead_position"]),
        "lead_p": float(rec["lead_p"]),
    })

windows = sorted(
    windows,
    key=lambda r: (chrom_sort_key(r["chromosome"]), r["locus_start"], r["locus_end"]),
)

# -----------------------------
# 2) Merge overlapping lead windows
# -----------------------------
merged = []
current = None

for w in windows:
    if current is None:
        current = {
            "chromosome": w["chromosome"],
            "locus_start": w["locus_start"],
            "locus_end": w["locus_end"],
            "leads": [w],
        }
        continue

    same_chrom = w["chromosome"] == current["chromosome"]
    overlaps_or_touches = w["locus_start"] <= current["locus_end"] + MERGE_GAP_BP

    if same_chrom and overlaps_or_touches:
        current["locus_end"] = max(current["locus_end"], w["locus_end"])
        current["leads"].append(w)
    else:
        merged.append(current)
        current = {
            "chromosome": w["chromosome"],
            "locus_start": w["locus_start"],
            "locus_end": w["locus_end"],
            "leads": [w],
        }

if current is not None:
    merged.append(current)

print("n_raw_clump_leads:", lead.height)
print("n_merged_loci:", len(merged))

# -----------------------------
# 3) Assign GWAS variants to merged loci
# -----------------------------
assigned = []

for i, loc in enumerate(merged, start=1):
    chrom = loc["chromosome"]
    locus_start = int(loc["locus_start"])
    locus_end = int(loc["locus_end"])

    lead_df = pl.DataFrame(loc["leads"]).sort(["lead_p", "lead_position"])
    best_lead = lead_df.row(0, named=True)

    locus_id = (
        f"{trait_id}_{study_id}_{ancestry}_"
        f"{chrom}_{locus_start}_{locus_end}"
    )

    # Locus-level HLA/MHC flag.
    # True when the merged locus overlaps chr6:25-34 Mb.
    is_mhc = (
        chrom == MHC_CHROM
        and locus_start <= MHC_END
        and locus_end >= MHC_START
    )
    analysis_group = "special_mhc" if is_mhc else "main_non_mhc"

    all_lead_variant_ids = ",".join(lead_df["lead_variant_id"].to_list())
    all_lead_positions = ",".join(str(x) for x in lead_df["lead_position"].to_list())

    sub = (
        gwas
        .filter(
            (pl.col("chromosome") == chrom)
            & (pl.col("position") >= locus_start)
            & (pl.col("position") <= locus_end)
        )
        .with_columns([
            pl.lit(locus_id).alias("locus_id"),
            pl.lit(trait_id).alias("trait_id"),
            pl.lit(study_id).alias("study_id"),
            pl.lit(ancestry).alias("ancestry"),
            pl.lit(best_lead["lead_variant_id"]).alias("lead_variant_id"),
            pl.lit(int(best_lead["lead_position"])).alias("lead_position"),
            pl.lit(float(best_lead["lead_p"])).alias("lead_p"),
            pl.lit(locus_start).alias("locus_start"),
            pl.lit(locus_end).alias("locus_end"),
            pl.lit(bool(is_mhc)).alias("is_mhc"),
            pl.lit(analysis_group).alias("analysis_group"),
            pl.lit(int(lead_df.height)).alias("n_clump_leads_in_locus"),
            pl.lit(all_lead_variant_ids).alias("all_lead_variant_ids"),
            pl.lit(all_lead_positions).alias("all_lead_positions"),
        ])
    )

    if sub.height >= MIN_VARIANTS_PER_LOCUS:
        assigned.append(sub)
    else:
        print(f"SKIP small locus: {locus_id} n_variants={sub.height}")

if not assigned:
    raise SystemExit("No variants assigned to merged loci.")

out = (
    pl.concat(assigned, how="diagonal_relaxed")
    # Merged intervals should not overlap. This deduplicates only accidental duplicate rows.
    .sort(["locus_id", "position", "p_value"])
    .unique(subset=["locus_id", "plink2_id"], keep="first", maintain_order=True)
    .select([
        "variant_id",
        "plink2_id",
        "rsid",
        "locus_id",
        "trait_id",
        "study_id",
        "ancestry",
        "chromosome",
        "position",
        "other_allele",
        "effect_allele",
        "beta",
        "se",
        "z",
        "eaf",
        "p_value",
        "lead_variant_id",
        "lead_position",
        "lead_p",
        "locus_start",
        "locus_end",
        "is_mhc",
        "analysis_group",
        "n_clump_leads_in_locus",
        "all_lead_variant_ids",
        "all_lead_positions",
    ])
)

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
out.write_parquet(OUT)

out_main = out.filter(pl.col("is_mhc") == False)
out_mhc = out.filter(pl.col("is_mhc") == True)

main_out = Path(str(OUT).replace(".parquet", ".main_non_mhc.parquet"))
mhc_out = Path(str(OUT).replace(".parquet", ".special_mhc.parquet"))

out_main.write_parquet(main_out)
out_mhc.write_parquet(mhc_out)

print("wrote main_non_mhc:", main_out, "rows:", out_main.height, "loci:", out_main["locus_id"].n_unique() if out_main.height else 0)
print("wrote special_mhc:", mhc_out, "rows:", out_mhc.height, "loci:", out_mhc["locus_id"].n_unique() if out_mhc.height else 0)

summary = (
    out.group_by("locus_id")
    .agg([
        pl.first("chromosome").alias("chromosome"),
        pl.min("locus_start").alias("locus_start"),
        pl.max("locus_end").alias("locus_end"),
        pl.first("lead_variant_id").alias("lead_variant_id"),
        pl.first("lead_position").alias("lead_position"),
        pl.first("lead_p").alias("lead_p"),
        pl.first("n_clump_leads_in_locus").alias("n_clump_leads_in_locus"),
        pl.len().alias("n_variants"),
    ])
    .with_columns(
        ((pl.col("n_variants") * pl.col("n_variants") * 8) / (1024**2)).alias("R_float64_MB")
    )
    .sort("n_variants", descending=True)
)

print("shape:", out.shape)
print("n_loci:", out["locus_id"].n_unique())
print(
    summary.select([
        pl.col("n_variants").min().alias("min_n_variants"),
        pl.col("n_variants").median().alias("median_n_variants"),
        pl.col("n_variants").max().alias("max_n_variants"),
        pl.col("R_float64_MB").max().alias("max_R_float64_MB"),
    ])
)
print("top loci:")
print(summary.head(20))
print("wrote:", OUT)