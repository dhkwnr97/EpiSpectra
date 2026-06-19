from pathlib import Path

import polars as pl

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
IN_PARQUET = Path("epispectra_data/interim/parquet/ground_truth/mpravardb_hg38_plus_lifted_hg19.parquet")

OUT_DIR = Path("epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos")
OUT_DIR.mkdir(parents=True, exist_ok=True)

AUTOSOMES = [f"chr{i}" for i in range(1, 23)]
HOLDOUT_CHROMS = ["chr8", "chr22"]
TRAINVAL_CHROMS = [c for c in AUTOSOMES if c not in HOLDOUT_CHROMS]

df = pl.read_parquet(IN_PARQUET)

required = {"variant_id", "label", "chromosome", "position", "ref", "alt"}
missing = sorted(required - set(df.columns))
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# ---------------------------------------------------------------------
# Step 1. Keep canonical autosomes only.
# Reason: current EpiSpectra training/test design is chr1-22 with chr8/22 holdout.
# ---------------------------------------------------------------------
df = (
    df.with_columns([
        pl.col("label").cast(pl.Int8),
        pl.col("chromosome").cast(pl.Utf8),
    ])
    .filter(pl.col("chromosome").is_in(AUTOSOMES))
)

# ---------------------------------------------------------------------
# Step 2. Aggregate row-level MPRA records to one variant-level record.
# Reason: EpiSpectra feature generation is variant-level; duplicated rows
# would overweight repeatedly tested variants and create contradictory labels.
# ---------------------------------------------------------------------
agg_exprs = [
    pl.len().alias("n_source_rows"),
    pl.sum("label").alias("n_positive_rows"),
    (pl.len() - pl.sum("label")).alias("n_negative_rows"),
    pl.n_unique("label").alias("n_unique_labels"),
    pl.min("label").alias("min_row_label"),
    pl.max("label").alias("label"),
    pl.min("pFDR").alias("min_pFDR") if "pFDR" in df.columns else pl.lit(None).alias("min_pFDR"),
    pl.max("abs_mpra_log2_alt_over_ref").alias("max_abs_mpra_log2_alt_over_ref") if "abs_mpra_log2_alt_over_ref" in df.columns else pl.lit(None).alias("max_abs_mpra_log2_alt_over_ref"),
]

optional_join_cols = [
    "biosample",
    "tissue",
    "disease",
    "MPRA_study",
    "source_build",
    "liftover_status",
    "effect_direction",
]

for c in optional_join_cols:
    if c in df.columns:
        agg_exprs.append(
            pl.col(c)
              .drop_nulls()
              .unique()
              .sort()
              .str.join("|")
              .alias(f"{c}s")
        )

variant_df = (
    df.group_by(["variant_id", "chromosome", "position", "ref", "alt"])
      .agg(agg_exprs)
      .with_columns([
          (pl.col("n_unique_labels") > 1).alias("has_conflicting_labels"),
          pl.lit("variant_level_any_positive_max_row_label").alias("source_label_policy"),
          pl.when(pl.col("chromosome").is_in(HOLDOUT_CHROMS))
            .then(pl.lit("test_chr8_chr22"))
            .otherwise(pl.lit("trainval_chr1_22_except_8_22"))
            .alias("split"),
      ])
      .sort(["chromosome", "position", "ref", "alt"])
)

# ---------------------------------------------------------------------
# Step 3. Split into train/validation and final test.
# Reason: chr8/chr22 must not be used in model selection, HPO, calibration,
# or feature selection decisions.
# ---------------------------------------------------------------------
trainval = variant_df.filter(pl.col("chromosome").is_in(TRAINVAL_CHROMS))
test = variant_df.filter(pl.col("chromosome").is_in(HOLDOUT_CHROMS))

variant_cols = ["variant_id", "chromosome", "position", "ref", "alt"]

# ---------------------------------------------------------------------
# Step 4. Write label and variant-universe tables.
# ---------------------------------------------------------------------
train_label_path = OUT_DIR / "ground_truth.variant_level_anypos.trainval_chr1_22_except_8_22.parquet"
test_label_path = OUT_DIR / "ground_truth.variant_level_anypos.test_chr8_chr22.parquet"
train_variant_path = OUT_DIR / "variants.variant_level_anypos.trainval_chr1_22_except_8_22.parquet"
test_variant_path = OUT_DIR / "variants.variant_level_anypos.test_chr8_chr22.parquet"
all_label_path = OUT_DIR / "ground_truth.variant_level_anypos.all_chr1_22.parquet"
summary_path = OUT_DIR / "summary.variant_level_anypos.tsv"

variant_df.write_parquet(all_label_path)
trainval.write_parquet(train_label_path)
test.write_parquet(test_label_path)
trainval.select(variant_cols).write_parquet(train_variant_path)
test.select(variant_cols).write_parquet(test_variant_path)

summary = (
    variant_df.group_by("split")
      .agg([
          pl.len().alias("n_variants"),
          pl.sum("label").alias("n_pos"),
          (pl.len() - pl.sum("label")).alias("n_neg"),
          (pl.sum("label") / pl.len()).alias("pos_rate"),
          pl.sum("has_conflicting_labels").alias("n_conflicting_variants"),
          (pl.sum("has_conflicting_labels") / pl.len()).alias("conflict_rate"),
      ])
      .sort("split")
)

summary.write_csv(summary_path, separator="\t")

print("\n[Summary]")
print(summary)

print("\n[Wrote]")
for p in [
    all_label_path,
    train_label_path,
    test_label_path,
    train_variant_path,
    test_variant_path,
    summary_path,
]:
    print(p)