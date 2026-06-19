from pathlib import Path

import polars as pl

BASE = Path("epispectra_data/processed/ground_truth/mpravardb_variant_level_anypos")

TRAIN_LABEL = BASE / "ground_truth.variant_level_anypos.trainval_chr1_22_except_8_22.parquet"
TEST_LABEL = BASE / "ground_truth.variant_level_anypos.test_chr8_chr22.parquet"

OUT_DIR = BASE / "alphagenome_track_universes"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
VARIANT_COLS = ["variant_id", "chromosome", "position", "ref", "alt"]

train = pl.read_parquet(TRAIN_LABEL)
test = pl.read_parquet(TEST_LABEL)

train_pos = train.filter(pl.col("label") == 1)
train_neg = train.filter(pl.col("label") == 0)

print("[Input]")
print("train:", train.shape, "pos:", train_pos.height, "neg:", train_neg.height)
print("test:", test.shape, "pos:", int(test["label"].sum()), "neg:", int((test["label"] == 0).sum()))

# ---------------------------------------------------------------------
# Helper: chromosome-stratified negative sampling.
# Reason: preserve chromosome distribution while reducing negative count.
# ---------------------------------------------------------------------
def stratified_sample_negatives(neg_df: pl.DataFrame, n_total: int, seed: int) -> pl.DataFrame:
    chrom_counts = (
        neg_df.group_by("chromosome")
              .agg(pl.len().alias("n_available"))
              .with_columns([
                  (pl.col("n_available") / pl.sum("n_available") * n_total)
                    .round()
                    .cast(pl.Int64)
                    .alias("n_take")
              ])
    )

    sampled_parts = []
    for row in chrom_counts.iter_rows(named=True):
        chrom = row["chromosome"]
        n_take = int(row["n_take"])
        part = neg_df.filter(pl.col("chromosome") == chrom)
        n_take = min(n_take, part.height)
        if n_take > 0:
            sampled_parts.append(part.sample(n=n_take, seed=seed, shuffle=True))

    sampled = pl.concat(sampled_parts, how="vertical") if sampled_parts else neg_df.head(0)

    # Correct small rounding mismatch.
    if sampled.height > n_total:
        sampled = sampled.sample(n=n_total, seed=seed, shuffle=True)
    elif sampled.height < n_total:
        missing = n_total - sampled.height
        extra = (
            neg_df.join(sampled.select("variant_id"), on="variant_id", how="anti")
                  .sample(n=min(missing, neg_df.height - sampled.height), seed=seed + 1, shuffle=True)
        )
        sampled = pl.concat([sampled, extra], how="vertical")

    return sampled.unique(subset=["variant_id"], keep="first")

# ---------------------------------------------------------------------
# Universe A: dev10k train + full test
# 5k positives + 5k negatives from trainval, plus all chr8/22 test.
# ---------------------------------------------------------------------
n_dev_pos = min(5000, train_pos.height)
dev_pos = train_pos.sample(n=n_dev_pos, seed=SEED, shuffle=True)
dev_neg = stratified_sample_negatives(train_neg, n_total=n_dev_pos, seed=SEED)

dev_train = pl.concat([dev_pos, dev_neg], how="vertical").unique(subset=["variant_id"])
dev_all = pl.concat([dev_train, test], how="vertical").unique(subset=["variant_id"])

dev_train_path = OUT_DIR / "variants.dev10k_train_balanced.parquet"
dev_all_path = OUT_DIR / "variants.dev10k_train_balanced_plus_full_chr8_chr22_test.parquet"

dev_train.select(VARIANT_COLS).write_parquet(dev_train_path)
dev_all.select(VARIANT_COLS).write_parquet(dev_all_path)

# ---------------------------------------------------------------------
# Universe B: all train positives + 1:1 stratified negatives + full test.
# ---------------------------------------------------------------------
neg_1to1 = stratified_sample_negatives(train_neg, n_total=train_pos.height, seed=SEED)
train_1to1 = pl.concat([train_pos, neg_1to1], how="vertical").unique(subset=["variant_id"])
all_1to1 = pl.concat([train_1to1, test], how="vertical").unique(subset=["variant_id"])

train_1to1_path = OUT_DIR / "variants.train_allpos_1to1neg.parquet"
all_1to1_path = OUT_DIR / "variants.train_allpos_1to1neg_plus_full_chr8_chr22_test.parquet"

train_1to1.select(VARIANT_COLS).write_parquet(train_1to1_path)
all_1to1.select(VARIANT_COLS).write_parquet(all_1to1_path)

# ---------------------------------------------------------------------
# Summaries
# ---------------------------------------------------------------------
summary = pl.DataFrame([
    {
        "universe": "dev10k_train_balanced",
        "n_variants": dev_train.height,
        "n_train_variants": dev_train.height,
        "n_test_variants_included": 0,
    },
    {
        "universe": "dev10k_train_balanced_plus_full_chr8_chr22_test",
        "n_variants": dev_all.height,
        "n_train_variants": dev_train.height,
        "n_test_variants_included": test.height,
    },
    {
        "universe": "train_allpos_1to1neg",
        "n_variants": train_1to1.height,
        "n_train_variants": train_1to1.height,
        "n_test_variants_included": 0,
    },
    {
        "universe": "train_allpos_1to1neg_plus_full_chr8_chr22_test",
        "n_variants": all_1to1.height,
        "n_train_variants": train_1to1.height,
        "n_test_variants_included": test.height,
    },
])

summary_path = OUT_DIR / "track_universe_summary.tsv"
summary.write_csv(summary_path, separator="\t")

print("\n[Summary]")
print(summary)

print("\n[Wrote]")
for p in [dev_train_path, dev_all_path, train_1to1_path, all_1to1_path, summary_path]:
    print(p)