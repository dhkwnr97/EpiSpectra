from pathlib import Path

import polars as pl

INP = "epispectra_data/processed/locus_mapping.parquet"
OUT = "epispectra_data/processed/filt_variants/locus_mapping_broad_top30_cap5k.parquet"

TOP_K_PER_LOCUS = 30
SUGGESTIVE_P = 1e-4
MAX_TOTAL = 5000

df = pl.read_parquet(INP)

required = {
    "variant_id",
    "locus_id",
    "chromosome",
    "position",
    "other_allele",
    "effect_allele",
    "p_value",
    "lead_variant_id",
}
missing = required - set(df.columns)
if missing:
    raise SystemExit(f"Missing columns: {sorted(missing)}")

# 1) Always keep clump lead variants.
lead = df.filter(pl.col("variant_id") == pl.col("lead_variant_id"))

# 2) Keep suggestive variants inside mapped loci.
suggestive = df.filter(pl.col("p_value") <= SUGGESTIVE_P)

# 3) Keep top-K variants per locus by association strength.
topk = (
    df
    .sort(["locus_id", "p_value"])
    .group_by("locus_id", maintain_order=True)
    .head(TOP_K_PER_LOCUS)
)

# 4) Union, de-duplicate, then global cap by p-value.
out = (
    pl.concat([lead, suggestive, topk], how="diagonal_relaxed")
    .unique(subset=["variant_id"], keep="first")
    .sort("p_value")
    .head(MAX_TOTAL)
)

# Keep canonical useful columns when present.
preferred_cols = [
    "variant_id",
    "plink2_id",
    "rsid",
    "locus_id",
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
    "locus_start",
    "locus_end",
]
out = out.select([c for c in preferred_cols if c in out.columns])

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
out.write_parquet(OUT)

print("input rows:", df.height)
print("input loci:", df["locus_id"].n_unique())
print("output rows:", out.height)
print("output loci:", out["locus_id"].n_unique())
print("min p:", out["p_value"].min())
print("max p:", out["p_value"].max())
print("median variants per locus:")
print(
    out.group_by("locus_id")
    .len()
    .select([
        pl.col("len").min().alias("min"),
        pl.col("len").median().alias("median"),
        pl.col("len").max().alias("max"),
    ])
)
print("wrote:", OUT)
