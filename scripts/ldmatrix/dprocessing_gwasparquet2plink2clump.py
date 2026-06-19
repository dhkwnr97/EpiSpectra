from pathlib import Path

import polars as pl

INP = "epispectra_data/processed/gwas/sle_WangYF2021_EAS_harmonized.parquet"
OUT = "epispectra_data/processed/loci/sle_WangYF2021_EAS_gwas_for_plink_clump.tsv"

df = (
    pl.read_parquet(INP)
    .select([
        pl.col("plink2_id").alias("ID"),
        pl.col("p_value").alias("P"),
    ])
    .filter(pl.col("ID").is_not_null() & pl.col("P").is_not_null())
    .unique(subset=["ID"], keep="first")
)

Path(OUT).parent.mkdir(parents=True, exist_ok=True)
df.write_csv(OUT, separator="\t")

print(df.shape)
print("wrote:", OUT)
