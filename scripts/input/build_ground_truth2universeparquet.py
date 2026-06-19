from pathlib import Path

import polars as pl

labels_path = Path("epispectra_data/processed/labels/ground_truth.mpravardb_ms_mpra.train_calibration.parquet")
out_path = Path("epispectra_data/processed/variants/universe.mpravardb_ms_mpra.train_calibration.parquet")
out_path.parent.mkdir(parents=True, exist_ok=True)

df = pl.read_parquet(labels_path)

required = ["variant_id", "chromosome", "position", "ref", "alt"]
missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

universe = (
    df.select(required)
      .unique(subset=["variant_id"])
      .sort(["chromosome", "position", "ref", "alt"])
)

universe.write_parquet(out_path)
print("wrote:", out_path)
print("rows:", universe.height)