import argparse
import os
import shutil
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--cache-root", required=True)
parser.add_argument("--delete", action="store_true")
args = parser.parse_args()

root = Path(args.cache_root)

print(f"🔍 Searching root: {root}")
if not root.exists():
    raise SystemExit(f"Root does not exist: {root}")

n_checked = 0
n_removed = 0

for dirpath, dirnames, filenames in os.walk(root):
    is_zarr_store = (
        dirpath.endswith(".zarr")
        or "zarr.json" in filenames
        or ".zarray" in filenames
    )

    if not is_zarr_store:
        continue

    n_checked += 1

    has_v3 = "zarr.json" in filenames
    has_v2 = ".zarray" in filenames

    if not has_v3 and not has_v2:
        print(f"🔥 [Broken] {dirpath}")
        if args.delete:
            shutil.rmtree(dirpath, ignore_errors=True)
            n_removed += 1

print("\n✅ Task Complete!")
print(f"Total zarr store counts: {n_checked}")
print(f"Total deleted broken zarr folder: {n_removed}")