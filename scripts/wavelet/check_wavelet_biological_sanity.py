import re
from pathlib import Path

import numpy as np
import polars as pl
import pywt

GPW = Path("epispectra_data/processed/wavelet/gpw.parquet")
AGW = Path("epispectra_data/processed/wavelet/agw.parquet")

SAFE_ZERO_EPS = 1e-12
DOMINANT_SCALE_HIGH = {8, 9}


def print_header(title: str):
    print("\n" + "=" * 100)
    print(title)
    print("=" * 100)


def load_parquet(path: Path, name: str) -> pl.DataFrame | None:
    if not path.exists():
        print(f"[MISSING] {name}: {path}")
        return None
    df = pl.read_parquet(path)
    print(f"[LOAD] {name}: {path}")
    print(f"       shape = {df.shape}")
    return df


def basic_missingness(df: pl.DataFrame, name: str):
    print_header(f"{name} | Basic missingness / finite sanity")

    numeric_cols = [
        c for c, dt in zip(df.columns, df.dtypes)
        if dt in {
            pl.Float32, pl.Float64,
            pl.Int8, pl.Int16, pl.Int32, pl.Int64,
            pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64,
        }
    ]

    if not numeric_cols:
        print("[WARN] No numeric columns found.")
        return

    rows = []
    n = df.height

    for c in numeric_cols:
        s = df[c]
        null_frac = s.null_count() / max(n, 1)

        try:
            vals = s.cast(pl.Float64).to_numpy()
            finite = np.isfinite(vals)
            nonfinite_frac = 1.0 - finite.mean() if vals.size else np.nan
            finite_vals = vals[finite]
            if finite_vals.size:
                std = float(np.std(finite_vals))
                minv = float(np.min(finite_vals))
                maxv = float(np.max(finite_vals))
                zero_frac = float(np.mean(np.abs(finite_vals) <= SAFE_ZERO_EPS))
            else:
                std = minv = maxv = zero_frac = np.nan
        except Exception:
            nonfinite_frac = std = minv = maxv = zero_frac = np.nan

        rows.append((c, null_frac, nonfinite_frac, zero_frac, std, minv, maxv))

    out = (
        pl.DataFrame(
            rows,
            schema=[
                "column", "null_frac", "nonfinite_frac",
                "near_zero_frac", "std", "min", "max"
            ],
            orient="row",
        )
        .with_columns([
            (pl.col("null_frac") >= 0.95).alias("mostly_null"),
            (pl.col("near_zero_frac") >= 0.95).alias("mostly_zero"),
            (pl.col("std") <= 1e-12).alias("constant_or_near_constant"),
        ])
        .sort(["mostly_null", "mostly_zero", "constant_or_near_constant", "null_frac"], descending=True)
    )

    print(out.head(40))
    print("\n[SUMMARY]")
    print(
        out.select([
            pl.len().alias("n_numeric_cols"),
            pl.col("mostly_null").sum().alias("mostly_null_cols_ge_95pct"),
            pl.col("mostly_zero").sum().alias("mostly_zero_cols_ge_95pct"),
            pl.col("constant_or_near_constant").sum().alias("constant_or_near_constant_cols"),
        ])
    )


def dominant_scale_qc(df: pl.DataFrame, name: str):
    print_header(f"{name} | Dominant-scale sanity")

    dom_cols = [c for c in df.columns if "dominant_scale" in c]
    if not dom_cols:
        print("[WARN] No dominant_scale columns found.")
        return

    for c in dom_cols:
        print(f"\n--- {c} ---")
        tab = (
            df
            .select(pl.col(c))
            .drop_nulls()
            .group_by(c)
            .len()
            .sort(c)
            .with_columns((pl.col("len") / pl.col("len").sum()).alias("frac"))
        )
        print(tab)

        if tab.height > 0:
            high_frac = (
                tab
                .filter(pl.col(c).is_in(list(DOMINANT_SCALE_HIGH)))
                .select(pl.col("frac").sum())
                .item()
            )
            max_frac = tab.select(pl.col("frac").max()).item()
            print(f"[QC] high_scale_8_9_frac = {high_frac:.3f}")
            print(f"[QC] max_single_scale_frac = {max_frac:.3f}")

            if high_frac >= 0.70:
                print("[FLAG] Dominant scale heavily concentrated at 8/9 -> coarse-scale boundary artifact risk.")
            if max_frac >= 0.90:
                print("[FLAG] Dominant scale almost single-valued -> feature may be biologically uninformative.")


def energy_scale_qc(df: pl.DataFrame, name: str):
    print_header(f"{name} | Energy-scale sanity")

    energy_cols = [c for c in df.columns if re.search(r"energy.*scale|energy_scale", c)]
    if not energy_cols:
        print("[WARN] No energy scale columns found.")
        return

    # Extract scale number.
    parsed = []
    for c in energy_cols:
        m = re.search(r"scale[_-]?(\d+)", c)
        if m:
            parsed.append((c, int(m.group(1))))

    if not parsed:
        print("[WARN] Energy columns found, but scale number could not be parsed.")
        print(energy_cols[:30])
        return

    rows = []
    for c, j in parsed:
        vals = df[c].cast(pl.Float64).to_numpy()
        vals = vals[np.isfinite(vals)]
        if vals.size == 0:
            rows.append((c, j, np.nan, np.nan, np.nan, np.nan, np.nan))
            continue
        rows.append((
            c, j,
            float(np.mean(vals)),
            float(np.median(vals)),
            float(np.std(vals)),
            float(np.mean(np.abs(vals) <= SAFE_ZERO_EPS)),
            float(np.quantile(vals, 0.99)),
        ))

    out = (
        pl.DataFrame(
            rows,
            schema=["column", "scale", "mean", "median", "std", "near_zero_frac", "q99"],
            orient="row",
        )
        .sort(["scale", "column"])
    )

    print(out)

    print("\n[By scale aggregate]")
    agg = (
        out.group_by("scale")
        .agg([
            pl.col("mean").mean().alias("mean_of_means"),
            pl.col("median").mean().alias("mean_of_medians"),
            pl.col("near_zero_frac").mean().alias("mean_near_zero_frac"),
            pl.col("q99").mean().alias("mean_q99"),
            pl.len().alias("n_cols"),
        ])
        .sort("scale")
    )
    print(agg)

    high = agg.filter(pl.col("scale").is_in([8, 9]))
    lowmid = agg.filter(pl.col("scale").is_in([1, 2, 3, 4, 5, 6]))

    if high.height and lowmid.height:
        high_mean = high.select(pl.col("mean_of_means").mean()).item()
        lowmid_mean = lowmid.select(pl.col("mean_of_means").mean()).item()
        ratio = high_mean / (lowmid_mean + SAFE_ZERO_EPS)
        print(f"\n[QC] mean_energy_high_scale_8_9 / mean_energy_scale_1_6 = {ratio:.3g}")
        if ratio > 10:
            print("[FLAG] High-scale energy dominates by >10x -> possible boundary/coarse artifact.")
        elif ratio < 1e-3:
            print("[FLAG] High-scale energy nearly absent -> level 8/9 may be useless or all-NaN/zero.")


def nan_reason_qc(df: pl.DataFrame, name: str):
    print_header(f"{name} | nan_reason / failure-mode sanity")

    reason_cols = [c for c in df.columns if "nan_reason" in c or "reason" in c]
    if not reason_cols:
        print("[INFO] No nan_reason-like columns found.")
        return

    for c in reason_cols:
        print(f"\n--- {c} ---")
        try:
            tab = (
                df
                .select(pl.col(c).cast(pl.Utf8))
                .fill_null("NULL")
                .group_by(c)
                .len()
                .sort("len", descending=True)
                .with_columns((pl.col("len") / pl.col("len").sum()).alias("frac"))
            )
            print(tab)
            bad_frac = (
                tab
                .filter(~pl.col(c).is_in(["null", "NULL", "None", ""]))
                .select(pl.col("frac").sum())
                .item()
            )
            if bad_frac >= 0.50:
                print("[FLAG] >=50% rows have non-null failure reason -> many wavelet features may be unusable.")
        except Exception as e:
            print(f"[WARN] Could not summarize {c}: {e}")


def gpw_specific_qc(df: pl.DataFrame):
    print_header("GPW-specific biological sanity")

    if "locus_id" in df.columns:
        locus_tab = (
            df.group_by("locus_id")
            .len()
            .select([
                pl.len().alias("n_loci"),
                pl.col("len").min().alias("min_rows_per_locus"),
                pl.col("len").median().alias("median_rows_per_locus"),
                pl.col("len").max().alias("max_rows_per_locus"),
            ])
        )
        print("[Locus row count]")
        print(locus_tab)

    perm_cols = [c for c in df.columns if "permutation" in c or "null_escape" in c]
    if perm_cols:
        print("\n[Permutation-null columns]")
        for c in perm_cols:
            print(f"\n--- {c} ---")
            try:
                print(
                    df.select(pl.col(c))
                    .fill_null(False)
                    .group_by(c)
                    .len()
                    .sort(c)
                    .with_columns((pl.col("len") / pl.col("len").sum()).alias("frac"))
                )
            except Exception:
                print(df.select(pl.col(c)).describe())

    density_cols = [c for c in df.columns if "density" in c]
    if density_cols:
        print("\n[SNP-density columns]")
        for c in density_cols:
            print(f"\n--- {c} ---")
            print(df.select(pl.col(c)).describe())


def agw_specific_qc(df: pl.DataFrame):
    print_header("AGW-specific biological sanity")

    total_cols = [c for c in df.columns if "total_perturbation" in c]
    if total_cols:
        rows = []
        for c in total_cols:
            vals = df[c].cast(pl.Float64).to_numpy()
            vals = vals[np.isfinite(vals)]
            if vals.size == 0:
                rows.append((c, np.nan, np.nan, np.nan, np.nan))
            else:
                rows.append((
                    c,
                    float(np.mean(np.abs(vals) <= SAFE_ZERO_EPS)),
                    float(np.median(vals)),
                    float(np.quantile(vals, 0.95)),
                    float(np.max(vals)),
                ))
        out = pl.DataFrame(
            rows,
            schema=["column", "near_zero_frac", "median", "q95", "max"],
            orient="row",
        ).sort("near_zero_frac", descending=True)
        print("[Total perturbation sanity]")
        print(out)

        if out.filter(pl.col("near_zero_frac") >= 0.95).height > 0:
            print("[FLAG] Some modalities have >=95% near-zero total perturbation -> biologically weak/degenerate AGW signal.")

    modality_candidates = sorted(set(
        re.findall(r"agw__([^_]+(?:_[^_]+)*)__", " ".join(df.columns))
    ))
    print(f"\n[Detected AGW modality-like prefixes] {modality_candidates}")


def pywavelets_safe_level_report():
    print_header("PyWavelets safe-level reference")

    w = pywt.Wavelet("db4")
    for n in [512, 1000, 1024]:
        safe = pywt.dwt_max_level(n, w.dec_len)
        print({
            "signal_len": n,
            "wavelet": "db4",
            "filter_len": w.dec_len,
            "safe_max_level": safe,
            "requested_level_in_blueprint": 9,
            "interpretation": "requested > safe -> boundary-effect warning expected" if safe < 9 else "requested <= safe"
        })


def final_red_flags(df: pl.DataFrame, name: str):
    print_header(f"{name} | Crude red-flag score")

    score = 0
    reasons = []

    numeric_cols = [
        c for c, dt in zip(df.columns, df.dtypes)
        if dt in {pl.Float32, pl.Float64, pl.Int32, pl.Int64, pl.UInt32, pl.UInt64}
    ]

    if numeric_cols:
        mostly_bad = 0
        for c in numeric_cols:
            vals = df[c].cast(pl.Float64).to_numpy()
            finite = np.isfinite(vals)
            if vals.size == 0 or finite.mean() < 0.5:
                mostly_bad += 1
                continue
            fv = vals[finite]
            if np.mean(np.abs(fv) <= SAFE_ZERO_EPS) >= 0.95 or np.std(fv) <= 1e-12:
                mostly_bad += 1

        frac_bad = mostly_bad / max(len(numeric_cols), 1)
        if frac_bad >= 0.5:
            score += 2
            reasons.append(f">=50% numeric columns are mostly zero/nonfinite/constant ({frac_bad:.2%})")
        elif frac_bad >= 0.25:
            score += 1
            reasons.append(f">=25% numeric columns are mostly zero/nonfinite/constant ({frac_bad:.2%})")

    dom_cols = [c for c in df.columns if "dominant_scale" in c]
    for c in dom_cols:
        tab = (
            df.select(pl.col(c))
            .drop_nulls()
            .group_by(c)
            .len()
            .with_columns((pl.col("len") / pl.col("len").sum()).alias("frac"))
        )
        if tab.height:
            high_frac = (
                tab.filter(pl.col(c).is_in([8, 9]))
                .select(pl.col("frac").sum())
                .item()
            )
            max_frac = tab.select(pl.col("frac").max()).item()
            if high_frac >= 0.70:
                score += 1
                reasons.append(f"{c}: scale 8/9 fraction >=70% ({high_frac:.2%})")
            if max_frac >= 0.90:
                score += 1
                reasons.append(f"{c}: one dominant scale >=90% ({max_frac:.2%})")

    print(f"[RED_FLAG_SCORE] {score}")
    if score == 0:
        print("[ROUGH_CALL] No obvious gross artifact from this quick scan.")
    elif score <= 2:
        print("[ROUGH_CALL] Mild/moderate concern. Use with sensitivity checks.")
    elif score <= 4:
        print("[ROUGH_CALL] Strong concern. Avoid biological interpretation until corrected/audited.")
    else:
        print("[ROUGH_CALL] Very strong concern. Likely biologically uninformative or artifact-dominated.")

    if reasons:
        print("\nReasons:")
        for r in reasons:
            print(f" - {r}")


def main():
    pywavelets_safe_level_report()

    gpw = load_parquet(GPW, "GPW")
    if gpw is not None:
        basic_missingness(gpw, "GPW")
        nan_reason_qc(gpw, "GPW")
        dominant_scale_qc(gpw, "GPW")
        energy_scale_qc(gpw, "GPW")
        gpw_specific_qc(gpw)
        final_red_flags(gpw, "GPW")

    agw = load_parquet(AGW, "AGW")
    if agw is not None:
        basic_missingness(agw, "AGW")
        nan_reason_qc(agw, "AGW")
        dominant_scale_qc(agw, "AGW")
        energy_scale_qc(agw, "AGW")
        agw_specific_qc(agw)
        final_red_flags(agw, "AGW")


if __name__ == "__main__":
    main()
