import os
import sys
import shlex
import argparse
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cDDPM_v2.config import CONFIG


# =============================================================================
# CONFIGURATION (Keep in sync with run_sensitivity.py)
# =============================================================================
ABLATIONS_ROOT = CONFIG["ablations"]["ablations_dir"]
SENSITIVITY_ROOT = os.path.join(os.path.dirname(ABLATIONS_ROOT), "sensitivity")
RESULTS_DIR = os.path.join(SENSITIVITY_ROOT, "results")

ALL_REGIMES = ["standard", "sparse_view", "degraded", "extreme_wedge", "worst_case"]

STUDY_METADATA = {
    "01_sampler": {
        "default_regimes": ["standard"],
        "reference": "ddpm_1000",
        "variants": ["ddpm_1000", "ddim_500", "ddim_250", "ddim_100", "ddim_50", "ddim_25", "ddim_10"],
    },
    "02_network_size": {
        "default_regimes": ["standard"],
        "reference": "ch_64",
        "variants": ["ch_32", "ch_64", "ch_96"],
    },
    "03_tv_weight": {
        "default_regimes": ["standard", "extreme_wedge"],
        "reference": "tv_1e-3",
        "variants": ["tv_0.0", "tv_1e-4", "tv_1e-3", "tv_1e-2"],
    },
    "04_cfg_scale": {
        "default_regimes": ["standard", "worst_case"],
        "reference": "cfg_1.5",
        "variants": ["cfg_1.0", "cfg_1.25", "cfg_1.5", "cfg_2.0", "cfg_3.0", "cfg_4.0"],
    },
    "05_projector_lambda": {
        "default_regimes": ["standard", "worst_case"],
        "reference": "proj_0.5",
        "variants": ["proj_0.0", "proj_0.1", "proj_0.25", "proj_0.5", "proj_1.0", "proj_2.0"],
    },
}

QUALITY_METRICS = ["psnr", "ssim", "psnr_full", "ssim_full", "r_factor"]
PRIMARY_DISPLAY_METRICS = ["psnr", "ssim", "r_factor"]

HIGHER_IS_BETTER = {
    "psnr": True,
    "ssim": True,
    "psnr_full": True,
    "ssim_full": True,
    "r_factor": False,
}


# =============================================================================
# STATISTICAL HELPERS
# =============================================================================
def holm_bonferroni_correction(p_values):
    """Step-down Holm-Bonferroni correction returning adjusted p-values in original order."""
    p_arr = np.asarray(p_values, dtype=np.float64)
    m = len(p_arr)
    if m == 0:
        return np.array([], dtype=np.float64)

    order = np.argsort(p_arr)
    sorted_p = p_arr[order]
    adjusted_sorted = np.empty(m, dtype=np.float64)

    running_max = 0.0
    for i in range(m):
        adj = (m - i) * sorted_p[i]
        running_max = max(running_max, adj)
        adjusted_sorted[i] = min(1.0, running_max)

    adjusted = np.empty(m, dtype=np.float64)
    adjusted[order] = adjusted_sorted
    return adjusted


def run_paired_wilcoxon(vals_ref, vals_var):
    """Two-sided paired Wilcoxon signed-rank test, safely handling identical arrays."""
    diff = np.asarray(vals_var, dtype=np.float64) - np.asarray(vals_ref, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat, p_val = wilcoxon(vals_var, vals_ref, alternative="two-sided", zero_method="wilcox")
    return float(stat), float(p_val)


# =============================================================================
# PER-STUDY, PER-REGIME ANALYSIS
# =============================================================================
def analyze_study_regime(study_name, regime_name):
    meta = STUDY_METADATA[study_name]
    ref_name = meta["reference"]
    eval_dir = os.path.join(SENSITIVITY_ROOT, study_name, "eval")

    loaded = {}
    summary_rows = []

    for variant_name in meta["variants"]:
        csv_path = os.path.join(eval_dir, f"{variant_name}_{regime_name}_per_sample.csv")
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path).sort_values("sample_idx").reset_index(drop=True)
        loaded[variant_name] = df

        row = {
            "study": study_name,
            "regime": regime_name,
            "variant": variant_name,
            "is_reference": variant_name == ref_name,
            "n_samples": len(df),
        }

        for m in QUALITY_METRICS:
            if m in df.columns:
                row[f"{m}_mean"] = float(df[m].mean())
                row[f"{m}_std"] = float(df[m].std(ddof=1)) if len(df) > 1 else 0.0
                row[f"{m}_median"] = float(df[m].median())

        if "inference_time_sec" in df.columns:
            row["inference_time_sec_mean"] = float(df["inference_time_sec"].mean())
            row["inference_time_sec_std"] = (
                float(df["inference_time_sec"].std(ddof=1)) if len(df) > 1 else 0.0
            )
            row["inference_time_sec_median"] = float(df["inference_time_sec"].median())

        if "peak_vram_mb" in df.columns:
            row["peak_vram_mb_max"] = float(df["peak_vram_mb"].max())
            row["peak_vram_mb_mean"] = float(df["peak_vram_mb"].mean())

        if "num_params_m" in df.columns:
            row["num_params_m"] = float(df["num_params_m"].iloc[0])

        summary_rows.append(row)

    if not summary_rows:
        print(f"[Skip] {study_name} ({regime_name}): no per-sample CSVs found yet.")
        return None

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)

    # Compute speedup_vs_ref if timing was recorded and reference is available
    if "inference_time_sec_mean" in summary_df.columns and ref_name in loaded:
        ref_time = float(loaded[ref_name]["inference_time_sec"].mean())
        summary_df["speedup_vs_ref"] = ref_time / (summary_df["inference_time_sec_mean"] + 1e-12)

    summary_path = os.path.join(RESULTS_DIR, f"{study_name}_{regime_name}_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    # Terminal summary readout
    print(f"\n============================================================")
    print(f"STUDY: {study_name.upper()} | REGIME: {regime_name.upper()} (ref={ref_name})")
    print(f"============================================================")
    display_cols = ["variant", "n_samples"]
    display_cols += [f"{m}_mean" for m in PRIMARY_DISPLAY_METRICS if f"{m}_mean" in summary_df.columns]
    for extra in ["inference_time_sec_mean", "speedup_vs_ref", "peak_vram_mb_max", "num_params_m"]:
        if extra in summary_df.columns:
            display_cols.append(extra)
    print(summary_df[display_cols].to_string(index=False))
    print(f"--> Saved summary: {summary_path}")

    # Paired Wilcoxon tests: every variant vs. reference
    if ref_name not in loaded:
        print(f"[Info] Reference '{ref_name}' not evaluated yet for {study_name} ({regime_name}). Skipping Wilcoxon tests.")
        return summary_df

    other_variants = [v for v in meta["variants"] if v in loaded and v != ref_name]
    if not other_variants:
        print(f"[Info] Need at least 1 non-reference variant in {study_name} ({regime_name}) for Wilcoxon tests.")
        return summary_df

    df_ref = loaded[ref_name]
    stat_rows = []

    for var_name in other_variants:
        df_var = loaded[var_name]
        merged = pd.merge(df_ref, df_var, on="sample_idx", suffixes=("_ref", "_var"))
        if len(merged) == 0:
            print(f"[Warning] No overlapping sample_idx between {ref_name} and {var_name}. Skipping.")
            continue

        for m in QUALITY_METRICS:
            col_ref, col_var = f"{m}_ref", f"{m}_var"
            if col_ref not in merged.columns or col_var not in merged.columns:
                continue

            vals_ref = merged[col_ref].values
            vals_var = merged[col_var].values
            diff = vals_var - vals_ref
            stat, p_val = run_paired_wilcoxon(vals_ref, vals_var)

            mean_diff = float(np.mean(diff))
            improved = (mean_diff > 0) if HIGHER_IS_BETTER[m] else (mean_diff < 0)

            stat_rows.append({
                "study": study_name,
                "regime": regime_name,
                "reference": ref_name,
                "variant": var_name,
                "metric": m,
                "n_paired": len(merged),
                "mean_ref": float(np.mean(vals_ref)),
                "mean_var": float(np.mean(vals_var)),
                "mean_diff_var_minus_ref": mean_diff,
                "median_diff_var_minus_ref": float(np.median(diff)),
                "direction": "improved" if improved else "degraded",
                "wilcoxon_stat": stat,
                "p_value": p_val,
            })

    stats_df = pd.DataFrame(stat_rows)
    stats_df["p_adjusted_holm"] = np.nan

    # Apply Holm-Bonferroni per metric family within this (study, regime)
    for _, sub_idx in stats_df.groupby("metric").groups.items():
        adj_p = holm_bonferroni_correction(stats_df.loc[sub_idx, "p_value"].values)
        stats_df.loc[sub_idx, "p_adjusted_holm"] = adj_p

    stats_df["significant_005"] = stats_df["p_adjusted_holm"] < 0.05

    stats_path = os.path.join(RESULTS_DIR, f"{study_name}_{regime_name}_statistical_tests.csv")
    stats_df.to_csv(stats_path, index=False)

    view = stats_df[stats_df["metric"].isin(PRIMARY_DISPLAY_METRICS)]
    print(f"\nWilcoxon Tests vs. Reference ({ref_name}):")
    print(
        view[
            ["variant", "metric", "mean_diff_var_minus_ref", "direction", "p_adjusted_holm", "significant_005"]
        ].to_string(index=False)
    )
    print(f"--> Saved statistical tests: {stats_path}")

    return summary_df


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 2: Sensitivity Aggregation & Statistical Testing")
    parser.add_argument(
        "--study",
        nargs="+",
        default=["all"],
        help=f"Study name(s) to analyze: {list(STUDY_METADATA.keys())} or 'all' (default: all).",
    )
    parser.add_argument(
        "--regime",
        nargs="+",
        default=None,
        help=f"Optional regime override: {ALL_REGIMES} or 'all' (default: each study's default regimes).",
    )
    return parser.parse_args(argv)


def main(cli_args=None):
    if isinstance(cli_args, str):
        cli_args = shlex.split(cli_args)

    args = parse_args(cli_args)

    if "all" in args.study:
        target_studies = list(STUDY_METADATA.keys())
    else:
        unknown = set(args.study) - set(STUDY_METADATA.keys())
        if unknown:
            raise ValueError(f"Unknown study(ies): {unknown}. Valid: {list(STUDY_METADATA.keys())}")
        target_studies = args.study

    for study_name in target_studies:
        if args.regime is None:
            regimes = STUDY_METADATA[study_name]["default_regimes"]
        elif "all" in args.regime:
            regimes = ALL_REGIMES
        else:
            unknown_r = set(args.regime) - set(ALL_REGIMES)
            if unknown_r:
                raise ValueError(f"Unknown regime(s): {unknown_r}. Valid: {ALL_REGIMES}")
            regimes = args.regime

        for regime_name in regimes:
            analyze_study_regime(study_name, regime_name)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()
    else:

        # STUDY:
        # 01_sampler
        # 02_network_size
        # 03_tv_weight
        # 04_cfg_scale
        # 05_projector_lambda

        main("""
            --study 01_sampler
        """)