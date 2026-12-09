import os
import argparse
import numpy as np
import pandas as pd
import sys
import shlex
from scipy.stats import wilcoxon

from cDDPM_v2.config import CONFIG


# =============================================================================
# CONFIGURATION
# =============================================================================
ABLATIONS_ROOT = CONFIG["ablations"]["ablations_dir"]
RESULTS_DIR = os.path.join(ABLATIONS_ROOT, "results")

EXPERIMENT_ORDER = [
    "01_minimal_baseline",
    "02_plus_sirt",
    "03_plus_acq_config",
    "04_plus_uncertainty",
    "05_plus_l1_tv",
    "06_plus_cfg",
    "07_full_system_projector",
]

REGIMES = [
    "standard",
    "sparse_view",
    "degraded",
    "extreme_wedge",
    "worst_case",
]

METRICS = ["psnr", "ssim", "psnr_full", "ssim_full", "r_factor"]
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
    """
    Step-down Holm-Bonferroni correction.
    Returns adjusted p-values in the original order.
    """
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


def run_paired_wilcoxon(vals_a, vals_b):
    """Two-sided paired Wilcoxon signed-rank test, safely handling identical arrays."""
    diff = np.asarray(vals_b, dtype=np.float64) - np.asarray(vals_a, dtype=np.float64)
    if np.allclose(diff, 0.0):
        return 0.0, 1.0
    stat, p_val = wilcoxon(vals_b, vals_a, alternative="two-sided", zero_method="wilcox")
    # stat close to 0 -> significant change, balanced otherwise
    # p_val -> should be less than 0.05 to indicate that the two models are statistically different
    return float(stat), float(p_val)


# =============================================================================
# PER-REGIME AGGREGATION & STATISTICAL TESTING
# =============================================================================
def analyze_regime(regime_name, experiment_names):
    """
    Reads <regime>_per_sample.csv for all available experiments, saves:
      - results/<regime>_summary.csv
      - results/<regime>_statistical_tests.csv
    Returns the summary DataFrame (or None if no data exists for this regime).
    """
    loaded = []
    summary_rows = []

    for exp_name in experiment_names:
        csv_path = os.path.join(
            ABLATIONS_ROOT, exp_name, "eval", f"{regime_name}_per_sample.csv"
        )
        if not os.path.exists(csv_path):
            continue

        df = pd.read_csv(csv_path).sort_values("sample_idx").reset_index(drop=True)
        loaded.append((exp_name, df))

        row = {
            "regime": regime_name,
            "experiment": exp_name,
            "n_samples": len(df),
        }
        for m in METRICS:
            if m in df.columns:
                row[f"{m}_mean"] = float(df[m].mean())
                row[f"{m}_std"] = float(df[m].std(ddof=1)) if len(df) > 1 else 0.0
                row[f"{m}_median"] = float(df[m].median())
        summary_rows.append(row)

    if not summary_rows:
        print(f"[Skip] Regime '{regime_name}': no per-sample CSVs found yet.")
        return None

    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(RESULTS_DIR, f"{regime_name}_summary.csv")
    summary_df.to_csv(summary_path, index=False)

    print(f"\n============================================================")
    print(f"REGIME: {regime_name.upper()} ({len(loaded)} experiments found)")
    print(f"============================================================")
    display_cols = ["experiment", "n_samples"] + [
        f"{m}_mean" for m in PRIMARY_DISPLAY_METRICS if f"{m}_mean" in summary_df.columns
    ]
    print(summary_df[display_cols].to_string(index=False))
    print(f"--> Saved summary: {summary_path}")

    if len(loaded) < 2:
        print(f"[Info] Need at least 2 evaluated experiments in '{regime_name}' for Wilcoxon tests.")
        return summary_df

    # Build comparison pairs: consecutive ladder steps + each step vs. baseline
    pairs = []
    for i in range(1, len(loaded)):
        pairs.append(("consecutive", loaded[i - 1], loaded[i]))

    baseline_item = loaded[0]
    for i in range(2, len(loaded)):
        pairs.append(("vs_baseline", baseline_item, loaded[i]))

    stat_rows = []
    for group_name, (name_a, df_a), (name_b, df_b) in pairs:
        merged = pd.merge(df_a, df_b, on="sample_idx", suffixes=("_a", "_b"))
        if len(merged) == 0:
            print(f"[Warning] No overlapping sample_idx between {name_a} and {name_b}. Skipping.")
            continue

        for m in METRICS:
            col_a, col_b = f"{m}_a", f"{m}_b"
            if col_a not in merged.columns or col_b not in merged.columns:
                continue

            vals_a = merged[col_a].values
            vals_b = merged[col_b].values
            diff = vals_b - vals_a
            stat, p_val = run_paired_wilcoxon(vals_a, vals_b)

            mean_diff = float(np.mean(diff))
            improved = (mean_diff > 0) if HIGHER_IS_BETTER[m] else (mean_diff < 0)

            stat_rows.append({
                "regime": regime_name,
                "comparison_group": group_name,
                "model_a": name_a,
                "model_b": name_b,
                "metric": m,
                "n_paired": len(merged),
                "mean_a": float(np.mean(vals_a)),
                "mean_b": float(np.mean(vals_b)),
                "mean_diff_b_minus_a": mean_diff,
                "median_diff_b_minus_a": float(np.median(diff)),
                "direction": "improved" if improved else "degraded",
                "wilcoxon_stat": stat,
                "p_value": p_val,
            })

    stats_df = pd.DataFrame(stat_rows)
    stats_df["p_adjusted_holm"] = np.nan

    # Apply Holm-Bonferroni per (comparison_group, metric) family
    for (_, _), sub_idx in stats_df.groupby(["comparison_group", "metric"]).groups.items():
        adj_p = holm_bonferroni_correction(stats_df.loc[sub_idx, "p_value"].values)
        stats_df.loc[sub_idx, "p_adjusted_holm"] = adj_p

    stats_df["significant_005"] = stats_df["p_adjusted_holm"] < 0.05

    stats_path = os.path.join(RESULTS_DIR, f"{regime_name}_statistical_tests.csv")
    stats_df.to_csv(stats_path, index=False)

    # Print consecutive comparisons for primary metrics
    consec_view = stats_df[
        (stats_df["comparison_group"] == "consecutive")
        & (stats_df["metric"].isin(PRIMARY_DISPLAY_METRICS))
    ]
    print(f"\nConsecutive Step Wilcoxon Tests ({regime_name}):")
    print(
        consec_view[
            ["model_a", "model_b", "metric", "mean_diff_b_minus_a", "p_adjusted_holm", "significant_005"]
        ].to_string(index=False)
    )
    print(f"--> Saved statistical tests: {stats_path}")

    return summary_df


# =============================================================================
# CLI ENTRYPOINT
# =============================================================================
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Phase 2: Ablation Aggregation & Statistical Testing")
    parser.add_argument(
        "--regime",
        nargs="+",
        default=["all"],
        help=f"Regime(s) to analyze: {REGIMES} or 'all' (default: all).",
    )
    parser.add_argument(
        "--exp",
        nargs="+",
        default=None,
        help="Optional subset of experiment names in desired comparison order.",
    )
    return parser.parse_args(argv)


def main(cli_args=None):

    if isinstance(cli_args, str):
        cli_args = shlex.split(cli_args)

    args = parse_args(cli_args)

    if "all" in args.regime:
        target_regimes = REGIMES
    else:
        unknown = set(args.regime) - set(REGIMES)
        if unknown:
            raise ValueError(f"Unknown regime(s): {unknown}. Valid: {REGIMES}")
        target_regimes = args.regime

    experiment_names = args.exp if args.exp is not None else EXPERIMENT_ORDER

    all_summaries = []
    for regime_name in target_regimes:
        df_sum = analyze_regime(regime_name, experiment_names)
        if df_sum is not None:
            all_summaries.append(df_sum)

    if len(all_summaries) > 1:
        combined = pd.concat(all_summaries, ignore_index=True)
        combined_path = os.path.join(RESULTS_DIR, "cross_regime_summary.csv")
        combined.to_csv(combined_path, index=False)
        print(f"\n--> Saved cross-regime master summary: {combined_path}")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main()  # Terminal arguments provided
    else:
        main("""
            --regime all
        """)

        # main("--regime standard")
        #
        # main("""
        #     --regime standard worst_case
        #     --exp 05_plus_l1_tv_no_cfg 06_plus_cfg 07_full_system_projector
        # """)