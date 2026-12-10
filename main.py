"""CLI entrypoint for Meteor Detection Using Radio Signal Analysis."""

from __future__ import annotations

import argparse
import os

from meteor_pipeline import (
    compute_binned_rate,
    compute_correlations,
    load_and_reconstruct_time,
    run_detection_pipeline,
    run_sensitivity_analysis,
    save_analysis_outputs,
)
from visualizations import generate_all_report_figures


def detect_meteors(
    file_path: str,
    window_size: int = 100,
    k: float = 4.0,
    distance: int = 20,
    drop_duplicates: bool = False,
    save_outputs: bool = True,
    generate_plots: bool = True,
    output_dir: str | None = None,
) -> int:
    """Run the full meteor detection pipeline, print report summaries, and export artifacts."""
    print("Reading and inspecting data...")
    df, inspection = load_and_reconstruct_time(file_path)

    print("\n" + "=" * 56)
    print("DATASET OVERVIEW & DATA CLEANING SUMMARY")
    print("=" * 56)
    print(f"Records x Columns       : {inspection.rows:,} x {inspection.columns}")
    print(f"Missing Values          : {inspection.missing_values}")
    print(f"Exact Duplicate Rows    : {inspection.duplicate_rows} ({inspection.duplicate_rows / inspection.rows * 100:.2f}%)")
    print(f"Constant Columns        : {inspection.constant_columns}")
    print(f"Hourly Time Wraps Fixed : {inspection.hourly_wraps} -> {inspection.duration_min:.2f} min (~{inspection.duration_min / 60:.1f} h)")
    print(f"Sampling Rate           : ~{inspection.sampling_rate_hz:.1f} readings/sec")
    print(f"Noise Floor Shift       : {inspection.noise_before_70m:.2f} dB (<=70m) -> {inspection.noise_after_70m:.2f} dB (>70m)")

    result = run_detection_pipeline(
        df,
        window_size=window_size,
        k=k,
        distance=distance,
        drop_duplicates=drop_duplicates,
    )
    m = result["metrics"]

    # Check duplicate sensitivity exactly as documented in the report
    dup_check = run_detection_pipeline(
        df,
        window_size=window_size,
        k=k,
        distance=distance,
        drop_duplicates=not drop_duplicates,
    )

    print("\n" + "=" * 56)
    print("DETECTION RESULTS & CLEANING IMPACT")
    print("=" * 56)
    print(f"Total number of meteors detected : {m['meteors_detected']}")
    print(f"Detection Rate                   : ~{m['rate_per_hour']:.1f} meteors/hour")
    print(f"Raw Level Std Dev                : {m['raw_std_db']:.2f} dB -> Residual Std Dev: {m['residual_std_db']:.2f} dB")
    print(f"Robust Std Dev (1.4826 * MAD)    : {m['robust_std_db']:.2f} dB (MAD = {m['mad_db']:.3f} dB)")
    print(f"Detection Threshold (k={k:g})      : {m['threshold_db']:.2f} dB above baseline")
    print(
        f"Peak Height (min/med/mean/max)   : "
        f"{m['peak_min_db']:.2f} / {m['peak_median_db']:.2f} / {m['peak_mean_db']:.2f} / {m['peak_max_db']:.2f} dB"
    )
    print(f"Duplicate-drop Sensitivity       : {m['meteors_detected']} vs {dup_check['metrics']['meteors_detected']} detections")

    top5 = result["events_df"].sort_values("Height_Above_Baseline_dB", ascending=False).head(5).copy()
    top5.insert(0, "Rank", range(1, len(top5) + 1))
    print("\n" + "=" * 56)
    print("STRONGEST DETECTED EVENTS (TOP 5)")
    print("=" * 56)
    print(
        top5[["Rank", "Elapsed_Min", "Level_dB", "Height_Above_Baseline_dB", "Duration_Sec"]]
        .round({"Elapsed_Min": 1, "Level_dB": 2, "Height_Above_Baseline_dB": 2, "Duration_Sec": 2})
        .to_string(index=False)
    )

    sensitivity = run_sensitivity_analysis(
        df,
        default_window=window_size,
        default_k=k,
        default_distance=distance,
    )
    print("\n" + "=" * 56)
    print("SENSITIVITY ANALYSIS")
    print("=" * 56)
    print("\n-- Effect of Threshold Multiplier (k) --")
    print(sensitivity["threshold_k"].to_string(index=False))
    print("\n-- Effect of Minimum Peak Distance --")
    print(sensitivity["distance"].to_string(index=False))
    print("\n-- Effect of Rolling-Median Window Size --")
    print(sensitivity["window"].to_string(index=False))

    correlations = compute_correlations(result, bin_minutes=5.0)
    print("\n" + "=" * 56)
    print("CORRELATION ANALYSIS (TOP FULL-SIGNAL & EVENT PAIRS)")
    print("=" * 56)
    print("\n-- Full Signal Recording (324,148 readings) --")
    print(correlations["ranked_full_pairs"].head(6).to_string(index=False))
    print("\n-- Detected Meteor Events --")
    print(correlations["ranked_event_pairs"].head(6).to_string(index=False))

    base_out = output_dir or os.path.join(os.path.dirname(os.path.abspath(file_path)), "outputs")
    if save_outputs:
        saved_files = save_analysis_outputs(
            inspection, result, sensitivity, base_out, correlations=correlations
        )
        print(f"\nSaved tabular/JSON outputs to: {base_out}")
        for name, path in saved_files.items():
            print(f"  - {name}: {os.path.basename(path)}")

    if generate_plots:
        rate_df = compute_binned_rate(result["events_df"], inspection.duration_min, bin_minutes=5.0)
        fig_dir = os.path.join(base_out, "figures")
        saved_figs = generate_all_report_figures(
            result, rate_df, sensitivity, fig_dir, correlations=correlations
        )
        print(f"\nGenerated {len(saved_figs)} report figures in: {fig_dir}")

    return int(m["meteors_detected"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Meteor Detection Using Radio Signal Analysis")
    parser.add_argument("--data", default=None, help="Path to data.csv")
    parser.add_argument("--window", type=int, default=100, help="Rolling median window size (readings)")
    parser.add_argument("--k", type=float, default=4.0, help="MAD threshold multiplier k")
    parser.add_argument("--distance", type=int, default=20, help="Minimum peak distance (readings)")
    parser.add_argument("--drop-duplicates", action="store_true", help="Drop exact duplicate rows before detection")
    parser.add_argument("--no-plots", action="store_true", help="Skip saving PNG figures")
    parser.add_argument("--no-export", action="store_true", help="Skip saving CSV/JSON outputs")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_path = args.data or os.path.join(current_dir, "data.csv")
    detect_meteors(
        file_path=file_path,
        window_size=args.window,
        k=args.k,
        distance=args.distance,
        drop_duplicates=args.drop_duplicates,
        save_outputs=not args.no_export,
        generate_plots=not args.no_plots,
    )
