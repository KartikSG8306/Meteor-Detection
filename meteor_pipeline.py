"""Core data loading, cleaning, meteor detection, and sensitivity analysis pipeline."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import find_peaks, peak_widths


@dataclass
class InspectionSummary:
    """Summary of raw dataset inspection and time reconstruction."""

    rows: int
    columns: int
    missing_values: int
    duplicate_rows: int
    constant_columns: dict[str, int | float]
    hourly_wraps: int
    duration_min: float
    sampling_rate_hz: float
    raw_level_mean: float
    raw_level_std: float
    raw_level_min: float
    raw_level_median: float
    raw_level_max: float
    noise_mean: float
    noise_std: float
    noise_before_70m: float
    noise_after_70m: float
    summary_stats_df: pd.DataFrame


def load_and_reconstruct_time(file_path: str) -> tuple[pd.DataFrame, InspectionSummary]:
    """Load raw CSV, inspect data quality, and reconstruct continuous elapsed time."""
    df = pd.read_csv(file_path)

    rows, cols = df.shape
    missing_values = int(df.isna().sum().sum())
    duplicate_rows = int(df.duplicated().sum())

    constant_columns: dict[str, int | float] = {}
    for col in df.columns:
        if df[col].nunique(dropna=False) == 1:
            val = df[col].iloc[0]
            constant_columns[col] = int(val) if np.issubdtype(type(val), np.integer) else float(val)

    # Reconstruct continuous time axis from mm:ss.s (hour is missing and wraps every 60 min)
    extracted = df["Time"].astype(str).str.extract(r"(\d+):(\d+\.\d+)").astype(float)
    sec = (extracted[0] * 60.0 + extracted[1]).to_numpy(copy=True)

    wrap_indices = np.where(np.diff(sec) < -1000.0)[0]
    for idx in wrap_indices:
        sec[idx + 1 :] += 3600.0

    elapsed_sec = sec - sec[0]
    df["t_sec"] = elapsed_sec
    df["t_min"] = elapsed_sec / 60.0

    duration_min = float(df["t_min"].iloc[-1])
    sampling_rate_hz = float(rows / elapsed_sec[-1]) if elapsed_sec[-1] > 0 else 0.0

    noise_before = float(df.loc[df["t_min"] <= 70.0, "Noise"].mean())
    noise_after = float(df.loc[df["t_min"] > 70.0, "Noise"].mean())

    stats_cols = [c for c in ["Level", "Noise", "Frequency", "Bandwidth"] if c in df.columns]
    stats = pd.DataFrame(
        {
            "Mean": df[stats_cols].mean(),
            "Std. deviation": df[stats_cols].std(),
            "Minimum": df[stats_cols].min(),
            "Median (50%)": df[stats_cols].median(),
            "Maximum": df[stats_cols].max(),
        }
    ).T

    summary = InspectionSummary(
        rows=rows,
        columns=cols,
        missing_values=missing_values,
        duplicate_rows=duplicate_rows,
        constant_columns=constant_columns,
        hourly_wraps=int(len(wrap_indices)),
        duration_min=duration_min,
        sampling_rate_hz=sampling_rate_hz,
        raw_level_mean=float(df["Level"].mean()),
        raw_level_std=float(df["Level"].std()),
        raw_level_min=float(df["Level"].min()),
        raw_level_median=float(df["Level"].median()),
        raw_level_max=float(df["Level"].max()),
        noise_mean=float(df["Noise"].mean()),
        noise_std=float(df["Noise"].std()),
        noise_before_70m=noise_before,
        noise_after_70m=noise_after,
        summary_stats_df=stats,
    )
    return df, summary


def run_detection_pipeline(
    df: pd.DataFrame,
    window_size: int = 100,
    k: float = 4.0,
    distance: int = 20,
    drop_duplicates: bool = False,
) -> dict[str, Any]:
    """Run rolling-median baseline removal, MAD thresholding, and peak detection."""
    work_df = df.drop_duplicates().reset_index(drop=True) if drop_duplicates else df

    baseline = (
        work_df["Level"]
        .rolling(window=int(window_size), center=True)
        .median()
        .bfill()
        .ffill()
    )
    residual = work_df["Level"] - baseline

    residual_median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - residual_median)))
    robust_std = 1.4826 * mad
    threshold = float(k) * robust_std

    peaks, properties = find_peaks(residual, height=threshold, distance=int(distance))

    # Measure peak width (at half height above baseline) as an event duration proxy
    if len(peaks) > 0:
        widths_samples, width_heights, left_ips, right_ips = peak_widths(
            residual.to_numpy(), peaks, rel_height=0.5
        )
        t_sec_arr = work_df["t_sec"].to_numpy()
        left_idx = np.clip(np.floor(left_ips).astype(int), 0, len(t_sec_arr) - 1)
        right_idx = np.clip(np.ceil(right_ips).astype(int), 0, len(t_sec_arr) - 1)
        duration_sec = np.maximum(t_sec_arr[right_idx] - t_sec_arr[left_idx], 0.0)
    else:
        widths_samples = np.array([], dtype=float)
        duration_sec = np.array([], dtype=float)

    peak_heights = properties["peak_heights"] if len(peaks) > 0 else np.array([], dtype=float)

    events_df = pd.DataFrame(
        {
            "Sample_Index": peaks,
            "Time_Label": work_df["Time"].iloc[peaks].to_numpy(),
            "Elapsed_Min": work_df["t_min"].iloc[peaks].to_numpy(),
            "Elapsed_Sec": work_df["t_sec"].iloc[peaks].to_numpy(),
            "Level_dB": work_df["Level"].iloc[peaks].to_numpy(),
            "Baseline_dB": baseline.iloc[peaks].to_numpy(),
            "Height_Above_Baseline_dB": peak_heights,
            "Noise_dB": work_df["Noise"].iloc[peaks].to_numpy(),
            "SNR_Approx_dB": work_df["Level"].iloc[peaks].to_numpy() - work_df["Noise"].iloc[peaks].to_numpy(),
            "Width_Samples": widths_samples,
            "Duration_Sec": duration_sec,
        }
    )
    events_df["Inter_Arrival_Sec"] = events_df["Elapsed_Sec"].diff()

    duration_min = float(work_df["t_min"].iloc[-1])
    duration_hr = duration_min / 60.0 if duration_min > 0 else 1.0
    rate_per_hour = float(len(peaks) / duration_hr)

    metrics = {
        "window_size": int(window_size),
        "k": float(k),
        "distance": int(distance),
        "drop_duplicates": bool(drop_duplicates),
        "records_used": int(len(work_df)),
        "meteors_detected": int(len(peaks)),
        "rate_per_hour": rate_per_hour,
        "mad_db": mad,
        "robust_std_db": robust_std,
        "threshold_db": threshold,
        "raw_std_db": float(work_df["Level"].std()),
        "residual_std_db": float(residual.std()),
        "peak_min_db": float(events_df["Height_Above_Baseline_dB"].min()) if len(events_df) else 0.0,
        "peak_median_db": float(events_df["Height_Above_Baseline_dB"].median()) if len(events_df) else 0.0,
        "peak_mean_db": float(events_df["Height_Above_Baseline_dB"].mean()) if len(events_df) else 0.0,
        "peak_max_db": float(events_df["Height_Above_Baseline_dB"].max()) if len(events_df) else 0.0,
        "median_duration_sec": float(events_df["Duration_Sec"].median()) if len(events_df) else 0.0,
    }

    return {
        "df": work_df,
        "baseline": baseline,
        "residual": residual,
        "peaks": peaks,
        "events_df": events_df,
        "metrics": metrics,
    }


def compute_binned_rate(
    events_df: pd.DataFrame,
    duration_min: float,
    bin_minutes: float = 5.0,
) -> pd.DataFrame:
    """Compute meteor detection counts per fixed time interval."""
    edges = np.arange(0.0, duration_min + bin_minutes, bin_minutes)
    if len(edges) < 2:
        edges = np.array([0.0, max(duration_min, bin_minutes)])
    counts, bin_edges = np.histogram(events_df["Elapsed_Min"].to_numpy(), bins=edges)
    centers = (bin_edges[:-1] + bin_edges[1:]) / 2.0
    return pd.DataFrame(
        {
            "Bin_Start_Min": bin_edges[:-1],
            "Bin_End_Min": bin_edges[1:],
            "Bin_Center_Min": centers,
            "Meteors": counts,
        }
    )


def run_sensitivity_analysis(
    df: pd.DataFrame,
    default_window: int = 100,
    default_k: float = 4.0,
    default_distance: int = 20,
) -> dict[str, pd.DataFrame]:
    """Sweep k, minimum distance, and rolling-median window size one parameter at a time."""
    # Precompute baseline once for default_window to speed up k and distance sweeps
    base_default = (
        df["Level"]
        .rolling(window=int(default_window), center=True)
        .median()
        .bfill()
        .ffill()
    )
    sig_default = df["Level"] - base_default
    mad_default = float(np.median(np.abs(sig_default - np.median(sig_default))))
    rs_default = 1.4826 * mad_default

    k_values = [3.0, 3.5, 4.0, 4.5, 5.0, 6.0]
    k_rows = []
    for k_val in k_values:
        thr = k_val * rs_default
        pk, _ = find_peaks(sig_default, height=thr, distance=int(default_distance))
        k_rows.append(
            {
                "Threshold_Multiplier_k": k_val,
                "Threshold_dB": round(thr, 2),
                "Meteors_Detected": int(len(pk)),
            }
        )

    dist_values = [5, 10, 20, 50, 100]
    dist_rows = []
    thr_default = float(default_k) * rs_default
    for dist_val in dist_values:
        pk, _ = find_peaks(sig_default, height=thr_default, distance=dist_val)
        dist_rows.append(
            {
                "Min_Peak_Distance_Readings": dist_val,
                "Approx_Seconds": round(dist_val / 17.26, 2),
                "Meteors_Detected": int(len(pk)),
            }
        )

    win_values = [25, 50, 100, 200, 500]
    win_rows = []
    for win_val in win_values:
        base_w = df["Level"].rolling(window=win_val, center=True).median().bfill().ffill()
        sig_w = df["Level"] - base_w
        rs_w = 1.4826 * float(np.median(np.abs(sig_w - np.median(sig_w))))
        thr_w = float(default_k) * rs_w
        pk, _ = find_peaks(sig_w, height=thr_w, distance=int(default_distance))
        win_rows.append(
            {
                "Baseline_Window_Readings": win_val,
                "Meteors_Detected": int(len(pk)),
                "Robust_Sigma_dB": round(rs_w, 3),
            }
        )

    return {
        "threshold_k": pd.DataFrame(k_rows),
        "distance": pd.DataFrame(dist_rows),
        "window": pd.DataFrame(win_rows),
    }


def _summarize_corr_pairs(pearson_df: pd.DataFrame, spearman_df: pd.DataFrame) -> pd.DataFrame:
    """Extract unique variable pairs ranked by absolute Pearson correlation."""
    cols = list(pearson_df.columns)
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            c1, c2 = cols[i], cols[j]
            r_val = float(pearson_df.loc[c1, c2])
            rho_val = float(spearman_df.loc[c1, c2])
            abs_r = abs(r_val)
            if abs_r >= 0.7:
                strength = "Strong"
            elif abs_r >= 0.4:
                strength = "Moderate"
            elif abs_r >= 0.2:
                strength = "Weak"
            else:
                strength = "Negligible / Orthogonal"
            direction = "Positive" if r_val > 0.05 else ("Negative" if r_val < -0.05 else "Uncorrelated")
            rows.append(
                {
                    "Variable_A": c1,
                    "Variable_B": c2,
                    "Pearson_r": round(r_val, 3),
                    "Spearman_rho": round(rho_val, 3),
                    "Strength": strength,
                    "Direction": direction,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out = out.reindex(out["Pearson_r"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return out


def compute_correlations(result: dict[str, Any], bin_minutes: float = 5.0) -> dict[str, Any]:
    """Compute Pearson & Spearman correlation matrices across full signal, events, and binned rates."""
    work_df = result["df"]
    full_frame = pd.DataFrame(
        {
            "Elapsed_Min": work_df["t_min"],
            "Level_dB": work_df["Level"],
            "Noise_dB": work_df["Noise"],
            "Baseline_dB": result["baseline"],
            "Residual_dB": result["residual"],
            "SNR_Approx_dB": work_df["Level"] - work_df["Noise"],
        }
    )
    full_pearson = full_frame.corr(method="pearson")
    full_spearman = full_frame.corr(method="spearman")

    events_df = result["events_df"]
    event_cols = [
        "Elapsed_Min",
        "Level_dB",
        "Baseline_dB",
        "Height_Above_Baseline_dB",
        "Noise_dB",
        "SNR_Approx_dB",
        "Duration_Sec",
        "Inter_Arrival_Sec",
    ]
    ev_sub = events_df[event_cols] if len(events_df) > 1 else pd.DataFrame(columns=event_cols)
    events_pearson = ev_sub.corr(method="pearson")
    events_spearman = ev_sub.corr(method="spearman")

    # 5-minute binned correlation (does meteor rate relate to noise floor or baseline drift?)
    duration_min = float(work_df["t_min"].iloc[-1])
    edges = np.arange(0.0, duration_min + bin_minutes, bin_minutes)
    if len(edges) < 2:
        edges = np.array([0.0, max(duration_min, bin_minutes)])
    full_frame["Bin"] = pd.cut(full_frame["Elapsed_Min"], bins=edges, include_lowest=True)
    binned_env = (
        full_frame.groupby("Bin", observed=False)
        .agg(
            Bin_Center_Min=("Elapsed_Min", "mean"),
            Mean_Level_dB=("Level_dB", "mean"),
            Mean_Noise_dB=("Noise_dB", "mean"),
            Mean_Baseline_dB=("Baseline_dB", "mean"),
        )
        .reset_index(drop=True)
    )
    rate_df = compute_binned_rate(events_df, duration_min, bin_minutes=bin_minutes)
    binned_df = pd.concat([rate_df[["Meteors"]], binned_env], axis=1).dropna()
    binned_pearson = binned_df.corr(method="pearson")

    return {
        "full_frame": full_frame.drop(columns=["Bin"]),
        "full_pearson": full_pearson,
        "full_spearman": full_spearman,
        "events_pearson": events_pearson,
        "events_spearman": events_spearman,
        "binned_df": binned_df,
        "binned_pearson": binned_pearson,
        "ranked_full_pairs": _summarize_corr_pairs(full_pearson, full_spearman),
        "ranked_event_pairs": _summarize_corr_pairs(events_pearson, events_spearman),
    }


def save_analysis_outputs(
    inspection: InspectionSummary,
    result: dict[str, Any],
    sensitivity: dict[str, pd.DataFrame],
    output_dir: str,
    correlations: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Persist detected meteor events, sensitivity tables, correlations, and summary metrics."""
    os.makedirs(output_dir, exist_ok=True)

    events_path = os.path.join(output_dir, "detected_meteors.csv")
    sens_k_path = os.path.join(output_dir, "sensitivity_threshold.csv")
    sens_d_path = os.path.join(output_dir, "sensitivity_distance.csv")
    sens_w_path = os.path.join(output_dir, "sensitivity_window.csv")
    summary_path = os.path.join(output_dir, "summary_metrics.json")

    result["events_df"].to_csv(events_path, index=False)
    sensitivity["threshold_k"].to_csv(sens_k_path, index=False)
    sensitivity["distance"].to_csv(sens_d_path, index=False)
    sensitivity["window"].to_csv(sens_w_path, index=False)

    saved = {
        "events_csv": events_path,
        "sensitivity_k_csv": sens_k_path,
        "sensitivity_distance_csv": sens_d_path,
        "sensitivity_window_csv": sens_w_path,
        "summary_json": summary_path,
    }

    if correlations is not None:
        corr_full_path = os.path.join(output_dir, "correlation_full.csv")
        corr_events_path = os.path.join(output_dir, "correlation_events.csv")
        correlations["full_pearson"].round(4).to_csv(corr_full_path)
        correlations["events_pearson"].round(4).to_csv(corr_events_path)
        saved["correlation_full_csv"] = corr_full_path
        saved["correlation_events_csv"] = corr_events_path

    payload = {
        "inspection": {
            "rows": inspection.rows,
            "columns": inspection.columns,
            "missing_values": inspection.missing_values,
            "duplicate_rows": inspection.duplicate_rows,
            "constant_columns": inspection.constant_columns,
            "hourly_wraps": inspection.hourly_wraps,
            "duration_min": round(inspection.duration_min, 2),
            "sampling_rate_hz": round(inspection.sampling_rate_hz, 2),
            "raw_level_mean": round(inspection.raw_level_mean, 2),
            "raw_level_std": round(inspection.raw_level_std, 2),
            "noise_before_70m": round(inspection.noise_before_70m, 2),
            "noise_after_70m": round(inspection.noise_after_70m, 2),
        },
        "detection": {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in result["metrics"].items()
        },
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    return saved
