"""Publication-quality visualizations matching the DAV report and presentation."""

from __future__ import annotations

import os
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import pearsonr, spearmanr

NAVY = "#1f4e78"
CRIMSON = "#c0392b"
AMBER = "#d68910"
TEAL = "#0e7c7b"


def _style_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fig1_raw_signal(df: pd.DataFrame) -> plt.Figure:
    """Figure 1: Raw received signal level over the full recording."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.plot(df["t_min"], df["Level"], color=NAVY, linewidth=0.25)
    ax.set_title("Raw received signal level (full recording)")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Level (dB)")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig2_distributions(df: pd.DataFrame) -> plt.Figure:
    """Figure 2: Distributions of Level and Noise."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=150)

    ax1.hist(df["Level"], bins=60, color=NAVY, edgecolor="none")
    ax1.set_title("Distribution of Level")
    ax1.set_xlabel("Level (dB)")
    ax1.set_ylabel("Count")
    _style_ax(ax1)

    ax2.hist(df["Noise"], bins=60, color=AMBER, edgecolor="none")
    ax2.set_title("Distribution of Noise")
    ax2.set_xlabel("Noise (dB)")
    _style_ax(ax2)

    fig.tight_layout()
    return fig


def fig3_baseline_zoom(
    df: pd.DataFrame,
    baseline: pd.Series,
    window_size: int = 100,
    start_min: float = 121.0,
    end_min: float = 124.0,
) -> plt.Figure:
    """Figure 3: Signal and rolling-median baseline (zoomed segment)."""
    mask = (df["t_min"] >= start_min) & (df["t_min"] <= end_min)
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.plot(df.loc[mask, "t_min"], df.loc[mask, "Level"], color=NAVY, linewidth=0.8, label="Level")
    ax.plot(
        df.loc[mask, "t_min"],
        baseline.loc[mask],
        color=CRIMSON,
        linewidth=1.8,
        label=f"Rolling median baseline (w={window_size})",
    )
    ax.set_title("Signal and rolling-median baseline (zoomed segment)")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Level (dB)")
    ax.legend(frameon=False, loc="upper right")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig4_residual_hist(residual: pd.Series, threshold: float) -> plt.Figure:
    """Figure 4: Residual signal and adaptive detection threshold (log scale)."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.hist(residual, bins=100, color=NAVY, log=True, edgecolor="none")
    ax.axvline(threshold, color=CRIMSON, linestyle="--", linewidth=1.6, label=f"Threshold = {threshold:.2f} dB")
    ax.set_title("Residual signal and adaptive detection threshold")
    ax.set_xlabel("Signal minus baseline (dB)")
    ax.set_ylabel("Count (log)")
    ax.legend(frameon=False, loc="upper right")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig5_detections_full(
    df: pd.DataFrame,
    residual: pd.Series,
    peaks: np.ndarray,
    threshold: float,
) -> plt.Figure:
    """Figure 5: All detected meteor peaks across the full recording."""
    fig, ax = plt.subplots(figsize=(10.5, 3.8), dpi=150)
    ax.plot(df["t_min"], residual, color=NAVY, linewidth=0.25)
    if len(peaks) > 0:
        ax.plot(
            df["t_min"].iloc[peaks],
            residual.iloc[peaks],
            "v",
            color=CRIMSON,
            markersize=4,
            label=f"Detected meteors ({len(peaks)})",
        )
    ax.axhline(threshold, color=AMBER, linestyle="--", linewidth=1.3, label="Threshold")
    ax.set_title("Meteor detections across the recording")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Signal (dB above baseline)")
    ax.legend(frameon=False, loc="upper center", ncol=2)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig6_detections_zoom(
    df: pd.DataFrame,
    residual: pd.Series,
    peaks: np.ndarray,
    threshold: float,
    start_min: float = 161.0,
    end_min: float = 163.5,
) -> plt.Figure:
    """Figure 6: Detected meteor peaks in a zoomed segment."""
    mask = (df["t_min"] >= start_min) & (df["t_min"] <= end_min)
    t_vals = df["t_min"].to_numpy()
    peak_mask = (t_vals[peaks] >= start_min) & (t_vals[peaks] <= end_min) if len(peaks) else np.array([], dtype=bool)
    zoom_peaks = peaks[peak_mask] if len(peaks) else np.array([], dtype=int)

    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.plot(df.loc[mask, "t_min"], residual.loc[mask], color=NAVY, linewidth=0.75)
    if len(zoom_peaks) > 0:
        ax.plot(
            df["t_min"].iloc[zoom_peaks],
            residual.iloc[zoom_peaks],
            "v",
            color=CRIMSON,
            markersize=6,
            label="Detected peaks",
        )
    ax.axhline(threshold, color=AMBER, linestyle="--", linewidth=1.2, label="Threshold")
    ax.set_title("Detected meteor peaks (zoomed segment)")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel("Signal (dB above baseline)")
    ax.legend(frameon=False, loc="lower right", ncol=2)
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig7_peak_amplitudes(events_df: pd.DataFrame) -> plt.Figure:
    """Figure 7: Distribution of detected peak amplitudes."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    if len(events_df) > 0:
        ax.hist(events_df["Height_Above_Baseline_dB"], bins=36, color=CRIMSON, edgecolor="none")
    ax.set_title("Distribution of detected peak amplitudes")
    ax.set_xlabel("Peak height above baseline (dB)")
    ax.set_ylabel("Number of meteors")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig8_rate_over_time(rate_df: pd.DataFrame, bin_minutes: float = 5.0) -> plt.Figure:
    """Figure 8: Meteor detection rate over time."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.bar(
        rate_df["Bin_Center_Min"],
        rate_df["Meteors"],
        width=bin_minutes * 0.85,
        color=NAVY,
        edgecolor="none",
    )
    ax.set_title("Meteor detection rate over time")
    ax.set_xlabel("Elapsed time (min)")
    ax.set_ylabel(f"Meteors per {int(bin_minutes) if float(bin_minutes).is_integer() else bin_minutes} min")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig9_sensitivity_threshold(sens_k_df: pd.DataFrame, current_k: float = 4.0) -> plt.Figure:
    """Figure 9: Sensitivity of detection count to threshold multiplier k."""
    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.plot(
        sens_k_df["Threshold_Multiplier_k"],
        sens_k_df["Meteors_Detected"],
        marker="o",
        color=NAVY,
        linewidth=1.8,
        markersize=6,
    )
    ax.axvline(current_k, color=CRIMSON, linestyle="--", linewidth=1.2)
    ax.set_title("Sensitivity of detection count to threshold")
    ax.set_xlabel("Threshold multiplier k (threshold = k * robust sigma)")
    ax.set_ylabel("Meteors detected")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def fig2b_distribution_boxplots(
    df: pd.DataFrame,
    residual: pd.Series,
    events_df: pd.DataFrame,
) -> plt.Figure:
    """Box plots comparing Raw Level, Residual, Noise regimes (<=70m vs >70m), and Peak Heights."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6), dpi=150)

    # Panel 1: Raw Level vs Residual vs Detected Peak Height
    box_data_left = [
        df["Level"].to_numpy(),
        residual.to_numpy(),
        events_df["Height_Above_Baseline_dB"].to_numpy() if len(events_df) > 0 else np.array([0.0]),
    ]
    bp1 = ax1.boxplot(
        box_data_left,
        tick_labels=["Raw Level (dB)", "Residual (dB)", "Peak Height (dB)"],
        patch_artist=True,
        flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35},
    )
    for patch, col in zip(bp1["boxes"], [NAVY, TEAL, CRIMSON]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp1["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.5)
    ax1.axhline(0.0, color="#888888", linestyle=":", linewidth=1.0)
    ax1.set_title("Signal & Peak Spread (Box Plots)")
    ax1.set_ylabel("Magnitude (dB)")
    _style_ax(ax1)

    # Panel 2: Noise floor shift before vs after 70 min
    noise_before = df.loc[df["t_min"] <= 70.0, "Noise"].to_numpy()
    noise_after = df.loc[df["t_min"] > 70.0, "Noise"].to_numpy()
    bp2 = ax2.boxplot(
        [noise_before, noise_after],
        tick_labels=["Noise ≤ 70 min", "Noise > 70 min"],
        patch_artist=True,
        flierprops={"marker": ".", "markersize": 2.5, "alpha": 0.35},
    )
    for patch, col in zip(bp2["boxes"], [AMBER, NAVY]):
        patch.set_facecolor(col)
        patch.set_alpha(0.75)
    for med in bp2["medians"]:
        med.set_color("#111111")
        med.set_linewidth(1.5)
    ax2.set_title("Background Noise Regime Shift (~70 min)")
    ax2.set_ylabel("Noise (dB)")
    _style_ax(ax2)

    fig.tight_layout()
    return fig


def fig10_correlation_heatmap(corr_df: pd.DataFrame, title: str = "Correlation Heatmap") -> plt.Figure:
    """Annotated correlation matrix heatmap using diverging color scale centered at zero."""
    fig, ax = plt.subplots(figsize=(8.6, 5.4), dpi=150)
    mask = np.triu(np.ones_like(corr_df, dtype=bool), k=1)
    sns.heatmap(
        corr_df,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-1.0,
        vmax=1.0,
        center=0.0,
        square=False,
        linewidths=0.6,
        linecolor="#ffffff",
        cbar_kws={"shrink": 0.85, "label": "Correlation"},
        ax=ax,
    )
    ax.set_title(title, pad=10)
    plt.xticks(rotation=30, ha="right")
    plt.yticks(rotation=0)
    fig.tight_layout()
    return fig


def fig11_correlation_scatter(
    data: pd.DataFrame,
    x_col: str,
    y_col: str,
    title: str | None = None,
    sample_limit: int = 8000,
) -> plt.Figure:
    """Scatter plot with linear trendline and Pearson/Spearman annotations."""
    clean = data[[x_col, y_col]].dropna()
    if len(clean) > sample_limit:
        plot_df = clean.sample(n=sample_limit, random_state=42)
    else:
        plot_df = clean

    fig, ax = plt.subplots(figsize=(8.6, 4.0), dpi=150)
    ax.scatter(
        plot_df[x_col],
        plot_df[y_col],
        s=14,
        alpha=0.45,
        color=NAVY,
        edgecolors="none",
        label=f"Samples (n={len(clean):,})",
    )

    if len(clean) >= 3 and clean[x_col].std() > 0 and clean[y_col].std() > 0:
        r_val, p_val = pearsonr(clean[x_col], clean[y_col])
        rho_val, _ = spearmanr(clean[x_col], clean[y_col])
        slope, intercept = np.polyfit(clean[x_col], clean[y_col], 1)
        x_line = np.linspace(clean[x_col].min(), clean[x_col].max(), 100)
        ax.plot(
            x_line,
            slope * x_line + intercept,
            color=CRIMSON,
            linewidth=1.8,
            label=f"OLS Trend (r={r_val:+.3f}, ρ={rho_val:+.3f}, p={p_val:.2e})",
        )

    ax.set_title(title or f"{y_col} vs {x_col}")
    ax.set_xlabel(x_col)
    ax.set_ylabel(y_col)
    ax.legend(frameon=False, loc="best")
    _style_ax(ax)
    fig.tight_layout()
    return fig


def generate_all_report_figures(
    result: dict[str, Any],
    rate_df: pd.DataFrame,
    sensitivity: dict[str, pd.DataFrame],
    figures_dir: str,
    correlations: dict[str, Any] | None = None,
) -> dict[str, str]:
    """Render and save all report figures (including box plots & correlation charts) to disk."""
    os.makedirs(figures_dir, exist_ok=True)
    df = result["df"]
    baseline = result["baseline"]
    residual = result["residual"]
    peaks = result["peaks"]
    events_df = result["events_df"]
    metrics = result["metrics"]

    builders = {
        "fig1_raw_signal.png": lambda: fig1_raw_signal(df),
        "fig2_distributions.png": lambda: fig2_distributions(df),
        "fig2b_distribution_boxplots.png": lambda: fig2b_distribution_boxplots(df, residual, events_df),
        "fig3_baseline_zoom.png": lambda: fig3_baseline_zoom(df, baseline, window_size=metrics["window_size"]),
        "fig4_residual_hist.png": lambda: fig4_residual_hist(residual, metrics["threshold_db"]),
        "fig5_detections_full.png": lambda: fig5_detections_full(df, residual, peaks, metrics["threshold_db"]),
        "fig6_detections_zoom.png": lambda: fig6_detections_zoom(df, residual, peaks, metrics["threshold_db"]),
        "fig7_peak_amplitudes.png": lambda: fig7_peak_amplitudes(events_df),
        "fig8_rate_over_time.png": lambda: fig8_rate_over_time(rate_df),
        "fig9_sensitivity_threshold.png": lambda: fig9_sensitivity_threshold(
            sensitivity["threshold_k"], current_k=metrics["k"]
        ),
    }

    if correlations is not None:
        builders["fig10_correlation_full.png"] = lambda: fig10_correlation_heatmap(
            correlations["full_pearson"],
            title="Pearson Correlation Matrix — Full Signal Recording (324,148 readings)",
        )
        builders["fig11_correlation_events.png"] = lambda: fig10_correlation_heatmap(
            correlations["events_pearson"],
            title=f"Pearson Correlation Matrix — Detected Meteor Events (n={len(events_df)})",
        )
        builders["fig12_correlation_scatter.png"] = lambda: fig11_correlation_scatter(
            events_df,
            x_col="Baseline_dB",
            y_col="Level_dB",
            title="Detected Events: Raw Level vs Local Baseline (Why Baseline Removal Is Needed)",
        )

    saved: dict[str, str] = {}
    for filename, fn in builders.items():
        fig = fn()
        out_path = os.path.join(figures_dir, filename)
        fig.savefig(out_path, bbox_inches="tight")
        plt.close(fig)
        saved[filename] = out_path

    return saved
