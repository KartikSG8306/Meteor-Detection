"""Interactive Streamlit Dashboard for Meteor Detection Using Radio Signal Analysis."""

from __future__ import annotations

import os

import altair as alt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

from meteor_pipeline import (
    compute_binned_rate,
    load_and_reconstruct_time,
    run_detection_pipeline,
    run_sensitivity_analysis,
)
from visualizations import (
    fig1_raw_signal,
    fig2_distributions,
    fig3_baseline_zoom,
    fig4_residual_hist,
    fig5_detections_full,
    fig6_detections_zoom,
    fig7_peak_amplitudes,
    fig8_rate_over_time,
    fig9_sensitivity_threshold,
)

st.set_page_config(
    page_title="Meteor Detection | Radio Signal DAV Dashboard",
    page_icon="☄️",
    layout="wide",
    initial_sidebar_state="expanded",
)

DATA_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data.csv")


@st.cache_data(show_spinner="Loading and reconstructing 324,148 radio readings...")
def cached_load(file_path: str):
    return load_and_reconstruct_time(file_path)


@st.cache_data(show_spinner="Running signal-processing pipeline...")
def cached_detect(_df: pd.DataFrame, window_size: int, k: float, distance: int, drop_duplicates: bool):
    return run_detection_pipeline(
        _df,
        window_size=window_size,
        k=k,
        distance=distance,
        drop_duplicates=drop_duplicates,
    )


@st.cache_data(show_spinner="Computing parameter sensitivity sweeps...")
def cached_sensitivity(_df: pd.DataFrame, window_size: int, k: float, distance: int):
    return run_sensitivity_analysis(
        _df,
        default_window=window_size,
        default_k=k,
        default_distance=distance,
    )


def _envelope_downsample(t_min: np.ndarray, values: np.ndarray, n_bins: int = 1800) -> pd.DataFrame:
    """Preserve sharp spikes across 324k points by taking min/max envelope per time bucket."""
    n = len(t_min)
    if n <= n_bins * 2:
        return pd.DataFrame({"t_min": t_min, "y_min": values, "y_max": values, "y_mid": values})
    chunks = np.array_split(np.arange(n), n_bins)
    rows = []
    for c in chunks:
        if len(c) == 0:
            continue
        seg = values[c]
        rows.append(
            {
                "t_min": float(t_min[c[len(c) // 2]]),
                "y_min": float(np.min(seg)),
                "y_max": float(np.max(seg)),
                "y_mid": float(np.median(seg)),
            }
        )
    return pd.DataFrame(rows)


def _reset_defaults() -> None:
    st.session_state["win_slider"] = 100
    st.session_state["k_slider"] = 4.0
    st.session_state["dist_slider"] = 20
    st.session_state["bin_slider"] = 5.0
    st.session_state["dup_check"] = False


def _render_fig(fig: plt.Figure) -> None:
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def main() -> None:
    df, inspection = cached_load(DATA_PATH)

    # Sidebar: Interactive Controls
    with st.sidebar:
        st.title("☄️ Meteor Detection")
        st.caption("Radio Signal Analysis Dashboard")
        st.divider()
        st.subheader("Detection Parameters")
        window_size = st.slider(
            "Rolling Median Window (readings)",
            min_value=25,
            max_value=500,
            value=100,
            step=25,
            key="win_slider",
            help="Default = 100 readings (~6 s). Larger windows smooth slower drifts.",
        )
        k_mult = st.slider(
            "Threshold Multiplier (k)",
            min_value=2.5,
            max_value=6.0,
            value=4.0,
            step=0.25,
            key="k_slider",
            help="Threshold T = k × (1.4826 × MAD). Report default = 4.0.",
        )
        distance = st.slider(
            "Minimum Peak Distance (readings)",
            min_value=5,
            max_value=100,
            value=20,
            step=5,
            key="dist_slider",
            help="Default = 20 readings (~1.2 s) to prevent double-counting one meteor.",
        )
        bin_minutes = st.select_slider(
            "Detection Rate Bin Width (min)",
            options=[1.0, 2.0, 5.0, 10.0, 15.0],
            value=5.0,
            key="bin_slider",
        )
        drop_dups = st.checkbox(
            "Drop 135 Exact Duplicate Rows",
            value=False,
            key="dup_check",
            help="Report verifies keeping vs dropping duplicates only shifts count from 526 to 527.",
        )
        st.button(
            "Reset to Report Defaults (w=100, k=4.0, d=20)",
            width="stretch",
            on_click=_reset_defaults,
        )

    result = cached_detect(df, window_size, k_mult, distance, drop_dups)
    sensitivity = cached_sensitivity(df, window_size, k_mult, distance)
    m = result["metrics"]
    events_df = result["events_df"]
    rate_df = compute_binned_rate(events_df, inspection.duration_min, bin_minutes=bin_minutes)

    # Top Header
    st.markdown("## ☄️ Meteor Detection Using Radio Signal Analysis")
    st.caption(
        f"Automated unsupervised signal-processing dashboard on {inspection.rows:,} radio-antenna readings "
        f"(~{inspection.duration_min:.1f} min / {inspection.duration_min / 60:.2f} hrs at ~{inspection.sampling_rate_hz:.1f} Hz, 103.3 MHz)."
    )

    # KPI Row
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Meteors Detected", f"{m['meteors_detected']:,}")
    c2.metric("Detection Rate", f"~{m['rate_per_hour']:.1f} / hr")
    c3.metric("Robust σ (MAD)", f"{m['robust_std_db']:.2f} dB")
    c4.metric("Threshold (k·σ)", f"{m['threshold_db']:.2f} dB")
    c5.metric("Median Peak", f"{m['peak_median_db']:.2f} dB")
    c6.metric("Strongest Peak", f"{m['peak_max_db']:.2f} dB")

    tabs = st.tabs(
        [
            "1. Overview & Results",
            "2. Dataset & Cleaning Impact",
            "3. Signal & Zoom Explorer",
            "4. Peak Analytics & Rate",
            "5. Sensitivity Analysis",
            "6. Methodology & ML Scope",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: OVERVIEW & RESULTS
    # ------------------------------------------------------------------
    with tabs[0]:
        st.subheader("Detected Meteors Across the Full Recording")
        col_mode, _ = st.columns([2, 5])
        view_mode = col_mode.radio(
            "Plot Style",
            ["Interactive Envelope + Peaks", "Publication Matplotlib (Fig 5)"],
            horizontal=True,
            key="tab1_mode",
        )

        if view_mode == "Publication Matplotlib (Fig 5)":
            _render_fig(fig5_detections_full(result["df"], result["residual"], result["peaks"], m["threshold_db"]))
        else:
            env = _envelope_downsample(result["df"]["t_min"].to_numpy(), result["residual"].to_numpy(), n_bins=1500)
            band = (
                alt.Chart(env)
                .mark_area(color="#1f4e78", opacity=0.45)
                .encode(
                    x=alt.X("t_min:Q", title="Elapsed Time (min)"),
                    y=alt.Y("y_min:Q", title="Signal (dB above baseline)"),
                    y2="y_max:Q",
                )
            )
            thr_rule = (
                alt.Chart(pd.DataFrame({"thr": [m["threshold_db"]]}))
                .mark_rule(color="#d68910", strokeDash=[6, 4], strokeWidth=2)
                .encode(y="thr:Q")
            )
            pts = (
                alt.Chart(events_df)
                .mark_point(shape="triangle-down", color="#c0392b", filled=True, size=55)
                .encode(
                    x="Elapsed_Min:Q",
                    y="Height_Above_Baseline_dB:Q",
                    tooltip=[
                        alt.Tooltip("Elapsed_Min:Q", title="Elapsed (min)", format=".2f"),
                        alt.Tooltip("Time_Label:N", title="Clock (mm:ss.s)"),
                        alt.Tooltip("Height_Above_Baseline_dB:Q", title="Peak Height (dB)", format=".2f"),
                        alt.Tooltip("Level_dB:Q", title="Raw Level (dB)", format=".2f"),
                        alt.Tooltip("Duration_Sec:Q", title="Width (sec)", format=".2f"),
                    ],
                )
            )
            st.altair_chart((band + thr_rule + pts).properties(height=360).interactive(), width="stretch")

        col_l, col_r = st.columns([1.2, 1])
        with col_l:
            st.markdown("#### Results Summary")
            summary_tbl = pd.DataFrame(
                [
                    ("Meteors detected", f"{m['meteors_detected']}"),
                    ("Detection rate", f"≈ {m['rate_per_hour']:.0f} meteors per hour"),
                    ("MAD / Robust standard deviation", f"{m['mad_db']:.3f} dB / {m['robust_std_db']:.2f} dB"),
                    ("Detection threshold", f"{m['threshold_db']:.2f} dB above baseline (k = {m['k']:g})"),
                    (
                        "Peak height (min / median / mean / max)",
                        f"{m['peak_min_db']:.2f} / {m['peak_median_db']:.2f} / {m['peak_mean_db']:.2f} / {m['peak_max_db']:.2f} dB",
                    ),
                    ("Median event half-width duration", f"{m['median_duration_sec']:.2f} s"),
                ],
                columns=["Metric", "Value"],
            )
            st.dataframe(summary_tbl, width="stretch", hide_index=True)

        with col_r:
            st.markdown("#### Strongest Detected Events (Top 5)")
            top5 = events_df.sort_values("Height_Above_Baseline_dB", ascending=False).head(5).copy()
            top5.insert(0, "Rank", range(1, len(top5) + 1))
            st.dataframe(
                top5[["Rank", "Elapsed_Min", "Level_dB", "Height_Above_Baseline_dB", "Duration_Sec"]].round(2),
                width="stretch",
                hide_index=True,
            )

    # ------------------------------------------------------------------
    # TAB 2: DATASET & CLEANING IMPACT
    # ------------------------------------------------------------------
    with tabs[1]:
        st.subheader("Dataset Overview & Data Cleaning Audit")
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Records × Columns", f"{inspection.rows:,} × {inspection.columns}")
        d2.metric("Missing Values", f"{inspection.missing_values}")
        d3.metric("Duplicate Rows", f"{inspection.duplicate_rows} (0.04%)")
        d4.metric("Hourly Wraps Reconstructed", f"{inspection.hourly_wraps} → {inspection.duration_min:.1f} min")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Attribute Schema & Roles")
            schema_df = pd.DataFrame(
                [
                    ("Time", "Text (mm:ss.s)", "0.1 s resolution; hour missing (5 wraps fixed)"),
                    ("Level", "Float (dB)", "Received signal strength — main feature"),
                    ("Noise", "Float (dB)", "Background noise floor measurement"),
                    ("Frequency", "Integer", f"Constant ({inspection.constant_columns.get('Frequency', 103300)}) — metadata only"),
                    ("Bandwidth", "Integer", f"Constant ({inspection.constant_columns.get('Bandwidth', 16000)}) — metadata only"),
                ],
                columns=["Column", "Type", "Description & Role"],
            )
            st.dataframe(schema_df, width="stretch", hide_index=True)

        with col_b:
            st.markdown("#### Summary Statistics (Raw Dataset)")
            st.dataframe(inspection.summary_stats_df.round(2), width="stretch")

        st.markdown("#### Impact of Data Cleaning & Noise-Floor Shift")
        ic1, ic2, ic3 = st.columns(3)
        ic1.metric(
            "Signal Std Dev Reduction",
            f"{m['residual_std_db']:.2f} dB (Residual)",
            delta=f"{m['residual_std_db'] - m['raw_std_db']:.2f} dB vs Raw ({m['raw_std_db']:.2f} dB)",
            delta_color="inverse",
        )
        ic2.metric(
            "Noise Floor Shift (~70 min)",
            f"{inspection.noise_after_70m:.2f} dB (>70m)",
            delta=f"{inspection.noise_after_70m - inspection.noise_before_70m:.2f} dB vs ≤70m ({inspection.noise_before_70m:.2f} dB)",
        )
        ic3.info(
            "**Outliers Intentionally Kept:** Meteors *are* the upper-tail outliers. "
            "Z-score/IQR filtering would erase the signal; rolling median + MAD handle them robustly."
        )

        st.markdown("#### Raw Signal & Feature Distributions (Report Figures 1 & 2)")
        _render_fig(fig1_raw_signal(df))
        _render_fig(fig2_distributions(df))

    # ------------------------------------------------------------------
    # TAB 3: SIGNAL PROCESSING & ZOOM EXPLORER
    # ------------------------------------------------------------------
    with tabs[2]:
        st.subheader("Interactive Signal-Processing & Zoom Explorer")
        preset_col, start_col, span_col = st.columns([1.8, 1.5, 1])
        preset = preset_col.selectbox(
            "Jump to Report / Event Segment",
            [
                "Custom Range",
                "Report Fig 3: Baseline Demo (121.0 – 124.0 min)",
                "Report Fig 6: Peak Detection Zoom (161.0 – 163.5 min)",
                "Strongest Event #1 (12.0 – 15.0 min)",
                "Noise-Floor Transition (68.0 – 73.0 min)",
            ],
        )
        default_start, default_span = 121.0, 3.0
        if "161.0" in preset:
            default_start, default_span = 161.0, 2.5
        elif "Strongest" in preset:
            default_start, default_span = 12.0, 3.0
        elif "Noise-Floor" in preset:
            default_start, default_span = 68.0, 5.0

        start_min = start_col.slider(
            "Window Start (min)",
            min_value=0.0,
            max_value=float(max(inspection.duration_min - 1.0, 1.0)),
            value=default_start,
            step=0.5,
        )
        span_min = span_col.slider("Window Span (min)", min_value=0.5, max_value=15.0, value=default_span, step=0.5)
        end_min = min(start_min + span_min, inspection.duration_min)

        z_mask = (result["df"]["t_min"] >= start_min) & (result["df"]["t_min"] <= end_min)
        z_df = pd.DataFrame(
            {
                "t_min": result["df"].loc[z_mask, "t_min"],
                "Level": result["df"].loc[z_mask, "Level"],
                "Baseline": result["baseline"].loc[z_mask],
                "Residual": result["residual"].loc[z_mask],
            }
        )
        z_peaks = events_df[(events_df["Elapsed_Min"] >= start_min) & (events_df["Elapsed_Min"] <= end_min)]

        st.caption(f"Showing {len(z_df):,} raw readings between **{start_min:.1f}–{end_min:.1f} min** ({len(z_peaks)} detected meteors in window).")

        c_left, c_right = st.columns(2)
        with c_left:
            _render_fig(
                fig3_baseline_zoom(result["df"], result["baseline"], window_size=window_size, start_min=start_min, end_min=end_min)
            )
        with c_right:
            _render_fig(
                fig6_detections_zoom(
                    result["df"],
                    result["residual"],
                    result["peaks"],
                    m["threshold_db"],
                    start_min=start_min,
                    end_min=end_min,
                )
            )

        st.markdown("#### Residual Signal Distribution & Adaptive Threshold (Report Figure 4)")
        _render_fig(fig4_residual_hist(result["residual"], m["threshold_db"]))

    # ------------------------------------------------------------------
    # TAB 4: PEAK ANALYTICS & RATE
    # ------------------------------------------------------------------
    with tabs[3]:
        st.subheader("Peak Strength, Duration & Detection Rate Over Time")

        p1, p2 = st.columns(2)
        with p1:
            _render_fig(fig7_peak_amplitudes(events_df))
        with p2:
            _render_fig(fig8_rate_over_time(rate_df, bin_minutes=bin_minutes))

        st.markdown("#### Peak Height vs. Half-Width Duration (Addressing Report Limitation)")
        if len(events_df) > 0:
            scatter = (
                alt.Chart(events_df)
                .mark_circle(size=55, opacity=0.75)
                .encode(
                    x=alt.X("Duration_Sec:Q", title="Estimated Peak Half-Width Duration (s)"),
                    y=alt.Y("Height_Above_Baseline_dB:Q", title="Peak Height Above Baseline (dB)"),
                    color=alt.Color("Elapsed_Min:Q", title="Elapsed (min)", scale=alt.Scale(scheme="viridis")),
                    tooltip=[
                        alt.Tooltip("Elapsed_Min:Q", title="Elapsed (min)", format=".2f"),
                        alt.Tooltip("Height_Above_Baseline_dB:Q", title="Peak Height (dB)", format=".2f"),
                        alt.Tooltip("Duration_Sec:Q", title="Duration (s)", format=".2f"),
                        alt.Tooltip("SNR_Approx_dB:Q", title="Level - Noise (dB)", format=".2f"),
                    ],
                )
                .properties(height=320)
                .interactive()
            )
            st.altair_chart(scatter, width="stretch")

        st.markdown("#### Detected Meteor Catalog")
        sort_by = st.selectbox(
            "Sort Events By",
            ["Height_Above_Baseline_dB (Strongest First)", "Elapsed_Min (Chronological)", "Duration_Sec (Longest First)"],
        )
        if "Strongest" in sort_by:
            display_events = events_df.sort_values("Height_Above_Baseline_dB", ascending=False)
        elif "Longest" in sort_by:
            display_events = events_df.sort_values("Duration_Sec", ascending=False)
        else:
            display_events = events_df.sort_values("Elapsed_Min", ascending=True)

        st.dataframe(display_events.round(3), width="stretch", height=300)
        csv_bytes = display_events.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Detected Meteors CSV",
            data=csv_bytes,
            file_name="detected_meteors.csv",
            mime="text/csv",
        )

    # ------------------------------------------------------------------
    # TAB 5: SENSITIVITY ANALYSIS
    # ------------------------------------------------------------------
    with tabs[4]:
        st.subheader("Parameter Sensitivity Analysis (One-at-a-Time Sweep)")
        st.info(
            "Each sweep varies one parameter while keeping the others fixed at your sidebar defaults "
            f"(window = **{window_size}**, k = **{k_mult:g}**, distance = **{distance}**)."
        )

        _render_fig(fig9_sensitivity_threshold(sensitivity["threshold_k"], current_k=k_mult))

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown("**1. Threshold Multiplier (k)**")
            st.dataframe(sensitivity["threshold_k"], width="stretch", hide_index=True)
            st.caption("Largest impact: moving k from 3.0 to 5.0 drops count from ~2,372 to ~106.")
        with s2:
            st.markdown("**2. Minimum Peak Distance**")
            st.dataframe(sensitivity["distance"], width="stretch", hide_index=True)
            st.caption("Moderate impact (~10–25%): prevents splitting one broad echo into multiple peaks.")
        with s3:
            st.markdown("**3. Rolling-Median Window Size**")
            st.dataframe(sensitivity["window"], width="stretch", hide_index=True)
            st.caption("Moderate impact: shorter windows slightly lower robust σ and raise counts.")

    # ------------------------------------------------------------------
    # TAB 6: METHODOLOGY, LIMITATIONS & FUTURE ML SCOPE
    # ------------------------------------------------------------------
    with tabs[5]:
        st.subheader("Signal-Processing Methodology, Limitations & ML Extension")

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(
                """
                #### 6-Step Detection Pipeline
                1. **Inspect & Reconstruct Time**: Check nulls (`0`), duplicates (`135`), constants (`Frequency`, `Bandwidth`), and unwrap `mm:ss.s` across `5` hourly resets (`312.96 min`).
                2. **Rolling-Median Baseline**: Centred window (`w = 100`, ~6 s), edge-filled via `bfill().ffill()`. Ignores short meteor spikes.
                3. **Residual Signal Extraction**: `signal = Level - baseline`, recentering around `0 dB` and cutting SD from `1.80` to `1.14 dB`.
                4. **Adaptive MAD Threshold**:
                   $$\\text{Robust } \\sigma = 1.4826 \\times \\text{median}(|s - \\text{median}(s)|), \\quad T = k \\times \\sigma$$
                5. **Peak Detection**: `scipy.signal.find_peaks(signal, height=T, distance=20)` prevents double-counting.
                6. **Count, Characterize & Validate Sensitivity**: Quantify amplitudes, rates, durations, and parameter sensitivity.
                """
            )
        with m2:
            st.markdown(
                """
                #### Reported Limitations & Recommendations
                - **No Ground-Truth Labels**: Precision and recall cannot be computed directly; `526` is the detector count at `k = 4`, not an absolute ground-truth total.
                - **Threshold Sensitivity**: Count depends strongly on `k`.
                - **Height-Only Rule**: Classic `find_peaks` ignores echo duration/shape; short interference glitches can resemble faint meteors.
                - **Reconstructed Hour**: Raw CSV only logs `mm:ss.s`, requiring chronological unwrap.

                **Next Steps (Chapter 9 Recommendations):**
                - Hand-label a subset of detections to compute Precision/Recall and tune `k`.
                - Extract peak duration, rise/decay asymmetry, and SNR features to train a **Random Forest** or **CNN on spectrograms**.
                """
            )

        st.divider()
        st.markdown("#### Exploratory ML Preview: Unsupervised Peak Clustering (K-Means)")
        st.caption(
            "Demonstrates Section 9's feature-based extension by grouping detected peaks using "
            "`Height_Above_Baseline_dB`, `Duration_Sec`, and `SNR_Approx_dB` (for exploratory analysis; does not alter the 526 rule-based count)."
        )
        if len(events_df) >= 6:
            n_clusters = st.slider("Number of Exploratory Peak Clusters", min_value=2, max_value=4, value=3)
            feat_cols = ["Height_Above_Baseline_dB", "Duration_Sec", "SNR_Approx_dB"]
            X_scaled = StandardScaler().fit_transform(events_df[feat_cols].fillna(0.0))
            km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
            clustered = events_df.copy()
            clustered["Cluster"] = [f"Cluster {c + 1}" for c in km.fit_predict(X_scaled)]

            cl_chart = (
                alt.Chart(clustered)
                .mark_circle(size=65, opacity=0.8)
                .encode(
                    x=alt.X("Duration_Sec:Q", title="Half-Width Duration (s)"),
                    y=alt.Y("Height_Above_Baseline_dB:Q", title="Peak Height Above Baseline (dB)"),
                    color=alt.Color("Cluster:N"),
                    tooltip=[
                        "Cluster:N",
                        alt.Tooltip("Elapsed_Min:Q", format=".2f"),
                        alt.Tooltip("Height_Above_Baseline_dB:Q", format=".2f"),
                        alt.Tooltip("Duration_Sec:Q", format=".2f"),
                        alt.Tooltip("SNR_Approx_dB:Q", format=".2f"),
                    ],
                )
                .properties(height=300)
                .interactive()
            )
            st.altair_chart(cl_chart, width="stretch")

            cluster_summary = (
                clustered.groupby("Cluster")[feat_cols]
                .agg(["count", "mean", "median"])
                .round(2)
            )
            cluster_summary.columns = ["_".join(c) for c in cluster_summary.columns]
            st.dataframe(cluster_summary, width="stretch")


if __name__ == "__main__":
    main()
