# Meteor Detection Using Radio Signal Analysis

## Overview

When a meteor enters Earth's atmosphere, it leaves a short-lived ionized trail (~80–120 km altitude) that reflects distant radio waves toward a receiver, causing brief spikes in received signal strength (`Level`). This project automatically detects, counts, characterizes, correlates, and visualizes meteor events from **324,148** real radio-antenna readings (~5.2 hours at ~17.3 Hz) without manual labeling.

---

## Project Structure

- [data.csv](data.csv) — Raw radio-antenna recording (`324,148 × 5`: `Time`, `Level`, `Noise`, `Frequency`, `Bandwidth`).
- [meteor_pipeline.py](meteor_pipeline.py) — Data inspection, hourly timestamp wrap reconstruction (`5` wraps → `312.96 min`), rolling-median baseline estimation, MAD robust thresholding, peak detection & half-width duration calculation, binned rate computation, Pearson/Spearman correlation analysis, and one-at-a-time sensitivity sweeps.
- [visualizations.py](visualizations.py) — Generates publication-quality figures covering time-series trends, histograms, box plots, correlation heatmaps, scatter plots with OLS trendlines, and sensitivity curves.
- [main.py](main.py) — CLI runner that executes the full pipeline, prints all summary/correlation/sensitivity tables, exports CSV/JSON outputs to `outputs/`, and saves all figures to `outputs/figures/`.
- [dashboard.py](dashboard.py) — Interactive Streamlit dashboard designed using Gestalt principles (**Proximity, Similarity, Continuity, Closure, Figure–Ground**) across 7 analytical tabs.
- [requirements.txt](requirements.txt) — Python dependencies.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the CLI Pipeline & Generate Figures

```bash
python main.py
```

Optional CLI flags:
```bash
python main.py --window 100 --k 4.0 --distance 20
python main.py --no-plots   # skip PNG figure generation
python main.py --no-export  # skip CSV/JSON export
```

### 3. Launch the Interactive Dashboard

```bash
streamlit run dashboard.py
```

---

## Key Analytics & Design Highlights

| Component | Summary |
| :--- | :--- |
| **Data Cleaning** | `324,148 × 5` (`0` missing, `135` exact duplicates verified), `5` hourly wraps fixed (`312.96 min`) |
| **Trend & Signal** | `526` meteors (`≈ 101 / hr`), robust $\sigma = 1.06\text{ dB}$, threshold $= 4.24\text{ dB}$ |
| **Distribution Analysis** | Histograms (raw Level, bimodal Noise, log-residual, peak heights) + Box Plots (spread & 70-min noise regime shift) |
| **Correlation Analysis** | Pearson & Spearman heatmaps + interactive scatter explorer (`Baseline vs Residual r = -0.005`, `Height vs Baseline r = -0.020`, `Elapsed_Min vs Noise r = -0.392`) |
| **Gestalt Principles** | **Proximity** (grouped sidebar/KPIs), **Similarity** (unified 4-color legend), **Continuity** (aligned time axes & 1→7 flow), **Closure** (bordered containers), **Figure–Ground** (high-contrast crimson peaks vs navy background) |
