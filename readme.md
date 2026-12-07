# Meteor Detection Using Radio Signal Analysis

## Overview

When a meteor enters Earth's atmosphere, it leaves a short-lived ionized trail (~80–120 km altitude) that reflects distant radio waves toward a receiver, causing brief spikes in received signal strength (`Level`). This project automatically detects, counts, characterizes, and visualizes meteor events from **324,148** real radio-antenna readings (~5.2 hours at ~17.3 Hz) without manual labeling.

---

## Project Structure

- [data.csv](data.csv) — Raw radio-antenna recording (`324,148 × 5`: `Time`, `Level`, `Noise`, `Frequency`, `Bandwidth`).
- [meteor_pipeline.py](meteor_pipeline.py) — Data inspection, hourly timestamp wrap reconstruction (`5` wraps → `312.96 min`), rolling-median baseline estimation, MAD robust thresholding, peak detection & half-width duration calculation, binned rate computation, and one-at-a-time sensitivity sweeps.
- [visualizations.py](visualizations.py) — Generates all 9 publication-quality figures from the DAV report & presentation.
- [main.py](main.py) — CLI runner that executes the full pipeline, prints all report tables/metrics, exports CSV/JSON outputs to `outputs/`, and saves all 9 figures to `outputs/figures/`.
- [dashboard.py](dashboard.py) — Interactive Streamlit dashboard covering all report sections, live parameter tuning, zoom explorer, sensitivity analysis, and an exploratory K-Means peak characterization preview.
- [requirements.txt](requirements.txt) — Python dependencies.

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run the CLI Pipeline & Generate Report Figures

```bash
python main.py
```

Optional CLI flags:
```bash
python main.py --window 100 --k 4.0 --distance 20
python main.py --no-plots   # skip PNG figure generation
python main.py --no-export  # skip CSV/JSON export
```

### 3. Launch the Interactive DAV Dashboard

```bash
streamlit run dashboard.py
```

---

## Key Results (Default Settings: `window = 100`, `k = 4.0`, `distance = 20`)

| Metric | Value |
| :--- | :--- |
| Records × Columns | `324,148 × 5` (`0` missing, `135` exact duplicates kept) |
| Reconstructed Duration | `312.96 min` (~5.2 hours across 5 hourly wraps) |
| Noise-Floor Shift | `-41.98 dB` (≤ 70 min) → `-45.55 dB` (> 70 min) |
| Signal Std Dev Reduction | `1.80 dB` (Raw) → `1.14 dB` (Residual) |
| Robust σ (`1.4826 × MAD`) | `1.06 dB` (`MAD = 0.715 dB`) |
| Adaptive Threshold (`4 × σ`) | `4.24 dB` above baseline |
| **Meteors Detected** | **`526`** (`≈ 101 / hour`) |
| Peak Height (`min / median / max`) | `4.24 / 4.66 / 8.44 dB` |
| Strongest Event | `8.44 dB` above baseline at `13.6 min` |
