# NORDGRID AI — Nordic Renewable Grid Forecasting & Anomaly Platform (Zone NO1 · Oslo)

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.15%20TemporalNet-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-16A34A?style=for-the-badge)
![FastAPI](https://img.shields.io/badge/FastAPI-0.165-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Tests](https://img.shields.io/badge/Pytest-7%2F7%20Passing-22C55E?style=for-the-badge)
![TypeScript](https://img.shields.io/badge/Dashboard-React%20%2B%20TypeScript-0284C7?style=for-the-badge&logo=typescript&logoColor=white)
[![Live Demo](https://img.shields.io/badge/%E2%96%B6%20Live%20Demo-nordgrid--ai.vercel.app-0D6B63?style=for-the-badge&logo=vercel&logoColor=white)](https://nordgrid-ai.vercel.app)

> **▶ Open the live NO1 Oslo Dispatch Workstation:** [nordgrid-ai.vercel.app](https://nordgrid-ai.vercel.app)

![NORDGRID AI — NO1 Oslo Dispatch & Forecasting Workstation](docs/nordgrid_dashboard.jpg)

An end-to-end **Applied Machine Learning & Deep Learning engineering platform** for day-ahead (24h+) Norwegian **NO1 (Oslo)** power grid load forecasting, **Split Conformal 90% uncertainty quantification**, physical driver explainability, **Z-score + EWMA anomaly detection**, and **Population Stability Index (PSI)** drift monitoring.

---

## Architecture

```
Open-Meteo ERA5 Archive (Oslo NO1: 59.9139°N, 10.7522°E · 2023–2024 · 17,544h)
   │
   ▼
src/nordgrid/data/ingest.py
   ├── Real hourly temp_2m, wind_speed_100m, shortwave_radiation, precipitation
   └── Calibrated NO1 electric-heating demand, wind/solar/hydro mix & fault windows
   │
   ▼
src/nordgrid/features.py  (19 Strict Causal 24h+ Features — Zero Target Leakage)
   ├── Cyclical encodings (hour / day-of-week / day-of-year sin+cos) & NO holidays
   ├── Thermal physics: Heating Degree Days (HDD), deep-freeze non-linearity, rolling temp
   └── Strict autoregressive load lags: t-24h, t-168h, rolling mean/std (shifted >=24h)
   │
   ├──► Models (src/nordgrid/models/)
   │      ├── PyTorch TemporalNet (1D-Conv stem + 2x Residual LayerNorm/SiLU blocks, HuberLoss)
   │      ├── LightGBM Regressor (exact TreeSHAP local attributions via pred_contrib)
   │      ├── Standardized Ridge Regression (exact linear counterfactual decomposition)
   │      └── Seasonal Naïve (t-168h weekly baseline)
   │
   ├──► Conformal Uncertainty (src/nordgrid/conformal.py)
   │      └── Finite-sample Split Conformal Calibration (alpha = 0.10 -> 90% intervals)
   │
   ├──► Grid Stress & Drift Monitor (src/nordgrid/anomaly.py)
   │      ├── Dual residual Z-score + empirically calibrated EWMA tracker
   │      └── Population Stability Index (PSI) across temp_c, wind_100m & load_mw
   │
   └──► Delivery Layers
          ├── FastAPI Service (src/nordgrid/api/app.py) + Dockerfile + GitHub Actions CI
          └── Interactive Stress-Test Web Dashboard (web/ · React + TypeScript + Vite)
```

---

## Empirical Walk-Forward CV Benchmarks

Evaluated with **3-fold Expanding-Window Walk-Forward Cross-Validation** (`17,544` hourly observations, `2023-01-01` to `2024-12-31`, mean load `4,907.32 MW`, zero future target leakage):

| Model | MAE (MW) | RMSE (MW) | MAPE (%) | R² | Conformal Cov@90% | Interval Width (MW) | Inference / 1k rows |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **PyTorch TemporalNet** | **106.16** | **133.80** | **2.44%** | **0.9538** | **93.1%** | **±320.4** (`640.7`) | 5.64 ms |
| **LightGBM** | 123.90 | 156.28 | 2.82% | 0.9415 | **92.5%** | ±412.4 (`824.7`) | 14.95 ms |
| **Ridge Regression** | 151.24 | 189.63 | 3.47% | 0.9100 | **91.7%** | ±335.1 (`670.2`) | 2.40 ms |
| **Seasonal Naïve (`t-168h`)** | 382.71 | 500.93 | 8.37% | 0.4611 | 86.7% | ±1213.1 (`2426.1`) | 0.07 ms |

> Raw benchmark artifacts: [`artifacts/benchmark_results.csv`](artifacts/benchmark_results.csv) and [`artifacts/nordgrid_artifacts.json`](artifacts/nordgrid_artifacts.json).

### Anomaly & Calibration Summary
- **Split Conformal (`alpha = 0.10`) held-out half-widths:** PyTorch TemporalNet `±205.79 MW`, LightGBM `±222.47 MW`, Ridge `±299.44 MW`.
- **Dual-Signal Grid Fault Detection (held-out second-half evaluation across 4 labeled stress events):** `95.8%` Recall (`23/24` fault hours caught), `46.9%` Precision, `0.6301` F1 with `warning_z = 4.0`, `critical_z = 5.0`, and empirically fitted EWMA standard deviation (`ewma_z = 4.2`).
- **Dataset Honesty Note:** Meteorology (`temperature_2m`, `wind_speed_100m`, `shortwave_radiation`, `precipitation`) is real hourly ERA5 reanalysis for Oslo from **Open-Meteo Archive** (`open-meteo-era5-oslo-no1`). Electric-heating load curves, Norwegian holiday drops, renewable hydro/wind/solar dispatch, and 4 fault windows are mapped via a transparent, physically calibrated telemetry model in [`src/nordgrid/data/ingest.py`](src/nordgrid/data/ingest.py).

---

## Interactive Web Dashboard (`web/`)

Designed with a **Nordic Swiss-Industrial** control-room UI for instant zero-API-key inspection:
- **72h Forecast Chart (`ForecastChart.tsx`):** Shaded 90% Split Conformal interval band, toggleable `Actual`, `PyTorch TemporalNet`, and `Seasonal Naïve` overlays, anomaly markers, and hourly hover inspector.
- **Nordic Stress-Test Controls:** Interactive presets (*Nominal NO1*, *Arctic Cold Snap -18°C*, *Nordic Wind Drought*, *Substation Surge Fault*) + real-time sliders (`Δ°C`, `Wind Scale`, `Grid Load Shock`).
- **Physical Explainability (`AttributionChart.tsx`):** Additive feature attributions aggregated into 6 physical grid drivers (`Thermal Demand`, `Grid Load Momentum`, `Diurnal Peak Schedule`, `Calendar & Norwegian Holidays`, `Wind Generation & Chill`, `Solar Offset`).
- **PSI Drift & Anomaly Monitor (`DriftMonitor.tsx`) + Benchmark Export (`BenchmarkTable.tsx`):** Live Population Stability Index (`stable` / `moderate_shift` / `drift`) and 1-click CSV/JSON export.

---

## Automated Verification (`pytest`)

Run the full test suite covering anti-leakage guarantees, model dominance over baselines, deterministic PyTorch inference, Split Conformal coverage, EWMA/PSI detection, and FastAPI endpoints:

```bash
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\pip.exe install -e . --no-deps
.venv\Scripts\pytest.exe
```

Observed suite result: **7/7 tests passing** (`tests/test_features_leakage.py`, `tests/test_models_and_conformal.py`, `tests/test_anomaly_and_drift.py`, `tests/test_api.py`).

---

## Quickstart (API, Training & Dashboard)

### 1. Re-run Ingestion, Walk-Forward CV & Artifact Export
```bash
python -m nordgrid.evaluation
```

### 2. Run FastAPI Service (`uvicorn`) or Docker
```bash
uvicorn nordgrid.api.app:app --reload --port 8000
```
Or with Docker:
```bash
docker build -t nordgrid-ai .
docker run -p 8000:8000 nordgrid-ai
```
Key endpoints (`http://localhost:8000/docs` for interactive Swagger UI):
- `GET /health`
- `GET /api/metrics`
- `GET /api/history?hours=72`
- `POST /api/forecast`
- `POST /api/anomaly-check`

### 3. Run Interactive Dashboard Locally
```bash
cd web
npm install
npm run dev
```

---

## License & Copyright

Copyright (c) 2026 **Giovanni Giove (TheRealGGIOVI)**. All Rights Reserved.  
Published strictly for academic evaluation, technical portfolio review, and educational inspection. See [LICENSE](LICENSE) for details.
