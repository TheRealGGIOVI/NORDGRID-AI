"""FastAPI application for real-time NO1 grid forecasting, conformal intervals & anomaly checks."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from ..anomaly import GridAnomalyDetector, compute_psi
from ..explainability import group_physical_attributions
from .schemas import (
    AnomalyCheckRequest,
    AnomalyCheckResponse,
    DriverAttribution,
    ForecastPoint,
    ForecastScenarioRequest,
    ForecastScenarioResponse,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACTS_PATH = REPO_ROOT / "artifacts" / "nordgrid_artifacts.json"


@lru_cache(maxsize=1)
def _load_artifacts(path_str: str = str(ARTIFACTS_PATH)) -> dict[str, Any]:
    path = Path(path_str)
    if not path.exists():
        from ..evaluation import run_full_pipeline

        return run_full_pipeline(artifacts_json_path=path)
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_scenario_params(req: ForecastScenarioRequest) -> tuple[float, float, float, float]:
    presets = {
        "normal": (0.0, 1.0, 1.0, 0.0),
        "arctic_cold_snap": (-18.0, 0.75, 0.8, 120.0),
        "wind_drought": (-2.0, 0.20, 0.9, 0.0),
        "grid_fault": (0.0, 1.0, 1.0, 680.0),
    }
    if (
        req.preset != "normal"
        and req.temp_delta_c == 0.0
        and req.wind_multiplier == 1.0
        and req.solar_multiplier == 1.0
        and req.load_shock_mw == 0.0
    ):
        return presets[req.preset]
    return req.temp_delta_c, req.wind_multiplier, req.solar_multiplier, req.load_shock_mw


def _ridge_predict_and_explain(
    weights: dict[str, Any], feature_map: dict[str, float]
) -> tuple[float, dict[str, float]]:
    feats = weights["features"]
    means = weights["means"]
    scales = weights["scales"]
    coefs = weights["coefs"]
    intercept = float(weights["intercept"])

    contribs: dict[str, float] = {}
    total = intercept
    for idx, col in enumerate(feats):
        scale = scales[idx] if abs(scales[idx]) > 1e-9 else 1.0
        z = (float(feature_map[col]) - float(means[idx])) / float(scale)
        c = z * float(coefs[idx])
        contribs[col] = c
        total += c
    return total, contribs


def create_app(artifacts_path: Path = ARTIFACTS_PATH) -> FastAPI:
    app = FastAPI(
        title="NORDGRID AI API",
        version="1.0.0",
        description="Norwegian NO1 Renewable Grid Forecasting, Conformal Uncertainty & Anomaly Service",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, object]:
        art = _load_artifacts(str(artifacts_path))
        return {
            "status": "ok",
            "project": art["project"],
            "zone": art["dataset"]["zone"],
            "rows": art["dataset"]["rows"],
        }

    @app.get("/api/metrics")
    def get_metrics() -> dict[str, object]:
        art = _load_artifacts(str(artifacts_path))
        return {
            "dataset": art["dataset"],
            "walk_forward_benchmarks": art["walk_forward_benchmarks"],
            "conformal": art["conformal"],
            "anomaly_detection": art["anomaly_detection"],
            "drift_monitor": art["drift_monitor"],
            "explainability": {
                "global_gain_importance": art["explainability"]["global_gain_importance"],
                "sample_peak_attribution": art["explainability"]["sample_peak_attribution"],
            },
        }

    @app.get("/api/history")
    def get_history(hours: int = Query(default=72, ge=12, le=168)) -> dict[str, object]:
        art = _load_artifacts(str(artifacts_path))
        tail = art["telemetry_168h"][-hours:]
        clean_tail = [{k: v for k, v in item.items() if k != "features"} for item in tail]
        return {"zone": art["dataset"]["zone"], "hours": len(clean_tail), "series": clean_tail}

    @app.post("/api/forecast", response_model=ForecastScenarioResponse)
    def forecast_scenario(req: ForecastScenarioRequest) -> ForecastScenarioResponse:
        art = _load_artifacts(str(artifacts_path))
        tail = art["telemetry_168h"][-req.horizon_hours :]
        weights = art["explainability"]["ridge_weights"]
        q90 = float(art["conformal"]["q_hat_lgbm_mw"])
        sigma = float(art["anomaly_detection"]["residual_std_mw"])

        temp_delta, wind_mult, solar_mult, load_shock = _resolve_scenario_params(req)

        detector = GridAnomalyDetector(
            warning_z=float(art["anomaly_detection"]["warning_z"]),
            critical_z=float(art["anomaly_detection"]["critical_z"]),
        )
        detector.residual_std = sigma
        detector.ewma_std = float(art["anomaly_detection"].get("ewma_std_mw", sigma * 0.72))

        scenario_preds: list[float] = []
        scenario_resids: list[float] = []
        raw_rows: list[tuple[dict[str, Any], float, float, float, float, dict[str, float]]] = []

        # Base temperature roll adjustment across the stress scenario
        for idx, row in enumerate(tail):
            f = dict(row["features"])
            base_ridge, _ = _ridge_predict_and_explain(weights, f)

            temp_new = float(row["temp_c"]) + temp_delta
            wind_new = max(0.2, float(row["wind_100m"]) * wind_mult)
            solar_new = max(0.0, float(row["solar_wm2"]) * solar_mult)

            f_sc = dict(f)
            f_sc["temp_c"] = temp_new
            f_sc["hdd"] = max(0.0, 17.0 - temp_new)
            f_sc["deep_freeze"] = max(0.0, -5.0 - temp_new) ** 1.25
            f_sc["temp_roll24_mean"] = float(f["temp_roll24_mean"]) + temp_delta * min(1.0, (idx + 6) / 24.0)
            f_sc["wind_100m"] = wind_new
            wind_norm = min(1.0, max(0.0, (wind_new - 3.0) / 11.0))
            f_sc["wind_power_proxy"] = 0.0 if wind_new > 25.0 else (wind_norm ** 2.4)
            f_sc["solar_wm2"] = solar_new

            sc_ridge, contribs = _ridge_predict_and_explain(weights, f_sc)
            delta_model = sc_ridge - base_ridge
            shock = load_shock if (req.preset != "grid_fault" or 18 <= idx <= 30) else 0.0
            scenario_hat = max(1800.0, float(row["lgbm_mw"]) + delta_model + shock)

            # Recompute renewable dispatch under scenario weather
            wind_mw = 0.0 if wind_new > 25.0 else 740.0 * (wind_norm ** 2.4)
            solar_mw = 260.0 * (solar_new / 800.0)
            hydro_mw = max(1400.0, min(scenario_hat * 0.98, (scenario_hat - wind_mw - solar_mw) * 0.94))

            scenario_preds.append(scenario_hat)
            scenario_resids.append((float(row["actual_mw"]) + shock) - float(row["lgbm_mw"]))
            raw_rows.append((row, temp_new, wind_new, solar_new, scenario_hat, contribs | {"__wind__": wind_mw, "__solar__": solar_mw, "__hydro__": hydro_mw}))

        flags, scores, _ = detector.detect(np.asarray(scenario_resids, dtype=float))

        series: list[ForecastPoint] = []
        peak_idx = int(np.argmax(scenario_preds))
        for idx, (row, t_new, w_new, s_new, sc_hat, extra) in enumerate(raw_rows):
            score = float(scores[idx])
            sev = "critical" if score >= detector.critical_z else ("warning" if flags[idx] == 1 else "normal")
            series.append(
                ForecastPoint(
                    timestamp=str(row["timestamp"]),
                    temp_c=round(t_new, 2),
                    wind_100m=round(w_new, 2),
                    solar_wm2=round(s_new, 1),
                    actual_mw=float(row["actual_mw"]),
                    lgbm_mw=float(row["lgbm_mw"]),
                    pytorch_mw=float(row["pytorch_mw"]),
                    ridge_mw=float(row["ridge_mw"]),
                    naive_mw=float(row["naive_mw"]),
                    scenario_forecast_mw=round(sc_hat, 1),
                    lower_90_mw=round(sc_hat - q90, 1),
                    upper_90_mw=round(sc_hat + q90, 1),
                    wind_mw=round(float(extra["__wind__"]), 1),
                    solar_mw=round(float(extra["__solar__"]), 1),
                    hydro_mw=round(float(extra["__hydro__"]), 1),
                    anomaly_score=round(score, 2),
                    anomaly_severity=sev,
                )
            )

        peak_contribs = {
            k: v for k, v in raw_rows[peak_idx][5].items() if not k.startswith("__")
        }
        grouped_peak = [
            DriverAttribution(driver=str(d["driver"]), delta_mw=float(d["delta_mw"]))
            for d in group_physical_attributions(peak_contribs)
        ]

        # Compute scenario PSI drift vs historical reference window
        base_temps = np.array([r["temp_c"] for r in art["telemetry_168h"]], dtype=float)
        base_winds = np.array([r["wind_100m"] for r in art["telemetry_168h"]], dtype=float)
        base_loads = np.array([r["actual_mw"] for r in art["telemetry_168h"]], dtype=float)
        psi_drift = {
            "temp_c": compute_psi(base_temps, np.array([p.temp_c for p in series], dtype=float)),
            "wind_100m": compute_psi(base_winds, np.array([p.wind_100m for p in series], dtype=float)),
            "load_mw": compute_psi(base_loads, np.array([p.scenario_forecast_mw for p in series], dtype=float)),
        }

        return ForecastScenarioResponse(
            zone=art["dataset"]["zone"],
            preset=req.preset,
            horizon_hours=len(series),
            conformal_q90_mw=q90,
            peak_forecast_mw=round(float(max(scenario_preds)), 1),
            total_anomalies=int(np.sum(flags)),
            psi_drift=psi_drift,
            peak_attribution=grouped_peak,
            series=series,
        )

    @app.post("/api/anomaly-check", response_model=AnomalyCheckResponse)
    def anomaly_check(req: AnomalyCheckRequest) -> AnomalyCheckResponse:
        if len(req.actual_load_mw) != len(req.predicted_load_mw):
            raise HTTPException(
                status_code=422,
                detail="actual_load_mw and predicted_load_mw must have identical length.",
            )
        art = _load_artifacts(str(artifacts_path))
        detector = GridAnomalyDetector(
            warning_z=float(art["anomaly_detection"]["warning_z"]),
            critical_z=float(art["anomaly_detection"]["critical_z"]),
        )
        detector.residual_std = float(art["anomaly_detection"]["residual_std_mw"])
        detector.ewma_std = float(
            art["anomaly_detection"].get("ewma_std_mw", detector.residual_std * 0.72)
        )
        residuals = np.asarray(req.actual_load_mw, dtype=float) - np.asarray(
            req.predicted_load_mw, dtype=float
        )
        flags, scores, events = detector.detect(residuals)
        return AnomalyCheckResponse(
            flagged_indices=[int(i) for i in np.where(flags == 1)[0]],
            scores=[round(float(s), 3) for s in scores],
            events=[
                {
                    "index": ev.index,
                    "severity": ev.severity,
                    "score": ev.score,
                    "residual_mw": ev.residual_mw,
                    "reason": ev.reason,
                }
                for ev in events
            ],
        )

    return app


app = create_app()
