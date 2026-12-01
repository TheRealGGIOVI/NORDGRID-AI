"""Pydantic v2 request and response schemas for the NORDGRID AI FastAPI service."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ForecastScenarioRequest(BaseModel):
    horizon_hours: int = Field(default=72, ge=24, le=72)
    temp_delta_c: float = Field(default=0.0, ge=-30.0, le=25.0)
    wind_multiplier: float = Field(default=1.0, ge=0.0, le=2.5)
    solar_multiplier: float = Field(default=1.0, ge=0.0, le=2.5)
    load_shock_mw: float = Field(default=0.0, ge=-1500.0, le=1500.0)
    preset: Literal["normal", "arctic_cold_snap", "wind_drought", "grid_fault"] = "normal"


class DriverAttribution(BaseModel):
    driver: str
    delta_mw: float


class ForecastPoint(BaseModel):
    timestamp: str
    temp_c: float
    wind_100m: float
    solar_wm2: float
    actual_mw: float
    lgbm_mw: float
    pytorch_mw: float
    ridge_mw: float
    naive_mw: float
    scenario_forecast_mw: float
    lower_90_mw: float
    upper_90_mw: float
    wind_mw: float
    solar_mw: float
    hydro_mw: float
    anomaly_score: float
    anomaly_severity: str


class ForecastScenarioResponse(BaseModel):
    zone: str
    preset: str
    horizon_hours: int
    conformal_q90_mw: float
    peak_forecast_mw: float
    total_anomalies: int
    psi_drift: dict[str, dict[str, object]]
    peak_attribution: list[DriverAttribution]
    series: list[ForecastPoint]


class AnomalyCheckRequest(BaseModel):
    actual_load_mw: list[float] = Field(..., min_length=1, max_length=168)
    predicted_load_mw: list[float] = Field(..., min_length=1, max_length=168)


class AnomalyCheckResponse(BaseModel):
    flagged_indices: list[int]
    scores: list[float]
    events: list[dict[str, object]]
