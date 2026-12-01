"""Integration tests for the NORDGRID AI FastAPI endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from nordgrid.api.app import create_app
from nordgrid.evaluation import run_full_pipeline


def test_api_health_metrics_history_forecast_and_anomaly(tmp_path: Path) -> None:
    artifacts_file = tmp_path / "nordgrid_artifacts.json"
    benchmark_file = tmp_path / "benchmark_results.csv"
    run_full_pipeline(
        torch_epochs=4,
        artifacts_json_path=artifacts_file,
        benchmark_csv_path=benchmark_file,
        sync_web=False,
    )
    app = create_app(artifacts_path=artifacts_file)
    client = TestClient(app)

    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["zone"] == "NO1-Oslo"

    r_metrics = client.get("/api/metrics")
    assert r_metrics.status_code == 200
    metrics_body = r_metrics.json()
    assert len(metrics_body["walk_forward_benchmarks"]) == 4

    r_hist = client.get("/api/history?hours=48")
    assert r_hist.status_code == 200
    assert r_hist.json()["hours"] == 48

    r_normal = client.post("/api/forecast", json={"horizon_hours": 48, "preset": "normal"})
    r_cold = client.post("/api/forecast", json={"horizon_hours": 48, "preset": "arctic_cold_snap"})
    assert r_normal.status_code == 200
    assert r_cold.status_code == 200

    normal_data = r_normal.json()
    cold_data = r_cold.json()
    assert len(normal_data["series"]) == 48
    assert cold_data["peak_forecast_mw"] > normal_data["peak_forecast_mw"]
    assert cold_data["psi_drift"]["temp_c"]["status"] in ("moderate_shift", "drift")

    r_anom = client.post(
        "/api/anomaly-check",
        json={
            "actual_load_mw": [5000.0, 5020.0, 6200.0, 5010.0],
            "predicted_load_mw": [5005.0, 4990.0, 5010.0, 5000.0],
        },
    )
    assert r_anom.status_code == 200
    assert 2 in r_anom.json()["flagged_indices"]
