"""Walk-Forward CV benchmark, Split Conformal calibration, anomaly eval, and artifact export."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .anomaly import GridAnomalyDetector, compute_psi, evaluate_anomaly_detection
from .conformal import SplitConformalCalibrator
from .data.ingest import DEFAULT_DATA_PATH, DEFAULT_META_PATH, ensure_dataset
from .explainability import group_physical_attributions
from .features import FEATURE_COLUMNS, build_features
from .models import (
    LightGBMForecaster,
    PyTorchTemporalForecaster,
    RidgeForecaster,
    SeasonalNaiveForecaster,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = REPO_ROOT / "artifacts"
ARTIFACTS_JSON_PATH = ARTIFACTS_DIR / "nordgrid_artifacts.json"
BENCHMARK_CSV_PATH = ARTIFACTS_DIR / "benchmark_results.csv"
WEB_PUBLIC_ARTIFACTS_PATH = REPO_ROOT / "web" / "public" / "nordgrid_artifacts.json"


@dataclass(frozen=True)
class ModelBenchmark:
    """Walk-forward empirical evaluation summary for a single forecasting model."""

    model: str
    mae_mw: float
    rmse_mw: float
    mape_pct: float
    r2: float
    conformal_coverage_90: float
    interval_width_mw: float
    inference_ms_per_1k: float


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE, RMSE, MAPE, and R² cleanly."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    mape = float(np.mean(np.abs((yt - yp) / np.maximum(np.abs(yt), 1.0))) * 100.0)
    r2 = float(r2_score(yt, yp))
    return {"mae_mw": mae, "rmse_mw": rmse, "mape_pct": mape, "r2": r2}


def walk_forward_evaluate(
    feat_df: pd.DataFrame,
    torch_epochs: int = 22,
) -> tuple[list[ModelBenchmark], dict[str, object]]:
    """Run expanding-window 3-fold Walk-Forward CV across all 4 model families."""
    n = len(feat_df)
    folds = [
        (int(n * 0.45), int(n * 0.55), int(n * 0.68)),
        (int(n * 0.58), int(n * 0.68), int(n * 0.82)),
        (int(n * 0.72), int(n * 0.82), n),
    ]

    model_specs: list[tuple[str, Callable[[], object]]] = [
        ("Seasonal Naïve (t-168h)", SeasonalNaiveForecaster),
        ("Ridge Regression", lambda: RidgeForecaster(alpha=10.0)),
        ("LightGBM", lambda: LightGBMForecaster()),
        ("PyTorch TemporalNet", lambda: PyTorchTemporalForecaster(epochs=torch_epochs)),
    ]

    benchmarks: list[ModelBenchmark] = []
    fold_summary: dict[str, dict[str, float]] = {}

    for display_name, factory in model_specs:
        fold_maes: list[float] = []
        fold_rmses: list[float] = []
        fold_mapes: list[float] = []
        fold_r2s: list[float] = []
        fold_covs: list[float] = []
        fold_widths: list[float] = []
        fold_latencies: list[float] = []

        for train_end, cal_end, test_end in folds:
            train_df = feat_df.iloc[:train_end]
            cal_df = feat_df.iloc[train_end:cal_end]
            test_df = feat_df.iloc[cal_end:test_end]

            # Filter severe injected faults out of training/calibration so normal dynamics stay sharp,
            # while testing both normal + anomaly resilience cleanly on held-out windows.
            train_clean = train_df[train_df["is_anomaly"] == 0]
            cal_clean = cal_df[cal_df["is_anomaly"] == 0]
            if len(cal_clean) < 48:
                cal_clean = cal_df

            model = factory()
            model.fit(train_clean, train_clean["load_mw"].to_numpy(dtype=float))

            cal_preds = model.predict(cal_clean)
            calibrator = SplitConformalCalibrator(alpha=0.10)
            calibrator.calibrate(cal_clean["load_mw"].to_numpy(dtype=float), cal_preds)

            t0 = time.perf_counter()
            test_preds = model.predict(test_df)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            lat_per_1k = elapsed_ms * (1000.0 / max(1, len(test_df)))

            test_normal = test_df[test_df["is_anomaly"] == 0]
            test_preds_normal = model.predict(test_normal) if len(test_normal) > 0 else test_preds
            test_y_normal = (
                test_normal["load_mw"].to_numpy(dtype=float)
                if len(test_normal) > 0
                else test_df["load_mw"].to_numpy(dtype=float)
            )

            m = compute_regression_metrics(test_y_normal, test_preds_normal)
            lo, hi = calibrator.predict_interval(test_preds_normal)
            cov = calibrator.empirical_coverage(test_y_normal, lo, hi)

            fold_maes.append(m["mae_mw"])
            fold_rmses.append(m["rmse_mw"])
            fold_mapes.append(m["mape_pct"])
            fold_r2s.append(m["r2"])
            fold_covs.append(cov)
            fold_widths.append(2.0 * calibrator.q_hat)
            fold_latencies.append(lat_per_1k)

        bm = ModelBenchmark(
            model=display_name,
            mae_mw=round(float(np.mean(fold_maes)), 2),
            rmse_mw=round(float(np.mean(fold_rmses)), 2),
            mape_pct=round(float(np.mean(fold_mapes)), 2),
            r2=round(float(np.mean(fold_r2s)), 4),
            conformal_coverage_90=round(float(np.mean(fold_covs)), 4),
            interval_width_mw=round(float(np.mean(fold_widths)), 1),
            inference_ms_per_1k=round(float(np.mean(fold_latencies)), 2),
        )
        benchmarks.append(bm)
        fold_summary[display_name] = asdict(bm)

    benchmarks.sort(key=lambda b: b.mae_mw)
    return benchmarks, fold_summary


def run_full_pipeline(
    torch_epochs: int = 24,
    artifacts_json_path: Path = ARTIFACTS_JSON_PATH,
    benchmark_csv_path: Path = BENCHMARK_CSV_PATH,
    sync_web: bool = True,
) -> dict[str, object]:
    """Execute ingestion, Walk-Forward CV, final calibration, anomaly & PSI checks, and export."""
    raw_df, data_summary = ensure_dataset(data_path=DEFAULT_DATA_PATH, meta_path=DEFAULT_META_PATH)
    feat_df = build_features(raw_df, drop_warmup=True)

    benchmarks, _ = walk_forward_evaluate(feat_df, torch_epochs=torch_epochs)

    # Final temporal split: 70% train / 14% calibration / 16% held-out live telemetry window
    n = len(feat_df)
    train_end = int(n * 0.70)
    cal_end = int(n * 0.84)

    train_df = feat_df.iloc[:train_end]
    cal_df = feat_df.iloc[train_end:cal_end]
    test_df = feat_df.iloc[cal_end:].reset_index(drop=True)

    train_clean = train_df[train_df["is_anomaly"] == 0]
    cal_clean = cal_df[cal_df["is_anomaly"] == 0]

    naive = SeasonalNaiveForecaster().fit(train_clean, train_clean["load_mw"].to_numpy(dtype=float))
    ridge = RidgeForecaster(alpha=10.0).fit(train_clean, train_clean["load_mw"].to_numpy(dtype=float))
    lgbm = LightGBMForecaster().fit(train_clean, train_clean["load_mw"].to_numpy(dtype=float))
    torch_net = PyTorchTemporalForecaster(epochs=torch_epochs).fit(
        train_clean, train_clean["load_mw"].to_numpy(dtype=float)
    )

    # Conformal calibration on clean calibration slice
    lgbm_cal_pred = lgbm.predict(cal_clean)
    y_cal_clean = cal_clean["load_mw"].to_numpy(dtype=float)
    conformal_lgbm = SplitConformalCalibrator(alpha=0.10)
    q_lgbm = conformal_lgbm.calibrate(y_cal_clean, lgbm_cal_pred)

    torch_cal_pred = torch_net.predict(cal_clean)
    conformal_torch = SplitConformalCalibrator(alpha=0.10)
    q_torch = conformal_torch.calibrate(y_cal_clean, torch_cal_pred)

    ridge_cal_pred = ridge.predict(cal_clean)
    conformal_ridge = SplitConformalCalibrator(alpha=0.10)
    q_ridge = conformal_ridge.calibrate(y_cal_clean, ridge_cal_pred)

    # Anomaly detection evaluation on full second-half stress test (where all 4 faults occur)
    stress_eval_df = feat_df.iloc[int(n * 0.58) :].reset_index(drop=True)
    stress_preds = lgbm.predict(stress_eval_df)
    stress_resids = stress_eval_df["load_mw"].to_numpy(dtype=float) - stress_preds

    detector = GridAnomalyDetector().fit(y_cal_clean, lgbm_cal_pred)
    pred_flags, _, _ = detector.detect(stress_resids)
    anomaly_metrics = evaluate_anomaly_detection(
        stress_eval_df["is_anomaly"].to_numpy(dtype=int),
        pred_flags,
    )

    # Test-window predictions (latest 168h for rich interactive telemetry)
    naive_test = naive.predict(test_df)
    ridge_test = ridge.predict(test_df)
    lgbm_test = lgbm.predict(test_df)
    torch_test = torch_net.predict(test_df)

    _, scores_test, events_test = detector.detect(
        test_df["load_mw"].to_numpy(dtype=float) - lgbm_test
    )

    # Drift baselines (PSI) across core grid drivers
    psi_summary = {
        "temp_c": compute_psi(train_df["temp_c"].to_numpy(), test_df["temp_c"].to_numpy()),
        "wind_100m": compute_psi(train_df["wind_100m"].to_numpy(), test_df["wind_100m"].to_numpy()),
        "load_mw": compute_psi(train_df["load_mw"].to_numpy(), test_df["load_mw"].to_numpy()),
    }

    # Global LightGBM gain importances + sample peak-hour TreeSHAP breakdown
    global_importances = lgbm.feature_importances()
    peak_idx = int(np.argmax(lgbm_test[-72:])) + max(0, len(test_df) - 72)
    base_val, raw_contribs = lgbm.explain_row(test_df.iloc[[peak_idx]])
    sample_attribution = {
        "timestamp": str(test_df["timestamp"].iloc[peak_idx]),
        "base_mw": round(base_val, 2),
        "predicted_mw": round(float(lgbm_test[peak_idx]), 2),
        "drivers": group_physical_attributions(raw_contribs),
    }

    # Export last 168 hours of telemetry for instant UI / API queries
    tail_start = max(0, len(test_df) - 168)
    history_window: list[dict[str, object]] = []
    for i in range(tail_start, len(test_df)):
        row = test_df.iloc[i]
        lgbm_hat = float(lgbm_test[i])
        history_window.append(
            {
                "timestamp": str(row["timestamp"]),
                "temp_c": round(float(row["temp_c"]), 2),
                "wind_100m": round(float(row["wind_100m"]), 2),
                "solar_wm2": round(float(row["solar_wm2"]), 1),
                "is_holiday": int(row["is_holiday"]),
                "actual_mw": round(float(row["load_mw"]), 1),
                "hydro_mw": round(float(row["hydro_mw"]), 1),
                "wind_mw": round(float(row["wind_mw"]), 1),
                "solar_mw": round(float(row["solar_mw"]), 1),
                "naive_mw": round(float(naive_test[i]), 1),
                "ridge_mw": round(float(ridge_test[i]), 1),
                "lgbm_mw": round(lgbm_hat, 1),
                "pytorch_mw": round(float(torch_test[i]), 1),
                "lower_90_mw": round(lgbm_hat - q_lgbm, 1),
                "upper_90_mw": round(lgbm_hat + q_lgbm, 1),
                "anomaly_score": float(scores_test[i]),
                "is_anomaly_label": int(row["is_anomaly"]),
                "features": {col: round(float(row[col]), 5) for col in FEATURE_COLUMNS},
            }
        )

    # Reference quantiles for live client-side PSI drift calculation
    ref_quantiles = {
        col: [round(float(x), 3) for x in np.quantile(train_df[col].to_numpy(), np.linspace(0, 1, 11))]
        for col in ("temp_c", "wind_100m", "load_mw")
    }

    artifacts: dict[str, object] = {
        "project": "NORDGRID AI",
        "dataset": asdict(data_summary),
        "walk_forward_benchmarks": [asdict(bm) for bm in benchmarks],
        "conformal": {
            "alpha": 0.10,
            "target_coverage": 0.90,
            "q_hat_lgbm_mw": round(q_lgbm, 2),
            "q_hat_pytorch_mw": round(q_torch, 2),
            "q_hat_ridge_mw": round(q_ridge, 2),
        },
        "anomaly_detection": {
            "residual_std_mw": round(detector.residual_std, 2),
            "ewma_std_mw": round(detector.ewma_std, 2),
            "warning_z": detector.warning_z,
            "critical_z": detector.critical_z,
            "ewma_z": detector.ewma_z,
            "evaluation": anomaly_metrics,
            "recent_test_events": [asdict(ev) for ev in events_test],
        },
        "drift_monitor": {
            "window_psi": psi_summary,
            "reference_deciles": ref_quantiles,
        },
        "explainability": {
            "global_gain_importance": global_importances,
            "sample_peak_attribution": sample_attribution,
            "ridge_weights": ridge.export_weights(),
        },
        "telemetry_168h": history_window,
    }

    artifacts_json_path.parent.mkdir(parents=True, exist_ok=True)
    artifacts_json_path.write_text(json.dumps(artifacts, indent=2), encoding="utf-8")

    bm_df = pd.DataFrame([asdict(bm) for bm in benchmarks])
    bm_df.to_csv(benchmark_csv_path, index=False)

    if sync_web:
        WEB_PUBLIC_ARTIFACTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        WEB_PUBLIC_ARTIFACTS_PATH.write_text(json.dumps(artifacts), encoding="utf-8")

    return artifacts


def main() -> None:
    artifacts = run_full_pipeline()
    print("=== NORDGRID AI // WALK-FORWARD CV BENCHMARKS ===")
    for row in artifacts["walk_forward_benchmarks"]:  # type: ignore[attr-defined]
        print(
            f"{row['model']:<25} | MAE {row['mae_mw']:6.2f} MW | RMSE {row['rmse_mw']:6.2f} MW | "
            f"MAPE {row['mape_pct']:4.2f}% | R2 {row['r2']:.4f} | Cov90 {row['conformal_coverage_90']*100:5.1f}%"
        )
    print("Anomaly eval:", artifacts["anomaly_detection"]["evaluation"])  # type: ignore[index]


if __name__ == "__main__":
    main()
