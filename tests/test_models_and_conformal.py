"""Model training, determinism, baseline dominance & Split Conformal tests."""

from __future__ import annotations

import numpy as np

from nordgrid.conformal import SplitConformalCalibrator
from nordgrid.data.ingest import _generate_offline_oslo_weather, synthesize_no1_grid_telemetry
from nordgrid.evaluation import compute_regression_metrics
from nordgrid.features import build_features
from nordgrid.models import (
    LightGBMForecaster,
    PyTorchTemporalForecaster,
    RidgeForecaster,
    SeasonalNaiveForecaster,
)


def _split_sample_data():
    weather = _generate_offline_oslo_weather("2023-01-01", "2024-03-31")
    raw = synthesize_no1_grid_telemetry(weather, seed=19)
    raw["is_anomaly"] = 0
    feat = build_features(raw, drop_warmup=True)

    n = len(feat)
    t1 = int(n * 0.60)
    t2 = int(n * 0.80)
    return feat.iloc[:t1], feat.iloc[t1:t2], feat.iloc[t2:]


def test_ml_and_pytorch_beat_seasonal_naive_and_calibrate_conformal() -> None:
    train_df, cal_df, test_df = _split_sample_data()
    y_train = train_df["load_mw"].to_numpy(dtype=float)
    y_cal = cal_df["load_mw"].to_numpy(dtype=float)
    y_test = test_df["load_mw"].to_numpy(dtype=float)

    naive = SeasonalNaiveForecaster().fit(train_df, y_train)
    ridge = RidgeForecaster().fit(train_df, y_train)
    lgbm = LightGBMForecaster(n_estimators=160).fit(train_df, y_train)
    torch_net = PyTorchTemporalForecaster(epochs=10, seed=42).fit(train_df, y_train)

    naive_mae = compute_regression_metrics(y_test, naive.predict(test_df))["mae_mw"]
    ridge_mae = compute_regression_metrics(y_test, ridge.predict(test_df))["mae_mw"]
    lgbm_mae = compute_regression_metrics(y_test, lgbm.predict(test_df))["mae_mw"]
    torch_mae = compute_regression_metrics(y_test, torch_net.predict(test_df))["mae_mw"]

    assert ridge_mae < naive_mae
    assert lgbm_mae < naive_mae
    assert torch_mae < naive_mae

    # Split Conformal coverage validation (~90% target on held-out slice)
    calibrator = SplitConformalCalibrator(alpha=0.10)
    q_hat = calibrator.calibrate(y_cal, lgbm.predict(cal_df))
    assert q_hat > 0.0
    lo, hi = calibrator.predict_interval(lgbm.predict(test_df))
    cov = calibrator.empirical_coverage(y_test, lo, hi)
    assert 0.78 <= cov <= 0.99


def test_pytorch_forecaster_is_deterministic_under_seed() -> None:
    train_df, _, test_df = _split_sample_data()
    y_train = train_df["load_mw"].to_numpy(dtype=float)

    m1 = PyTorchTemporalForecaster(epochs=6, seed=123).fit(train_df, y_train)
    m2 = PyTorchTemporalForecaster(epochs=6, seed=123).fit(train_df, y_train)

    np.testing.assert_allclose(m1.predict(test_df), m2.predict(test_df), rtol=1e-5, atol=1e-3)
