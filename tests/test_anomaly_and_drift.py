"""Tests for GridAnomalyDetector (Z-score + EWMA) and PSI drift monitor."""

from __future__ import annotations

import numpy as np

from nordgrid.anomaly import GridAnomalyDetector, compute_psi, evaluate_anomaly_detection


def test_detector_flags_point_spikes_and_ewma_shifts() -> None:
    rng = np.random.default_rng(11)
    y_cal = np.full(400, 5000.0)
    y_pred_cal = y_cal + rng.normal(0.0, 95.0, size=400)

    detector = GridAnomalyDetector().fit(y_cal, y_pred_cal)

    residuals = rng.normal(0.0, 75.0, size=60)
    y_true = np.zeros(60, dtype=int)
    # Inject a sudden substation surge and a sustained grid imbalance
    residuals[20:23] = +780.0
    y_true[20:23] = 1
    residuals[45:50] = -420.0
    y_true[45:50] = 1

    flags, scores, events = detector.detect(residuals)
    metrics = evaluate_anomaly_detection(y_true, flags)

    assert len(events) >= 2
    assert np.max(scores) >= 3.8
    assert metrics["recall"] >= 0.70
    assert metrics["precision"] >= 0.60


def test_psi_distinguishes_stable_vs_drifted_distributions() -> None:
    rng = np.random.default_rng(22)
    ref = rng.normal(5.0, 4.0, size=2000)
    same = rng.normal(5.1, 4.0, size=1000)
    shifted = rng.normal(-12.0, 4.0, size=1000)

    res_same = compute_psi(ref, same)
    res_shifted = compute_psi(ref, shifted)

    assert res_same["psi"] < 0.05
    assert res_same["status"] == "stable"
    assert res_shifted["psi"] >= 0.25
    assert res_shifted["status"] == "drift"
