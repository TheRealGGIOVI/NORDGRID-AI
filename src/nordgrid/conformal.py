"""Split Conformal Prediction for distribution-free 90% prediction intervals."""

from __future__ import annotations

import numpy as np


class SplitConformalCalibrator:
    """Finite-sample Split Conformal uncertainty calibrator for regression intervals."""

    def __init__(self, alpha: float = 0.10) -> None:
        if not 0.0 < alpha < 1.0:
            raise ValueError("alpha must lie strictly between 0 and 1.")
        self.alpha = alpha
        self.q_hat: float = 0.0
        self.n_calib: int = 0

    def calibrate(self, y_calib: np.ndarray, y_pred_calib: np.ndarray) -> float:
        """Calibrate symmetric conformal half-width q_hat with finite-sample correction."""
        residuals = np.abs(np.asarray(y_calib, dtype=float) - np.asarray(y_pred_calib, dtype=float))
        n = len(residuals)
        if n == 0:
            raise ValueError("Calibration set cannot be empty.")
        self.n_calib = n
        quantile_level = min(1.0, float(np.ceil((n + 1) * (1.0 - self.alpha)) / n))
        self.q_hat = float(np.quantile(residuals, quantile_level, method="higher"))
        return self.q_hat

    def predict_interval(self, y_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return [lower, upper] prediction intervals around point forecasts."""
        preds = np.asarray(y_pred, dtype=float)
        return preds - self.q_hat, preds + self.q_hat

    @staticmethod
    def empirical_coverage(y_true: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
        """Fraction of realized targets contained within [lower, upper]."""
        yt = np.asarray(y_true, dtype=float)
        inside = (yt >= np.asarray(lower, dtype=float)) & (yt <= np.asarray(upper, dtype=float))
        return float(np.mean(inside))
