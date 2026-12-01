"""Statistical and regularized linear baseline forecasters."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

from ..features import FEATURE_COLUMNS


class SeasonalNaiveForecaster:
    """Weekly seasonal baseline predicting load_mw(t) = load_mw(t - 168h)."""

    name = "Seasonal Naïve (t-168h)"

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SeasonalNaiveForecaster":
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return X["load_lag_168h"].to_numpy(dtype=float)


class RidgeForecaster:
    """Standardized Ridge Regression baseline with exact linear attribution."""

    name = "Ridge Regression"

    def __init__(self, alpha: float = 10.0) -> None:
        self.alpha = alpha
        self.scaler = StandardScaler()
        self.model = Ridge(alpha=alpha, random_state=42)
        self.feature_names = list(FEATURE_COLUMNS)

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "RidgeForecaster":
        X_mat = X[self.feature_names].to_numpy(dtype=float)
        X_scaled = self.scaler.fit_transform(X_mat)
        self.model.fit(X_scaled, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_mat = X[self.feature_names].to_numpy(dtype=float)
        X_scaled = self.scaler.transform(X_mat)
        return self.model.predict(X_scaled)

    def explain_row(self, X_row: pd.DataFrame) -> tuple[float, dict[str, float]]:
        """Exact additive linear feature contributions summing to y_hat - intercept."""
        x_vec = X_row[self.feature_names].to_numpy(dtype=float)[0]
        x_scaled = self.scaler.transform(x_vec.reshape(1, -1))[0]
        contribs = x_scaled * self.model.coef_
        base = float(self.model.intercept_)
        return base, {col: float(val) for col, val in zip(self.feature_names, contribs)}

    def export_weights(self) -> dict[str, object]:
        """Export standardized weights for portable telemetry & client-side counterfactuals."""
        return {
            "features": self.feature_names,
            "means": [round(float(m), 6) for m in self.scaler.mean_],
            "scales": [round(float(s), 6) for s in self.scaler.scale_],
            "coefs": [round(float(c), 6) for c in self.model.coef_],
            "intercept": round(float(self.model.intercept_), 4),
        }
