"""Gradient Boosted Trees (LightGBM) forecaster with exact TreeSHAP contributions."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from ..features import FEATURE_COLUMNS


class LightGBMForecaster:
    """LightGBM tabular time-series regressor with exact TreeSHAP explanations."""

    name = "LightGBM"

    def __init__(
        self,
        n_estimators: int = 380,
        learning_rate: float = 0.045,
        num_leaves: int = 31,
        random_state: int = 42,
    ) -> None:
        self.feature_names = list(FEATURE_COLUMNS)
        self.model = LGBMRegressor(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
            subsample=0.88,
            colsample_bytree=0.90,
            min_child_samples=20,
            random_state=random_state,
            n_jobs=4,
            verbose=-1,
        )

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LightGBMForecaster":
        X_df = X[self.feature_names]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(X_df, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        X_df = X[self.feature_names]
        return np.asarray(self.model.predict(X_df), dtype=float)

    def explain_row(self, X_row: pd.DataFrame) -> tuple[float, dict[str, float]]:
        """Compute exact TreeSHAP feature contributions via LightGBM pred_contrib."""
        X_df = X_row[self.feature_names].iloc[[0]]
        raw = np.asarray(self.model.predict(X_df, pred_contrib=True), dtype=float)[0]
        contribs = {col: float(val) for col, val in zip(self.feature_names, raw[:-1])}
        base_value = float(raw[-1])
        return base_value, contribs

    def feature_importances(self) -> dict[str, float]:
        """Normalized gain-based global feature importances."""
        gains = np.asarray(self.model.booster_.feature_importance(importance_type="gain"), dtype=float)
        total = float(gains.sum()) or 1.0
        pairs = sorted(zip(self.feature_names, gains / total), key=lambda kv: kv[1], reverse=True)
        return {col: round(float(score), 4) for col, score in pairs}
