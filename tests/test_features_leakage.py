"""Strict causality and physical invariant tests for NO1 feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from nordgrid.data.ingest import _generate_offline_oslo_weather, synthesize_no1_grid_telemetry
from nordgrid.features import FEATURE_COLUMNS, build_features


def _sample_grid_df(hours: int = 420) -> pd.DataFrame:
    weather = _generate_offline_oslo_weather("2024-01-01", "2024-01-20").iloc[:hours].copy()
    return synthesize_no1_grid_telemetry(weather, seed=7)


def test_zero_target_leakage_across_time_cutoff() -> None:
    """Mutating future & contemporaneous load_mw[t:] must never alter features at <= t."""
    base_df = _sample_grid_df()
    cutoff = 300

    mutated_df = base_df.copy()
    mutated_df.loc[cutoff:, "load_mw"] = mutated_df.loc[cutoff:, "load_mw"] + 4500.0

    feat_base = build_features(base_df, drop_warmup=False)
    feat_mut = build_features(mutated_df, drop_warmup=False)

    lag_cols = ["load_lag_24h", "load_lag_168h", "load_roll24_mean_lag24", "load_roll24_std_lag24"]
    np.testing.assert_allclose(
        feat_base.loc[:cutoff, lag_cols].to_numpy(),
        feat_mut.loc[:cutoff, lag_cols].to_numpy(),
        equal_nan=True,
    )


def test_physical_hdd_deep_freeze_and_cyclical_bounds() -> None:
    """Verify cyclical embeddings stay on unit circle and cold-surge features remain nonnegative."""
    df = _sample_grid_df()
    feat = build_features(df, drop_warmup=True)

    assert len(feat) > 150
    for col in FEATURE_COLUMNS:
        assert not feat[col].isna().any(), f"NaN encountered in {col}"

    hour_norm = feat["hour_sin"] ** 2 + feat["hour_cos"] ** 2
    np.testing.assert_allclose(hour_norm, 1.0, atol=1e-6)
    assert (feat["hdd"] >= 0.0).all()
    assert (feat["deep_freeze"] >= 0.0).all()
    assert ((feat["wind_power_proxy"] >= 0.0) & (feat["wind_power_proxy"] <= 1.0)).all()
