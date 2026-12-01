"""Strict causal 24h-ahead feature engineering (zero target leakage)."""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURE_COLUMNS: tuple[str, ...] = (
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
    "doy_sin",
    "doy_cos",
    "is_weekend",
    "is_holiday",
    "temp_c",
    "hdd",
    "deep_freeze",
    "temp_roll24_mean",
    "wind_100m",
    "wind_power_proxy",
    "solar_wm2",
    "load_lag_24h",
    "load_lag_168h",
    "load_roll24_mean_lag24",
    "load_roll24_std_lag24",
)

MIN_HISTORY_HOURS = 192  # 168h weekly lag + 24h causal rolling buffer


def build_features(df: pd.DataFrame, drop_warmup: bool = True) -> pd.DataFrame:
    """Build strictly causal features for day-ahead (24h+) grid forecasting.

    Every autoregressive load feature uses ``shift(24)`` or ``shift(168)`` so
    future and contemporaneous load values ``load_mw[t:]`` are never accessed
    when constructing row ``t``.
    """
    out = df.copy()
    ts = pd.to_datetime(out["timestamp"], utc=True)

    hour = ts.dt.hour.to_numpy(dtype=float)
    dow = ts.dt.dayofweek.to_numpy(dtype=float)
    doy = ts.dt.dayofyear.to_numpy(dtype=float)

    out["hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0)
    out["dow_sin"] = np.sin(2.0 * np.pi * dow / 7.0)
    out["dow_cos"] = np.cos(2.0 * np.pi * dow / 7.0)
    out["doy_sin"] = np.sin(2.0 * np.pi * doy / 365.25)
    out["doy_cos"] = np.cos(2.0 * np.pi * doy / 365.25)
    out["is_weekend"] = (dow >= 5).astype(float)
    out["is_holiday"] = out["is_holiday"].astype(float)

    temp = out["temp_c"].astype(float)
    out["hdd"] = np.maximum(0.0, 17.0 - temp)
    out["deep_freeze"] = np.maximum(0.0, -5.0 - temp) ** 1.25
    out["temp_roll24_mean"] = temp.rolling(24, min_periods=1).mean()

    wind = out["wind_100m"].astype(float)
    wind_norm = np.clip((wind - 3.0) / 11.0, 0.0, 1.0)
    out["wind_power_proxy"] = np.where(wind > 25.0, 0.0, wind_norm ** 2.4)
    out["solar_wm2"] = out["solar_wm2"].astype(float)

    load = out["load_mw"].astype(float)
    # Strict causal lags (>= 24h behind prediction timestamp t)
    load_lag_24 = load.shift(24)
    out["load_lag_24h"] = load_lag_24
    out["load_lag_168h"] = load.shift(168)
    out["load_roll24_mean_lag24"] = load_lag_24.rolling(24, min_periods=24).mean()
    out["load_roll24_std_lag24"] = load_lag_24.rolling(24, min_periods=24).std().fillna(0.0)

    if drop_warmup:
        out = out.dropna(subset=list(FEATURE_COLUMNS)).reset_index(drop=True)
    return out
