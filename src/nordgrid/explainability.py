"""Physical driver grouping for transparent grid forecast attributions."""

from __future__ import annotations

PHYSICAL_GROUPS: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "Thermal Demand (HDD & Freeze)",
        ("temp_c", "hdd", "deep_freeze", "temp_roll24_mean"),
    ),
    (
        "Grid Load Momentum (Lags)",
        ("load_lag_24h", "load_lag_168h", "load_roll24_mean_lag24", "load_roll24_std_lag24"),
    ),
    (
        "Diurnal Peak Schedule",
        ("hour_sin", "hour_cos"),
    ),
    (
        "Calendar & Norwegian Holidays",
        ("dow_sin", "dow_cos", "doy_sin", "doy_cos", "is_weekend", "is_holiday"),
    ),
    (
        "Wind Generation & Chill",
        ("wind_100m", "wind_power_proxy"),
    ),
    (
        "Solar Offset",
        ("solar_wm2",),
    ),
)


def group_physical_attributions(raw_contribs: dict[str, float]) -> list[dict[str, object]]:
    """Aggregate 19 causal feature attributions into 6 physical drivers preserving sum."""
    grouped: list[dict[str, object]] = []
    for driver_name, cols in PHYSICAL_GROUPS:
        delta = sum(float(raw_contribs.get(col, 0.0)) for col in cols)
        grouped.append({"driver": driver_name, "delta_mw": round(delta, 2)})
    grouped.sort(key=lambda item: abs(float(item["delta_mw"])), reverse=True)
    return grouped
