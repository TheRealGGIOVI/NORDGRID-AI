"""Data ingestion and physical calibration for Norwegian Zone NO1 (Oslo)."""

from .ingest import DataSummary, ensure_dataset, fetch_oslo_weather, load_dataset

__all__ = ["DataSummary", "ensure_dataset", "fetch_oslo_weather", "load_dataset"]
