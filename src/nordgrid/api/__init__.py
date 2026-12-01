"""FastAPI REST service exposing NO1 forecasting, conformal uncertainty, and anomaly APIs."""

from .app import app, create_app

__all__ = ["app", "create_app"]
