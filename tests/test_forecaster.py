"""Unit tests for chronological forecasting, validation metrics, and confidence bounds."""

from __future__ import annotations

import numpy as np
import pandas as pd

from services.forecaster import generate_forecast


def test_generate_forecast_chronological_validation_and_bounds() -> None:
    dates = pd.date_range("2026-01-01", periods=90, freq="D")
    t = np.arange(90, dtype=float)
    vals = 200.0 + 3.0 * t + 25.0 * np.sin(2.0 * np.pi * t / 7.0)
    df = pd.DataFrame({"timestamp": dates, "value": vals})

    fc = generate_forecast(df, horizon=14, median_step_seconds=86400.0)
    assert fc["horizon_steps"] == 14
    assert len(fc["forecast_points"]) == 14
    assert fc["train_size"] + fc["validation_size"] == 90
    assert len(fc["validation_series"]) == fc["validation_size"]

    ml_m = fc["metrics"]["ml_model"]
    naive_m = fc["metrics"]["naive_baseline"]
    assert ml_m["mae"] >= 0
    assert ml_m["rmse"] >= ml_m["mae"]
    assert ml_m["rmse"] < naive_m["rmse"]
    assert fc["metrics"]["beats_naive_baseline"] is True

    # Confidence intervals must bracket predicted values and widen over time
    widths = [pt["upper_bound"] - pt["lower_bound"] for pt in fc["forecast_points"]]
    for pt in fc["forecast_points"]:
        assert pt["lower_bound"] <= pt["predicted"] <= pt["upper_bound"]
    assert widths[-1] > widths[0]
    assert len(fc["limitations"]) >= 3


def test_generate_forecast_small_hourly_series() -> None:
    dates = pd.date_range("2026-05-01", periods=16, freq="h")
    vals = np.linspace(10.0, 25.0, 16)
    df = pd.DataFrame({"timestamp": dates, "value": vals})

    fc = generate_forecast(df, horizon=5, median_step_seconds=3600.0)
    assert len(fc["forecast_points"]) == 5
    assert ":" in fc["forecast_points"][0]["timestamp"]
