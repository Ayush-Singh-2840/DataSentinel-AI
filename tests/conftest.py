"""Shared pytest fixtures for DataSentinel AI unit and integration tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from services.config import AppConfig


@pytest.fixture
def test_config(tmp_path: Path) -> AppConfig:
    """Provide isolated AppConfig with deterministic test thresholds and no live API key."""
    demo_path = Path(__file__).resolve().parent.parent / "data" / "demo_telemetry.csv"
    return AppConfig(
        gemini_api_key="",
        gemini_model="gemini-3.5-flash-lite",
        gemini_timeout_seconds=5.0,
        max_upload_bytes=1024 * 1024,
        max_rows=5000,
        max_cols=20,
        min_rows=15,
        rate_limit_requests=100,
        rate_limit_window_seconds=60,
        default_forecast_horizon=14,
        max_forecast_horizon=60,
        demo_csv_path=demo_path,
        debug=False,
    )


@pytest.fixture
def synthetic_csv_bytes() -> bytes:
    """Create valid synthetic CSV bytes with trend, weekly seasonality, missing values, duplicates, and spikes."""
    rng = np.random.default_rng(7)
    dates = pd.date_range("2026-01-01", periods=60, freq="D")
    t = np.arange(60, dtype=float)
    vals = 100.0 + 1.5 * t + 18.0 * np.sin(2.0 * np.pi * t / 7.0) + rng.normal(0.0, 2.0, size=60)
    vals[15] = 280.0  # Clear spike anomaly
    vals[38] = 10.0   # Clear drop anomaly

    df = pd.DataFrame({"timestamp": dates.strftime("%Y-%m-%d"), "throughput": np.round(vals, 2)})
    df.loc[10, "throughput"] = np.nan
    df = pd.concat([df, df.iloc[[5]]], ignore_index=True)
    return df.to_csv(index=False).encode("utf-8")
