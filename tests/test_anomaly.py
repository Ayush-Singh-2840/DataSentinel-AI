"""Unit tests for Isolation Forest anomaly detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from services.anomaly import detect_anomalies


def test_detect_anomalies_identifies_injected_outliers() -> None:
    dates = pd.date_range("2026-03-01", periods=80, freq="D")
    rng = np.random.default_rng(11)
    vals = 500.0 + rng.normal(0.0, 5.0, size=80)
    vals[20] = 920.0  # Extreme positive spike
    vals[55] = 140.0  # Extreme negative drop

    df = pd.DataFrame({"timestamp": dates, "value": vals})
    report = detect_anomalies(df)

    assert report["total_points"] == 80
    assert report["anomaly_count"] >= 2
    flagged_indices = set(report["anomaly_indices"])
    assert 20 in flagged_indices
    assert 55 in flagged_indices
    assert all(item["severity"] in {"Critical", "High", "Medium"} for item in report["anomalies"])


def test_detect_anomalies_constant_series_returns_zero() -> None:
    dates = pd.date_range("2026-03-01", periods=30, freq="D")
    df = pd.DataFrame({"timestamp": dates, "value": np.full(30, 42.0)})
    report = detect_anomalies(df)
    assert report["anomaly_count"] == 0
    assert report["anomalies"] == []


def test_anomaly_filter_rejects_post_spike_false_positives():
    import random

    rng = random.Random(42)
    values = []

    for i in range(120):
        value = 500 + i * 4 + rng.randint(-30, 30)
        if i in [25, 60, 95]:
            value *= 3
        values.append(value)

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=120, freq="D"),
        "value": values,
    })

    report = detect_anomalies(df)

    assert report["anomaly_count"] == 3
    assert set(report["anomaly_indices"]) == {25, 60, 95}
