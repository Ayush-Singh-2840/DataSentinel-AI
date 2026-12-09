import pandas as pd
import pytest

from services.analyzer import (
    _safe_float,
    analyze_series,
)
from services.validator import ValidationError


@pytest.mark.parametrize(("frequency", "expected"), [
    ("min", "Minutely"),
    ("7D", "Weekly"),
    ("30D", "Monthly"),
    ("90D", "Multi-month / Irregular"),
])
def test_sampling_cadences(frequency, expected):
    df = pd.DataFrame({
        "timestamp": pd.date_range(
            "2020-01-01", periods=20, freq=frequency
        ),
        "value": range(20),
    })

    result = analyze_series(df, "timestamp", "value")

    assert result.statistics["cadence"] == expected


def test_invalid_timestamps():
    df = pd.DataFrame({
        "timestamp": ["invalid"] * 20,
        "value": range(20),
    })

    with pytest.raises(ValidationError, match="No valid timestamps"):
        analyze_series(df, "timestamp", "value")


@pytest.mark.parametrize("value", [
    float("nan"),
    float("inf"),
    float("-inf"),
])
def test_nonfinite_statistics(value):
    assert _safe_float(value) == 0.0


def test_zero_initial_mean():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20),
        "value": [0] * 4 + [10] * 16,
    })

    result = analyze_series(df, "timestamp", "value")

    assert result.statistics["observation_count"] == 20
    assert result.statistics["mean"] == 8.0


def test_downward_trend():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20),
        "value": list(range(100, 80, -1)),
    })

    result = analyze_series(df, "timestamp", "value")

    assert result.statistics["trend_direction"] == "Downward"
    assert result.statistics["trend_slope_per_step"] < 0


def test_imputation_and_removed_points_are_distinct():
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=30),
        "value": [None, 100, None, 900] + [200] * 26,
    })

    result = analyze_series(df, "timestamp", "value")
    quality = result.quality_report

    assert quality["imputed_points"] == 1
    assert quality["dropped_leading_points"] == 1
    assert quality["cleaned_rows"] == 29
    assert quality["missing_target_values"] == 2
