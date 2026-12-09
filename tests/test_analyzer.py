"""Unit tests for data hygiene diagnostics and vectorized statistical analysis."""

from __future__ import annotations

import pandas as pd
import pytest

from services.analyzer import analyze_series
from services.validator import ValidationError


def test_analyze_series_detects_missing_duplicates_and_stats() -> None:
    dates = pd.date_range("2026-01-01", periods=20, freq="D").strftime("%Y-%m-%d").tolist()
    values = [float(100 + i * 5) for i in range(20)]
    df = pd.DataFrame({"timestamp": dates, "metric": values})
    df.loc[4, "metric"] = None
    df.loc[12, "metric"] = None
    df = pd.concat([df, df.iloc[[2, 2]]], ignore_index=True)

    bundle = analyze_series(df, "timestamp", "metric")
    assert bundle.quality_report["raw_rows"] == 22
    assert bundle.quality_report["cleaned_rows"] == 20
    assert bundle.quality_report["exact_duplicate_rows"] == 2
    assert bundle.quality_report["duplicate_timestamps"] == 2
    assert bundle.quality_report["missing_target_values"] == 2
    assert bundle.quality_report["imputed_points"] == 2
    assert bundle.statistics["cadence"] == "Daily"
    assert bundle.statistics["trend_direction"] == "Upward"
    assert bundle.statistics["overall_change_pct"] > 0


def test_analyze_series_handles_hourly_cadence_and_insufficient_valid_rows() -> None:
    dates = pd.date_range("2026-01-01", periods=20, freq="h").strftime("%Y-%m-%d %H:%M:%S").tolist()
    df = pd.DataFrame({"timestamp": dates, "metric": [50.0] * 20})
    bundle = analyze_series(df, "timestamp", "metric")
    assert bundle.statistics["cadence"] == "Hourly"
    assert bundle.statistics["trend_direction"] == "Stable"

    sparse_df = df.copy()
    sparse_df.loc[5:, "metric"] = None
    with pytest.raises(ValidationError):
        analyze_series(sparse_df, "timestamp", "metric", min_valid_points=15)


def test_causal_missing_value_imputation() -> None:
    import pandas as pd

    from services.analyzer import analyze_series

    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=30),
        "value": [None, 100, None, 900] + [200] * 26,
    })

    result = analyze_series(df, "timestamp", "value")
    clean = result.clean_df

    assert len(clean) == 29
    assert clean.iloc[1]["value"] == 100
    assert bool(clean.iloc[1]["is_imputed"])
    assert result.quality_report["completeness_pct"] == 93.33


def test_completeness_does_not_double_count() -> None:
    import pandas as pd

    from services.analyzer import analyze_series

    df = pd.DataFrame({
        "timestamp": ["invalid"] + [
            f"2026-01-{i:02d}" for i in range(2, 21)
        ],
        "value": [None] + list(range(1, 20)),
    })

    result = analyze_series(df, "timestamp", "value")

    assert result.quality_report["completeness_pct"] == 95.0
