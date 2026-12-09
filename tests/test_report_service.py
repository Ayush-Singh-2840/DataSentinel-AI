"""Unit tests for Markdown, JSON, and formula-injection-safe CSV reports."""

from __future__ import annotations

import json

from services.report_service import (
    build_csv_report,
    build_json_report,
    build_markdown_report,
    sanitize_csv_cell,
)


def test_sanitize_csv_cell_neutralizes_formula_prefixes() -> None:
    assert sanitize_csv_cell("=CMD|' /C calc'!A0") == "'=CMD|' /C calc'!A0"
    assert sanitize_csv_cell("+1+1") == "'+1+1"
    assert sanitize_csv_cell("-2+3") == "'-2+3"
    assert sanitize_csv_cell("@SUM(A1:A2)") == "'@SUM(A1:A2)"
    assert sanitize_csv_cell("normal_text") == "normal_text"


def test_report_builders_output_valid_formats() -> None:
    sample = {
        "metadata": {"dataset_name": "demo.csv", "date_column": "timestamp", "target_column": "rps"},
        "data_quality": {
            "raw_rows": 50,
            "cleaned_rows": 49,
            "missing_target_values": 1,
            "missing_target_pct": 2.0,
            "duplicate_timestamps": 1,
            "exact_duplicate_rows": 1,
            "completeness_pct": 96.0,
        },
        "statistics": {
            "start_date": "2026-01-01",
            "end_date": "2026-02-19",
            "cadence": "Daily",
            "mean": 100.0,
            "median": 99.0,
            "std": 8.0,
            "min": 80.0,
            "max": 130.0,
            "iqr": 10.0,
            "q1": 95.0,
            "q3": 105.0,
            "trend_direction": "Upward",
            "overall_change_pct": 12.5,
        },
        "anomalies": {
            "anomaly_count": 1,
            "anomalies": [
                {
                    "timestamp": "2026-01-15",
                    "value": 130.0,
                    "expected_value": 100.0,
                    "deviation_pct": 30.0,
                    "severity": "High",
                    "reason": "=HYPERLINK(\"http://evil\") spike",
                }
            ],
        },
        "forecast": {
            "model_name": "Ridge Pipeline",
            "train_size": 39,
            "validation_size": 10,
            "metrics": {
                "ml_model": {"mae": 2.1, "rmse": 2.8, "mape_pct": 2.0},
                "naive_baseline": {"mae": 6.4, "rmse": 7.9, "mape_pct": 6.2},
                "moving_avg_baseline": {"mae": 7.1, "rmse": 8.5, "mape_pct": 7.0},
            },
            "forecast_points": [
                {"step": 1, "timestamp": "2026-02-20", "predicted": 112.0, "lower_bound": 106.0, "upper_bound": 118.0}
            ],
            "limitations": ["Sample limitation note."],
        },
        "insights": {
            "model": "Deterministic Heuristic Engine",
            "risk_level": "Moderate",
            "executive_summary": "Summary line.",
            "forecast_outlook": "Outlook line.",
            "recommendations": [
                {"priority": "High", "title": "Check Spike", "action": "Inspect logs", "rationale": "High deviation"}
            ],
        },
    }

    md = build_markdown_report(sample)
    assert "# DataSentinel AI — Intelligence Report: demo.csv" in md
    assert "Chronological Validation" in md

    parsed = json.loads(build_json_report(sample))
    assert parsed["metadata"]["dataset_name"] == "demo.csv"

    csv_text = build_csv_report(sample)
    assert "'=HYPERLINK" in csv_text
    assert "FORECAST,2026-02-20" in csv_text


def test_csv_numeric_values_and_malicious_strings() -> None:
    assert sanitize_csv_cell(-100.5) == "-100.5"
    assert sanitize_csv_cell(100) == "100"
    assert sanitize_csv_cell("=1+1") == "'=1+1"
    assert sanitize_csv_cell("  =1+1") == "'  =1+1"

    sample = {
        "anomalies": {
            "anomalies": [{
                "timestamp": "2026-01-01",
                "value": "=1+1",
                "expected_value": -100,
                "deviation_pct": "@SUM(A1:A2)",
                "severity": "High",
                "reason": "Test",
            }]
        },
        "forecast": {
            "model_name": "Ridge",
            "forecast_points": [],
        },
    }

    result = build_csv_report(sample)

    assert "'=1+1" in result
    assert "'@SUM(A1:A2)" in result
    assert ",-100," in result
