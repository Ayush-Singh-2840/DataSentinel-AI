"""Sanitized downloadable report generators (Markdown, JSON, and formula-safe CSV)."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from services.validator import sanitize_identifier

_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> str:
    """Neutralize spreadsheet formula injection in exported CSV cells."""
    if type(value) in (int, float):
        return str(value)

    text = str(value) if value is not None else ""
    stripped = text.lstrip()
    if (text and text[0] in _FORMULA_PREFIXES) or (stripped and stripped[0] in _FORMULA_PREFIXES):
        return f"'{text}"
    return text


def _md_cell(value: Any) -> str:
    """Escape Markdown table pipes and line breaks in untrusted report values."""
    return str(value if value is not None else "").replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def build_markdown_report(analysis_result: dict[str, Any]) -> str:
    """Render a clean executive Markdown report from an analysis payload."""
    meta = analysis_result["metadata"]
    quality = analysis_result["data_quality"]
    stats = analysis_result["statistics"]
    anom = analysis_result["anomalies"]
    fc = analysis_result["forecast"]
    insights = analysis_result["insights"]

    dataset = sanitize_identifier(meta.get("dataset_name", "dataset"))
    target = sanitize_identifier(meta.get("target_column", "metric"))
    ml_m = fc["metrics"]["ml_model"]
    naive_m = fc["metrics"]["naive_baseline"]
    ma_m = fc["metrics"]["moving_avg_baseline"]

    lines: list[str] = [
        f"# DataSentinel AI — Intelligence Report: {dataset}",
        "",
        f"- **Target Metric:** `{target}`",
        f"- **Time Column:** `{sanitize_identifier(meta.get('date_column', 'timestamp'))}`",
        f"- **Date Range:** {stats['start_date']} to {stats['end_date']} ({stats['cadence']})",
        f"- **Intelligence Engine:** {insights['model']} (Risk Level: **{insights['risk_level']}**)",
        "",
        "## 1. Executive Summary",
        insights["executive_summary"],
        "",
        "## 2. Data Quality & Hygiene Audit",
        f"- Raw rows: {quality['raw_rows']} | Cleaned rows: {quality['cleaned_rows']}",
        f"- Missing target values: {quality['missing_target_values']} ({quality['missing_target_pct']}%)",
        f"- Duplicate timestamps: {quality['duplicate_timestamps']} | Exact duplicate rows: {quality['exact_duplicate_rows']}",
        f"- Completeness score: {quality['completeness_pct']}%",
        "",
        "## 3. Statistical Summary",
        "| Metric | Value |",
        "| --- | ---: |",
        f"| Mean | {stats['mean']} |",
        f"| Median | {stats['median']} |",
        f"| Std Dev | {stats['std']} |",
        f"| Min / Max | {stats['min']} / {stats['max']} |",
        f"| IQR (Q1–Q3) | {stats['iqr']} ({stats['q1']}–{stats['q3']}) |",
        f"| Trend Direction | {stats['trend_direction']} ({stats['overall_change_pct']:+.2f}%) |",
        "",
        f"## 4. Isolation Forest Anomaly Detection ({anom['anomaly_count']} Detected)",
    ]

    if anom["anomalies"]:
        lines.extend(
            [
                "| Timestamp | Value | Expected | Deviation | Severity | Reason |",
                "| --- | ---: | ---: | ---: | --- | --- |",
            ]
        )
        for item in anom["anomalies"]:
            lines.append(
                f"| {_md_cell(item['timestamp'])} | {item['value']} | {item['expected_value']} | "
                f"{item['deviation_pct']:+.2f}% | {_md_cell(item['severity'])} | {_md_cell(item['reason'])} |"
            )
    else:
        lines.append("No statistically significant anomalies detected.")

    lines.extend(
        [
            "",
            "## 5. Chronological Validation & Forecast Metrics",
            f"- **Model:** {fc['model_name']}",
            f"- **Split:** {fc['train_size']} training observations -> {fc['validation_size']} chronological holdout observations",
            "",
            "| Model | MAE | RMSE | MAPE (%) |",
            "| --- | ---: | ---: | ---: |",
            f"| ML Forecaster | {ml_m['mae']} | {ml_m['rmse']} | {ml_m['mape_pct']}% |",
            f"| Naive Persistence Baseline | {naive_m['mae']} | {naive_m['rmse']} | {naive_m['mape_pct']}% |",
            f"| Moving Average Baseline | {ma_m['mae']} | {ma_m['rmse']} | {ma_m['mape_pct']}% |",
            "",
            f"**Forecast Outlook:** {insights['forecast_outlook']}",
            "",
            "| Step | Timestamp | Predicted | Lower Estimate | Upper Estimate |",
            "| ---: | --- | ---: | ---: | ---: |",
        ]
    )

    for pt in fc["forecast_points"]:
        lines.append(
            f"| {pt['step']} | {pt['timestamp']} | {pt['predicted']} | {pt['lower_bound']} | {pt['upper_bound']} |"
        )

    lines.extend(["", "## 6. Actionable Recommendations"])
    for idx, rec in enumerate(insights["recommendations"], start=1):
        lines.append(f"{idx}. **[{rec['priority']}] {rec['title']}** — {rec['action']} *(Rationale: {rec['rationale']})*")

    lines.extend(["", "## 7. Prediction Limitations & Methodology"])
    for lim in fc["limitations"]:
        lines.append(f"- {lim}")

    return "\n".join(lines) + "\n"


def build_json_report(analysis_result: dict[str, Any]) -> str:
    """Serialize sanitized JSON report with pretty formatting."""
    return json.dumps(analysis_result, indent=2, allow_nan=False)


def build_csv_report(analysis_result: dict[str, Any]) -> str:
    """Build formula-injection-safe CSV export containing detected anomalies and future forecast."""
    output = io.StringIO()
    writer = csv.writer(output)
    writer.writerow(
        [
            "record_type",
            "timestamp",
            "value_or_predicted",
            "expected_or_lower_ci",
            "upper_ci",
            "deviation_pct_or_step",
            "severity_or_model",
            "notes",
        ]
    )

    for anom in analysis_result["anomalies"]["anomalies"]:
        writer.writerow(
            [
                "ANOMALY",
                sanitize_csv_cell(anom["timestamp"]),
                sanitize_csv_cell(anom["value"]),
                sanitize_csv_cell(anom["expected_value"]),
                "",
                sanitize_csv_cell(anom["deviation_pct"]),
                sanitize_csv_cell(anom["severity"]),
                sanitize_csv_cell(anom["reason"]),
            ]
        )

    for pt in analysis_result["forecast"]["forecast_points"]:
        writer.writerow(
            [
                "FORECAST",
                sanitize_csv_cell(pt["timestamp"]),
                sanitize_csv_cell(pt["predicted"]),
                sanitize_csv_cell(pt["lower_bound"]),
                sanitize_csv_cell(pt["upper_bound"]),
                sanitize_csv_cell(pt["step"]),
                sanitize_csv_cell(analysis_result["forecast"]["model_name"]),
                "Chronologically validated multi-step forecast",
            ]
        )

    return output.getvalue()
