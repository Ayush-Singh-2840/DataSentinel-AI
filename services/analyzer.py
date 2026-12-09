"""Time-series data quality diagnostics, cleaning, and vectorized statistical analysis."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from services.validator import ValidationError


@dataclass(frozen=True)
class AnalysisBundle:
    """Cleaned time-series DataFrame paired with data quality and statistical summaries."""

    clean_df: pd.DataFrame
    quality_report: dict[str, Any]
    statistics: dict[str, Any]


def _infer_cadence(timestamps: pd.Series) -> tuple[str, float]:
    """Infer dominant sampling cadence label and median step duration in seconds."""
    diffs = timestamps.diff().dropna().dt.total_seconds()
    positive_diffs = diffs[diffs > 0]
    if positive_diffs.empty:
        return "Daily (assumed)", 86400.0

    median_sec = float(positive_diffs.median())
    if median_sec <= 90:
        return "Minutely", median_sec
    if median_sec <= 5400:
        return "Hourly", median_sec
    if median_sec <= 129600:
        return "Daily", median_sec
    if median_sec <= 864000:
        return "Weekly", median_sec
    if median_sec <= 3024000:
        return "Monthly", median_sec
    return "Multi-month / Irregular", median_sec


def _safe_float(value: Any, decimals: int = 4) -> float:
    """Convert scalar to finite rounded float."""
    num = float(value)
    if not np.isfinite(num):
        return 0.0
    return round(num, decimals)


def _clean_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    min_valid_points: int,
) -> tuple[pd.DataFrame, dict[str, Any], int]:
    """Clean observations and generate data quality diagnostics."""
    raw_rows = len(df)
    exact_duplicate_rows = int(df.duplicated().sum())
    total_missing_cells_all_cols = int(df.isna().sum().sum())

    parsed_ts = pd.to_datetime(df[date_col], errors="coerce", format="mixed")
    numeric_vals = pd.to_numeric(df[target_col], errors="coerce")

    invalid_timestamp_count = int(parsed_ts.isna().sum())
    missing_target_mask = numeric_vals.isna()
    missing_target_count = int(missing_target_mask.sum())

    missing_timestamps_sample = [
        str(val) for val in df.loc[missing_target_mask, date_col].head(15).tolist()
    ]

    working = pd.DataFrame(
        {
            "timestamp": parsed_ts,
            "value": numeric_vals,
        }
    )

    # Drop rows without valid timestamps
    working = working.dropna(subset=["timestamp"]).copy()
    if working.empty:
        raise ValidationError("No valid timestamps remained after parsing.", status_code=400)

    # Detect duplicate timestamps before aggregation
    dup_ts_mask = working.duplicated(subset=["timestamp"], keep=False)
    duplicate_timestamp_count = int(working.duplicated(subset=["timestamp"], keep="first").sum())
    duplicate_ts_samples = [
        ts.isoformat() for ts in working.loc[dup_ts_mask, "timestamp"].drop_duplicates().head(10)
    ]

    # Sort chronologically and aggregate duplicate timestamps by mean
    working = working.sort_values("timestamp", kind="mergesort")
    if duplicate_timestamp_count > 0:
        working = (
            working.groupby("timestamp", as_index=False, sort=True)["value"]
            .mean()
        )

    valid_observed_count = int(working["value"].notna().sum())
    if valid_observed_count < min_valid_points:
        raise ValidationError(
            f"At least {min_valid_points} valid non-missing observations are required after cleaning "
            f"(found {valid_observed_count}).",
            status_code=400,
        )

    is_imputed = working["value"].isna()
    missing_before_fill = int(is_imputed.sum())

    # Causal forward fill prevents future observations leaking into training.
    working["value"] = working["value"].ffill()
    working = working.dropna(subset=["value"]).copy()
    working["value"] = working["value"].astype(float)
    working["is_imputed"] = is_imputed.loc[working.index].to_numpy(dtype=bool)
    imputed_count = int(working["is_imputed"].sum())
    dropped_leading_points = missing_before_fill - imputed_count
    working = working.reset_index(drop=True)

    n = len(working)
    quality_report = {
        "raw_rows": raw_rows,
        "cleaned_rows": int(n),
        "exact_duplicate_rows": exact_duplicate_rows,
        "duplicate_timestamps": duplicate_timestamp_count,
        "duplicate_timestamp_samples": duplicate_ts_samples,
        "invalid_timestamps": invalid_timestamp_count,
        "missing_target_values": missing_target_count,
        "missing_target_pct": _safe_float((missing_target_count / max(1, raw_rows)) * 100.0, 2),
        "missing_timestamp_samples": missing_timestamps_sample,
        "total_missing_cells_all_cols": total_missing_cells_all_cols,
        "imputed_points": imputed_count,
        "dropped_leading_points": dropped_leading_points,
        "completeness_pct": _safe_float(
            float((parsed_ts.notna() & numeric_vals.notna()).mean()) * 100.0,
            2,
        ),
        "cleaning_actions": [
            f"Aggregated {duplicate_timestamp_count} duplicate timestamp record(s) by mean."
            if duplicate_timestamp_count > 0
            else "No duplicate timestamps found.",
            f"Imputed {imputed_count} missing target value(s) via causal forward fill."
            if imputed_count > 0
            else "No missing target values required imputation.",
            f"Removed {dropped_leading_points} leading missing observation(s).",
        ],
    }

    return working, quality_report, valid_observed_count


def _compute_statistics(
    working: pd.DataFrame, valid_observed_count: int
) -> dict[str, Any]:
    """Compute descriptive statistics and time-series diagnostics."""
    values = working["value"].to_numpy(dtype=float)
    n = len(values)
    cadence_label, median_step_sec = _infer_cadence(working["timestamp"])

    mean_val = float(np.mean(values))
    median_val = float(np.median(values))
    std_val = float(np.std(values, ddof=1)) if n > 1 else 0.0
    min_val = float(np.min(values))
    max_val = float(np.max(values))
    q1 = float(np.percentile(values, 25))
    q3 = float(np.percentile(values, 75))
    iqr = q3 - q1
    cv_pct = (std_val / abs(mean_val) * 100.0) if abs(mean_val) > 1e-9 else 0.0

    # Skewness and excess kurtosis using vectorized NumPy moments
    if std_val > 1e-9 and n >= 3:
        centered = (values - mean_val) / std_val
        skewness = float(np.mean(centered**3))
        kurtosis = float(np.mean(centered**4) - 3.0)
    else:
        skewness = 0.0
        kurtosis = 0.0

    # Linear regression slope (unit change per step)
    x_idx = np.arange(n, dtype=float)
    if n >= 2 and np.var(x_idx) > 0:
        slope = float(np.polyfit(x_idx, values, 1)[0])
    else:
        slope = 0.0

    # Robust trend % comparing first 20% window vs final 20% window
    slice_len = max(1, n // 5)
    early_mean = float(np.mean(values[:slice_len]))
    late_mean = float(np.mean(values[-slice_len:]))
    if abs(early_mean) > 1e-9:
        overall_change_pct = (late_mean - early_mean) / abs(early_mean) * 100.0
    else:
        overall_change_pct = 0.0

    if overall_change_pct > 3.0:
        trend_direction = "Upward"
    elif overall_change_pct < -3.0:
        trend_direction = "Downward"
    else:
        trend_direction = "Stable"

    # Rolling volatility (std of first differences)
    diffs = np.diff(values)
    step_volatility = float(np.std(diffs, ddof=1)) if len(diffs) > 1 else 0.0

    # Autocorrelation checks (lag-1 and lag-7)
    s_series = working["value"]
    lag1_ac = float(s_series.autocorr(lag=1)) if n > 5 and std_val > 1e-9 else 0.0
    lag7_ac = float(s_series.autocorr(lag=7)) if n > 14 and std_val > 1e-9 else 0.0
    if not np.isfinite(lag1_ac):
        lag1_ac = 0.0
    if not np.isfinite(lag7_ac):
        lag7_ac = 0.0

    statistics = {
        "observation_count": int(n),
        "valid_observed_count": valid_observed_count,
        "start_date": working["timestamp"].iloc[0].strftime("%Y-%m-%d %H:%M:%S")
        if median_step_sec < 86400
        else working["timestamp"].iloc[0].strftime("%Y-%m-%d"),
        "end_date": working["timestamp"].iloc[-1].strftime("%Y-%m-%d %H:%M:%S")
        if median_step_sec < 86400
        else working["timestamp"].iloc[-1].strftime("%Y-%m-%d"),
        "cadence": cadence_label,
        "median_step_seconds": _safe_float(median_step_sec, 1),
        "mean": _safe_float(mean_val, 3),
        "median": _safe_float(median_val, 3),
        "std": _safe_float(std_val, 3),
        "min": _safe_float(min_val, 3),
        "max": _safe_float(max_val, 3),
        "q1": _safe_float(q1, 3),
        "q3": _safe_float(q3, 3),
        "iqr": _safe_float(iqr, 3),
        "cv_pct": _safe_float(cv_pct, 2),
        "skewness": _safe_float(skewness, 3),
        "kurtosis": _safe_float(kurtosis, 3),
        "trend_slope_per_step": _safe_float(slope, 4),
        "overall_change_pct": _safe_float(overall_change_pct, 2),
        "trend_direction": trend_direction,
        "step_volatility": _safe_float(step_volatility, 3),
        "lag1_autocorr": _safe_float(lag1_ac, 3),
        "lag7_autocorr": _safe_float(lag7_ac, 3),
    }

    return statistics


def analyze_series(
    df: pd.DataFrame,
    date_col: str,
    target_col: str,
    min_valid_points: int = 15,
) -> AnalysisBundle:
    """Clean a time series and compute its quality and statistical summaries."""
    working, quality_report, valid_observed_count = _clean_series(
        df, date_col, target_col, min_valid_points
    )
    statistics = _compute_statistics(working, valid_observed_count)

    return AnalysisBundle(
        clean_df=working,
        quality_report=quality_report,
        statistics=statistics,
    )
