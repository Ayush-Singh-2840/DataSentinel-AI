"""Isolation Forest anomaly detection with engineered time-series features."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


def _classify_severity(abs_z: float, decision_score: float) -> str:
    """Assign human-readable severity tier from local z-score and isolation margin."""
    if abs_z >= 3.5 or decision_score <= -0.14:
        return "Critical"
    if abs_z >= 2.5 or decision_score <= -0.07:
        return "High"
    return "Medium"


def _describe_anomaly(value: float, baseline: float, z_score: float, dev_pct: float) -> str:
    """Create a concise operational explanation for a detected anomaly."""
    direction = "Spike above" if value >= baseline else "Drop below"
    return f"{direction} local baseline ({dev_pct:+.1f}%, {z_score:+.2f}σ)"


def detect_anomalies(clean_df: pd.DataFrame) -> dict[str, Any]:
    """Detect multivariate time-series anomalies using Isolation Forest."""
    n = len(clean_df)
    values = clean_df["value"].astype(float)

    # Constant series has no anomalies
    global_std = float(values.std(ddof=1)) if n > 1 else 0.0
    if global_std <= 1e-9:
        return {
            "total_points": int(n),
            "anomaly_count": 0,
            "anomaly_rate_pct": 0.0,
            "contamination_used": 0.0,
            "baseline_series": [round(float(v), 3) for v in values.tolist()],
            "anomalies": [],
            "anomaly_indices": [],
        }

    window = max(5, min(15, n // 6))
    rolling_median = values.rolling(window=window, min_periods=1, center=True).median()
    rolling_std = (
        values.rolling(window=window, min_periods=2, center=True)
        .std(ddof=1)
        .bfill()
        .ffill()
        .fillna(global_std)
    )
    # Guard against near-zero local variance causing artificial infinite z-scores
    min_local_std = max(global_std * 0.20, 1e-6)
    safe_local_std = rolling_std.clip(lower=min_local_std)

    residual = values - rolling_median
    rolling_z = residual / safe_local_std
    diff_1 = values.diff().fillna(0.0)
    diff_2 = values.diff().diff().fillna(0.0)

    feature_matrix = np.column_stack(
        [
            values.to_numpy(dtype=float),
            residual.to_numpy(dtype=float),
            rolling_z.to_numpy(dtype=float),
            diff_1.to_numpy(dtype=float),
            diff_2.to_numpy(dtype=float),
        ]
    )

    scaled_features = StandardScaler().fit_transform(feature_matrix)

    # Adaptive contamination bounded conservatively between 3% and 8%
    contamination = min(0.08, max(0.03, round(6.0 / n, 3)))
    model = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=42,
    )
    # Fit once and reuse decision scores for anomaly classification.
    model.fit(scaled_features)
    decision_scores = model.decision_function(scaled_features)

    # Require both Isolation Forest flag (-1) AND meaningful local deviation
    # to suppress false positives on clean periodic series
    z_arr = rolling_z.to_numpy(dtype=float)
    baseline_arr = rolling_median.to_numpy(dtype=float)
    val_arr = values.to_numpy(dtype=float)
    timestamps = clean_df["timestamp"]

    anomaly_mask = (decision_scores < 0.0) & (np.abs(z_arr) >= 1.65)
    anomaly_indices = np.where(anomaly_mask)[0].tolist()

    anomalies: list[dict[str, Any]] = []
    for idx in anomaly_indices:
        val = float(val_arr[idx])
        base = float(baseline_arr[idx])
        z_val = float(z_arr[idx])
        d_score = float(decision_scores[idx])
        dev_pct = ((val - base) / abs(base) * 100.0) if abs(base) > 1e-9 else 0.0
        severity = _classify_severity(abs(z_val), d_score)
        # Convert decision_score into an intuitive 0-100 risk index
        risk_score = int(np.clip(round((0.25 - d_score) * 200.0), 10, 100))

        ts = timestamps.iloc[idx]
        ts_str = ts.strftime("%Y-%m-%d %H:%M") if ts.hour or ts.minute else ts.strftime("%Y-%m-%d")

        anomalies.append(
            {
                "index": int(idx),
                "timestamp": ts_str,
                "value": round(val, 3),
                "expected_value": round(base, 3),
                "deviation_pct": round(dev_pct, 2),
                "z_score": round(z_val, 2),
                "isolation_score": round(d_score, 4),
                "risk_score": risk_score,
                "severity": severity,
                "reason": _describe_anomaly(val, base, z_val, dev_pct),
            }
        )

    # Sort table entries by severity risk descending, keeping index list chronological
    anomalies_sorted = sorted(anomalies, key=lambda item: (-item["risk_score"], item["index"]))

    return {
        "total_points": int(n),
        "anomaly_count": len(anomalies_sorted),
        "anomaly_rate_pct": round((len(anomalies_sorted) / max(1, n)) * 100.0, 2),
        "contamination_used": float(contamination),
        "baseline_series": [round(float(v), 3) for v in baseline_arr.tolist()],
        "anomalies": anomalies_sorted,
        "anomaly_indices": [int(i) for i in anomaly_indices],
    }
