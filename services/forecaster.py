"""Chronologically validated ML forecasting with baseline comparison and heuristic uncertainty estimates."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def _compute_metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute real MAE, RMSE, and safe MAPE on holdout arrays."""
    errors = actual - predicted
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))

    non_zero = np.abs(actual) > 1e-6
    if np.any(non_zero):
        mape = float(np.mean(np.abs(errors[non_zero] / actual[non_zero])) * 100.0)
    else:
        mape = 0.0

    return {
        "mae": round(mae, 3),
        "rmse": round(rmse, 3),
        "mape_pct": round(mape, 2),
    }


def _build_feature_row(
    history: list[float],
    ts: pd.Timestamp,
    step_index: int,
    scale_denom: float,
    lags: list[int],
    include_hourly: bool,
) -> list[float]:
    """Build strictly causal lag, rolling, trend, and cyclical calendar features."""
    hist_len = len(history)
    last_val = history[-1]

    lag_feats = [history[-lag] if hist_len >= lag else last_val for lag in lags]

    w3 = history[-min(3, hist_len) :]
    w7 = history[-min(7, hist_len) :]
    roll_mean_3 = float(np.mean(w3))
    roll_mean_7 = float(np.mean(w7))
    roll_std_7 = float(np.std(w7, ddof=1)) if len(w7) > 1 else 0.0

    # Linear trend coordinate normalized by training length
    t_norm = step_index / max(1.0, scale_denom)

    # Weekly cyclical harmonics
    dow = float(ts.day_of_week)
    sin_w1 = float(np.sin(2.0 * np.pi * dow / 7.0))
    cos_w1 = float(np.cos(2.0 * np.pi * dow / 7.0))
    sin_w2 = float(np.sin(4.0 * np.pi * dow / 7.0))
    cos_w2 = float(np.cos(4.0 * np.pi * dow / 7.0))

    features = [
        t_norm,
        *lag_feats,
        roll_mean_3,
        roll_mean_7,
        roll_std_7,
        sin_w1,
        cos_w1,
        sin_w2,
        cos_w2,
    ]

    if include_hourly:
        hour = float(ts.hour) + float(ts.minute) / 60.0
        features.extend(
            [
                float(np.sin(2.0 * np.pi * hour / 24.0)),
                float(np.cos(2.0 * np.pi * hour / 24.0)),
            ]
        )

    return features


def _build_training_matrix(
    train_values: list[float],
    train_timestamps: list[pd.Timestamp],
    lags: list[int],
    include_hourly: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized construction of strictly causal training features and targets."""
    n_train = len(train_values)
    max_lag = max(lags)
    scale_denom = max(1.0, float(n_train))

    val_series = pd.Series(train_values, dtype=float)
    ts_series = pd.Series(pd.to_datetime(train_timestamps))
    prev_series = val_series.shift(1)

    idx_slice = slice(max_lag, n_train)
    t_norm = np.arange(max_lag, n_train, dtype=float) / scale_denom
    lag_cols = [val_series.shift(lag).to_numpy(dtype=float)[idx_slice] for lag in lags]

    roll_mean_3 = prev_series.rolling(3, min_periods=1).mean().to_numpy(dtype=float)[idx_slice]
    roll_mean_7 = prev_series.rolling(7, min_periods=1).mean().to_numpy(dtype=float)[idx_slice]
    roll_std_7 = (
        prev_series.rolling(7, min_periods=2).std(ddof=1).fillna(0.0).to_numpy(dtype=float)[idx_slice]
    )

    dow = ts_series.dt.day_of_week.to_numpy(dtype=float)[idx_slice]
    sin_w1 = np.sin(2.0 * np.pi * dow / 7.0)
    cos_w1 = np.cos(2.0 * np.pi * dow / 7.0)
    sin_w2 = np.sin(4.0 * np.pi * dow / 7.0)
    cos_w2 = np.cos(4.0 * np.pi * dow / 7.0)

    columns = [
        t_norm,
        *lag_cols,
        roll_mean_3,
        roll_mean_7,
        roll_std_7,
        sin_w1,
        cos_w1,
        sin_w2,
        cos_w2,
    ]

    if include_hourly:
        hours = (
            ts_series.dt.hour.to_numpy(dtype=float)[idx_slice]
            + ts_series.dt.minute.to_numpy(dtype=float)[idx_slice] / 60.0
        )
        columns.extend([np.sin(2.0 * np.pi * hours / 24.0), np.cos(2.0 * np.pi * hours / 24.0)])

    x_matrix = np.column_stack(columns)
    y_vector = val_series.to_numpy(dtype=float)[idx_slice]
    return x_matrix, y_vector


def _fit_and_rollout(
    train_values: list[float],
    train_timestamps: list[pd.Timestamp],
    future_timestamps: list[pd.Timestamp],
    lags: list[int],
    include_hourly: bool,
) -> np.ndarray:
    """Fit regularized Ridge autoregressive model and perform recursive multi-step rollout."""
    n_train = len(train_values)
    scale_denom = float(n_train)

    x_matrix, y_vector = _build_training_matrix(
        train_values=train_values,
        train_timestamps=train_timestamps,
        lags=lags,
        include_hourly=include_hourly,
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", Ridge(alpha=5.0)),
        ]
    )
    model.fit(x_matrix, y_vector)

    # Combine fitted scaling and linear regression into one affine
    # transformation to avoid repeated estimator validation.
    scaler = model.named_steps["scaler"]
    ridge = model.named_steps["ridge"]
    coefficients = ridge.coef_ / scaler.scale_
    intercept = float(ridge.intercept_ - np.dot(coefficients, scaler.mean_))

    # Recursive rollout without leaking future actuals
    history = list(train_values)
    preds: list[float] = []

    # Soft clamp against runaway exponential divergence
    hist_min = float(np.min(train_values))
    hist_max = float(np.max(train_values))
    hist_span = max(hist_max - hist_min, float(np.std(train_values)) * 2.0, 1.0)
    lower_guard = hist_min - 2.5 * hist_span
    upper_guard = hist_max + 2.5 * hist_span

    for step_offset, ts in enumerate(future_timestamps):
        feat = _build_feature_row(
            history=history,
            ts=ts,
            step_index=n_train + step_offset,
            scale_denom=scale_denom,
            lags=lags,
            include_hourly=include_hourly,
        )
        pred = float(np.dot(feat, coefficients) + intercept)
        pred = float(np.clip(pred, lower_guard, upper_guard))
        preds.append(pred)
        history.append(pred)

    return np.array(preds, dtype=float)


def generate_forecast(
    clean_df: pd.DataFrame,
    horizon: int = 14,
    median_step_seconds: float = 86400.0,
) -> dict[str, Any]:
    """Evaluate ML forecaster chronologically against baselines and forecast future steps."""
    n = len(clean_df)
    values = clean_df["value"].astype(float).tolist()
    timestamps = clean_df["timestamp"].tolist()

    # Chronological holdout split (last 20%, bounded between 5 and 30 steps)
    val_size = max(5, min(30, round(n * 0.20)))
    if n - val_size < 10:
        val_size = max(3, n - 10)

    train_size = n - val_size
    train_vals = values[:train_size]
    train_ts = timestamps[:train_size]
    val_vals = np.array(values[train_size:], dtype=float)
    val_ts = timestamps[train_size:]

    # Choose causal lags safely smaller than training window
    candidate_lags = [1, 2, 3, 7]
    lags = [lag for lag in candidate_lags if lag < max(2, train_size // 2)]
    if not lags:
        lags = [1]

    include_hourly = median_step_seconds < 43200.0

    # 1. ML model recursive chronological validation
    ml_val_preds = _fit_and_rollout(
        train_values=train_vals,
        train_timestamps=train_ts,
        future_timestamps=val_ts,
        lags=lags,
        include_hourly=include_hourly,
    )

    # 2. Naive persistence baseline (last known training observation)
    naive_val_preds = np.full(shape=val_size, fill_value=train_vals[-1], dtype=float)

    # 3. Trailing 7-step moving-average baseline
    ma_window = min(7, len(train_vals))
    ma_val = float(np.mean(train_vals[-ma_window:]))
    ma_val_preds = np.full(shape=val_size, fill_value=ma_val, dtype=float)

    observed_mask = np.ones(val_size, dtype=bool)
    if "is_imputed" in clean_df.columns:
        observed_mask = ~clean_df["is_imputed"].iloc[train_size:].to_numpy(dtype=bool)

    if not observed_mask.any():
        from services.validator import ValidationError
        raise ValidationError("Forecast validation requires observed holdout values.")

    ml_metrics = _compute_metrics(val_vals[observed_mask], ml_val_preds[observed_mask])
    naive_metrics = _compute_metrics(val_vals[observed_mask], naive_val_preds[observed_mask])
    ma_metrics = _compute_metrics(val_vals[observed_mask], ma_val_preds[observed_mask])

    mae_imp = (
        ((naive_metrics["mae"] - ml_metrics["mae"]) / naive_metrics["mae"] * 100.0)
        if naive_metrics["mae"] > 1e-9
        else 0.0
    )
    rmse_imp = (
        ((naive_metrics["rmse"] - ml_metrics["rmse"]) / naive_metrics["rmse"] * 100.0)
        if naive_metrics["rmse"] > 1e-9
        else 0.0
    )

    # Refit on full series for future horizon forecast
    step_delta = pd.Timedelta(seconds=max(1.0, median_step_seconds))
    last_ts = timestamps[-1]
    future_ts = [last_ts + step_delta * (i + 1) for i in range(horizon)]

    # Use full-series lags if more history is available
    full_lags = [lag for lag in candidate_lags if lag < max(2, n // 2)] or [1]
    future_preds = _fit_and_rollout(
        train_values=values,
        train_timestamps=timestamps,
        future_timestamps=future_ts,
        lags=full_lags,
        include_hourly=include_hourly,
    )

    # Estimate prediction interval width from chronological validation residuals
    residuals = val_vals[observed_mask] - ml_val_preds[observed_mask]
    residual_std = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(ml_metrics["mae"] * 1.253)
    residual_std = max(residual_std, ml_metrics["mae"] * 0.5, 1e-6)

    forecast_points: list[dict[str, Any]] = []
    for step_idx, (ts, pred) in enumerate(zip(future_ts, future_preds)):
        # Uncertainty grows with sqrt of forecast step
        horizon_scale = float(np.sqrt(1.0 + 0.15 * step_idx))
        margin = 1.96 * residual_std * horizon_scale
        ts_str = ts.strftime("%Y-%m-%d %H:%M") if include_hourly else ts.strftime("%Y-%m-%d")
        forecast_points.append(
            {
                "step": step_idx + 1,
                "timestamp": ts_str,
                "predicted": round(float(pred), 3),
                "lower_bound": round(float(pred - margin), 3),
                "upper_bound": round(float(pred + margin), 3),
            }
        )

    validation_series: list[dict[str, Any]] = []
    for ts, actual_v, pred_v, naive_v in zip(val_ts, val_vals, ml_val_preds, naive_val_preds):
        ts_str = ts.strftime("%Y-%m-%d %H:%M") if include_hourly else ts.strftime("%Y-%m-%d")
        validation_series.append(
            {
                "timestamp": ts_str,
                "actual": round(float(actual_v), 3),
                "predicted": round(float(pred_v), 3),
                "naive_baseline": round(float(naive_v), 3),
            }
        )

    beats_naive = ml_metrics["rmse"] < naive_metrics["rmse"]
    limitations = [
        f"Chronological validation evaluated on the final {val_size} observations ({train_size} training points); short histories limit multi-season generalization.",
        "Recursive multi-step forecasting feeds prior predictions into subsequent lag features, causing uncertainty bands to widen across longer horizons.",
        "Model assumes historical trend and cyclical cadence persist; unprecedented external shocks, policy changes, or outages cannot be predicted from univariate history alone.",
        "Isolation Forest anomaly flags depend on local rolling dispersion and assume anomalies represent a minority (<10%) of observations.",
    ]
    if not beats_naive:
        limitations.insert(
            0,
            "On this dataset, the ML forecaster did not outperform the naive persistence baseline on RMSE—indicating high stochastic noise or weak autocorrelation.",
        )

    last_val = float(values[-1])
    end_pred = float(future_preds[-1])
    projected_change_pct = ((end_pred - last_val) / abs(last_val) * 100.0) if abs(last_val) > 1e-9 else 0.0

    return {
        "model_name": "Ridge Autoregressive + Cyclical Trend Pipeline",
        "horizon_steps": int(horizon),
        "train_size": int(train_size),
        "validation_size": int(val_size),
        "evaluated_observations": int(observed_mask.sum()),
        "lags_used": full_lags,
        "metrics": {
            "ml_model": ml_metrics,
            "naive_baseline": naive_metrics,
            "moving_avg_baseline": ma_metrics,
            "mae_improvement_vs_naive_pct": round(mae_imp, 2),
            "rmse_improvement_vs_naive_pct": round(rmse_imp, 2),
            "beats_naive_baseline": bool(beats_naive),
        },
        "summary": {
            "last_observed": round(last_val, 3),
            "forecast_end_value": round(end_pred, 3),
            "projected_change_pct": round(projected_change_pct, 2),
            "forecast_mean": round(float(np.mean(future_preds)), 3),
        },
        "validation_series": validation_series,
        "forecast_points": forecast_points,
        "limitations": limitations,
    }
