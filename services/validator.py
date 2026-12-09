"""Strict CSV upload validation, sanitization, and column auto-detection."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd

from services.config import AppConfig

_SAFE_LABEL_RE = re.compile(r"[^A-Za-z0-9_.\- ]+")
_DATE_NAME_HINTS = (
    "timestamp",
    "datetime",
    "date",
    "time",
    "period",
    "day",
    "month",
    "year",
    "created",
    "recorded",
    "dt",
)


class ValidationError(ValueError):
    """Raised when uploaded CSV data fails security or structural validation."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class ValidatedDataset:
    """Validated and schema-inspected dataset ready for time-series analysis."""

    dataset_name: str
    dataframe: pd.DataFrame
    date_col: str
    target_col: str
    available_date_cols: list[str]
    available_numeric_cols: list[str]
    raw_row_count: int
    raw_col_count: int


def sanitize_identifier(raw_text: str, fallback: str = "dataset", max_len: int = 64) -> str:
    """Sanitize untrusted filenames or column names for safe UI/prompt usage."""
    if not raw_text:
        return fallback
    cleaned = _SAFE_LABEL_RE.sub("_", str(raw_text).strip())
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" ._")
    if not cleaned:
        return fallback
    return cleaned[:max_len]


def _detect_date_columns(df: pd.DataFrame) -> list[str]:
    """Identify columns that parse reliably as datetimes with >1 distinct timestamp."""
    candidates: list[tuple[int, str]] = []
    sample_df = df.head(min(len(df), 500))

    for col in df.columns:
        series = sample_df[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        # Pure numeric columns (e.g. prices or counts) should not be mistaken for epoch ns timestamps
        if pd.api.types.is_numeric_dtype(series):
            continue

        non_null = series.dropna().astype(str).str.strip()
        non_null = non_null[non_null != ""]
        if len(non_null) < max(5, int(len(sample_df) * 0.5)):
            continue

        parsed = pd.to_datetime(non_null, errors="coerce", format="mixed")
        valid_ratio = float(parsed.notna().mean())
        unique_count = int(parsed.dropna().nunique())

        if valid_ratio >= 0.80 and unique_count >= 2:
            lowered = str(col).lower()
            priority = 0 if any(hint in lowered for hint in _DATE_NAME_HINTS) else 1
            candidates.append((priority, str(col)))

    candidates.sort(key=lambda item: item[0])
    return [col for _, col in candidates]


def _detect_numeric_columns(df: pd.DataFrame, exclude_cols: set[str]) -> list[str]:
    """Identify numeric columns suitable as time-series forecasting targets."""
    numeric_cols: list[str] = []
    for col in df.columns:
        col_str = str(col)
        if col_str in exclude_cols:
            continue
        series = df[col]
        if pd.api.types.is_bool_dtype(series):
            continue
        numeric = pd.to_numeric(series, errors="coerce")
        valid_ratio = float(numeric.notna().mean())
        if valid_ratio >= 0.65 and int(numeric.dropna().nunique()) >= 1:
            numeric_cols.append(col_str)
    return numeric_cols


def _decode_upload(raw_bytes: bytes, filename: str, config: AppConfig) -> str:
    """Validate upload security and decode UTF-8 content."""
    if not filename or not filename.strip().lower().endswith(".csv"):
        raise ValidationError("Only .csv files are accepted.", status_code=400)

    if not raw_bytes:
        raise ValidationError("Uploaded CSV file is empty.", status_code=400)

    if len(raw_bytes) > config.max_upload_bytes:
        max_mb = config.max_upload_bytes / (1024 * 1024)
        raise ValidationError(
            f"File exceeds maximum allowed size of {max_mb:.1f} MB.",
            status_code=413,
        )

    if b"\x00" in raw_bytes:
        raise ValidationError("Invalid file content: binary null bytes detected.", status_code=400)

    try:
        decoded = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValidationError(
            "CSV file must be valid UTF-8 encoded text.",
            status_code=400,
        ) from exc

    if not decoded.strip():
        raise ValidationError("Uploaded CSV contains no readable data.", status_code=400)

    return decoded


def _parse_csv(decoded: str) -> pd.DataFrame:
    """Parse CSV content and reject duplicate headers."""
    try:
        headers = next(csv.reader(io.StringIO(decoded), strict=True))
    except (csv.Error, StopIteration) as exc:
        raise ValidationError("Invalid CSV header.") from exc

    headers = [header.strip() for header in headers]
    if len(headers) != len(set(headers)):
        raise ValidationError("CSV contains duplicate column header names.")

    try:
        df = pd.read_csv(io.StringIO(decoded), skipinitialspace=True)
    except pd.errors.EmptyDataError as exc:
        raise ValidationError("CSV file contains no columns or rows.", status_code=400) from exc
    except pd.errors.ParserError as exc:
        raise ValidationError(f"Malformed CSV syntax: {exc}", status_code=400) from exc
    except Exception as exc:
        raise ValidationError("Unable to parse CSV file.", status_code=400) from exc

    return df


def _validate_shape(df: pd.DataFrame, config: AppConfig) -> None:
    """Enforce dataset dimensions and normalize headers."""
    if df.empty or len(df.columns) < 2:
        raise ValidationError(
            "CSV must contain at least one timestamp column and one numeric metric column.",
            status_code=400,
        )

    if len(df.columns) > config.max_cols:
        raise ValidationError(
            f"CSV exceeds maximum column limit of {config.max_cols}.",
            status_code=400,
        )

    if len(df) > config.max_rows:
        raise ValidationError(
            f"CSV exceeds maximum row limit of {config.max_rows:,}.",
            status_code=400,
        )

    if len(df) < config.min_rows:
        raise ValidationError(
            f"CSV must contain at least {config.min_rows} rows for reliable ML analysis.",
            status_code=400,
        )

    # Normalize column headers to stripped strings and guard duplicates
    df.columns = [str(c).strip() for c in df.columns]
    if len(set(df.columns)) != len(df.columns):
        raise ValidationError("CSV contains duplicate column header names.", status_code=400)



def _select_date_column(df: pd.DataFrame, date_col: str | None) -> tuple[str, list[str]]:
    """Detect and validate the selected timestamp column."""
    available_date_cols = _detect_date_columns(df)
    if not available_date_cols:
        raise ValidationError(
            "No valid date/timestamp column detected. Include a parseable date or timestamp column.",
            status_code=400,
        )

    chosen_date_col = date_col.strip() if date_col else available_date_cols[0]
    if chosen_date_col not in df.columns:
        raise ValidationError(
            f"Selected timestamp column '{sanitize_identifier(chosen_date_col)}' does not exist.",
            status_code=400,
        )
    if chosen_date_col not in available_date_cols:
        # Double-check explicit selection
        parsed_explicit = pd.to_datetime(df[chosen_date_col], errors="coerce", format="mixed")
        if float(parsed_explicit.notna().mean()) < 0.70 or int(parsed_explicit.dropna().nunique()) < 2:
            raise ValidationError(
                f"Column '{sanitize_identifier(chosen_date_col)}' is not a valid timestamp series.",
                status_code=400,
            )
        available_date_cols = [chosen_date_col] + available_date_cols

    return chosen_date_col, available_date_cols


def _select_target_column(df: pd.DataFrame, chosen_date_col: str, target_col: str | None) -> tuple[str, list[str]]:
    """Detect and validate the selected numeric metric."""
    available_numeric_cols = _detect_numeric_columns(df, exclude_cols={chosen_date_col})
    if not available_numeric_cols:
        raise ValidationError(
            "No valid numeric metric column detected for forecasting and anomaly detection.",
            status_code=400,
        )

    chosen_target_col = target_col.strip() if target_col else available_numeric_cols[0]
    if chosen_target_col not in available_numeric_cols:
        if chosen_target_col not in df.columns:
            raise ValidationError(
                f"Selected target column '{sanitize_identifier(chosen_target_col)}' does not exist.",
                status_code=400,
            )
        raise ValidationError(
            f"Column '{sanitize_identifier(chosen_target_col)}' does not contain enough valid numeric values.",
            status_code=400,
        )

    numeric_target = pd.to_numeric(df[chosen_target_col], errors="coerce")
    if np.isinf(numeric_target.to_numpy(dtype=float)).any():
        raise ValidationError("Selected numeric metric contains infinite values.")

    return chosen_target_col, available_numeric_cols


def validate_and_load_csv(
    raw_bytes: bytes,
    filename: str,
    config: AppConfig,
    date_col: str | None = None,
    target_col: str | None = None,
) -> ValidatedDataset:
    """Validate and prepare a CSV dataset for time-series analysis."""
    safe_filename = sanitize_identifier(filename or "uploaded.csv", fallback="uploaded.csv")
    decoded = _decode_upload(raw_bytes, filename, config)
    df = _parse_csv(decoded)
    _validate_shape(df, config)
    chosen_date_col, available_date_cols = _select_date_column(df, date_col)
    chosen_target_col, available_numeric_cols = _select_target_column(
        df, chosen_date_col, target_col
    )

    return ValidatedDataset(
        dataset_name=safe_filename,
        dataframe=df,
        date_col=chosen_date_col,
        target_col=chosen_target_col,
        available_date_cols=available_date_cols,
        available_numeric_cols=available_numeric_cols,
        raw_row_count=len(df),
        raw_col_count=len(df.columns),
    )
