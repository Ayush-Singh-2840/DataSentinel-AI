"""Application configuration loader with safe defaults and zero secret exposure."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class AppConfig:
    """Immutable configuration settings for DataSentinel AI."""

    gemini_api_key: str
    gemini_model: str
    gemini_timeout_seconds: float
    max_upload_bytes: int
    max_rows: int
    max_cols: int
    min_rows: int
    rate_limit_requests: int
    rate_limit_window_seconds: int
    default_forecast_horizon: int
    max_forecast_horizon: int
    demo_csv_path: Path
    debug: bool


def _parse_int(name: str, default: int, minimum: int = 1) -> int:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return max(minimum, value)
    except ValueError:
        return default


def _parse_float(name: str, default: float, minimum: float = 0.5) -> float:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        return max(minimum, value)
    except ValueError:
        return default


def load_config() -> AppConfig:
    """Load configuration from environment variables and optional .env file."""
    load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)

    return AppConfig(
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip() or "gemini-3.5-flash-lite",
        gemini_timeout_seconds=_parse_float("GEMINI_TIMEOUT_SECONDS", 15.0, minimum=1.0),
        max_upload_bytes=_parse_int("MAX_UPLOAD_BYTES", 5 * 1024 * 1024, minimum=1024),
        max_rows=_parse_int("MAX_CSV_ROWS", 50_000, minimum=20),
        max_cols=_parse_int("MAX_CSV_COLS", 50, minimum=2),
        min_rows=_parse_int("MIN_CSV_ROWS", 15, minimum=10),
        rate_limit_requests=_parse_int("RATE_LIMIT_REQUESTS", 30, minimum=1),
        rate_limit_window_seconds=_parse_int("RATE_LIMIT_WINDOW_SECONDS", 60, minimum=1),
        default_forecast_horizon=_parse_int("DEFAULT_FORECAST_HORIZON", 14, minimum=1),
        max_forecast_horizon=_parse_int("MAX_FORECAST_HORIZON", 60, minimum=1),
        demo_csv_path=BASE_DIR / "data" / "demo_telemetry.csv",
        debug=os.getenv("FLASK_DEBUG", "false").strip().lower() == "true",
    )
