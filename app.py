"""DataSentinel AI Flask web application and API endpoints."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from functools import wraps
from typing import Any

from flask import (
    Flask,
    Response,
    jsonify,
    render_template,
    request,
    send_from_directory,
)
from werkzeug.exceptions import HTTPException, RequestEntityTooLarge

from services.analyzer import analyze_series
from services.anomaly import detect_anomalies
from services.config import AppConfig, load_config
from services.forecaster import generate_forecast
from services.gemini_service import generate_ai_insights
from services.rate_limiter import SlidingWindowRateLimiter
from services.report_service import (
    build_csv_report,
    build_json_report,
    build_markdown_report,
)
from services.validator import (
    ValidationError,
    sanitize_identifier,
    validate_and_load_csv,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _parse_horizon(raw_value: Any, config: AppConfig) -> int:
    """Parse and clamp forecast horizon into safe bounds."""
    if raw_value is None or str(raw_value).strip() == "":
        return config.default_forecast_horizon
    try:
        horizon = int(raw_value)
    except (TypeError, ValueError) as exc:
        raise ValidationError("Forecast horizon must be a whole number.", status_code=400) from exc

    if horizon < 3 or horizon > config.max_forecast_horizon:
        raise ValidationError(
            f"Forecast horizon must be between 3 and {config.max_forecast_horizon} steps.",
            status_code=400,
        )
    return horizon


def _run_pipeline(
    raw_bytes: bytes,
    filename: str,
    config: AppConfig,
    date_col: str | None = None,
    target_col: str | None = None,
    horizon: int | None = None,
    is_demo: bool = False,
) -> dict[str, Any]:
    """Execute end-to-end validation, statistical profiling, anomaly detection, forecasting, and AI insights."""
    effective_horizon = horizon if horizon is not None else config.default_forecast_horizon

    validated = validate_and_load_csv(
        raw_bytes=raw_bytes,
        filename=filename,
        config=config,
        date_col=date_col,
        target_col=target_col,
    )

    bundle = analyze_series(
        df=validated.dataframe,
        date_col=validated.date_col,
        target_col=validated.target_col,
        min_valid_points=config.min_rows,
    )

    anomaly_report = detect_anomalies(bundle.clean_df)

    forecast_report = generate_forecast(
        clean_df=bundle.clean_df,
        horizon=effective_horizon,
        median_step_seconds=bundle.statistics["median_step_seconds"],
    )

    insights = generate_ai_insights(
        config=config,
        dataset_name=validated.dataset_name,
        date_col=validated.date_col,
        target_col=validated.target_col,
        quality=bundle.quality_report,
        stats=bundle.statistics,
        anomaly_report=anomaly_report,
        forecast_report=forecast_report,
    )

    include_hourly = bundle.statistics["median_step_seconds"] < 43200.0
    timestamps = [
        ts.strftime("%Y-%m-%d %H:%M") if include_hourly else ts.strftime("%Y-%m-%d")
        for ts in bundle.clean_df["timestamp"]
    ]
    values = [round(float(v), 3) for v in bundle.clean_df["value"].tolist()]
    imputed_flags = [bool(x) for x in bundle.clean_df["is_imputed"].tolist()]

    return {
        "metadata": {
            "dataset_name": validated.dataset_name,
            "is_demo": is_demo,
            "date_column": validated.date_col,
            "target_column": validated.target_col,
            "available_date_columns": validated.available_date_cols,
            "available_numeric_columns": validated.available_numeric_cols,
            "raw_row_count": validated.raw_row_count,
            "raw_col_count": validated.raw_col_count,
        },
        "data_quality": bundle.quality_report,
        "statistics": bundle.statistics,
        "anomalies": anomaly_report,
        "forecast": forecast_report,
        "insights": insights,
        "series": {
            "timestamps": timestamps,
            "values": values,
            "baseline": anomaly_report["baseline_series"],
            "is_imputed": imputed_flags,
        },
    }


def _client_ip() -> str:
    """Resolve client IP safely behind Cloud Run / reverse proxy headers."""
    forwarded = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    return forwarded or request.remote_addr or "unknown"


def create_app(config: AppConfig | None = None) -> Flask:
    """Create and configure the DataSentinel AI Flask application."""
    cfg = config or load_config()
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_upload_bytes + 65536
    app.config["DATASENTINEL_CONFIG"] = cfg

    limiter = SlidingWindowRateLimiter(
        max_requests=cfg.rate_limit_requests,
        window_seconds=cfg.rate_limit_window_seconds,
    )
    app.config["RATE_LIMITER"] = limiter

    def rate_limited(fn: Callable[..., Any]) -> Callable[..., Any]:
        @wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            allowed, remaining, retry_after = limiter.check(_client_ip())
            if not allowed:
                response = jsonify(
                    {
                        "error": "Rate limit exceeded. Please wait before submitting another request.",
                        "retry_after_seconds": retry_after,
                    }
                )
                response.status_code = 429
                response.headers["Retry-After"] = str(retry_after)
                return response

            result = fn(*args, **kwargs)
            resp = app.make_response(result)
            resp.headers["X-RateLimit-Remaining"] = str(remaining)
            return resp

        return wrapper

    @app.after_request
    def apply_security_headers(response: Response) -> Response:
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Permissions-Policy"] = "geolocation=(), microphone=(), camera=()"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self'; "
            "img-src 'self' data:; "
            "font-src 'self'; "
            "connect-src 'self'; "
            "object-src 'none'; "
            "base-uri 'self'; "
            "frame-ancestors 'none';"
        )
        return response

    @app.errorhandler(ValidationError)
    def handle_validation_error(err: ValidationError) -> tuple[Response, int]:
        return jsonify({"error": err.message}), err.status_code

    @app.errorhandler(RequestEntityTooLarge)
    def handle_payload_too_large(_err: RequestEntityTooLarge) -> tuple[Response, int]:
        max_mb = cfg.max_upload_bytes / (1024 * 1024)
        return jsonify({"error": f"Uploaded file exceeds maximum allowed size of {max_mb:.1f} MB."}), 413

    @app.errorhandler(HTTPException)
    def handle_http_exception(err: HTTPException) -> tuple[Response, int]:
        if request.path.startswith("/api/"):
            return jsonify({"error": err.description or "Request error."}), err.code or 400
        return jsonify({"error": err.description or "Error"}), err.code or 400

    @app.errorhandler(Exception)
    def handle_unexpected_error(err: Exception) -> tuple[Response, int]:
        logger.exception("Unhandled application error: %s", type(err).__name__)
        return jsonify({"error": "An internal processing error occurred. Please check your input CSV."}), 500

    @app.get("/")
    def index() -> str:
        return render_template(
            "index.html",
            max_upload_mb=round(cfg.max_upload_bytes / (1024 * 1024), 1),
            default_horizon=cfg.default_forecast_horizon,
            max_horizon=cfg.max_forecast_horizon,
        )

    @app.get("/favicon.ico")
    def favicon() -> Response:
        return send_from_directory(
            os.path.join(app.root_path, "static"),
            "favicon.svg",
            mimetype="image/svg+xml",
        )

    @app.get("/health")
    def health() -> tuple[Response, int]:
        has_key = bool(cfg.gemini_api_key and cfg.gemini_api_key != "your_gemini_api_key_here")
        return (
            jsonify(
                {
                    "status": "healthy",
                    "service": "DataSentinel AI",
                    "gemini_configured": has_key,
                }
            ),
            200,
        )

    @app.post("/api/analyze")
    @rate_limited
    def analyze_upload() -> tuple[Response, int]:
        if "file" not in request.files:
            raise ValidationError("No CSV file uploaded in request field 'file'.", status_code=400)

        uploaded = request.files["file"]
        filename = uploaded.filename or ""
        raw_bytes = uploaded.read(cfg.max_upload_bytes + 1)

        date_col = request.form.get("date_col") or None
        target_col = request.form.get("target_col") or None
        horizon = _parse_horizon(request.form.get("horizon"), cfg)

        payload = _run_pipeline(
            raw_bytes=raw_bytes,
            filename=filename,
            config=cfg,
            date_col=date_col,
            target_col=target_col,
            horizon=horizon,
            is_demo=False,
        )
        return jsonify(payload), 200

    @app.post("/api/demo")
    @rate_limited
    def analyze_demo() -> tuple[Response, int]:
        if not cfg.demo_csv_path.is_file():
            raise ValidationError("Demo dataset is not available on server.", status_code=500)

        body = request.get_json(silent=True) or {}
        if not isinstance(body, dict):
            raise ValidationError("Invalid JSON request body.", status_code=400)

        for field in ("date_col", "target_col"):
            value = body.get(field)
            if value is not None and not isinstance(value, str):
                raise ValidationError(f"{field} must be a string.")

        date_col = body.get("date_col") or None
        target_col = body.get("target_col") or None
        horizon = _parse_horizon(body.get("horizon"), cfg)

        raw_bytes = cfg.demo_csv_path.read_bytes()
        payload = _run_pipeline(
            raw_bytes=raw_bytes,
            filename="demo_telemetry.csv",
            config=cfg,
            date_col=date_col,
            target_col=target_col,
            horizon=horizon,
            is_demo=True,
        )
        return jsonify(payload), 200

    @app.get("/api/demo/download")
    @rate_limited
    def download_demo_csv() -> Response:
        if not cfg.demo_csv_path.is_file():
            raise ValidationError("Demo dataset is not available on server.", status_code=404)
        csv_bytes = cfg.demo_csv_path.read_bytes()
        return Response(
            csv_bytes,
            status=200,
            mimetype="text/csv",
            headers={
                "Content-Disposition": 'attachment; filename="demo_telemetry.csv"',
            },
        )

    @app.post("/api/export")
    @rate_limited
    def export_report() -> Response:
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValidationError("Export request must be valid JSON.", status_code=400)

        fmt = str(body.get("format", "markdown")).strip().lower()
        report_data = body.get("report_data")
        required_keys = {"metadata", "data_quality", "statistics", "anomalies", "forecast", "insights"}
        if not isinstance(report_data, dict) or not required_keys.issubset(report_data.keys()):
            raise ValidationError("Missing required analysis sections for report export.", status_code=400)

        if any(not isinstance(report_data[key], dict) for key in required_keys):
            raise ValidationError("Invalid analysis section structure.")

        base_name = sanitize_identifier(
            str(report_data["metadata"].get("dataset_name", "dataset")).removesuffix(".csv"),
            fallback="dataset",
        ).replace(" ", "_")

        if fmt == "markdown":
            try:
                content = build_markdown_report(report_data)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValidationError("Invalid report data structure.") from exc
            ext = "md"
            mimetype = "text/markdown"
        elif fmt == "json":
            try:
                content = build_json_report(report_data)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValidationError("Invalid report data structure.") from exc
            ext = "json"
            mimetype = "application/json"
        elif fmt == "csv":
            try:
                content = build_csv_report(report_data)
            except (KeyError, TypeError, ValueError, AttributeError) as exc:
                raise ValidationError("Invalid report data structure.") from exc
            ext = "csv"
            mimetype = "text/csv"
        else:
            raise ValidationError("Supported export formats are 'markdown', 'json', and 'csv'.", status_code=400)

        return Response(
            content,
            status=200,
            mimetype=mimetype,
            headers={
                "Content-Disposition": f'attachment; filename="datasentinel_{base_name}_report.{ext}"',
            },
        )

    return app


app = create_app()

if __name__ == "__main__":
    runtime_cfg = app.config["DATASENTINEL_CONFIG"]
    port = int(os.getenv("PORT", "8080"))
    app.run(host="127.0.0.1", port=port, debug=runtime_cfg.debug)
