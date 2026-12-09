"""Integration tests for DataSentinel AI Flask endpoints, security headers, and error handling."""

from __future__ import annotations

import io
from dataclasses import replace

from app import create_app
from services.config import AppConfig


def test_health_and_index_routes_with_security_headers(test_config: AppConfig) -> None:
    flask_app = create_app(test_config)
    client = flask_app.test_client()

    index_resp = client.get("/")
    assert index_resp.status_code == 200
    assert b"DataSentinel AI" in index_resp.data
    assert index_resp.headers["X-Content-Type-Options"] == "nosniff"
    assert index_resp.headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in index_resp.headers

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    data = health_resp.get_json()
    assert data["status"] == "healthy"
    assert data["gemini_configured"] is False

    fav_resp = client.get("/favicon.ico")
    assert fav_resp.status_code == 200


def test_demo_workflow_and_report_exports(test_config: AppConfig) -> None:
    flask_app = create_app(test_config)
    client = flask_app.test_client()

    demo_resp = client.post("/api/demo", json={"horizon": 10})
    assert demo_resp.status_code == 200
    payload = demo_resp.get_json()

    assert payload["metadata"]["is_demo"] is True
    assert payload["data_quality"]["missing_target_values"] >= 1
    assert payload["data_quality"]["duplicate_timestamps"] >= 1
    assert payload["anomalies"]["anomaly_count"] >= 2
    assert len(payload["forecast"]["forecast_points"]) == 10
    assert payload["insights"]["source"] == "fallback"

    # Export Markdown, JSON, and CSV
    for fmt in ("markdown", "json", "csv"):
        exp = client.post("/api/export", json={"format": fmt, "report_data": payload})
        assert exp.status_code == 200
        assert "attachment" in exp.headers["Content-Disposition"]
        assert exp.headers["Content-Type"].count("charset=utf-8") <= 1

    bad_exp = client.post("/api/export", json={"format": "pdf", "report_data": payload})
    assert bad_exp.status_code == 400


def test_demo_download_route(test_config: AppConfig) -> None:
    flask_app = create_app(test_config)
    client = flask_app.test_client()

    dl = client.get("/api/demo/download")
    assert dl.status_code == 200
    assert b"requests_per_min" in dl.data


def test_analyze_upload_success_and_validation_errors(
    test_config: AppConfig, synthetic_csv_bytes: bytes
) -> None:
    flask_app = create_app(test_config)
    client = flask_app.test_client()

    ok_resp = client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(synthetic_csv_bytes), "upload_test.csv"), "horizon": "7"},
        content_type="multipart/form-data",
    )
    assert ok_resp.status_code == 200
    body = ok_resp.get_json()
    assert len(body["forecast"]["forecast_points"]) == 7
    assert body["anomalies"]["anomaly_count"] >= 2

    # Missing file
    missing_resp = client.post("/api/analyze", data={}, content_type="multipart/form-data")
    assert missing_resp.status_code == 400

    # Invalid extension
    bad_ext = client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(synthetic_csv_bytes), "malware.txt")},
        content_type="multipart/form-data",
    )
    assert bad_ext.status_code == 400

    # Invalid horizon
    bad_horizon = client.post(
        "/api/analyze",
        data={"file": (io.BytesIO(synthetic_csv_bytes), "test.csv"), "horizon": "999"},
        content_type="multipart/form-data",
    )
    assert bad_horizon.status_code == 400


def test_rate_limiting_returns_429(test_config: AppConfig) -> None:
    strict_cfg = replace(test_config, rate_limit_requests=2, rate_limit_window_seconds=60)
    flask_app = create_app(strict_cfg)
    client = flask_app.test_client()

    assert client.post("/api/demo", json={"horizon": 7}).status_code == 200
    assert client.post("/api/demo", json={"horizon": 7}).status_code == 200
    third = client.post("/api/demo", json={"horizon": 7})
    assert third.status_code == 429
    assert "Retry-After" in third.headers


def test_invalid_demo_column_types(test_config: AppConfig) -> None:
    client = create_app(test_config).test_client()

    for field in ("date_col", "target_col"):
        for value in (123, [], {}, True):
            response = client.post(
                "/api/demo", json={field: value}
            )
            assert response.status_code == 400
            assert "error" in response.get_json()


def test_malformed_export_sections(test_config: AppConfig) -> None:
    client = create_app(test_config).test_client()

    payload = {
        "metadata": [],
        "data_quality": {},
        "statistics": {},
        "anomalies": {},
        "forecast": {},
        "insights": {},
    }

    for fmt in ("markdown", "json", "csv"):
        response = client.post(
            "/api/export",
            json={"format": fmt, "report_data": payload},
        )
        assert response.status_code == 400
        assert "error" in response.get_json()

    payload["metadata"] = {}

    for fmt in ("markdown", "csv"):
        response = client.post(
            "/api/export",
            json={"format": fmt, "report_data": payload},
        )
        assert response.status_code == 400


def test_json_export_rejects_nonfinite_values(test_config: AppConfig) -> None:
    client = create_app(test_config).test_client()

    payload = client.post("/api/demo").get_json()

    for value in (float("nan"), float("inf"), float("-inf")):
        payload["statistics"]["mean"] = value

        response = client.post(
            "/api/export",
            json={"format": "json", "report_data": payload},
        )

        assert response.status_code == 400
        assert "error" in response.get_json()
