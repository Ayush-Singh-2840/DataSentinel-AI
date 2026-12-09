"""Unit tests for CSV upload validation and identifier sanitization."""

from __future__ import annotations

import pytest

from services.config import AppConfig
from services.validator import (
    ValidationError,
    sanitize_identifier,
    validate_and_load_csv,
)


def test_sanitize_identifier_strips_unsafe_characters() -> None:
    assert sanitize_identifier("sales<script>alert(1)</script>.csv") == "sales_script_alert_1_script_.csv"
    assert sanitize_identifier("../../../etc/passwd") == "etc_passwd"
    assert sanitize_identifier("   ") == "dataset"
    assert len(sanitize_identifier("a" * 100)) == 64


def test_validate_and_load_csv_success(test_config: AppConfig, synthetic_csv_bytes: bytes) -> None:
    result = validate_and_load_csv(synthetic_csv_bytes, "../my_data.csv", test_config)
    assert result.date_col == "timestamp"
    assert result.target_col == "throughput"
    assert result.dataset_name == "my_data.csv"
    assert result.raw_row_count == 61


def test_validate_rejects_non_csv_extension(test_config: AppConfig, synthetic_csv_bytes: bytes) -> None:
    with pytest.raises(ValidationError) as exc:
        validate_and_load_csv(synthetic_csv_bytes, "payload.exe", test_config)
    assert exc.value.status_code == 400


def test_validate_rejects_empty_and_null_bytes(test_config: AppConfig) -> None:
    with pytest.raises(ValidationError):
        validate_and_load_csv(b"", "empty.csv", test_config)

    with pytest.raises(ValidationError):
        validate_and_load_csv(b"timestamp,val\n2026-01-01,1\x002\n", "binary.csv", test_config)


def test_validate_rejects_oversized_file(test_config: AppConfig) -> None:
    oversized = b"a" * (test_config.max_upload_bytes + 10)
    with pytest.raises(ValidationError) as exc:
        validate_and_load_csv(oversized, "big.csv", test_config)
    assert exc.value.status_code == 413


def test_validate_rejects_non_utf8(test_config: AppConfig) -> None:
    with pytest.raises(ValidationError):
        validate_and_load_csv(b"\xff\xfe\xfd\x80", "bad_encoding.csv", test_config)


def test_validate_rejects_too_few_rows(test_config: AppConfig) -> None:
    small = b"timestamp,val\n" + b"\n".join(f"2026-01-{i:02d},{i}".encode() for i in range(1, 6))
    with pytest.raises(ValidationError):
        validate_and_load_csv(small, "small.csv", test_config)


def test_validate_rejects_missing_date_or_numeric_column(test_config: AppConfig) -> None:
    no_dates = "cat,val\n" + "\n".join(f"item_{i},{i * 2}" for i in range(20))
    with pytest.raises(ValidationError):
        validate_and_load_csv(no_dates.encode(), "no_dates.csv", test_config)

    no_nums = "timestamp,label\n" + "\n".join(f"2026-01-{i:02d},alpha_{i}" for i in range(1, 21))
    with pytest.raises(ValidationError):
        validate_and_load_csv(no_nums.encode(), "no_nums.csv", test_config)


def test_validate_rejects_invalid_explicit_columns(test_config: AppConfig, synthetic_csv_bytes: bytes) -> None:
    with pytest.raises(ValidationError):
        validate_and_load_csv(synthetic_csv_bytes, "ok.csv", test_config, date_col="missing_col")
    with pytest.raises(ValidationError):
        validate_and_load_csv(synthetic_csv_bytes, "ok.csv", test_config, target_col="missing_col")


@pytest.mark.parametrize("value", ["inf", "-inf", "Infinity"])
def test_rejects_infinite_numeric_values(
    test_config: AppConfig, value: str
) -> None:
    data = "timestamp,value\n" + "\n".join(
        f"2026-01-{i:02d},{value if i == 10 else i}"
        for i in range(1, 21)
    )

    with pytest.raises(ValidationError, match="infinite"):
        validate_and_load_csv(
            data.encode(), "infinite.csv", test_config
        )


@pytest.mark.parametrize("header", [
    "timestamp,value,value",
    "timestamp,value, value",
])
def test_rejects_duplicate_csv_headers(
    test_config: AppConfig, header: str
) -> None:
    data = header + "\n" + "\n".join(
        f"2026-01-{i:02d},{i},{i * 2}"
        for i in range(1, 21)
    )

    with pytest.raises(ValidationError, match="duplicate"):
        validate_and_load_csv(
            data.encode(), "duplicate.csv", test_config
        )


def test_accepts_constant_numeric_series(test_config: AppConfig) -> None:
    data = "timestamp,value\n" + "\n".join(
        f"2026-01-{i:02d},100"
        for i in range(1, 21)
    )

    result = validate_and_load_csv(
        data.encode(), "constant.csv", test_config
    )

    assert result.target_col == "value"
    assert result.raw_row_count == 20
    assert result.dataframe["value"].nunique() == 1
