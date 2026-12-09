from dataclasses import replace

import pandas as pd
import pytest

from services.validator import (
    ValidationError,
    sanitize_identifier,
    validate_and_load_csv,
)


def make_csv():
    return pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=30),
        "value": range(30),
        "flag": [True, False] * 15,
        "label": ["invalid"] * 30,
        "sparse": ["2026-01-01"] + [None] * 29,
    }).to_csv(index=False).encode()


def test_empty_identifier():
    assert sanitize_identifier("") == "dataset"


def test_boolean_and_sparse_columns(test_config):
    result = validate_and_load_csv(make_csv(), "test.csv", test_config)

    assert "flag" not in result.available_numeric_cols
    assert "flag" not in result.available_date_cols
    assert "sparse" not in result.available_date_cols


@pytest.mark.parametrize("content", [
    b"   \n   ",
    b'"unclosed,value\n',
    b"timestamp,value\n",
    b"value\n1\n2\n3\n",
    b"timestamp,value\n2026-01-01,1\n2026-01-02,2,3\n",
])
def test_invalid_csv_content(test_config, content):
    with pytest.raises(ValidationError):
        validate_and_load_csv(content, "invalid.csv", test_config)


def test_maximum_rows(test_config):
    cfg = replace(test_config, max_rows=20)

    with pytest.raises(ValidationError, match="maximum row"):
        validate_and_load_csv(make_csv(), "test.csv", cfg)


def test_maximum_columns(test_config):
    cfg = replace(test_config, max_cols=2)

    with pytest.raises(ValidationError, match="maximum column"):
        validate_and_load_csv(make_csv(), "test.csv", cfg)


def test_invalid_existing_date_column(test_config):
    with pytest.raises(ValidationError, match="not a valid timestamp"):
        validate_and_load_csv(
            make_csv(), "test.csv", test_config, date_col="label"
        )


def test_invalid_existing_numeric_column(test_config):
    with pytest.raises(ValidationError, match="valid numeric values"):
        validate_and_load_csv(
            make_csv(), "test.csv", test_config, target_col="label"
        )


def test_explicit_date_column_with_partial_validity(test_config):
    df = pd.DataFrame({
        "timestamp": pd.date_range("2026-01-01", periods=20),
        "alternate": [
            str(x.date())
            for x in pd.date_range("2026-01-01", periods=15)
        ] + ["invalid"] * 5,
        "value": range(20),
    })

    result = validate_and_load_csv(
        df.to_csv(index=False).encode(),
        "test.csv",
        test_config,
        date_col="alternate",
    )

    assert result.date_col == "alternate"
    assert "alternate" in result.available_date_cols
