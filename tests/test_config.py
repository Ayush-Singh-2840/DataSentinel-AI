from services.config import _parse_float, _parse_int, load_config


def test_integer_configuration(monkeypatch):
    monkeypatch.delenv("TEST_INT", raising=False)
    assert _parse_int("TEST_INT", 10) == 10

    monkeypatch.setenv("TEST_INT", "invalid")
    assert _parse_int("TEST_INT", 10) == 10

    monkeypatch.setenv("TEST_INT", "-5")
    assert _parse_int("TEST_INT", 10, minimum=2) == 2

    monkeypatch.setenv("TEST_INT", "25")
    assert _parse_int("TEST_INT", 10) == 25


def test_float_configuration(monkeypatch):
    monkeypatch.delenv("TEST_FLOAT", raising=False)
    assert _parse_float("TEST_FLOAT", 5.0) == 5.0

    monkeypatch.setenv("TEST_FLOAT", "invalid")
    assert _parse_float("TEST_FLOAT", 5.0) == 5.0

    monkeypatch.setenv("TEST_FLOAT", "-2")
    assert _parse_float("TEST_FLOAT", 5.0) == 0.5

    monkeypatch.setenv("TEST_FLOAT", "2.5")
    assert _parse_float("TEST_FLOAT", 5.0) == 2.5


def test_configuration_environment_overrides(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " fake-test-key ")
    monkeypatch.setenv("GEMINI_MODEL", " ")
    monkeypatch.setenv("MAX_CSV_ROWS", "10000")
    monkeypatch.setenv("FLASK_DEBUG", "true")

    config = load_config()

    assert config.gemini_api_key == "fake-test-key"
    assert config.gemini_model == "gemini-3.5-flash-lite"
    assert config.max_rows == 10000
    assert config.debug is True
