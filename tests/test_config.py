"""Tests for application configuration."""

from app.core.config import Settings


def test_default_settings() -> None:
    settings = Settings()
    assert settings.APP_NAME == "Celloscope AI/ML Take Home"
    assert settings.APP_VERSION == "0.1.0"
    assert settings.SERVICE_NAME == "celloscope-ai"
    assert settings.DEBUG is False
    assert settings.SPEECH_PROVIDER == "mock"
    assert settings.OCR_PROVIDER == "mock"
    assert settings.USE_MOCK_PROVIDERS is True


def test_env_override(monkeypatch) -> None:
    monkeypatch.setenv("APP_VERSION", "9.9.9")
    monkeypatch.setenv("SERVICE_NAME", "test-service")
    monkeypatch.setenv("DEBUG", "true")
    settings = Settings()
    assert settings.APP_VERSION == "9.9.9"
    assert settings.SERVICE_NAME == "test-service"
    assert settings.DEBUG is True
