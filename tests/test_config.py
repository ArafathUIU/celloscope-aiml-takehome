"""Tests for application configuration."""

import pytest
from pydantic import ValidationError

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


def test_speech_provider_accepts_faster_whisper() -> None:
    settings = Settings(SPEECH_PROVIDER="faster-whisper")
    assert settings.SPEECH_PROVIDER == "faster-whisper"


def test_speech_provider_rejects_invalid_value() -> None:
    with pytest.raises(ValidationError):
        Settings(SPEECH_PROVIDER="invalid-provider")
