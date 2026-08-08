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


def test_default_whisper_settings() -> None:
    settings = Settings()
    assert settings.WHISPER_MODEL_SIZE == "large-v3"
    assert settings.WHISPER_DEVICE == "cpu"
    assert settings.WHISPER_COMPUTE_TYPE == "int8"


def test_default_max_audio_file_size() -> None:
    settings = Settings()
    assert settings.MAX_AUDIO_FILE_SIZE_MB == 25


def test_env_override_whisper_settings(monkeypatch) -> None:
    monkeypatch.setenv("WHISPER_MODEL_SIZE", "tiny")
    monkeypatch.setenv("WHISPER_DEVICE", "cuda")
    monkeypatch.setenv("WHISPER_COMPUTE_TYPE", "float16")
    monkeypatch.setenv("MAX_AUDIO_FILE_SIZE_MB", "50")
    settings = Settings()
    assert settings.WHISPER_MODEL_SIZE == "tiny"
    assert settings.WHISPER_DEVICE == "cuda"
    assert settings.WHISPER_COMPUTE_TYPE == "float16"
    assert settings.MAX_AUDIO_FILE_SIZE_MB == 50
