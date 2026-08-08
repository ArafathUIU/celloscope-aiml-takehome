"""Real-audio integration tests for the transcription endpoint.

These tests exercise the real application wiring (route → service → provider)
using actual audio fixtures. They require FasterWhisperProvider and will
download the Whisper model on first run, so they are marked as integration
tests and excluded from the default test suite.
"""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app

TESTDATA_AUDIO_DIR = Path(__file__).parent.parent.parent / "testdata" / "audio"


def _audio_fixture(name: str) -> Path:
    return TESTDATA_AUDIO_DIR / name


def _fixture_exists(name: str) -> bool:
    return _audio_fixture(name).exists()


@pytest.fixture
def mock_provider_settings(monkeypatch) -> None:
    monkeypatch.setattr(settings, "SPEECH_PROVIDER", "faster-whisper")
    monkeypatch.setattr(settings, "OCR_PROVIDER", "mock")
    monkeypatch.setattr(settings, "USE_MOCK_PROVIDERS", True)
    monkeypatch.setattr(settings, "WHISPER_MODEL_SIZE", "tiny")


@pytest.mark.integration
@pytest.mark.skipif(not _fixture_exists("silence.wav"), reason="silence.wav fixture missing")
def test_silence_audio_returns_no_speech(mock_provider_settings) -> None:
    client = TestClient(app)
    with open(_audio_fixture("silence.wav"), "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("silence.wav", f, "audio/wav")},
            data={"language": "en"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is True
    assert data["transcript"] == ""


@pytest.mark.integration
@pytest.mark.skipif(not _fixture_exists("ambient_noise.wav"), reason="ambient_noise.wav fixture missing")
def test_ambient_noise_returns_no_speech(mock_provider_settings) -> None:
    client = TestClient(app)
    with open(_audio_fixture("ambient_noise.wav"), "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("ambient_noise.wav", f, "audio/wav")},
            data={"language": "en"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is True
    assert data["transcript"] == ""


@pytest.mark.integration
@pytest.mark.skipif(not _fixture_exists("speech_en.wav"), reason="speech_en.wav fixture missing")
def test_english_speech_returns_transcript(mock_provider_settings) -> None:
    client = TestClient(app)
    with open(_audio_fixture("speech_en.wav"), "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech_en.wav", f, "audio/wav")},
            data={"language": "en"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is False
    assert data["transcript"].strip() != ""


@pytest.mark.integration
@pytest.mark.skipif(not _fixture_exists("speech_bn.wav"), reason="speech_bn.wav fixture missing")
def test_bengali_speech_returns_transcript(mock_provider_settings) -> None:
    client = TestClient(app)
    with open(_audio_fixture("speech_bn.wav"), "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech_bn.wav", f, "audio/wav")},
            data={"language": "bn"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is False
    assert data["transcript"].strip() != ""


@pytest.mark.integration
@pytest.mark.skipif(not _fixture_exists("speech_with_silence.wav"), reason="speech_with_silence.wav fixture missing")
def test_speech_with_silence_returns_transcript(mock_provider_settings) -> None:
    client = TestClient(app)
    with open(_audio_fixture("speech_with_silence.wav"), "rb") as f:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("speech_with_silence.wav", f, "audio/wav")},
            data={"language": "en"},
        )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is False
    assert data["transcript"].strip() != ""
