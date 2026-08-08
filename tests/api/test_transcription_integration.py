"""End-to-end integration tests for the transcription endpoint.

These tests exercise the real application wiring (route → service → provider)
using the mock speech provider so the suite remains deterministic and does not
download any AI model.
"""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


@pytest.fixture
def mock_provider_settings(monkeypatch) -> None:
    monkeypatch.setattr(settings, "SPEECH_PROVIDER", "mock")
    monkeypatch.setattr(settings, "OCR_PROVIDER", "mock")
    monkeypatch.setattr(settings, "USE_MOCK_PROVIDERS", True)


def test_end_to_end_transcription_with_mock_provider(mock_provider_settings) -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["transcript"] == "Mock transcription result"
    assert data["language"] == "en"
    assert data["provider"] == "mock"
    assert "duration" in data


def test_end_to_end_transcription_without_language(mock_provider_settings) -> None:
    client = TestClient(app)
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["language"] == "auto"
