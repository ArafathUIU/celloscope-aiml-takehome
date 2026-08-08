"""Tests for the transcription API endpoint."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from app.adapters.speech.mock import MockSpeechProvider
from app.api.routes.transcription import get_transcription_service
from app.main import app
from app.services.transcription import TranscriptionService

client = TestClient(app)


def _make_mock_service() -> TranscriptionService:
    return TranscriptionService(MockSpeechProvider())


@pytest.fixture
def override_service():
    app.dependency_overrides[get_transcription_service] = _make_mock_service
    yield
    app.dependency_overrides.clear()


def test_transcribe_endpoint_exists(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200


def test_transcribe_returns_required_fields(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert "transcript" in data
    assert "language" in data
    assert "duration" in data
    assert "provider" in data
    assert data["transcript"] == "Mock transcription result"
    assert data["language"] == "en"
    assert data["provider"] == "mock"


def test_transcribe_accepts_bengali_language(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "bn"},
    )
    assert response.status_code == 200
    assert response.json()["language"] == "bn"


def test_transcribe_without_language_uses_auto(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["language"] == "auto"


def test_transcribe_rejects_missing_audio() -> None:
    response = client.post("/api/v1/transcribe", data={"language": "en"})
    assert response.status_code == 422


def test_transcribe_rejects_empty_audio(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("empty.wav", BytesIO(b""), "audio/wav")},
    )
    assert response.status_code == 400


def test_route_does_not_depend_on_faster_whisper() -> None:
    import app.api.routes.transcription as transcription_module

    forbidden = {"faster_whisper", "FasterWhisperProvider"}
    module_names = set(transcription_module.__dict__.keys())
    assert not forbidden.intersection(module_names)


def test_openapi_contains_transcribe_endpoint() -> None:
    openapi = app.openapi()
    paths = openapi["paths"]
    assert "/api/v1/transcribe" in paths
    assert "post" in paths["/api/v1/transcribe"]
    responses = paths["/api/v1/transcribe"]["post"]["responses"]
    assert "200" in responses
