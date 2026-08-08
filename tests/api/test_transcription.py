"""Tests for the transcription API endpoint."""

from io import BytesIO

import pytest
from fastapi.testclient import TestClient

from app.adapters.speech.mock import MockSpeechProvider
from app.api.routes.transcription import get_transcription_service
from app.core.exceptions import ProviderError
from app.main import app
from app.models.transcription import TranscriptionResult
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
    assert response.json()["detail"] == "Audio file is empty"


def test_transcribe_rejects_unsupported_language(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "fr"},
    )
    assert response.status_code == 422


def test_transcribe_rejects_unsupported_audio_format(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.txt", BytesIO(b"not-audio"), "text/plain")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Unsupported audio format"


def test_transcribe_accepts_audio_with_generic_content_type_and_valid_extension(
    override_service,
) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.mp3", BytesIO(b"fake-audio"), "application/octet-stream")},
        data={"language": "en"},
    )
    assert response.status_code == 200


def test_transcribe_rejects_oversized_audio(override_service) -> None:
    large_bytes = b"x" * (26 * 1024 * 1024)
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("large.wav", BytesIO(large_bytes), "audio/wav")},
    )
    assert response.status_code == 413
    assert "exceeds" in response.json()["detail"]


def test_provider_failure_returns_safe_error(override_service) -> None:
    class FailingProvider:
        async def transcribe(
            self,
            audio_bytes: bytes,
            language: str | None = None,
        ) -> TranscriptionResult:
            raise ProviderError("model failed")

    def _make_failing_service() -> TranscriptionService:
        return TranscriptionService(FailingProvider())  # type: ignore[arg-type]

    app.dependency_overrides[get_transcription_service] = _make_failing_service
    try:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        )
        assert response.status_code == 500
        data = response.json()
        assert "detail" in data
        assert "model failed" not in data["detail"]
        assert "service unavailable" in data["detail"].lower()
    finally:
        app.dependency_overrides.clear()


def test_provider_failure_does_not_expose_stack_trace(override_service) -> None:
    class FailingProvider:
        async def transcribe(
            self,
            audio_bytes: bytes,
            language: str | None = None,
        ) -> TranscriptionResult:
            raise ProviderError("internal whisper path /tmp/model.bin")

    def _make_failing_service() -> TranscriptionService:
        return TranscriptionService(FailingProvider())  # type: ignore[arg-type]

    app.dependency_overrides[get_transcription_service] = _make_failing_service
    try:
        response = client.post(
            "/api/v1/transcribe",
            files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        )
        body = response.text
        assert "/tmp/model.bin" not in body
        assert "Traceback" not in body
    finally:
        app.dependency_overrides.clear()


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


def test_get_root_still_works() -> None:
    response = client.get("/")
    assert response.status_code == 200


def test_get_health_still_works() -> None:
    response = client.get("/health")
    assert response.status_code == 200


def test_transcribe_response_includes_no_speech_field(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("test.wav", BytesIO(b"fake-audio"), "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200
    assert "no_speech" in response.json()
    assert response.json()["no_speech"] is False


def test_transcribe_silence_returns_no_speech(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("silence.wav", BytesIO(bytes(64)), "audio/wav")},
        data={"language": "en"},
    )
    assert response.status_code == 200
    data = response.json()
    assert data["no_speech"] is True
    assert data["transcript"] == ""
    assert data["language"] == "en"


def test_empty_file_is_not_no_speech(override_service) -> None:
    response = client.post(
        "/api/v1/transcribe",
        files={"audio": ("empty.wav", BytesIO(b""), "audio/wav")},
    )
    assert response.status_code == 400
    assert response.json()["detail"] == "Audio file is empty"
