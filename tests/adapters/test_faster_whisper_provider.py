"""Tests for the faster-whisper speech provider.

These tests mock faster-whisper so the test suite does not download models.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.adapters.speech.base import SpeechProvider
from app.adapters.speech.faster_whisper import FasterWhisperProvider
from app.core.exceptions import ProviderError


@pytest.fixture
def provider() -> FasterWhisperProvider:
    return FasterWhisperProvider(model_size="tiny", device="cpu", compute_type="int8")


def test_satisfies_protocol(provider: FasterWhisperProvider) -> None:
    assert isinstance(provider, SpeechProvider)


def test_model_is_not_loaded_at_instantiation() -> None:
    with patch("app.adapters.speech.faster_whisper.WhisperModel") as mock_model:
        FasterWhisperProvider(model_size="tiny", device="cpu", compute_type="int8")
        mock_model.assert_not_called()


def test_model_is_loaded_lazily(provider: FasterWhisperProvider) -> None:
    with patch("app.adapters.speech.faster_whisper.WhisperModel") as mock_model:
        _ = provider.model
        mock_model.assert_called_once_with("tiny", device="cpu", compute_type="int8")


def test_model_is_reused(provider: FasterWhisperProvider) -> None:
    with patch("app.adapters.speech.faster_whisper.WhisperModel") as mock_model:
        first = provider.model
        second = provider.model
        assert first is second
        mock_model.assert_called_once()


@pytest.mark.anyio
async def test_transcribe_passes_language(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text="hello")]
    fake_info = SimpleNamespace(language="en", duration=1.5)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio", language="bn")

    mock_model.transcribe.assert_called_once()
    call_kwargs = mock_model.transcribe.call_args.kwargs
    assert call_kwargs["language"] == "bn"
    assert result.language == "bn"
    assert result.transcript == "hello"
    assert result.provider == "faster-whisper"


@pytest.mark.anyio
async def test_transcribe_combines_multiple_segments(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text="hello "), SimpleNamespace(text="world")]
    fake_info = SimpleNamespace(language="en", duration=2.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.transcript == "hello world"


@pytest.mark.anyio
async def test_transcribe_uses_detected_language_when_not_provided(
    provider: FasterWhisperProvider,
) -> None:
    fake_segments = [SimpleNamespace(text="hello")]
    fake_info = SimpleNamespace(language="bn", duration=1.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.language == "bn"


@pytest.mark.anyio
async def test_transcribe_includes_duration(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text="hello")]
    fake_info = SimpleNamespace(language="en", duration=3.5)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.duration_seconds == 3.5
    assert result.no_speech is False


@pytest.mark.anyio
async def test_transcribe_empty_segments_mark_no_speech(provider: FasterWhisperProvider) -> None:
    fake_segments: list[SimpleNamespace] = []
    fake_info = SimpleNamespace(language="en", duration=2.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.no_speech is True
    assert result.transcript == ""
    assert result.duration_seconds == 2.0


@pytest.mark.anyio
async def test_transcribe_whitespace_segments_mark_no_speech(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text="   "), SimpleNamespace(text="\n\t")]
    fake_info = SimpleNamespace(language="en", duration=2.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.no_speech is True
    assert result.transcript == ""


@pytest.mark.anyio
async def test_transcribe_high_no_speech_prob_hallucination_is_no_speech(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text=" You", no_speech_prob=0.9)]
    fake_info = SimpleNamespace(language="en", duration=2.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.no_speech is True
    assert result.transcript == ""


@pytest.mark.anyio
async def test_transcribe_speech_with_pauses_is_not_no_speech(provider: FasterWhisperProvider) -> None:
    fake_segments = [SimpleNamespace(text="hello "), SimpleNamespace(text="world")]
    fake_info = SimpleNamespace(language="en", duration=2.0)
    mock_model = MagicMock()
    mock_model.transcribe.return_value = (fake_segments, fake_info)
    provider._model = mock_model

    result = await provider.transcribe(b"audio")

    assert result.no_speech is False
    assert result.transcript == "hello world"


@pytest.mark.anyio
async def test_rejects_empty_audio(provider: FasterWhisperProvider) -> None:
    with pytest.raises(ValueError, match="audio_bytes must not be empty"):
        await provider.transcribe(b"")


def test_model_load_failure_raises_provider_error() -> None:
    with patch(
        "app.adapters.speech.faster_whisper.WhisperModel",
        side_effect=RuntimeError("download failed"),
    ):
        provider = FasterWhisperProvider(model_size="tiny", device="cpu", compute_type="int8")
        with pytest.raises(ProviderError, match="Failed to load Whisper model"):
            _ = provider.model


@pytest.mark.anyio
async def test_transcribe_failure_raises_provider_error(
    provider: FasterWhisperProvider,
) -> None:
    mock_model = MagicMock()
    mock_model.transcribe.side_effect = RuntimeError("inference failed")
    provider._model = mock_model

    with pytest.raises(ProviderError, match="Transcription failed"):
        await provider.transcribe(b"audio")
