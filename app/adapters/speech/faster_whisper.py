"""faster-whisper speech provider adapter."""

import os
import tempfile
from typing import Any

from faster_whisper import WhisperModel

from app.core.exceptions import ProviderError
from app.models.transcription import TranscriptionResult


class FasterWhisperProvider:
    """Concrete SpeechProvider using faster-whisper.

    The Whisper model is loaded lazily on first use and reused for subsequent
    transcriptions. No model is downloaded during import or image build.
    """

    def __init__(
        self,
        model_size: str = "small",
        device: str = "cpu",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: WhisperModel | None = None

    @property
    def model(self) -> WhisperModel:
        """Lazy-load and cache the Whisper model."""
        if self._model is None:
            try:
                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception as exc:
                raise ProviderError(f"Failed to load Whisper model: {exc}") from exc
        return self._model

    def _segments_to_text(self, segments: list[Any]) -> str:
        """Combine faster-whisper segments into a single transcript."""
        return "".join(segment.text for segment in segments)

    def _is_no_speech(self, segments: list[Any], transcript: str) -> bool:
        """Return True when the audio contains no meaningful speech.

        Combines an empty transcript check with the model's own no-speech
        probability. This catches Whisper hallucinations such as "You" on
        pure silence while preserving real speech detections.
        """
        if transcript.strip() == "":
            return True
        if not segments:
            return True
        # If every segment is likely non-speech, treat the whole clip as silence.
        return all(
            getattr(segment, "no_speech_prob", 0.0) > 0.8
            for segment in segments
        )

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str | None = None,
        task: str = "transcribe",
    ) -> TranscriptionResult:
        """Transcribe audio using faster-whisper."""
        if not audio_bytes:
            raise ValueError("audio_bytes must not be empty")

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            segments, info = self.model.transcribe(
                tmp_path,
                language=language,
                task=task,
                beam_size=5,
                condition_on_previous_text=False,
                word_timestamps=True,
            )
            segments = list(segments)
            transcript = self._segments_to_text(segments)
            no_speech = self._is_no_speech(segments, transcript)
            return TranscriptionResult(
                transcript="" if no_speech else transcript,
                language=language or info.language,
                duration_seconds=info.duration,
                provider="faster-whisper",
                no_speech=no_speech,
            )
        except Exception as exc:
            raise ProviderError(f"Transcription failed: {exc}") from exc
        finally:
            os.unlink(tmp_path)
