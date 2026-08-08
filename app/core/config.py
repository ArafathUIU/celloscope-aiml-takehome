"""Application configuration."""

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    APP_NAME: str = "Celloscope AI/ML Take Home"
    APP_VERSION: str = "0.1.0"
    SERVICE_NAME: str = "celloscope-ai"
    DEBUG: bool = False

    SPEECH_PROVIDER: Literal["mock", "faster-whisper"] = "mock"
    OCR_PROVIDER: Literal["mock", "paddleocr"] = "mock"
    EXTRACTION_PROVIDER: str = "deterministic"
    USE_MOCK_PROVIDERS: bool = True

    # faster-whisper configuration (used when SPEECH_PROVIDER=faster_whisper)
    # large-v3 is required for reliable Bengali Unicode script output.
    WHISPER_MODEL_SIZE: str = "large-v3"
    WHISPER_DEVICE: str = "cpu"
    WHISPER_COMPUTE_TYPE: str = "int8"

    # Upload limits
    MAX_AUDIO_FILE_SIZE_MB: int = 25


settings = Settings()
