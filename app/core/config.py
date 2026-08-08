"""Application configuration."""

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

    SPEECH_PROVIDER: str = "mock"
    OCR_PROVIDER: str = "mock"
    USE_MOCK_PROVIDERS: bool = True


settings = Settings()
