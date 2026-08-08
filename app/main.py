"""FastAPI application bootstrap."""

from fastapi import FastAPI

from app.api.routes import transcription
from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

app.include_router(transcription.router)


@app.get("/")
def read_root() -> dict[str, str]:
    """Service status and metadata."""
    return {
        "status": "ok",
        "service": settings.SERVICE_NAME,
        "version": settings.APP_VERSION,
    }


@app.get("/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "healthy"}
