"""FastAPI application bootstrap."""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api.routes import document, transcription
from app.core.config import settings

app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
)

app.include_router(transcription.router)
app.include_router(document.router)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_UI_PATH = PROJECT_ROOT / "index.html"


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


@app.get("/ui", response_class=FileResponse, include_in_schema=False)
def test_ui() -> FileResponse:
    """Serve the developer transcription test UI."""
    return FileResponse(TEST_UI_PATH, media_type="text/html")
