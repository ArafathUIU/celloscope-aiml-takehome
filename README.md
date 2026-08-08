# Celloscope AI/ML Take Home

Speech transcription (Bengali/English) and lab-report extraction service.

## Status

- Repository initialized, layered project structure established, dependencies pinned via `uv`.
- FastAPI application containerized with Docker and Docker Compose; default environment runs without credentials or model downloads.
- Provider adapters, service orchestration, assignment endpoints, and additional tests are in progress.

## Stack

- Python 3.11+ (pinned via `.python-version`)
- `uv` package manager (`pyproject.toml` + `uv.lock` for reproducible resolution)
- FastAPI, Pydantic, pydantic-settings, Uvicorn, python-multipart

## Project structure

```
app/
├── api/          HTTP routing, request/response schemas
│   ├── routes/
│   └── schemas/
├── services/     orchestration and business logic
├── adapters/     provider and model integration
│   ├── speech/
│   └── ocr/
├── core/         configuration and cross-cutting concerns
└── models/       domain models and business entities
tests/
testdata/         self-sourced test data
docs/             engineering documentation
```

## Documents

- `DECISIONS.md` — architecture decision log (maintained throughout development).
- `docs/ENGINEERING_NOTES.md` — engineering rationale and development plan.
- `docs/ARCHITECTURE.md` — layered architecture description.
- `docs/REQUIREMENT_TRACEABILITY.md` — mapping of assignment requirements to implementation.

## Development

```bash
uv sync
uv run pytest
uv run pytest --cov
uv run ruff check .
uv run mypy .
```

Run optional integration tests (may download models):

```bash
uv run pytest -m integration
```

## Running with Docker

The application can be started with Docker Compose. The default Compose
environment explicitly uses the mock providers and requires no API credentials
or AI model downloads.

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`.

- `GET /` — service metadata
- `GET /health` — health check
- `POST /api/v1/transcribe` — transcribe an audio file

Example transcription request using the default mock provider:

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "audio=@sample.wav" \
  -F "language=en"
```

The response contains:

```json
{
  "transcript": "...",
  "language": "en",
  "duration": 0.0,
  "provider": "mock"
}
```

Supported languages are `en` and `bn`; omit `language` to let the provider
auto-detect. Audio files are limited to 25 MB by default and must be a common
audio format (e.g. wav, mp3, m4a, ogg, webm, flac).

Stop the environment with:

```bash
docker compose down
```
