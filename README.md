# Celloscope AI/ML Take Home

Speech transcription (Bengali/English) and lab-report extraction service.

## Status

- **Phase 1.1 completed:** repository initialized, layered project structure established, dependencies pinned via `uv`.
- Later phases will add the API layer, service orchestration, provider adapters, tests, and Docker.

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
uv run ruff check .
uv run mypy app
```
