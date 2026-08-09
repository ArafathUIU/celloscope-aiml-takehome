# Requirement Traceability

Maps assignment requirements to where they are (or will be) addressed. This
table is updated throughout development.

| # | Requirement | Where addressed | Status |
| --- | --- | --- | --- |
| 1 | `POST /api/v1/transcribe` | `app/api/routes/transcription.py` | Done |
| 2 | Transcription provider adapter pattern (real + mock) | `app/adapters/speech/` | Done |
| 3 | Input validation: formats + >25 MB rejected with structured error | `app/api/routes/transcription.py` | Done |
| 4 | No-speech / silence handling | `app/adapters/speech/faster_whisper.py`, `app/adapters/speech/mock.py`, `app/api/routes/transcription.py` | Done |
| 5 | `POST /api/v1/documents/extract` | `app/api/routes/document.py`, `app/services/extraction.py` | Done |
| 6 | OCR provider adapter pattern (real + mock) | `app/adapters/ocr/base.py`, `app/adapters/ocr/mock.py`, `app/adapters/ocr/paddle_ocr.py` | Done |
| 7 | Every result carries `raw_line` verbatim | `app/models/document.py`, `app/services/extraction.py` | Done |
| 8 | Every result includes a numeric value | `app/services/normalization.py` | Done — numeric where parseable; non-numeric preserved verbatim (see DECISIONS.md) |
| 9 | Value and unit normalisation to a documented canonical form | `app/services/normalization.py` | Done |
| 10 | Non-lab-report documents degrade gracefully | `app/services/extraction.py` | Done |
| 11 | Python 3.11+, FastAPI, type hints throughout | `pyproject.toml`, project-wide | Done |
| 12 | Layer separation, dependencies inward | `app/` structure | Done |
| 13 | Docker on mocks from a clean clone, no creds/model download | `Dockerfile`, `docker-compose.yml` | Done |
| 14 | Targeted tests (normaliser, validation, integration per endpoint) | `tests/services/test_normalization.py`, `tests/services/test_extraction.py`, `tests/api/test_document.py`, `tests/api/test_transcription.py` | Done |
| 15 | Typed settings object via env vars, no secrets | `app/core/config.py` | Done |
| 16 | Git history: small, single-purpose, unsquashed commits | repo history | In progress — maintained throughout development |
| 17 | README (run, architecture, normalisation, test data, limitations) | `README.md` | In progress — final pass in docs milestone |
| 18 | DECISIONS.md (3-5 consequential choices, incl. model choice) | `DECISIONS.md` | In progress |
| 19 | Self-sourced test data with provenance + reference transcripts | `testdata/audio/`, `testdata/transcripts/`, `testdata/documents/`, `testdata/preprocessing/` | Done |
| 20 | Speech provider abstraction | `app/adapters/speech/base.py` | Done |
| 21 | Real speech provider | `app/adapters/speech/faster_whisper.py` | Done |
| 22 | Mock speech provider | `app/adapters/speech/mock.py` | Done |
| 23 | OCR provider abstraction | `app/adapters/ocr/base.py` | Done |
| 24 | Real OCR provider | `app/adapters/ocr/paddle_ocr.py` | Done |
| 25 | Mock OCR provider | `app/adapters/ocr/mock.py` | Done |
| 26 | Runtime provider selection | `app/adapters/factory.py` | Done |
