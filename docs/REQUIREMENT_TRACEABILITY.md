# Requirement Traceability

Maps assignment requirements to where they are (or will be) addressed. This
table is updated throughout development.

| # | Requirement | Where addressed | Status |
| --- | --- | --- | --- |
| 1 | `POST /api/v1/transcribe` | `app/api/routes/` | Pending |
| 2 | Transcription provider adapter pattern (real + mock) | `app/adapters/speech/`, `app/services/` | Pending |
| 3 | Input validation: formats + >25 MB rejected with structured error | `app/api/routes/`, `app/api/schemas/` | Pending |
| 4 | No-speech / silence handling | `app/services/` | Pending |
| 5 | `POST /api/v1/documents/extract` | `app/api/routes/` | Pending |
| 6 | OCR provider adapter pattern (real + mock) | `app/adapters/ocr/`, `app/services/` | Pending |
| 7 | Every result carries `raw_line` verbatim | `app/services/`, `app/models/` | Pending |
| 8 | Every result includes a numeric value | `app/services/` | Pending |
| 9 | Value and unit normalisation to a documented canonical form | `app/services/` | Pending |
| 10 | Non-lab-report documents degrade gracefully | `app/services/` | Pending |
| 11 | Python 3.11+, FastAPI, type hints throughout | `pyproject.toml`, project-wide | Phase 1 done |
| 12 | Layer separation, dependencies inward | `app/` structure | Phase 1 done |
| 13 | Docker on mocks from a clean clone, no creds/model download | root (Dockerfile/compose, later) | Pending |
| 14 | Targeted tests (normaliser, validation, integration per endpoint) | `tests/` | Pending |
| 15 | Typed settings object via env vars, no secrets | `app/core/` | Pending |
| 16 | Git history: small, single-purpose, unsquashed commits | repo history | In progress |
| 17 | README (run, architecture, normalisation, test data, limitations) | `README.md` | In progress |
| 18 | DECISIONS.md (3-5 consequential choices, incl. model choice) | `DECISIONS.md` | In progress |
| 19 | Self-sourced test data with provenance + reference transcripts | `testdata/` | Pending |