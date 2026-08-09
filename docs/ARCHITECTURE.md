# Architecture

> **Status:** Transcription service, document ingestion, OCR preprocessing,
> and lab-report extraction are implemented. Mock and real provider adapters
> (faster-whisper, PaddleOCR) are both available behind the provider protocols.

## Goal

A layered FastAPI service in which dependencies point inward and provider
concerns never leak into HTTP handling.

## Layers

```
HTTP  →  api/                    HTTP routing, request/response models, validation
             services/           orchestration and business logic
                 adapters/       provider integration
                     speech/     SpeechProvider protocol + concrete adapters
                     ocr/        OCRProvider protocol + concrete adapters
```

Dependencies point inward only:

- `api/` depends on `services/`.
- `services/` depends on provider abstractions (`SpeechProvider`, `OCRProvider`).
- Concrete adapters implement the protocols and have no downward dependencies.
- Domain models (`app/models/`) are used by services and adapters but depend on
  neither FastAPI nor provider SDKs.

### Enforcement (mechanical)

- No provider SDK or model library imported outside `adapters/`.
- No FastAPI types (`Request`, `Response`, `UploadFile`, `HTTPException`) in
  `services/`.

## Layers

| Layer | Responsibility | Example contents |
| --- | --- | --- |
| `api` | HTTP contract, validation, response shaping | `routes/`, `schemas/` (DTOs) |
| `services` | Orchestration, business rules, normalisation orchestration | transcription / extraction services |
| `adapters` | Provider + model integration, mock replay | `speech/`, `ocr/` |

## Provider adapter pattern

Each capability is defined by a protocol in `app/adapters/`:

- `SpeechProvider` in `app/adapters/speech/base.py`
- `OCRProvider` in `app/adapters/ocr/base.py`

Services depend on these protocols, not on concrete implementations. Each
protocol has at least two concrete adapters:

- **Real:** an actual provider (hosted API or self-hosted model).
- **Mock:** deterministic, offline replay — no network, no model load.

Implemented mocks:

```
SpeechProvider
 └── MockSpeechProvider      (app/adapters/speech/mock.py)

OCRProvider
 └── MockOCRProvider         (app/adapters/ocr/mock.py)
```

The active implementation is chosen by configuration (environment), not by
code change. Mocks are the default so the service runs on a clean clone.

Provider resolution is handled by a small factory (`app/adapters/factory.py`)
that is only used at composition time. Services receive a protocol instance
and remain unaware of which adapter is active.

This design isolates external dependencies behind stable contracts. Replacing
one provider with another does not require changes to the service or API
layers.

## Non-negotiable data rule

Every extracted lab-report result carries `raw_line` — the exact text the OCR
returned for that row, preserved verbatim. The normaliser must never silently
drop or "clean up" the raw line.