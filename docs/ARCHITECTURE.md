# Architecture

> **Status:** DRAFT. The layering is established; concrete modules will be
> described as they are implemented.

## Goal

A layered FastAPI service in which dependencies point inward and provider
concerns never leak into HTTP handling.

## Layers

```
HTTP  →  api/          HTTP routing, request/response models, validation
            services/  orchestration and business logic
                adapters/   provider and model integration
```

Dependencies point inward only:

- `api/` depends on `services/`.
- `services/` depends on `adapters/`.
- `adapters/` has no downward dependencies — it is the leaf boundary.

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

Both endpoints expose a single interface in front of (at least) two
implementations:

- **Real:** an actual provider (hosted API or self-hosted model).
- **Mock:** replays recorded responses from disk — no network, no model load.

The active implementation is chosen by configuration (environment), not by
code change. Mocks are the default so the service runs on a clean clone.

## Non-negotiable data rule

Every extracted lab-report result carries `raw_line` — the exact text the OCR
returned for that row, preserved verbatim. The normaliser must never silently
drop or "clean up" the raw line.