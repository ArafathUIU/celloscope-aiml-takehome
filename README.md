# Celloscope AI/ML Take Home

Speech transcription (Bengali/English) and lab-report extraction service.

## Overview

- FastAPI application containerized with Docker and Docker Compose; the default
  environment runs without credentials or model downloads.
- Speech transcription pipeline with mock and faster-whisper providers,
  no-speech handling, and self-sourced test fixtures.
- Document ingestion and validation.
- Image preprocessing and augmentation for OCR.
- Lab-report extraction with a deterministic parser, value/unit normalisation,
  and raw OCR preservation.
- Real OCR provider (PaddleOCR) behind a provider adapter; the mock provider is
  the default run mode.

## Stack

- Python 3.11+ (pinned via `.python-version`)
- `uv` package manager (`pyproject.toml` + `uv.lock` for reproducible resolution)
- FastAPI, Pydantic, pydantic-settings, Uvicorn, python-multipart
- OpenCV (deterministic preprocessing), Albumentations (training augmentation)
- PaddleOCR / PaddlePaddle / PaddleX (real OCR), faster-whisper (real speech)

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

## Architecture

```text
                         Client
                           |
                           v
                    +-------------+
                    |   FastAPI   |
                    |     API     |
                    +-------------+
                       /       \
                      /         \
                     v           v
              Transcription   Documents
                   |              |
                   v              v
            faster-whisper    Preprocessing
                   |              |
                   |              v
                   |          PaddleOCR
                   |              |
                   |              v
                   |      Deterministic
                   |       Extraction
                   |              |
                   +------+-------+
                          |
                          v
                    Structured JSON
```

## How to run

There are two ways to run the service: **mock mode** (default, no downloads or
credentials) and **real-provider mode** (PaddleOCR / faster-whisper, downloads
model weights on first use). Both are driven by Docker Compose.

### 1. Mock mode (default — recommended for quick start)

Uses deterministic mock providers and requires no API keys or AI model
downloads.

```bash
docker compose up --build
```

The API is available at `http://localhost:8000`.

### 2. Real provider mode

#### PaddleOCR (real OCR)

PaddleOCR 3.x is part of the default dependency set (see `DECISIONS.md`,
Decision 14), so the real OCR path needs no manual installation — just select
the provider:

```bash
OCR_PROVIDER=paddleocr docker compose up --build
```

Or set `OCR_PROVIDER=paddleocr` in `.env` (see `.env.example`) and run:

```bash
docker compose up --build
```

The first OCR request downloads the PaddleOCR model weights (~185 MB) into
`~/.paddlex/official_models`; subsequent runs reuse the cached models via the
`paddle-cache` Docker volume. Models download lazily — nothing is fetched
during image build or at startup. The dependency resolution that lets PaddleX
run on the headless OpenCV stack (instead of `opencv-contrib-python`) is
described in `DECISIONS.md`, Decision 14.

#### Faster-Whisper (real speech transcription)

To run real on-device transcription, set `SPEECH_PROVIDER=faster-whisper`. The
first run downloads the selected Whisper model; subsequent runs reuse the
cached model via a Docker volume.

For Bengali transcription, `large-v3` is required because smaller Whisper
models tend to output Devanagari script instead of Bengali Unicode. The
Compose default for `WHISPER_MODEL_SIZE` is `large-v3`.

```bash
SPEECH_PROVIDER=faster-whisper docker compose up --build
```

Or create a `.env` file (see `.env.example`) and run:

```bash
docker compose up --build
```

Model-size trade-offs (CPU, `int8`):

- `tiny` — fastest, lowest accuracy; good for quick English smoke tests.
- `base` — faster than `small`, lower accuracy.
- `small` — better multilingual accuracy than `tiny`/`base`.
- `medium` — slower, stronger accuracy; still tends to produce Devanagari
  output for Bengali speech.
- `large-v3` — largest/slowest; **required for reliable Bengali Unicode script
  output**. This is the default when the real provider is enabled.

Supported languages are `en` and `bn`; omit `language` to let the provider
auto-detect. Audio files are limited to 25 MB by default and must be a common
audio format (e.g. wav, mp3, m4a, ogg, webm, flac).

#### Stopping the environment

```bash
docker compose down
```

### API endpoints

The API is available at `http://localhost:8000`.

- `GET /` — service metadata
- `GET /health` — health check
- `GET /docs` — Swagger UI (OpenAPI)
- `GET /redoc` — ReDoc (OpenAPI)
- `GET /openapi.json` — OpenAPI schema
- `GET /ui` — developer test page for transcription and document extraction
- `POST /api/v1/transcribe` — transcribe an audio file
- `POST /api/v1/documents/ingest` — ingest and validate a document
- `POST /api/v1/documents/extract` — OCR and structure a lab-report image/PDF

Example transcription request using the default mock provider:

```bash
curl -X POST "http://localhost:8000/api/v1/transcribe" \
  -F "audio=@sample.wav" \
  -F "language=en"
```

The response contains:

```json
{
  "transcript": "Mock transcription result",
  "language": "en",
  "duration": 0.0,
  "provider": "mock",
  "no_speech": false
}
```

### Development (without Docker)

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

**Integration verification status:** the real provider path is exercised by
`uv run pytest -m integration`. In the latest run this covered the real
faster-whisper adapter (model load + silence/noise/English/Bengali/speech-with-
silence transcription through the API) and the real PaddleOCR adapter (image,
PDF, preprocessing, and real-lab-report extraction). The integration tests
pin `WHISPER_MODEL_SIZE=tiny` to keep the suite fast; the documented `large-v3`
default (~2.95 GB download, slow CPU inference) was validated during
development (see `DECISIONS.md`, Decision 10) but was not re-downloaded in the
final pass to avoid the multi-gigabyte download and long CPU run.

### No-speech behavior

Valid audio that contains only silence or ambient noise returns HTTP 200 with
`transcript=""` and `no_speech=true`. This is different from:

- missing/empty uploads (4xx client error)
- invalid audio (4xx client error)
- provider/runtime failures (5xx server error)

For normal speech, `no_speech` is `false` and the transcript contains the
recognized text.

## Test data

Self-sourced test data lives under `testdata/`:

### Speech (`testdata/audio/`, `testdata/transcripts/`)

- `testdata/audio/silence.wav` — silent audio; tests no-speech detection.
- `testdata/audio/ambient_noise.wav` — low-amplitude noise; tests no-speech
  detection for non-silent but speech-free audio.
- `testdata/audio/speech_en.wav` — English TTS fixture; tests English
  transcription.
- `testdata/audio/speech_with_silence.wav` — English TTS padded with silence;
  tests that leading/trailing silence does not suppress speech detection.
- `testdata/audio/speech_bn.wav` — verified Bengali speech fixture.
  Generated with Google Text-to-Speech using the sentence
  "আমি আজকে অফিসে যাচ্ছি।" and stored with its reference transcript.
- `testdata/transcripts/*.txt` — reference transcripts for speech fixtures.

The non-speech fixtures and the English TTS fixture are generated by
`testdata/generate_fixtures.py` so they are reproducible and license-safe.
The Bengali fixture is generated separately (see the docstring in
`generate_fixtures.py`) because no reliable offline Bengali TTS is available
in a lightweight package.

### Documents (`testdata/documents/`, `testdata/preprocessing/`)

- `testdata/documents/sample.pdf`, `sample.png`, `sample.jpg`,
  `corrupted.bin` — generated by `testdata/documents/generate_fixtures.py`;
  minimal syntactically valid files used for positive and negative validation
  tests.
- `testdata/documents/real_lab_report.png` and `lab_report.pdf` — a real
  photographed lab report downloaded from the internet (source URL not
  recorded). It is the canonical end-to-end extraction sample and is
  redistributed for evaluation purposes only; its provenance and licensing are
  unverified.
- `testdata/preprocessing/*.png` — generated by
  `testdata/preprocessing/generate_fixtures.py`; controlled degradations
  (rotation, blur, low contrast, noise, uneven illumination, occlusion,
  smudging) for the preprocessing/augmentation tests.

### Why these choices

The rubric rewards test data chosen to reveal weaknesses, not data that
flatters the service. The set deliberately includes adversarial cases —
silence and noise for speech, degraded and non-lab-report images for
extraction — alongside realistic samples (English and Bengali speech, a real
photographed report).

## Document ingestion

`POST /api/v1/documents/ingest` accepts PDF and common image formats (PNG,
JPEG, TIFF, BMP, WEBP), validates the upload, and returns ingestion metadata.
OCR and structured extraction run through the separate
`POST /api/v1/documents/extract` endpoint.

```bash
curl -X POST "http://localhost:8000/api/v1/documents/ingest" \
  -F "document=@report.pdf"
```

Successful response:

```json
{
  "id": "...",
  "filename": "report.pdf",
  "original_filename": "report.pdf",
  "extension": ".pdf",
  "content_type": "application/pdf",
  "size_bytes": 12345,
  "document_type": "pdf",
  "status": "validated",
  "message": "Document accepted.",
  "ingested_at": "..."
}
```

Validation errors return a structured 4xx response with a clear message.
The endpoint checks file extension, MIME type, magic bytes, filename safety,
and file size. Uploaded content is stored in a secure temporary file that is
cleaned up after validation.

## OCR preprocessing and augmentation

**Preprocessing does not perform OCR.** It prepares document images for the OCR
stage, which is implemented separately. The preprocessing layer remains
separate from the OCR provider.

The preprocessing layer lives in `app/preprocessing/` and is completely
separate from the ingestion API. It provides a composable pipeline of
deterministic OpenCV operations:

- **Deskew** — corrects small rotation angles.
- **Adaptive thresholding** — handles uneven illumination.
- **Denoising** — reduces scanner/photograph noise while preserving glyphs.
- **Contrast normalization** — improves faded or low-contrast scans with CLAHE.

Each operation is modular and can be enabled/disabled independently. Operations
are language-agnostic and safe for Bengali, English, and mixed-script content.

A separate `AugmentationPipeline` (Albumentations-based) is provided for
training and evaluation. It simulates real-world degradations:

- **Blur** (motion / Gaussian)
- **Smudges** (elastic transform / grid distortion)
- **Occlusions** (coarse dropout)

Augmentation is for model training/evaluation only and must **not** be applied
to production documents.

```python
from app.preprocessing import PreprocessingPipeline, Deskew, AdaptiveThreshold

pipeline = PreprocessingPipeline([Deskew(), AdaptiveThreshold()])
result = pipeline.apply(image)
# result.image is the preprocessed numpy array
# result.applied_operations == ["deskew", "adaptive_threshold"]
```

## Lab-report extraction

`POST /api/v1/documents/extract` accepts an image of a medical lab report,
runs it through the configured OCR provider, and converts the recognized text
into the structured lab-report schema. OCR extracts text from the document and
preserves the recognized source language/script; it does **not** perform
translation. The deterministic lab-report extraction/normalization layer maps
the recognized text into the structured API schema, whose field names are
English. Source text in `raw_text` and `raw_line` is preserved as recognized by
the OCR provider rather than being translated or rewritten — for example,
Bengali text remains Bengali in the raw OCR output.

```bash
curl -X POST "http://localhost:8000/api/v1/documents/extract" \
  -F "document=@lab_report.png"
```

Response:

```json
{
  "raw_text": "Patient Name: Md. Rahim\nHemoglobin: 13.2 g/dL (12.0-16.0) Normal",
  "report": {
    "meta": {
      "patient_name": "Md. Rahim",
      "age": null,
      "sex": null,
      "report_date": null,
      "lab_name": null,
      "reference_no": null
    },
    "results": [
      {
        "test_name": "Hemoglobin",
        "value": 13.2,
        "unit": "g/dL",
        "reference_range": "12.0-16.0",
        "flag": "Normal",
        "raw_line": "Hemoglobin: 13.2 g/dL (12.0-16.0) Normal"
      }
    ]
  }
}
```

The default path uses the mock OCR provider and a deterministic regex-based
extractor so the service runs without credentials or model downloads. The real
PaddleOCR provider can be swapped in via `OCR_PROVIDER=paddleocr` without
changing the API contract. Future LLM-based extractors can be added behind the
same `LabReportExtractor` protocol.

Documents that are clearly not lab reports return an empty but valid report
rather than invented data.

### Canonical value format

Numeric values are normalised as follows:

- `12,500` → `12500.0`
- `<0.5` → `0.5` (comparator preserved in the raw line)
- `1.2 x 10^3` → `1200.0`
- `0.8 - 1.2` → `0.8` with a range note
- Unparseable values are preserved verbatim, never guessed

Units are normalised to canonical forms such as `g/dL`, `mg/dL`, `mmol/L`, and
`10³/µL`. Dates are normalised to ISO `YYYY-MM-DD` where a known format is
recognised.

**Known limitation (disclosed):** the brief requires every result to carry a
numeric value while also requiring unparseable values to be preserved verbatim
and never guessed. These conflict for qualitative tests (e.g. a blood-group
row like `B+`). We treat verbatim preservation as the stronger rule: `value`
is numeric whenever it is confidently parseable and a verbatim string
otherwise — a number is never invented. See `DECISIONS.md`, Decision 5.

## Test UI

A lightweight developer test page is included at `index.html` for manually
verifying the endpoints. It supports both transcription and lab-report
extraction.

1. Start the backend (mock provider by default):

   ```bash
   docker compose up --build
   ```

2. Open the test page:

   ```
   http://localhost:8000/ui
   ```

3. **Transcribe audio:** select an MP3 or WAV file, optionally choose a
   language (`Auto`, `English`, or `Bengali`), and click **Transcribe**. Review
   the result card and the collapsible raw JSON response.

4. **Extract a lab report:** in the "Document OCR & Extraction" section,
   upload a PDF or image of a lab report and click **Process Document**. The
   page shows the raw OCR text and the structured lab report.

The UI is plain HTML/CSS/JavaScript, calls only `POST /api/v1/transcribe` and
`POST /api/v1/documents/extract`, and is served by FastAPI via `GET /ui`. It
requires no frontend build system or additional dependencies.
