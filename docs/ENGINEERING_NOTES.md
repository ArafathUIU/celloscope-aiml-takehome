# Engineering Notes

Internal engineering documentation. Captures interpretation of the brief,
architecture rationale, technology evaluation, risks, and the development
plan. Complementary to `DECISIONS.md` (the structured decision log).

## 1. Understanding the Assignment

An AI service with two capabilities:

1. **Transcription** — `POST /api/v1/transcribe`: Bengali/English audio,
   returns transcript, detected language, audio duration, and the provider
   that produced it.
2. **Lab-report extraction** — `POST /api/v1/documents/extract`: a photo of
   an English lab report, returns header metadata plus a table of results.

### Key engineering constraints

- Python 3.11+, FastAPI, type hints throughout.
- Three layers, dependencies pointing inward: `api/` → `services/` →
  `adapters/`. No provider SDK/model imports outside `adapters/`. No FastAPI
  types in `services/` (checked mechanically).
- Provider adapter pattern for both endpoints: one real provider, one mock
  replaying recorded responses from disk; selected by configuration.
- `docker compose up` on a clean clone must run on mocks — no credentials,
  no model download. Real adapters activate via `.env`.
- Self-sourced test data with documented provenance and reference
  transcripts.
- Strict value/unit normalisation; unparseable input preserved verbatim,
  never guessed.
- Git history as a document: small, single-purpose commits, unsquashed.

## 2. Initial Architecture Decisions

- **Why FastAPI?** Modern async framework, Pydantic-integrated request
  validation, automatic OpenAPI docs, first-class multipart upload support —
  minimal ceremony for a service whose contract is JSON in/out.
- **Why layered architecture?** The assignment enforces it, and it keeps
  provider/model concerns from leaking into HTTP handling. Boundaries are
  mechanically checkable and keep the service testable against mocks.
- **Why provider adapters?** Both endpoints must support a real provider and
  a mock behind one interface, switched by configuration, not code. This
  makes the service runnable without credentials and lets tests be
  deterministic.
- **Why mock providers as the default?** The clean-clone run requirement is
  a hard grading rule; mocks make it achievable and keep the default path
  free of network and model downloads.

## 3. Technology Evaluation

### Speech recognition

- **Option A — faster-whisper (self-hosted):** Open-source Whisper
  implementation; offline, no API key, supports auto-detection. Strong on
  English; Bengali quality is uncertain (published FLEURS ~104% WER for
  large-v2; API leaderboard ~78% WER). CPU inference on the available
  hardware means using a smaller model (`base`/`small`) for acceptable
  latency, trading some accuracy for speed.
- **Option B — Sarvam AI `saaras:v3` (hosted):** Trained on Indian speech;
  ~19–20% WER on IndicVoices/BRIDGE; one model covers `bn`, `en`, and
  auto-detect. Hosted, so no model download, but requires an API key and
  network. REST cap ~30 s per request (Batch API for longer audio).
- **Decision:** Use faster-whisper as the primary real adapter. Validate
  against self-recorded Bengali clips with reference transcripts. If the
  measured word-error rate is unacceptable, switch the default real adapter
  to Sarvam `saaras:v3` while keeping both behind the same interface.
  Disclosed limitation: code-mixed Bengali–English reliability is expected
  to be partial with either provider.

### OCR

- **Option A — Tesseract:** Classic engine; collapses on angled/noisy photos
  (~38% accuracy in benchmarks) — exactly the brief's scenario.
- **Option B — EasyOCR:** Better than Tesseract but trails on degraded
  documents.
- **Option C — PaddleOCR:** Deep-learning PP-OCR pipeline; statistically tied
  with Google Vision on angled/noisy phone-photographed documents (~91.7%);
  free and offline.
- **Decision:** PaddleOCR (self-hosted). Offline, free, and robust on the
  inputs the brief describes. Model download kept off the default compose
  path.

## 4. Risks

- **OCR quality:** photographed lab reports are hard (angle, shadow,
  cut-off). Mitigation: PaddleOCR choice, mock tests for degraded inputs,
  graceful degradation for non-lab-report documents.
- **Bengali speech:** Whisper `small` and `medium` produced Devanagari output
  for verified Bengali audio. `large-v3` produces Bengali Unicode script and
  is now the configured real-provider model. Remaining spelling/orthographic
  errors are model transcription limitations and are not artificially
  corrected.
- **No-speech detection:** based on empty or whitespace-only segments from the
  provider. It avoids treating silence as an error but may not perfectly
  classify very quiet speech or non-speech sounds.
- **Docker portability:** model downloads and credentials must not be on the
  default compose path. Mitigation: mock-first defaults, `.env`-activated
  real adapters, no secrets committed.
- **Parsing ambiguity:** values like `<0.5`, `1.2 x 10^3`, ranges, and
  inconsistent units are inherently ambiguous. Mitigation: strict
  normaliser with documented canonical forms; anything unparseable is
  preserved verbatim.

## 5. Development Plan

- **Phase 1 — Foundation:** repository init, structure, docs, dependencies.
- **Phase 2 — Speech transcription:** transcription provider adapters,
  service, endpoint, validation, no-speech handling, test data.
- **Phase 3 — Document extraction:**
  - Phase 3.1 — Document ingestion and validation.
  - Phase 3.2 — OCR-specific image preprocessing and augmentation.
  - Phase 3.3 — Lab-report extraction service, endpoint, value/unit
    normaliser, test data.
  - Phase 3.4 — Real OCR provider (PaddleOCR) behind the `OCRProvider`
    protocol, activated by configuration. Implemented against the PaddleOCR
    3.x API (requires `paddleocr>=3,<4` + `paddlepaddle>=3`); PaddleOCR 2.x is
    unsupported because it needs `numpy<2` and cannot share a virtualenv with
    the faster-whisper stack.
- **Phase 4 — Delivery:** Docker (mock default), README, decision-log
  finalisation.

## 6. Known Limitations

- Speech transcription, document ingestion/preprocessing, lab-report
  extraction, and a configurable real OCR provider (PaddleOCR) are
  implemented. The PaddleOCR model weights are downloaded only when the real
  provider is explicitly enabled.
- Real FasterWhisper integration tests require a model download and are
  excluded from the default test suite.
