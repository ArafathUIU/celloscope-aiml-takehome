# Architecture Decisions

This document is the running decision log for the project. It is updated
throughout development, not written once at the end. Each entry records the
problem, the options considered, the decision, the reasoning, and the
trade-offs accepted.

---

## Decision 1 — Speech recognition provider

**Status:** DECIDED — primary choice locked; Bengali validation pending.

### Problem

Choose a "real" speech-to-text provider to sit behind the transcription
adapter interface. Requirements: Bengali (`bn`), English (`en`), and
auto-detection, per the assignment.

### Options

- **OpenAI Whisper API / faster-whisper** — Whisper-family models; hosted API
  or self-hosted open source, offline.
- **Sarvam AI `saaras:v3`** — hosted API built for Indian languages.

### Decision

**Primary:** faster-whisper (self-hosted open source).  
**Fallback:** Sarvam AI `saaras:v3` if self-recorded Bengali validation shows
unacceptable word-error rate.

### Why

- The assignment places no scoring weight on API vs. self-hosted models;
  either is acceptable if documented and runnable behind the adapter
  interface.
- faster-whisper is offline, free, and needs no API key or network on the
  real path. This keeps credentials out of the repo and lets a reviewer
  exercise the real adapter locally if they choose.
- English transcription is well supported; auto-detection is available via
  the model's language probabilities.
- Bengali is the biggest open question. Published benchmarks suggest
  Whisper-family models struggle on Bengali (~104% WER for large-v2 on
  FLEURS, ~78% WER for the API on Bengali leaderboards), while Sarvam
  reports ~19–20% WER on IndicVoices/BRIDGE. We will validate against our
  own self-recorded Bengali clips and reference transcripts before deciding
  whether to switch the default real adapter to Sarvam.

### Trade-offs

- Self-hosted model download and CPU inference. On the available CPU we will
  default to a smaller model (e.g. `base` or `small`) for reasonable
  latency; larger models can be configured via `WHISPER_MODEL_SIZE`.
- Whisper's Bengali accuracy is unproven for this use case. The Sarvam
  fallback is ready if validation fails.
- Code-mixed Bengali–English reliability is expected to be partial with
  either family.
- Real path requires the model download; the Docker default path still runs
  on mocks with no download.

---

## Decision 2 — OCR provider

**Status:** DECIDED — PaddleOCR adapter implemented; kept off the default path.

### Problem

Choose a "real" OCR provider to extract structured data from photographed
English lab reports (angled, poor light, possibly cut off).

### Options

- **Tesseract** — traditional open source, CPU-only.
- **EasyOCR** — open source, PyTorch-based.
- **PaddleOCR** — open source, deep-learning (PP-OCR), self-hosted.
- **Google Cloud Vision** — hosted API.
- **Sarvam Vision** — hosted document model.

### Decision

PaddleOCR (self-hosted open source).

### Why

- On angled/noisy phone-photographed documents, PaddleOCR (~91.7%) is
  statistically tied with Google Vision (~96.7%) and far ahead of EasyOCR
  (~82.8%) and Tesseract (~38%).
- Offline and free: no API key, no per-image cost, works without network.
- Runs locally, keeping the "runs on someone else's machine" promise intact.

### Trade-offs

- ~185 MB model download — happens lazily on the first OCR request, kept off
  the default `docker compose` path (mock providers are the default); real
  adapters activate via `.env` or `docker-compose` environment overrides.
- `paddleocr`, `paddlepaddle`, and `paddlex` are part of the default dependency
  set so the real OCR path works from a clean clone inside Docker without
  manual installation. Their dependency conflict with the headless OpenCV
  stack is resolved at build time; see **Decision 14** for what was rejected
  and why.
- The adapter targets the **PaddleOCR 3.x** API (`use_textline_orientation`,
  `predict`). PaddleOCR 2.x is not supported: it requires `numpy<2` and cannot
  coexist with the faster-whisper stack in a single virtualenv. CPU inference
  additionally disables oneDNN/MKLDNN (`enable_mkldnn=False`) because
  PaddlePaddle 3.3.x crashes on the PP-OCRv6 detection model.

---

## Decision 3 — Mock-first provider adapters

**Status:** DRAFT — architecture locked, implementation pending.

### Problem

The assignment requires the service to run on a clean clone with no
credentials and no model download, while still supporting real providers.

### Options

- Real models as the default, mocks as an option.
- Mock adapters as the default, real providers activated via configuration.

### Decision

Mock adapters are the default; real providers activate via environment
configuration (no code change).

### Why

- This is an explicit grading requirement: `docker compose up` from a clean
  clone must run on mocks.
- Mocks replay recorded responses from disk — zero network, zero model load.

### Trade-offs

- Real-provider fidelity is only exercised manually through `.env`.

---

## Decision 4 — Test data strategy

**Status:** DRAFT — composition to be finalized in the test-data milestone.

### Problem

The assignment provides no data; the test set must be self-sourced, with
provenance documented, and chosen to reveal weaknesses.

### Decision

Blend of (a) self-recorded English and Bengali audio with written reference
transcripts and (b) synthetic adversarial cases (silence, noise, ambiguous
values, angled/faint/cut-off images).

### Why

The rubric rewards data chosen to break the service, not data that flatters
it.

### Trade-offs

- More effort than downloading a clean public dataset; disclosed gaps in
  coverage are documented in the README.

---

## Decision 5 — Value and unit normalisation canonical form

**Status:** DECIDED.

### Problem

Lab-report values appear as `12.5`, `<0.5`, `12,500`, `1.2 x 10^3`,
`0.8 - 1.2`; units as `mg/dL`, `gm/dl`, `g/dL`, `mmol/L`, `10^3/uL`; dates in
several formats. A canonical form must be designed and documented.

### Decision

- Numeric values are parsed to `float` where possible; the raw string is
  preserved when parsing fails.
- Comparators (`<`, `>`, `<=`, `>=`) are extracted and the numeric portion is
  stored in `value`.
- Scientific notation (`1.2 x 10^3`) is expanded to its decimal value.
- Ranges (`0.8 - 1.2`) store the lower bound as `value` and are flagged as a
  range in the parsed metadata.
- Units are canonicalised: `gm/dl` and `g/dl` → `g/dL`; `mg/dl` → `mg/dL`;
  `mmol/l` → `mmol/L`; `/ul` and `/uL` → `/µL`; `10^3/uL` → `10³/µL`.
- Dates are normalised to ISO `YYYY-MM-DD` when a known format is recognised;
  otherwise the raw date string is preserved.
- Anything that cannot be confidently parsed is preserved verbatim, never
  guessed.

### Requirement ambiguity — "every result must include a numeric value"

The brief states that every result must include a numeric value while also
stating that anything not confidently parseable must be preserved verbatim and
never guessed at. These two rules conflict for qualitative lab tests (e.g. a
blood-group row such as `B+`). We treat the **verbatim-preservation rule as
the stronger constraint**: results are numeric (`float`) whenever the value is
confidently parseable, and preserved verbatim otherwise — we never invent a
number to satisfy the numeric rule. This trade-off is surfaced here rather
than hidden.

---

## Decision 6 — Docker development environment

**Status:** DECIDED.

### Problem

Provide a reproducible runtime environment that satisfies the assignment's
requirement that `docker compose up` on a clean clone runs the service without
credentials, external services, or model downloads.

### Decision

Add a production-oriented `Dockerfile` and a simple `docker-compose.yml` now,
while the application is still a small FastAPI foundation. The Compose file
explicitly sets `SPEECH_PROVIDER=mock`, `OCR_PROVIDER=mock`, and
`USE_MOCK_PROVIDERS=true` so the default container cannot accidentally invoke a
real provider.

### Why

- The rubric weights "Runs cleanly — Docker, config, validation" at 10% and
  explicitly rewards `docker compose up` working first try on a clean clone.
- Introducing Docker before provider adapters guarantees the credential-free,
  model-download-free path is designed in from the start, not bolted on later.
- The explicit mock-provider environment in `docker-compose.yml` is safer than
  relying on `.env` defaults, because it prevents a reviewer from accidentally
  enabling a real provider in a container that has no keys.

### Trade-offs

- Slightly larger repository footprint (Dockerfile, compose file, .dockerignore).
- Image size is not minimized to the last megabyte; the priority is correctness
  and simplicity over a minimal multi-stage build.

---

## Decision 7 — Provider abstraction layer

**Status:** DECIDED.

### Problem

How should external speech-to-text and OCR providers be integrated so the
service can switch between real providers, mock providers, and future
alternatives without rewriting business logic?

### Options

- **Direct SDK calls from services:** Simple at first but couples business
  logic to vendor APIs and makes testing dependent on network or model loads.
- **Provider abstractions with concrete adapters:** Services depend on
  protocols; concrete adapters implement the protocols and hide SDK details.

### Decision

Use provider protocols (`SpeechProvider`, `OCRProvider`) and concrete adapters
in `app/adapters/`.

### Why

- Isolates external dependencies behind stable contracts.
- Keeps business logic independent of vendor SDKs.
- Makes the service testable with lightweight stub implementations.
- Supports the assignment's explicit provider adapter pattern requirement.
- Allows provider replacement (e.g. faster-whisper ↔ Sarvam, PaddleOCR ↔ cloud
  vision) without changing services or routes.

### Trade-offs

- Adds a small amount of abstraction code.
- Requires maintaining the provider contracts as the system evolves.

---

## Decision 8 — Mock-first providers

**Status:** DECIDED.

### Problem

How can the application be developed, tested, and run in Docker without
external API credentials or AI model downloads?

### Decision

Implement deterministic mock providers (`MockSpeechProvider`,
`MockOCRProvider`) behind the provider protocols before building any real
provider.

### Why

- The assignment requires `docker compose up` on a clean clone to run without
  credentials or model downloads. Mocks make this possible immediately.
- Mocks produce deterministic results, making tests fast and reliable.
- Business logic and API routes can be built and tested independently of
  slower or rate-limited real providers.
- The mock path remains useful for CI and local development even after real
  providers are added.

### Trade-offs

- Mock results do not represent real transcription or OCR quality.
- Real-provider integration must still be built and validated separately.

---

## Decision 9 — No-speech transcription handling

**Status:** DECIDED.

### Problem

Valid audio uploads may contain only silence or ambient noise. The assignment
requires the service to handle these reliably and distinguish them from invalid
input, empty uploads, and provider failures.

### Options

- **Return an empty transcript with no explicit indicator.** Ambiguous for API
  consumers and hard to distinguish from a bug.
- **Return an explicit `no_speech` boolean.** Clear, self-documenting, and
  backward-compatible.
- **Treat no-speech audio as a client error.** Incorrect semantics, because the
  audio file is valid and the request was processed successfully.

### Decision

Return HTTP 200 with `transcript=""` and `no_speech=true` for valid audio that
contains no meaningful speech.

### Why

- The audio is valid and the request succeeds, so HTTP 200 is appropriate.
- The explicit flag makes the API contract unambiguous.
- It avoids conflating valid silence with invalid input or provider failures.
- It can be tested deterministically with mock providers and real silence
  fixtures.

### Trade-offs

- Adds one response field, slightly increasing response size.
- Consumers must check `no_speech` to handle silence explicitly.

---

## Decision 10 — Faster-Whisper model and decoding configuration for Bengali

**Status:** DECIDED.

### Problem

The assignment requires Bengali/English speech transcription. Initial evaluation
of faster-whisper `small` and `medium` produced Devanagari script for verified
Bengali audio, failing the Bengali Unicode requirement. A verified Bengali
fixture was then used to compare models and decoding options.

### Options

- **faster-whisper `small`** — fast, small (~464 MB), but outputs Devanagari
  for Bengali audio.
- **faster-whisper `medium`** — slower (~1.46 GB), somewhat better semantic
  accuracy, still outputs Devanagari.
- **faster-whisper `large-v3`** — slowest (~2.95 GB), but the only evaluated
  Whisper model that produces Bengali Unicode script.
- **Bengali-specific STT provider** — not evaluated; may be better for
  production but requires additional integration.

### Decision

Use `faster-whisper large-v3` as the real speech provider. Explicitly set
`condition_on_previous_text=False` and `word_timestamps=True` in the adapter's
call to `WhisperModel.transcribe`.

### Why

- Controlled evaluation showed `large-v3` is the only evaluated model that
  outputs Bengali Unicode characters.
- With the default `condition_on_previous_text=True`, `large-v3` returned only
  two segments and omitted the final Bengali sentence.
- A controlled comparison with `condition_on_previous_text=False` recovered the
  missing content; adding `word_timestamps=True` ensured the model split the
  output into three segments so the complete third sentence was preserved.
- English transcription and silence detection remain correct with this
  configuration.

### Trade-offs

- `large-v3` is significantly larger and slower than `small`/`medium`.
- First model load and transcription can take several minutes on CPU.
- The transcript still contains minor spelling errors compared to the ground
  truth, but the semantic content and Bengali script are present.
- A dedicated Bengali STT provider may offer better accuracy and latency for
  production use.

---

## Decision 11 — Document ingestion architecture (Phase 3.1)

**Status:** DECIDED.

### Problem

The assignment requires extracting structured data from photographed lab
reports. Before OCR or extraction can run, uploaded documents must be received,
validated, and safely stored. Phase 3.1 is scoped to ingestion and validation
only; OCR providers will be added in later phases.

### Options

- **Combine ingestion and OCR in one endpoint.** Simpler initially but couples
  the upload API to a specific OCR engine and makes benchmarking or swapping
  engines harder.
- **Separate ingestion from OCR.** The upload endpoint validates and stores the
  document, returning a validated document object. A future endpoint or service
  will pass that object to an OCR provider. This keeps the ingestion API stable
  regardless of which OCR engine is used.

### Decision

Separate document ingestion from OCR. The ingestion layer produces an
`IngestedDocument` domain object and never calls an OCR provider. The future
extraction layer will consume `IngestedDocument` and delegate to an
`OCRProvider` adapter.

### Why

- The ingestion API contract stays stable when OCR engines are benchmarked or
  replaced.
- Validation, security, and storage concerns are isolated from OCR complexity.
- It mirrors the provider-adapter pattern already used for speech transcription.

### Trade-offs

- Requires an additional extraction endpoint/service in a later phase.
- Temporary storage must be managed between ingestion and extraction; Phase 3.1
  cleans up immediately because no downstream consumer exists yet.

---

## Decision 12 — OCR preprocessing pipeline (Phase 3.2)

**Status:** DECIDED.

### Problem

Photographed lab reports (Nothi documents) are often skewed, noisy, unevenly
lit, faded, or smudged. Before an OCR engine can run, images need
deterministic preprocessing that preserves Bengali and English glyphs.
Separately, training/evaluation data needs controlled degradation simulation.

### Options

- **Inline preprocessing inside a future OCR provider.** Ties preprocessing to
  a specific OCR engine and makes benchmarking harder.
- **Independent preprocessing layer.** A reusable pipeline of operations that
  can be called by any future OCR provider or training script.

### Decision

Implement an independent preprocessing layer in `app/preprocessing/`. It
contains:

- `PreprocessingOperation` abstraction and concrete OpenCV-based operations:
  deskew, adaptive thresholding, denoising, contrast normalization.
- `PreprocessingPipeline` to compose operations deterministically.
- `AugmentationPipeline` using Albumentations for blur, smudge, and occlusion
  simulation, restricted to training/evaluation data.

### Why

- Keeps preprocessing decoupled from ingestion, OCR provider selection, and the
  HTTP layer.
- Operations can be benchmarked and tuned independently of OCR accuracy.
- The same preprocessing can be reused by any future OCR provider (PaddleOCR,
  transformer-based vision models, CNN-LSTM hybrids, etc.).
- Albumentations provides well-tested degradation transforms without custom
  implementations for blur, smudge, and occlusion.

### Trade-offs

- Adds OpenCV and Albumentations dependencies.
- Preprocessing hyperparameters (block sizes, clip limits, etc.) are defaults;
  they may need tuning once real OCR evaluation begins.
- Phase 3.2 does not perform OCR, so the practical impact on accuracy is
  unverified until Phase 3.3.

### Important note

The final OCR architecture remains an explicit future decision. The assignment
requires benchmarking transformer-based vision models against hybrid CNN-LSTM
approaches for Bengali-English mixed-script recognition. Phase 3.2 is
intentionally OCR-engine-agnostic.

---

## Decision 13 — Lab-report extraction architecture (Phase 3.3)

**Status:** DECIDED.

### Problem

Extract structured English data from photographed lab reports. The assignment
requires an exact output schema, raw OCR line preservation, value/unit/date
normalisation, and graceful degradation for non-lab-report inputs.

### Options

- **Monolithic endpoint that embeds parsing logic.** Fast to write but couples
  the HTTP contract to a specific parser and makes future LLM-based extraction
  harder.
- **Service + provider adapter.** The API depends on a service; the service
  depends on ``OCRProvider`` and ``LabReportExtractor`` protocols. Concrete
  adapters can be deterministic regex parsers now and LLM-based extractors
  later.

### Decision

Use the service + provider adapter pattern. The default ``mock`` OCR path is
paired with a ``DeterministicLabReportExtractor`` that requires no external
models or credentials. The extractor returns the assignment's exact schema,
preserves raw OCR text verbatim, and leaves missing fields as ``null``.

### Why

- Keeps the API contract stable regardless of OCR engine or extraction strategy.
- Allows a future real OCR provider and/or LLM extractor to be enabled purely by
  configuration.
- Meets the assignment requirement that ``docker compose up`` runs without
  credentials or model downloads.
- Raw OCR is preserved exactly as returned, satisfying the ``raw_line`` and
  verbatim-preservation rules.

### Trade-offs

- The deterministic parser covers common lab-report layouts but will miss
  unusual formats; a future LLM-based extractor can be added behind the same
  protocol.
- Value/unit/date normalisation is rule-based and may need expansion as more
  real report formats are evaluated.
- Confidence scores are not fabricated; they are omitted when not available from
  the extractor.

### Source-language note

The assignment PDF specifies English-language lab reports. The implementation
keeps raw OCR text verbatim, so any non-English text present in the source is
preserved unchanged. The structured schema itself uses English field names as
required by the assignment.

---

## Decision 14 — PaddleOCR in the default dependency set via a headless-OpenCV patch

**Status:** DECIDED.

### Problem

The real OCR path must work from a clean clone (`docker compose up` with
`OCR_PROVIDER=paddleocr`) without manual installation. But paddlex's OCR
pipeline gate requires the `opencv-contrib-python` distribution, while this
project needs `opencv-python-headless` for a GUI-free server image. The two
distributions cannot coexist in one environment: both install a top-level
`cv2` module, and the last-installed wheel silently shadows the other.

### Options

- **Install `opencv-contrib-python` and drop headless.** Rejected: it drags in
  GUI runtime libraries (libGL, GTK/Qt) into the server image, breaks the
  "runs on someone else's machine" promise, and still shadows the headless
  build used by the preprocessing layer.
- **Keep paddle out of the default deps; require manual `uv pip install`.**
  Rejected: it breaks the clean-clone Docker story for the real OCR path and
  contradicts the "real adapters activate via `.env`" claim.
- **Ship paddle in default deps and patch the PaddleX availability gate.**
  Chosen.

### Decision

- Add `paddleocr`, `paddlepaddle`, and `paddlex` to the project dependencies
  and declare `[tool.uv] exclude-dependencies = ["opencv-contrib-python"]` so
  uv's resolver never installs a second OpenCV distribution.
- Patch paddlex's `deps` module at Docker build time so its OCR availability
  check treats `opencv-python-headless` as satisfying the
  `opencv-contrib-python` requirement (both provide the same `cv2` module).
  The patch is a small, pinned source transformation guarded by an assertion
  so it fails loudly if the paddlex layout ever changes.

### Why

- Keeps the default `docker compose up` path mock-only (no downloads, no
  credentials) while making the real OCR path a one-line configuration change
  on a clean clone.
- Avoids shipping GUI libraries and a shadowed `cv2` into the runtime image.
- The `opencv-python-headless` wheel provides the identical `cv2` API surface
  used by preprocessing and by PaddleOCR inference, so the substitution is
  functionally transparent.

### Trade-offs

- The build-time patch is version-sensitive: if a future paddlex release
  changes the gate, the assertion in the Dockerfile `RUN` step fails and the
  patch must be updated before the image builds.
- PaddleOCR model weights (~185 MB) are downloaded on the first real OCR
  request and cached under `~/.paddlex` (a named Docker volume in Compose), so
  first request after a clean build is slower than the mock path.
