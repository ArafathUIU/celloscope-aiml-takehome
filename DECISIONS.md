# Architecture Decisions

This document is the running decision log for the project. It is updated
throughout development, not written once at the end. Each entry records the
problem, the options considered, the decision, the reasoning, and the
trade-offs accepted.

---

## Decision 1 — Speech recognition provider

**Status:** DRAFT — to be revalidated during the ASR adapter milestone.

### Problem

Choose a "real" speech-to-text provider to sit behind the transcription
adapter interface. Requirements: Bengali (`bn`), English (`en`), and
auto-detection, per the assignment.

### Options

- **OpenAI Whisper API** — hosted, no model download.
- **faster-whisper** — self-hosted open source, offline.
- **Sarvam AI `saaras:v3`** — hosted API built for Indian languages.

### Decision

Sarvam AI `saaras:v3` (cloud API).

### Why

- Bengali is the core language in this brief. Published benchmarks show
  Whisper-family models effectively fail on it: ~104% WER (Whisper
  large-v2, FLEURS) and ~78% WER (Whisper API, Bengali leaderboard).
- Saaras v3 reports ~19–20% WER on Indic benchmarks (IndicVoices / BRIDGE),
  ahead of GPT-4o Transcribe, Gemini 3 Pro, Deepgram Nova-3 on Indic data.
- One model handles `bn` + `en` + auto-detection.
- Cloud API avoids GPU requirements and model downloads on the real path;
  the Docker default path runs on mocks regardless.

### Trade-offs

- Real path requires network access and an API key (kept out of the repo).
- REST endpoint caps audio at ~30 s; longer audio needs the Batch API.
- Code-mixed Bengali–English reliability is "partial" per BRIDGE.
- Disclosed, not hidden: see `docs/ENGINEERING_NOTES.md`.

---

## Decision 2 — OCR provider

**Status:** DRAFT — to be revalidated during the OCR adapter milestone.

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

- ~500 MB model download — kept off the default `docker compose` path;
  real adapters activate via `.env`.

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

**Status:** TO BE DECIDED at the normaliser milestone.

### Problem

Lab-report values appear as `12.5`, `<0.5`, `12,500`, `1.2 x 10^3`,
`0.8 - 1.2`; units as `mg/dL`, `gm/dl`, `g/dL`, `mmol/L`, `10^3/uL`; dates in
several formats. A canonical form must be designed and documented.

### Decision

(Pending.) Will be recorded here with the exact canonical forms once
designed. Anything unparseable is preserved verbatim, never guessed.
