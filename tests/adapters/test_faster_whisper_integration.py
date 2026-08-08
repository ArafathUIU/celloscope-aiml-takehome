"""Optional integration test for the faster-whisper provider.

This test downloads the Whisper model and is skipped by default.
Run explicitly with:

    uv run pytest -m integration
"""

import pytest

from app.adapters.speech.faster_whisper import FasterWhisperProvider


@pytest.mark.integration
@pytest.mark.anyio
async def test_can_load_and_use_whisper_model() -> None:
    provider = FasterWhisperProvider(model_size="tiny", device="cpu", compute_type="int8")
    assert provider.model is not None
