"""Generate small transcription test audio fixtures.

Run with:

    uv run python testdata/generate_fixtures.py

This script produces:
- silence.wav: silent audio
- ambient_noise.wav: low-level random noise
- speech_en.wav: English TTS saying a short sentence
- speech_with_silence.wav: English TTS padded with silence

speech_bn.wav must be provided separately because reliable Bengali TTS is
not available in a lightweight, offline package.
"""

import os
import random
import wave
from pathlib import Path

import pyttsx3

TESTDATA_DIR = Path(__file__).parent
AUDIO_DIR = TESTDATA_DIR / "audio"
SAMPLE_RATE = 16000


def _write_wav(path: Path, frames: bytes, sample_rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(frames)


def _seconds_to_frames(seconds: float, sample_rate: int = SAMPLE_RATE) -> int:
    return int(seconds * sample_rate)


def generate_silence(duration_seconds: float = 2.0) -> bytes:
    """Generate silent PCM frames."""
    frames = _seconds_to_frames(duration_seconds)
    return b"\x00\x00" * frames


def generate_noise(duration_seconds: float = 2.0, seed: int = 42) -> bytes:
    """Generate low-amplitude random noise PCM frames."""
    rng = random.Random(seed)
    frames = _seconds_to_frames(duration_seconds)
    samples = []
    for _ in range(frames):
        # Low amplitude noise around zero.
        value = int(rng.gauss(0, 200))
        value = max(-32768, min(32767, value))
        samples.append(value.to_bytes(2, "little", signed=True))
    return b"".join(samples)


def generate_tts_wav(text: str, output_path: Path) -> None:
    """Generate a WAV file from text using offline TTS."""
    engine = pyttsx3.init()
    engine.setProperty("rate", 150)
    engine.save_to_file(text, str(output_path))
    engine.runAndWait()


def pad_with_silence(input_path: Path, output_path: Path, padding_seconds: float = 1.0) -> None:
    """Add leading and trailing silence to an existing WAV file."""
    with wave.open(str(input_path), "rb") as wav:
        params = wav.getparams()
        frames = wav.readframes(params.nframes)

    silence = b"\x00\x00" * _seconds_to_frames(padding_seconds, params.framerate)
    combined = silence + frames + silence

    with wave.open(str(output_path), "wb") as out:
        out.setnchannels(params.nchannels)
        out.setsampwidth(params.sampwidth)
        out.setframerate(params.framerate)
        out.writeframes(combined)


def main() -> None:
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)

    _write_wav(AUDIO_DIR / "silence.wav", generate_silence())
    _write_wav(AUDIO_DIR / "ambient_noise.wav", generate_noise())

    generate_tts_wav("Hello, this is a short test sentence for transcription.", AUDIO_DIR / "speech_en.wav")
    pad_with_silence(AUDIO_DIR / "speech_en.wav", AUDIO_DIR / "speech_with_silence.wav")

    print(f"Fixtures written to {AUDIO_DIR.resolve()}")
    for path in sorted(AUDIO_DIR.iterdir()):
        size_kb = os.path.getsize(path) / 1024
        print(f"  {path.name}: {size_kb:.1f} KB")


if __name__ == "__main__":
    main()
