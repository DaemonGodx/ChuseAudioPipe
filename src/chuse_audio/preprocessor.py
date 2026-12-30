"""Audio normalization helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import soundfile as sf

from .extractor import AudioExtractionError


def preprocess_audio(source: Path, destination: Path, ffmpeg: str | None = None) -> tuple[Path, float, int]:
    """Convert audio to mono 16 kHz PCM WAV and validate its metadata."""
    executable = ffmpeg or shutil.which("ffmpeg")
    if not executable:
        raise AudioExtractionError("FFmpeg was not found. Install it and ensure ffmpeg is on PATH.")
    source, destination = Path(source), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-map", "0:a:0", "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        raise AudioExtractionError(f"Audio preprocessing failed: {result.stderr.strip() or 'unknown FFmpeg error'}")
    try:
        info = sf.info(str(destination))
    except (RuntimeError, OSError) as exc:
        raise AudioExtractionError(f"Generated WAV is invalid: {exc}") from exc
    if info.frames == 0 or info.duration <= 0:
        raise AudioExtractionError("Audio is empty; nothing can be transcribed.")
    if info.channels != 1 or info.samplerate != 16000:
        raise AudioExtractionError(f"Generated WAV has unexpected format: {info.channels} channels at {info.samplerate} Hz.")
    return destination, float(info.duration), int(info.samplerate)
