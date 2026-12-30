"""FFmpeg based audio extraction and conversion."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

SUPPORTED_EXTENSIONS = {
    ".mp4", ".mkv", ".mov", ".avi", ".wav", ".mp3", ".m4a", ".flac",
    ".aac", ".ogg", ".opus", ".wma", ".webm",
}


class AudioExtractionError(RuntimeError):
    """Raised when FFmpeg cannot extract audio from an input."""


def validate_input(path: Path) -> Path:
    """Return a resolved input path or raise a clear validation error."""
    path = Path(path).expanduser()
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input is not a file: {path}")
    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported input type '{path.suffix}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}")
    return path.resolve()


def extract_audio(source: Path, destination: Path, ffmpeg: str | None = None) -> Path:
    """Extract the first audio stream into a PCM WAV file."""
    source = validate_input(source)
    executable = ffmpeg or shutil.which("ffmpeg")
    if not executable:
        raise AudioExtractionError("FFmpeg was not found. Install it and ensure ffmpeg is on PATH.")
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [executable, "-nostdin", "-hide_banner", "-loglevel", "error", "-y", "-i", str(source), "-map", "0:a:0", "-vn", "-acodec", "pcm_s16le", str(destination)]
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode:
        detail = result.stderr.strip() or "unknown FFmpeg error"
        raise AudioExtractionError(f"Could not extract audio from '{source.name}': {detail}")
    if not destination.exists() or destination.stat().st_size == 0:
        raise AudioExtractionError("FFmpeg produced an empty audio file.")
    return destination
