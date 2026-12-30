"""Speech transcription through faster-whisper."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def transcribe_audio(
    audio_path: Path,
    model_size: str = "base",
    language: str | None = None,
    *,
    word_timestamps: bool = False,
) -> list[dict[str, Any]]:
    """Transcribe audio, optionally including word timestamps for speaker matching."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError("faster-whisper is unavailable. Install project dependencies with pip install -r requirements.txt") from exc
    try:
        model = WhisperModel(model_size, device="cpu", compute_type="int8")
        segments, _ = model.transcribe(
            str(audio_path),
            language=language,
            vad_filter=True,
            word_timestamps=word_timestamps,
        )
        result = []
        for segment in segments:
            text = segment.text.strip()
            if not text:
                continue
            item = {
                "start": round(float(segment.start), 3),
                "end": round(float(segment.end), 3),
                "text": text,
            }
            if word_timestamps:
                item["words"] = [
                    {
                        "start": round(float(word.start), 3),
                        "end": round(float(word.end), 3),
                        "text": word.word,
                    }
                    for word in (segment.words or [])
                    if word.start is not None and word.end is not None
                ]
            result.append(item)
    except Exception as exc:
        message = str(exc)
        if "download" in message.lower() or "network" in message.lower():
            raise RuntimeError(f"Could not download/load faster-whisper model '{model_size}': {message}") from exc
        raise RuntimeError(f"Transcription failed: {message}") from exc
    if not result:
        raise RuntimeError("No speech was detected in the audio.")
    return result
