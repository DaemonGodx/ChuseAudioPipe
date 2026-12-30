"""Speaker diarization and timestamp based transcript speaker assignment."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

PIPELINE_ID = "pyannote/speaker-diarization-3.1"


class DiarizationError(RuntimeError):
    """Raised when speaker diarization cannot be run."""


def get_hf_token() -> str:
    """Read an optional Hugging Face token without displaying it."""
    load_dotenv()
    token = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_TOKEN")
    if not token:
        raise DiarizationError(
            "Speaker diarization needs a Hugging Face token. Accept the model conditions for "
            "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0, then set HF_TOKEN "
            "in a .env file or environment variable. See README.md."
        )
    return token


def canonicalize_turns(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Replace toolkit-specific labels with stable anonymous IDs by first occurrence."""
    ordered_labels: list[str] = []
    for turn in sorted(turns, key=lambda item: (float(item["start"]), float(item["end"]))):
        label = str(turn["speaker_id"])
        if label not in ordered_labels:
            ordered_labels.append(label)
    labels = {label: f"SPEAKER_{index:02d}" for index, label in enumerate(ordered_labels, 1)}
    return [
        {
            "start": round(float(turn["start"]), 3),
            "end": round(float(turn["end"]), 3),
            "speaker_id": labels[str(turn["speaker_id"])],
        }
        for turn in sorted(turns, key=lambda item: (float(item["start"]), float(item["end"])))
    ]


def assign_speakers(
    transcript_segments: list[dict[str, Any]],
    diarization: list[dict[str, Any]],
    *,
    minimum_coverage: float = 0.5,
    minimum_margin: float = 0.15,
) -> list[dict[str, Any]]:
    """Assign a speaker only when one label clearly dominates timestamp overlap."""
    assigned: list[dict[str, Any]] = []
    for segment in transcript_segments:
        start, end = float(segment["start"]), float(segment["end"])
        duration = max(end - start, 0.0)
        overlap_by_speaker: dict[str, float] = {}
        for turn in diarization:
            overlap = max(0.0, min(end, float(turn["end"])) - max(start, float(turn["start"])))
            if overlap:
                speaker = str(turn["speaker_id"])
                overlap_by_speaker[speaker] = overlap_by_speaker.get(speaker, 0.0) + overlap

        ranking = sorted(overlap_by_speaker.items(), key=lambda pair: pair[1], reverse=True)
        speaker_id: str | None = None
        if ranking and duration > 0:
            best_coverage = ranking[0][1] / duration
            next_coverage = ranking[1][1] / duration if len(ranking) > 1 else 0.0
            if best_coverage >= minimum_coverage and best_coverage - next_coverage >= minimum_margin:
                speaker_id = ranking[0][0]
        assigned.append({**segment, "speaker_id": speaker_id})
    return assigned


def split_segments_by_speaker(
    transcript_segments: list[dict[str, Any]],
    diarization: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Split ASR spans at word boundaries and attach confident speaker labels."""
    output: list[dict[str, Any]] = []
    for segment in transcript_segments:
        words = segment.get("words") or []
        if not words:
            output.extend(assign_speakers([segment], diarization))
            continue

        word_segments = [
            {"start": word["start"], "end": word["end"], "text": word["text"]}
            for word in words
        ]
        assigned_words = assign_speakers(word_segments, diarization)
        current_words: list[dict[str, Any]] = []
        current_speaker: str | None = None
        for word in assigned_words:
            speaker = word["speaker_id"]
            if current_words and speaker != current_speaker:
                output.append(
                    {
                        "start": current_words[0]["start"],
                        "end": current_words[-1]["end"],
                        "text": "".join(item["text"] for item in current_words).strip(),
                        "speaker_id": current_speaker,
                    }
                )
                current_words = []
            if not current_words:
                current_speaker = speaker
            current_words.append(word)
        if current_words:
            output.append(
                {
                    "start": current_words[0]["start"],
                    "end": current_words[-1]["end"],
                    "text": "".join(item["text"] for item in current_words).strip(),
                    "speaker_id": current_speaker,
                }
            )
    return output


def diarize_audio(audio_path: Path, token: str | None = None) -> list[dict[str, Any]]:
    """Run pyannote's pretrained pipeline on the normalized 16 kHz WAV."""
    token = token or get_hf_token()
    try:
        from pyannote.audio import Pipeline
    except ImportError as exc:
        raise DiarizationError(
            "pyannote.audio is not installed. Install diarization dependencies with "
            'python -m pip install -e ".[diarization]".'
        ) from exc

    try:
        import torch
        from pyannote.audio.core.task import Problem, Resolution, Specifications

        # These checkpoint metadata types are the inspected task dataclass and
        # its two enum fields, plus PyTorch's version metadata. Keep weights_only
        # loading enabled and allowlist no other globals.
        torch.serialization.add_safe_globals(
            [torch.torch_version.TorchVersion, Specifications, Problem, Resolution]
        )
        pipeline = Pipeline.from_pretrained(PIPELINE_ID, use_auth_token=token)
        if pipeline is None:
            raise DiarizationError(
                f"Could not load {PIPELINE_ID}. Confirm you accepted its access conditions and "
                "the pyannote/segmentation-3.0 conditions, and that HF_TOKEN has read access."
            )
        annotation = pipeline(str(audio_path))
        turns = [
            {"start": float(segment.start), "end": float(segment.end), "speaker_id": str(label)}
            for segment, _, label in annotation.itertracks(yield_label=True)
            if float(segment.end) > float(segment.start)
        ]
    except DiarizationError:
        raise
    except Exception as exc:
        message = str(exc).lower()
        if any(term in message for term in ("401", "403", "gated", "access", "unauthorized", "forbidden")):
            raise DiarizationError(
                f"Hugging Face denied access to {PIPELINE_ID}. Accept the access conditions for "
                "pyannote/speaker-diarization-3.1 and pyannote/segmentation-3.0, and verify HF_TOKEN."
            ) from exc
        detail = str(exc).replace(token, "[redacted]")
        raise DiarizationError(f"Speaker diarization failed: {detail}") from exc
    if not turns:
        raise DiarizationError("The diarization model did not detect any speaker turns.")
    return canonicalize_turns(turns)
