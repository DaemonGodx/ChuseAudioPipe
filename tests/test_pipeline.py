import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from chuse_audio import cli, diarizer
from chuse_audio.cli import timestamp_text
from chuse_audio.diarizer import (
    DiarizationError,
    assign_speakers,
    canonicalize_turns,
    get_hf_token,
    split_segments_by_speaker,
)
from chuse_audio.extractor import validate_input
from chuse_audio.preprocessor import preprocess_audio


def test_validate_input(tmp_path: Path) -> None:
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"placeholder")
    assert validate_input(audio) == audio.resolve()
    with pytest.raises(FileNotFoundError):
        validate_input(tmp_path / "missing.wav")
    unsupported = tmp_path / "sample.txt"
    unsupported.write_text("not audio", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported"):
        validate_input(unsupported)


def test_timestamp_formatting() -> None:
    assert timestamp_text(65.125) == "00:01:05.125"
    assert timestamp_text(3661.9) == "01:01:01.900"


def test_audio_preprocessing(tmp_path: Path) -> None:
    source = tmp_path / "stereo.wav"
    output = tmp_path / "mono.wav"
    sf.write(source, np.zeros((8000, 2), dtype=np.float32), 8000)
    _, duration, sample_rate = preprocess_audio(source, output)
    assert sample_rate == 16000
    assert duration == pytest.approx(1.0, abs=0.02)
    info = sf.info(output)
    assert info.channels == 1
    assert info.samplerate == 16000


def test_json_structure_with_mocked_transcription(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise CLI JSON output while avoiding a model download."""
    source = tmp_path / "sample.wav"
    sf.write(source, np.zeros(16000, dtype=np.float32), 16000)
    segments = [{"start": 0.0, "end": 1.25, "text": "hello"}]
    monkeypatch.setattr(cli, "transcribe_audio", lambda *args, **kwargs: segments)
    result = CliRunner().invoke(cli.app, ["process", str(source), "--output", str(tmp_path / "out")])
    assert result.exit_code == 0, result.output
    path = tmp_path / "out" / "sample_transcription.json"
    loaded = json.loads(path.read_text(encoding="utf-8"))
    assert loaded["segments"] == segments
    assert set(loaded["segments"][0]) == {"start", "end", "text"}
    assert (tmp_path / "out" / "sample_processed_audio.wav").exists()


def test_diarization_labels_and_ambiguous_overlap() -> None:
    turns = canonicalize_turns(
        [
            {"start": 1.0, "end": 2.0, "speaker_id": "raw-b"},
            {"start": 0.0, "end": 1.3, "speaker_id": "raw-a"},
            {"start": 1.8, "end": 2.5, "speaker_id": "raw-b"},
        ]
    )
    assert turns[0]["speaker_id"] == "SPEAKER_01"
    assert turns[1]["speaker_id"] == "SPEAKER_02"
    assert turns[2]["speaker_id"] == "SPEAKER_02"
    assigned = assign_speakers(
        [
            {"start": 0.1, "end": 1.0, "text": "first"},
            {"start": 1.0, "end": 1.3, "text": "ambiguous"},
        ],
        turns,
    )
    assert assigned[0]["speaker_id"] == "SPEAKER_01"
    assert assigned[1]["speaker_id"] is None


def test_missing_hugging_face_token_is_actionable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HUGGINGFACE_TOKEN", raising=False)
    monkeypatch.setattr(diarizer, "load_dotenv", lambda: False)
    with pytest.raises(DiarizationError, match="pyannote/speaker-diarization-3.1"):
        get_hf_token()


def test_word_timestamps_split_a_mixed_transcript_segment() -> None:
    transcript = [
        {
            "start": 0.0,
            "end": 2.0,
            "text": " hello there",
            "words": [
                {"start": 0.1, "end": 0.5, "text": " hello"},
                {"start": 0.6, "end": 0.9, "text": " there"},
                {"start": 1.1, "end": 1.4, "text": " friend"},
            ],
        }
    ]
    turns = [
        {"start": 0.0, "end": 1.0, "speaker_id": "SPEAKER_01"},
        {"start": 1.0, "end": 2.0, "speaker_id": "SPEAKER_02"},
    ]
    matched = split_segments_by_speaker(transcript, turns)
    assert [(item["text"], item["speaker_id"]) for item in matched] == [
        ("hello there", "SPEAKER_01"),
        ("friend", "SPEAKER_02"),
    ]


def test_diarized_cli_json_schema(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"input mocked by test")
    processed = tmp_path / "processed.wav"
    processed.write_bytes(b"processed mocked by test")
    turns = [{"start": 0.0, "end": 1.2, "speaker_id": "SPEAKER_01"}]
    monkeypatch.setattr(cli, "extract_audio", lambda src, dst: dst)
    monkeypatch.setattr(cli, "preprocess_audio", lambda src, dst: (dst, 1.2, 16000))
    monkeypatch.setattr(cli, "transcribe_audio", lambda *args, **kwargs: [{"start": 0.1, "end": 1.0, "text": "hello"}])
    monkeypatch.setattr(cli, "diarize_audio", lambda *args, **kwargs: turns)
    monkeypatch.setattr(cli, "get_hf_token", lambda: "test-token")
    result = CliRunner().invoke(cli.app, ["process", str(source), "--output", str(tmp_path / "out"), "--diarize"])
    assert result.exit_code == 0, result.output
    payload = json.loads((tmp_path / "out" / "meeting_transcription.json").read_text(encoding="utf-8"))
    assert payload["audio_file"] == "meeting.wav"
    assert payload["speakers"] == [{"speaker_id": "SPEAKER_01"}]
    assert payload["segments"][0]["speaker_id"] == "SPEAKER_01"
    assert payload["diarization"] == turns
