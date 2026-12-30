# CHUSE Audio Pipeline

A small command line prototype that extracts audio from a video or audio file, converts it to mono 16 kHz WAV, and transcribes it with faster-whisper on the CPU.

## Requirements and installation

Python 3.11 or newer is required. Python 3.11 is preferred; this machine currently has Python 3.13.5. On Windows, install Python from [python.org](https://www.python.org/downloads/) or use `winget install Python.Python.3.11` if you want the preferred version. FFmpeg must be installed and available on `PATH`. On Windows, install it with:

```powershell
winget install Gyan.FFmpeg
```

From the project directory, create and activate a virtual environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If Python 3.11 is unavailable, use the installed interpreter instead:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Then install the project and dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

To add optional speaker diarization dependencies while preserving the project's `av>=11,<19` range, install:

```powershell
python -m pip install -e ".[dev,diarization]"
```

The diarization extra pins `pyannote.audio` 3.3.2 and a matched PyTorch/Torchaudio 2.8.0 pair. PyTorch is a large dependency, so it is separate from the default install.

The first transcription downloads the selected faster-whisper model if it is not cached. The default model is `base` and runs on CPU with int8 compute.

## Commands

```powershell
chuse-audio --help
chuse-audio info
chuse-audio process samples\demo.mp4 --output outputs --model base
```

Pass `--language en` to specify English. Omit `--language` for automatic language detection. Audio inputs such as WAV, MP3, M4A, FLAC, AAC, OGG, OPUS, and WMA are also accepted. Video inputs include MP4, MKV, MOV, AVI, and WebM.

The CLI prints each pipeline stage and the recognized transcript. Output files are written into the selected output directory with unique names so existing results are not silently replaced:

- `<input>_transcription.json` with segment start/end seconds and text
- `<input>_transcription.txt` with readable timestamps and text
- `<input>_processed_audio.wav` in mono 16 kHz PCM format

Put an audio or video file in `samples` before running the demo. `samples\demo.mp4` is available in this workspace.

## Current scope and next steps

Implemented: input validation, FFmpeg extraction, mono 16 kHz preprocessing, faster-whisper transcription, timestamped JSON/TXT outputs, environment info, and optional anonymous speaker diarization. Face recognition, GUI, and visual speaker identification are outside this prototype.

## Speaker diarization

The optional `--diarize` flag runs the pretrained `pyannote/speaker-diarization-3.1` pipeline on the same preprocessed mono 16 kHz WAV used for transcription. It requests word-level timestamps from faster-whisper, then groups adjacent words by speaker turn. This avoids leaving a long transcript span unassigned just because it crosses a speaker change. Words that overlap speakers ambiguously get `"speaker_id": null`. It does not identify real-world people or use video frames.

The pretrained model is gated on Hugging Face. Sign in and accept conditions for both [pyannote/speaker-diarization-3.1](https://huggingface.co/pyannote/speaker-diarization-3.1) and [pyannote/segmentation-3.0](https://huggingface.co/pyannote/segmentation-3.0), then create a read token at [Hugging Face token settings](https://huggingface.co/settings/tokens). Put the token in a project-root `.env` file (ignored by git):

```text
HF_TOKEN=hf_your_token_here
```

Or set `HF_TOKEN` in PowerShell for the current terminal session:

```powershell
$env:HF_TOKEN = "hf_your_token_here"
```

Run diarization with:

```powershell
chuse-audio process samples\demo.mp4 --output outputs --model base --diarize
```

The combined JSON uses this shape (values below illustrate the schema only):

```json
{
  "audio_file": "demo.mp4",
  "duration": 23.21,
  "speakers": [{"speaker_id": "SPEAKER_01"}],
  "segments": [{"start": 0.5, "end": 3.2, "text": "recognized words", "speaker_id": "SPEAKER_01"}],
  "diarization": [{"start": 0.4, "end": 3.3, "speaker_id": "SPEAKER_01"}]
}
```

## Development checks

```powershell
python -m pytest
ruff check .
```
