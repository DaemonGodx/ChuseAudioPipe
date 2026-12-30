"""Command line interface for CHUSE Audio."""

from __future__ import annotations

import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from . import __version__
from .diarizer import diarize_audio, get_hf_token, split_segments_by_speaker
from .extractor import AudioExtractionError, extract_audio, validate_input
from .preprocessor import preprocess_audio
from .transcriber import transcribe_audio

app = typer.Typer(help="CHUSE Audio Pipeline: extract, normalize, and transcribe audio.", no_args_is_help=True)
console = Console()


def timestamp_text(seconds: float) -> str:
    """Format seconds as HH:MM:SS.mmm."""
    milliseconds = round(max(0.0, seconds) * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, millis = divmod(remainder, 1000)
    return f"{hours:02d}:{minutes:02d}:{whole_seconds:02d}.{millis:03d}"


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    index = 2
    while True:
        candidate = path.with_name(f"{path.stem}_{index}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


@app.command()
def info() -> None:
    """Show environment and runtime configuration."""
    import shutil
    try:
        import faster_whisper  # noqa: F401
        whisper_status = "available"
    except ImportError:
        whisper_status = "not installed"
    try:
        diarization_status = f"pyannote.audio {version('pyannote.audio')}"
    except PackageNotFoundError:
        diarization_status = "not installed (optional)"
    try:
        torch_status = f"PyTorch {version('torch')}"
    except PackageNotFoundError:
        torch_status = "not installed"
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Project", f"CHUSE Audio {__version__}")
    table.add_row("Python", platform.python_version())
    table.add_row("Operating system", f"{platform.system()} {platform.release()}")
    table.add_row("FFmpeg", shutil.which("ffmpeg") or "not found")
    table.add_row("faster-whisper", whisper_status)
    table.add_row("Diarization", diarization_status)
    table.add_row("PyTorch", torch_status)
    table.add_row("Execution", "CPU / int8 (default)")
    console.print(Panel(table, title="Environment", expand=False))


@app.command()
def process(
    input_file: Path = typer.Argument(..., exists=False, readable=False, help="Audio or video file to process."),
    output: Path = typer.Option(Path("outputs"), "--output", help="Directory for generated files."),
    model: str = typer.Option("base", "--model", help="faster-whisper model size."),
    language: str | None = typer.Option(None, "--language", help="Language code (omit for automatic detection)."),
    diarize: bool = typer.Option(False, "--diarize", help="Identify anonymous speakers with pyannote.audio."),
) -> None:
    """Extract, preprocess, transcribe, and save transcript files."""
    try:
        source = validate_input(input_file)
        hf_token = get_hf_token() if diarize else None
        output.mkdir(parents=True, exist_ok=True)
        stem = source.stem
        extracted = _unique_path(output / f"{stem}_extracted.wav")
        processed = _unique_path(output / f"{stem}_processed_audio.wav")
        json_path = _unique_path(output / f"{stem}_transcription.json")
        txt_path = _unique_path(output / f"{stem}_transcription.txt")
        console.print("[bold cyan][1/3] Extracting audio...[/]")
        extract_audio(source, extracted)
        console.print("[bold cyan][2/3] Preprocessing audio...[/]")
        _, duration, sample_rate = preprocess_audio(extracted, processed)
        extracted.unlink(missing_ok=True)
        console.print(f"Audio ready: {duration:.2f}s, {sample_rate} Hz, mono")
        console.print("[bold cyan][3/3] Transcribing speech...[/]")
        segments = transcribe_audio(
            processed, model_size=model, language=language, word_timestamps=diarize
        )
        if diarize:
            console.print("[bold cyan][4/4] Identifying speakers...[/]")
            turns = diarize_audio(processed, token=hf_token)
            segments = split_segments_by_speaker(segments, turns)
            speakers = sorted({turn["speaker_id"] for turn in turns})
            payload = {
                "audio_file": source.name,
                "duration": round(duration, 3),
                "speakers": [{"speaker_id": speaker_id} for speaker_id in speakers],
                "segments": segments,
                "diarization": turns,
            }
        else:
            payload = {"source": str(source), "model": model, "language": language, "sample_rate": sample_rate, "duration": duration, "segments": segments}
        json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        lines = [f"[{timestamp_text(s['start'])} --> {timestamp_text(s['end'])}] {s['text']}" for s in segments]
        txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        console.print(Panel("\n".join(lines), title="Transcript", expand=False))
        console.print(f"Saved: {json_path}\n       {txt_path}\n       {processed}")
    except (FileNotFoundError, ValueError, AudioExtractionError, RuntimeError, OSError) as exc:
        console.print(f"[bold red]Error:[/] {exc}")
        raise typer.Exit(code=1) from exc


def main() -> None:
    app()


if __name__ == "__main__":
    main()
