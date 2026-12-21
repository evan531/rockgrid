"""Typer CLI entrypoint for rockgrid."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Optional

import soundfile as sf
import typer

from rockgrid.beats import detect_beats
from rockgrid.models import BeatMap
from rockgrid.preview import render_preview_click
from rockgrid.stems import load_audio, separate_stems
from rockgrid.timemap import build_beatmap
from rockgrid.warp import render_stems

app = typer.Typer(
    name="rockgrid",
    help=(
        "Quantize variable-tempo classic rock recordings into steady-BPM, "
        "phase-aligned stems for DAW remixing."
    ),
    no_args_is_help=True,
)


def check_system_binaries() -> None:
    """Verify that ffmpeg and rubberband binaries are available on PATH."""
    missing: list[str] = []
    if shutil.which("ffmpeg") is None:
        missing.append("ffmpeg")
    if shutil.which("rubberband") is None:
        missing.append("rubberband")

    if not missing:
        return

    typer.secho(
        f"Error: Required system binary/binaries not found on PATH: {', '.join(missing)}",
        fg=typer.colors.RED,
        err=True,
    )
    typer.echo("", err=True)

    if "ffmpeg" in missing:
        typer.echo("Install FFmpeg on Windows:", err=True)
        typer.echo("  winget install Gyan.FFmpeg", err=True)
        typer.echo("  (Restart PowerShell after installing so ffmpeg.exe is on PATH.)", err=True)
        typer.echo("", err=True)

    if "rubberband" in missing:
        typer.echo("Install Rubber Band CLI on Windows:", err=True)
        typer.echo("  1. Download the Windows CLI zip from https://breakfastquay.com/rubberband/", err=True)
        typer.echo("  2. Extract it to a folder (e.g. C:\\Tools\\rubberband).", err=True)
        typer.echo("  3. Add that folder to your Windows PATH and restart PowerShell.", err=True)
        typer.echo("", err=True)

    raise typer.Exit(code=1)


def _run_analyze(
    audio_path: Path,
    bpm: Optional[float],
    out: Path,
    device: str,
    track_drums: bool,
) -> Path:
    """Core implementation of Stage 1 (analyze)."""
    check_system_binaries()

    audio_path = audio_path.expanduser().resolve()
    if not audio_path.exists():
        typer.secho(f"Error: Audio file not found: {audio_path}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1)

    workspace_dir = out.expanduser().resolve() / audio_path.stem
    stems_dir = workspace_dir / "stems"
    workspace_dir.mkdir(parents=True, exist_ok=True)

    typer.secho(f"[1/4] Separating 4 stems with Demucs (htdemucs) -> {stems_dir}", fg=typer.colors.CYAN)
    stem_paths = separate_stems(audio_path=audio_path, stems_dir=stems_dir, device=device)

    # Read sample_rate and num_samples from the separated drums stem so beatmap matches
    # the exact Demucs stem sample rate/length (and fallback to mix if needed).
    drums_info = sf.info(str(stem_paths["drums"]))
    sample_rate = int(drums_info.samplerate)
    num_samples = int(drums_info.frames)

    beat_source = stem_paths["drums"] if track_drums else audio_path
    source_label = "isolated drums stem" if track_drums else "original mix"
    typer.secho(
        f"[2/4] Detecting beats & downbeats with beat_this ({source_label})...",
        fg=typer.colors.CYAN,
    )
    beats, downbeats = detect_beats(audio_path=beat_source, device=device)

    typer.secho("[3/4] Building bar-anchored beatmap & flagging outlier bars...", fg=typer.colors.CYAN)
    beatmap = build_beatmap(
        source_file=str(audio_path),
        sample_rate=sample_rate,
        num_samples=num_samples,
        beats=beats,
        downbeats=downbeats,
        target_bpm=bpm,
    )

    beatmap_path = workspace_dir / "beatmap.json"
    beatmap.save(beatmap_path)

    flagged_count = sum(1 for bar in beatmap.bars if bar.flagged)
    typer.echo(
        f"      Detected {len(beatmap.bars)} bars | "
        f"Median BPM: {beatmap.detected_median_bpm:.2f} | "
        f"Target BPM: {beatmap.target_bpm:.2f} | "
        f"Flagged (unwarped): {flagged_count}"
    )
    typer.echo(f"      Saved beatmap -> {beatmap_path}")

    # For preview_click.wav, if the original mix sample rate differs from Demucs (44.1kHz),
    # sum the 4 Demucs stems so sample rate and length match beatmap.json exactly.
    typer.secho("[4/4] Rendering preview_click.wav for tempo-lock audit...", fg=typer.colors.CYAN)
    preview_path = workspace_dir / "preview_click.wav"
    mix_audio, mix_sr = load_audio(audio_path)
    if mix_sr == sample_rate:
        render_preview_click(
            audio_path=audio_path,
            beatmap=beatmap,
            output_path=preview_path,
            target_bpm=beatmap.target_bpm,
            loaded_audio=(mix_audio, mix_sr),
        )
    else:
        # Sum stems into a temporary mix WAV at Demucs's sample rate
        import tempfile

        import numpy as np

        summed = np.zeros((num_samples, 2), dtype=np.float32)
        for p in stem_paths.values():
            stem_data, _ = sf.read(str(p), dtype="float32", always_2d=True)
            if stem_data.shape[1] == 1:
                stem_data = np.repeat(stem_data, 2, axis=1)
            summed += stem_data[:num_samples, :2]

        with tempfile.TemporaryDirectory(prefix="rockgrid_mix_") as tmp_dir:
            tmp_mix = Path(tmp_dir) / "mix.wav"
            sf.write(str(tmp_mix), summed, sample_rate, subtype="FLOAT")
            render_preview_click(
                audio_path=tmp_mix,
                beatmap=beatmap,
                output_path=preview_path,
                target_bpm=beatmap.target_bpm,
            )

    typer.secho(f"Analysis complete! Audit {preview_path}", fg=typer.colors.GREEN)
    typer.echo(f"Edit {beatmap_path} if needed, then run:")
    typer.echo(f'  rockgrid render "{workspace_dir}"')
    return workspace_dir


def _run_render(workspace_dir: Path, bpm: Optional[float]) -> None:
    """Core implementation of Stage 2 (render)."""
    check_system_binaries()

    workspace_dir = workspace_dir.expanduser().resolve()
    beatmap_path = workspace_dir / "beatmap.json"
    if not beatmap_path.exists():
        typer.secho(
            f"Error: beatmap.json not found in {workspace_dir}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    beatmap = BeatMap.load(beatmap_path)
    effective_bpm = float(bpm) if bpm is not None else float(beatmap.target_bpm)

    typer.secho(
        f"Rendering 4 stems from {workspace_dir} -> {effective_bpm:.2f} BPM (Rubber Band R3)...",
        fg=typer.colors.CYAN,
    )
    outputs = render_stems(workspace_dir=workspace_dir, beatmap=beatmap, target_bpm=effective_bpm)

    typer.secho("Render complete! DAW-ready stems:", fg=typer.colors.GREEN)
    for stem, path in outputs.items():
        info = sf.info(str(path))
        typer.echo(f"  - {stem:6s}: {path} ({info.frames} samples @ {info.samplerate} Hz)")


@app.command()
def analyze(
    audio_path: Path = typer.Argument(..., help="Path to the input audio file."),
    bpm: Optional[float] = typer.Option(
        None, "--bpm", help="Target BPM (defaults to detected median BPM)."
    ),
    out: Path = typer.Option(
        Path("workspaces"), "--out", help="Parent output directory for project workspaces."
    ),
    device: str = typer.Option(
        "auto", "--device", help="Inference device: auto, cuda, or cpu."
    ),
    track_drums: bool = typer.Option(
        False,
        "--track-drums",
        help="Run beat_this on the isolated drums.wav stem instead of the original mix.",
    ),
) -> None:
    """Stage 1: Separate stems, detect downbeats, write beatmap.json, and render preview_click.wav."""
    _run_analyze(
        audio_path=audio_path,
        bpm=bpm,
        out=out,
        device=device,
        track_drums=track_drums,
    )


@app.command()
def render(
    workspace_dir: Path = typer.Argument(..., help="Path to an analyzed workspace directory."),
    bpm: Optional[float] = typer.Option(
        None,
        "--bpm",
        help="Override the target BPM saved in beatmap.json without re-analyzing.",
    ),
) -> None:
    """Stage 2: Warp all 4 stems using beatmap.json and Rubber Band R3."""
    _run_render(workspace_dir=workspace_dir, bpm=bpm)


@app.command()
def run(
    audio_path: Path = typer.Argument(..., help="Path to the input audio file."),
    bpm: Optional[float] = typer.Option(
        None, "--bpm", help="Target BPM (defaults to detected median BPM)."
    ),
    out: Path = typer.Option(
        Path("workspaces"), "--out", help="Parent output directory for project workspaces."
    ),
    device: str = typer.Option(
        "auto", "--device", help="Inference device: auto, cuda, or cpu."
    ),
    track_drums: bool = typer.Option(
        False,
        "--track-drums",
        help="Run beat_this on the isolated drums.wav stem instead of the original mix.",
    ),
) -> None:
    """One-shot convenience command: run analyze followed immediately by render."""
    workspace_dir = _run_analyze(
        audio_path=audio_path,
        bpm=bpm,
        out=out,
        device=device,
        track_drums=track_drums,
    )
    _run_render(workspace_dir=workspace_dir, bpm=bpm)


@app.command()
def ui(
    host: str = typer.Option("127.0.0.1", "--host", help="Host interface to bind."),
    port: int = typer.Option(7860, "--port", help="Port to serve the web UI on."),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Do not automatically open the web browser."
    ),
) -> None:
    """Launch the local rockgrid web UI in your browser."""
    import threading
    import webbrowser

    import uvicorn

    url = f"http://{host}:{port}"
    typer.secho(f"Starting rockgrid web UI at {url}", fg=typer.colors.GREEN)
    if not no_browser and host in {"127.0.0.1", "localhost"}:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    uvicorn.run("rockgrid.web.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    app()
