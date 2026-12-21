"""Demucs 4-stem separation and Windows-safe audio loading."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from rockgrid.models import STEM_NAMES


def resolve_device(device: str = "auto") -> str:
    """Resolve 'auto', 'cuda', or 'cpu' to a concrete PyTorch device string."""
    normalized = device.strip().lower()
    if normalized not in {"auto", "cuda", "cpu"}:
        raise ValueError(f"Unsupported device '{device}'. Expected 'auto', 'cuda', or 'cpu'.")
    if normalized == "auto":
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    return normalized


def probe_audio_duration(audio_path: Path, timeout: float = 30.0) -> float:
    """Return audio duration in seconds using soundfile with ffprobe fallback."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        info = sf.info(str(audio_path))
        if info.samplerate > 0 and info.frames > 0:
            return float(info.frames) / float(info.samplerate)
    except sf.LibsndfileError:
        pass

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-protocol_whitelist",
        "file",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    result = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout,
    )
    duration = float(result.stdout.strip())
    if not np.isfinite(duration) or duration <= 0:
        raise ValueError("Unable to determine a valid audio duration.")
    return duration


def load_audio(audio_path: Path, timeout: float = 120.0) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 2D array (samples, channels) and sample rate.

    Uses soundfile directly for WAV/FLAC/OGG, and falls back to ffmpeg decoding
    via a temporary WAV file inside a TemporaryDirectory for MP3/M4A/etc.
    Restricts ffmpeg to local file protocols only (-protocol_whitelist file).
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_path}")

    try:
        data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
        return data, int(sr)
    except sf.LibsndfileError:
        pass

    with tempfile.TemporaryDirectory(prefix="rockgrid_decode_") as tmp_dir:
        tmp_wav = Path(tmp_dir) / "decoded.wav"
        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file",
            "-i",
            str(audio_path),
            "-acodec",
            "pcm_f32le",
            str(tmp_wav),
        ]
        subprocess.run(cmd, check=True, timeout=timeout)
        data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
        return data, int(sr)


def separate_stems(
    audio_path: Path,
    stems_dir: Path,
    device: str = "auto",
    timeout: float | None = None,
) -> dict[str, Path]:
    """Run Demucs (htdemucs, 4-stem) and save raw stems to `<stems_dir>/<stem>.wav`."""
    if not audio_path.exists():
        raise FileNotFoundError(f"Input audio file not found: {audio_path}")

    resolved_device = resolve_device(device)
    resolved_timeout = (
        timeout
        if timeout is not None
        else float(os.environ.get("ROCKGRID_DEMUCS_TIMEOUT", "600"))
    )
    stems_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="rockgrid_demucs_") as tmp_dir:
        tmp_out = Path(tmp_dir)
        cmd = [
            sys.executable,
            "-m",
            "demucs",
            "-n",
            "htdemucs",
            "-d",
            resolved_device,
            "-o",
            str(tmp_out),
            str(audio_path),
        ]
        subprocess.run(cmd, check=True, timeout=resolved_timeout)

        model_dir = tmp_out / "htdemucs"
        track_dir = model_dir / audio_path.stem
        if not track_dir.exists():
            # Fallback if Demucs sanitized the track folder name
            candidates = [p for p in model_dir.iterdir() if p.is_dir()] if model_dir.exists() else []
            if len(candidates) == 1:
                track_dir = candidates[0]
            else:
                raise RuntimeError(
                    f"Demucs did not produce expected stem folder under {model_dir}"
                )

        output_paths: dict[str, Path] = {}
        for stem in STEM_NAMES:
            src_wav = track_dir / f"{stem}.wav"
            if not src_wav.exists():
                raise RuntimeError(f"Expected Demucs stem missing: {src_wav}")
            dst_wav = stems_dir / f"{stem}.wav"
            shutil.copy2(src_wav, dst_wav)
            output_paths[stem] = dst_wav

    return output_paths
