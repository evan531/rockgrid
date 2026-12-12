"""Beat and downbeat tracking using beat_this (File2Beats)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from rockgrid.stems import resolve_device


def detect_beats(
    audio_path: Path,
    device: str = "auto",
) -> tuple[np.ndarray, np.ndarray]:
    """Run beat_this File2Beats (checkpoint_path='final0') on an audio file.

    Returns:
        Tuple of (beats, downbeats) as 1D float64 numpy arrays of timestamps in seconds.
    """
    if not audio_path.exists():
        raise FileNotFoundError(f"Audio file not found for beat tracking: {audio_path}")

    resolved_device = resolve_device(device)

    try:
        from beat_this.inference import File2Beats
    except ImportError as exc:
        raise ImportError(
            "beat_this is not installed. Install it via:\n"
            '  pip install beat-this\n'
            'or from GitHub:\n'
            '  pip install "beat-this @ git+https://github.com/CPJKU/beat_this.git"'
        ) from exc

    tracker = File2Beats(checkpoint_path="final0", device=resolved_device)
    beats, downbeats = tracker(str(audio_path))
    return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)
