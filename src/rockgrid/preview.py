"""Preview click-track synthesis and rendering for tempo-lock auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from rockgrid.models import BeatMap
from rockgrid.stems import load_audio
from rockgrid.timemap import build_timemap, compute_bar_target_starts
from rockgrid.warp import ensure_stereo, normalize_length, warp_audio


def _make_click_burst(
    sample_rate: int,
    frequency_hz: float,
    duration_sec: float = 0.035,
    amplitude: float = 0.8,
) -> np.ndarray:
    """Synthesize a crisp percussive sine click with fast exponential decay."""
    num_samples = max(1, int(round(duration_sec * sample_rate)))
    t = np.arange(num_samples, dtype=np.float32) / float(sample_rate)
    envelope = np.exp(-t * 95.0, dtype=np.float32)
    wave = np.sin(2.0 * np.pi * frequency_hz * t, dtype=np.float32) * envelope * amplitude
    return wave


def synthesize_click_track(
    beatmap: BeatMap,
    total_samples: int,
    target_bpm: float | None = None,
) -> np.ndarray:
    """Synthesize a stereo metronome click track aligned to the warped target grid.

    Uses a higher-pitched accent click (1200 Hz) for bar downbeats and a softer
    lower-pitched click (800 Hz) for subsequent beats. Skips clicks during unwarped
    rubato sections (warp=False) so grid lock-in is immediately audible.
    """
    sr = int(beatmap.sample_rate)
    bpm = float(target_bpm) if target_bpm is not None else float(beatmap.target_bpm)
    beat_sec = 60.0 / bpm

    click_mono = np.zeros(total_samples, dtype=np.float32)
    downbeat_burst = _make_click_burst(sr, frequency_hz=1200.0, duration_sec=0.040, amplitude=0.9)
    beat_burst = _make_click_burst(sr, frequency_hz=800.0, duration_sec=0.030, amplitude=0.55)

    bar_starts = compute_bar_target_starts(beatmap, target_bpm=bpm)
    for bar, start_sec in bar_starts:
        if not bar.warp or bar.beats <= 0:
            continue
        for beat_idx in range(bar.beats):
            click_time = start_sec + beat_idx * beat_sec
            start_sample = int(round(click_time * sr))
            if start_sample < 0 or start_sample >= total_samples:
                continue
            burst = downbeat_burst if beat_idx == 0 else beat_burst
            end_sample = min(total_samples, start_sample + burst.size)
            click_mono[start_sample:end_sample] += burst[: end_sample - start_sample]

    return np.stack([click_mono, click_mono], axis=-1)


def render_preview_click(
    audio_path: Path,
    beatmap: BeatMap,
    output_path: Path,
    target_bpm: float | None = None,
    loaded_audio: tuple[np.ndarray, int] | None = None,
) -> Path:
    """Warp the full mix and overlay a synchronized metronome click to preview_click.wav."""
    effective_bpm = float(target_bpm) if target_bpm is not None else float(beatmap.target_bpm)
    time_map = build_timemap(beatmap, target_bpm=effective_bpm)

    mix, sr = loaded_audio if loaded_audio is not None else load_audio(audio_path)
    if sr != beatmap.sample_rate:
        raise ValueError(
            f"Mix sample rate ({sr} Hz) does not match beatmap sample rate ({beatmap.sample_rate} Hz)."
        )

    mix = normalize_length(ensure_stereo(mix), beatmap.num_samples)
    warped_mix = warp_audio(mix, sr, time_map)
    click_track = synthesize_click_track(
        beatmap=beatmap,
        total_samples=warped_mix.shape[0],
        target_bpm=effective_bpm,
    )

    combined = (0.80 * warped_mix) + (0.40 * click_track)
    peak = float(np.max(np.abs(combined))) if combined.size > 0 else 0.0
    if peak > 0.99:
        combined = combined * (0.99 / peak)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_path), combined.astype(np.float32), sr, subtype="PCM_16")
    return output_path
