"""Time-warping via pyrubberband (Rubber Band R3) and stem rendering."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyrubberband as pyrb
import soundfile as sf

from rockgrid.models import STEM_NAMES, BeatMap
from rockgrid.timemap import build_timemap


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Ensure audio array has shape (num_samples, 2) with float32 dtype."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=-1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    if arr.shape[1] > 2:
        return arr[:, :2]
    return arr


def normalize_length(audio: np.ndarray, target_length: int) -> np.ndarray:
    """Pad with silence or trim audio so its length matches target_length exactly."""
    current_length = audio.shape[0]
    if current_length == target_length:
        return audio
    if current_length > target_length:
        return audio[:target_length]
    pad_amount = target_length - current_length
    pad = np.zeros((pad_amount, audio.shape[1]), dtype=audio.dtype)
    return np.concatenate([audio, pad], axis=0)


def format_bpm_tag(bpm: float) -> str:
    """Format a BPM float cleanly for filenames (e.g. 120.0 -> '120', 124.5 -> '124.5')."""
    text = f"{bpm:.2f}".rstrip("0").rstrip(".")
    return text


def warp_audio(
    audio: np.ndarray,
    sample_rate: int,
    time_map: list[tuple[int, int]],
) -> np.ndarray:
    """Apply Rubber Band R3 finer engine time-map stretching to an audio array.

    Guarantees stereo float32 output normalized to exact target length `time_map[-1][1]`.
    """
    stereo = ensure_stereo(audio)
    expected_length = int(time_map[-1][1])

    warped = pyrb.timemap_stretch(
        stereo,
        sample_rate,
        time_map,
        rbargs={"-3": ""},
    )
    warped_stereo = ensure_stereo(warped)
    return normalize_length(warped_stereo, expected_length)


def render_stems(
    workspace_dir: Path,
    beatmap: BeatMap,
    target_bpm: float | None = None,
) -> dict[str, Path]:
    """Warp all 4 stems in `<workspace_dir>/stems/` using the exact same time map.

    Exports stereo 24-bit WAV files to `<workspace_dir>/rendered/<stem>_<bpm>bpm.wav`
    with identical sample lengths across all 4 stems.
    """
    effective_bpm = float(target_bpm) if target_bpm is not None else float(beatmap.target_bpm)
    time_map = build_timemap(beatmap, target_bpm=effective_bpm)
    expected_length = int(time_map[-1][1])
    bpm_tag = format_bpm_tag(effective_bpm)

    stems_dir = workspace_dir / "stems"
    rendered_dir = workspace_dir / "rendered"
    rendered_dir.mkdir(parents=True, exist_ok=True)

    outputs: dict[str, Path] = {}
    for stem in STEM_NAMES:
        stem_path = stems_dir / f"{stem}.wav"
        if not stem_path.exists():
            raise FileNotFoundError(
                f"Missing stem file '{stem_path}'. Run 'rockgrid analyze' first."
            )

        audio, sr = sf.read(str(stem_path), dtype="float32", always_2d=True)
        if sr != beatmap.sample_rate:
            raise ValueError(
                f"Sample rate mismatch for {stem_path}: got {sr} Hz, "
                f"expected {beatmap.sample_rate} Hz from beatmap.json."
            )

        # Ensure input stem matches beatmap.num_samples before applying shared time map
        audio = normalize_length(ensure_stereo(audio), beatmap.num_samples)
        warped = warp_audio(audio, sr, time_map)
        warped = normalize_length(warped, expected_length)

        out_path = rendered_dir / f"{stem}_{bpm_tag}bpm.wav"
        sf.write(str(out_path), warped, sr, subtype="PCM_24")
        outputs[stem] = out_path

    return outputs
