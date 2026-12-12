"""Beatmap construction and monotonic sample time-map generation."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from rockgrid.models import Bar, BeatMap

DEFAULT_OUTLIER_THRESHOLD = 0.20


def _clean_timestamps(timestamps: Sequence[float], duration_sec: float) -> np.ndarray:
    """Sort, filter to [0, duration_sec), and deduplicate near-identical timestamps."""
    arr = np.asarray(timestamps, dtype=np.float64)
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    arr = arr[(arr >= 0.0) & (arr < duration_sec)]
    if arr.size == 0:
        return np.empty(0, dtype=np.float64)
    arr = np.sort(arr)
    # Collapse duplicates within 10ms
    deduped = [float(arr[0])]
    for t in arr[1:]:
        if float(t) - deduped[-1] > 0.01:
            deduped.append(float(t))
    return np.asarray(deduped, dtype=np.float64)


def build_bars_from_detections(
    beats: Sequence[float],
    downbeats: Sequence[float],
    duration_sec: float,
    outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
) -> tuple[list[Bar], float]:
    """Convert raw beat and downbeat timestamps into Bar entries and median BPM.

    Counts detected beats between consecutive downbeats so stray 2/4 or 3/4 bars
    are preserved rather than forced into 4/4. Flags bars whose local BPM deviates
    by more than `outlier_threshold` (default 20%) from the track median BPM.
    """
    if duration_sec <= 0:
        raise ValueError(f"duration_sec must be positive, got {duration_sec}")

    clean_beats = _clean_timestamps(beats, duration_sec)
    clean_downbeats = _clean_timestamps(downbeats, duration_sec)

    if clean_downbeats.size == 0:
        raise ValueError("No downbeats were detected in the audio.")

    raw_bars: list[tuple[float, int, float]] = []
    complete_bpms: list[float] = []

    for i in range(clean_downbeats.size - 1):
        start = float(clean_downbeats[i])
        end = float(clean_downbeats[i + 1])
        bar_dur = end - start
        if bar_dur <= 0.0:
            continue

        # Tolerance ensures beats aligned with `start` count in this bar,
        # while beats aligned with `end` belong to the next bar.
        tol = min(0.05, 0.25 * bar_dur)
        in_bar = clean_beats[(clean_beats >= start - tol) & (clean_beats < end - tol)]
        beat_count = max(1, int(in_bar.size))
        local_bpm = (beat_count * 60.0) / bar_dur

        raw_bars.append((start, beat_count, local_bpm))
        complete_bpms.append(local_bpm)

    # Compute track median BPM from complete bars (or fallback to beat intervals)
    if complete_bpms:
        median_bpm = float(np.median(complete_bpms))
    elif clean_beats.size >= 2:
        median_ibi = float(np.median(np.diff(clean_beats)))
        median_bpm = 60.0 / median_ibi if median_ibi > 0 else 120.0
    else:
        median_bpm = 120.0

    # Final bar starting at the last detected downbeat
    last_start = float(clean_downbeats[-1])
    tail_dur = duration_sec - last_start
    if tail_dur > 0.0:
        tol = min(0.05, 0.25 * tail_dur)
        tail_beats = clean_beats[clean_beats >= last_start - tol]
        tail_beat_count = max(1, int(tail_beats.size))
        if tail_beats.size >= 2:
            tail_ibi = float(np.median(np.diff(tail_beats)))
            tail_bpm = 60.0 / tail_ibi if tail_ibi > 0 else median_bpm
        else:
            tail_bpm = median_bpm
        raw_bars.append((last_start, tail_beat_count, tail_bpm))

    bars: list[Bar] = []
    for idx, (start, beat_count, local_bpm) in enumerate(raw_bars):
        deviation = abs(local_bpm - median_bpm) / median_bpm if median_bpm > 0 else 0.0
        flagged = deviation > outlier_threshold
        bars.append(
            Bar(
                index=idx,
                start_sec=start,
                beats=beat_count,
                local_bpm=local_bpm,
                warp=not flagged,
                flagged=flagged,
            )
        )

    return bars, median_bpm


def build_beatmap(
    source_file: str,
    sample_rate: int,
    num_samples: int,
    beats: Sequence[float],
    downbeats: Sequence[float],
    target_bpm: float | None = None,
    outlier_threshold: float = DEFAULT_OUTLIER_THRESHOLD,
) -> BeatMap:
    """Build a complete BeatMap from detected beats and downbeats."""
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")

    duration_sec = num_samples / sample_rate
    bars, median_bpm = build_bars_from_detections(
        beats=beats,
        downbeats=downbeats,
        duration_sec=duration_sec,
        outlier_threshold=outlier_threshold,
    )
    resolved_target = float(target_bpm) if target_bpm is not None else round(median_bpm, 2)
    if resolved_target <= 0:
        raise ValueError(f"target_bpm must be positive, got {resolved_target}")

    return BeatMap(
        source_file=source_file,
        sample_rate=sample_rate,
        num_samples=num_samples,
        detected_median_bpm=median_bpm,
        target_bpm=resolved_target,
        bars=bars,
    )


def _compute_anchor_timeline(
    beatmap: BeatMap,
    target_bpm: float | None = None,
) -> tuple[list[tuple[int, int]], list[tuple[Bar, float]]]:
    """Compute strictly monotonic (src_sample, tgt_sample) anchors and bar target start times."""
    sr = int(beatmap.sample_rate)
    num_samples = int(beatmap.num_samples)
    bpm = float(target_bpm) if target_bpm is not None else float(beatmap.target_bpm)

    if sr <= 0:
        raise ValueError(f"sample_rate must be positive, got {sr}")
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}")
    if bpm <= 0:
        raise ValueError(f"target_bpm must be positive, got {bpm}")

    if not beatmap.bars:
        return [(0, 0), (num_samples, num_samples)], []

    # Sort bars by start_sec in case manual edits reordered them
    sorted_bars = sorted(beatmap.bars, key=lambda b: b.start_sec)

    # Filter out bars whose start_sec falls at or past the end of the audio,
    # and clamp negative start_sec to 0.0.
    valid_bars: list[tuple[Bar, int]] = []
    for bar in sorted_bars:
        src_sample = int(round(bar.start_sec * sr))
        src_sample = max(0, src_sample)
        if src_sample >= num_samples:
            continue
        if valid_bars and src_sample <= valid_bars[-1][1]:
            # Skip duplicate or non-monotonic bar start after clamping
            continue
        valid_bars.append((bar, src_sample))

    if not valid_bars:
        return [(0, 0), (num_samples, num_samples)], []

    time_map: list[tuple[int, int]] = [(0, 0)]
    bar_target_starts: list[tuple[Bar, float]] = []

    first_bar, first_src = valid_bars[0]
    # Pre-roll before first downbeat plays 1:1 unwarped
    tgt_sec = first_src / sr
    if first_src > 0:
        first_tgt = max(1, int(round(tgt_sec * sr)))
        time_map.append((first_src, first_tgt))
        tgt_sec = first_tgt / sr

    bar_target_starts.append((first_bar, tgt_sec))

    # Map each complete bar interval [bar_i, bar_{i+1})
    for i in range(len(valid_bars) - 1):
        bar, src_start = valid_bars[i]
        next_bar, src_end = valid_bars[i + 1]
        src_delta = src_end - src_start

        if bar.warp and bar.beats > 0:
            delta_sec = bar.beats * (60.0 / bpm)
        else:
            delta_sec = src_delta / sr

        tgt_sec += delta_sec
        tgt_sample = int(round(tgt_sec * sr))
        prev_src, prev_tgt = time_map[-1]

        # Enforce strict monotonicity on both source and target axes
        if src_end <= prev_src:
            continue
        if tgt_sample <= prev_tgt:
            tgt_sample = prev_tgt + 1
            tgt_sec = tgt_sample / sr

        time_map.append((src_end, tgt_sample))
        bar_target_starts.append((next_bar, tgt_sec))

    # Map the tail from the last bar downbeat to num_samples
    last_bar, last_src = valid_bars[-1]
    prev_src, prev_tgt = time_map[-1]
    tail_src = num_samples - prev_src

    if tail_src > 0:
        if last_bar.warp and last_bar.local_bpm > 0:
            tail_delta_sec = (tail_src / sr) * (last_bar.local_bpm / bpm)
        else:
            tail_delta_sec = tail_src / sr

        final_tgt = int(round((tgt_sec + tail_delta_sec) * sr))
        if final_tgt <= prev_tgt:
            final_tgt = prev_tgt + 1
        time_map.append((num_samples, final_tgt))

    return time_map, bar_target_starts


def build_timemap(
    beatmap: BeatMap,
    target_bpm: float | None = None,
) -> list[tuple[int, int]]:
    """Build a strictly monotonic (source_sample, target_sample) time map.

    Guarantees:
    - First point is (0, 0).
    - Last point has source_sample == beatmap.num_samples.
    - Strictly increasing on both source and target sample coordinates.
    - Unwarped bars (warp=False) advance 1:1 with source sample delta.
    """
    time_map, _ = _compute_anchor_timeline(beatmap, target_bpm=target_bpm)
    return time_map


def compute_bar_target_starts(
    beatmap: BeatMap,
    target_bpm: float | None = None,
) -> list[tuple[Bar, float]]:
    """Return each bar paired with its exact start time (seconds) on the warped timeline."""
    _, bar_target_starts = _compute_anchor_timeline(beatmap, target_bpm=target_bpm)
    return bar_target_starts
