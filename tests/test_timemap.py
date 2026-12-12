"""Unit tests for beatmap construction and monotonic time-map generation."""

from __future__ import annotations

from pathlib import Path

import pytest

from rockgrid.models import Bar, BeatMap
from rockgrid.timemap import (
    build_bars_from_detections,
    build_beatmap,
    build_timemap,
    compute_bar_target_starts,
)


def _assert_strictly_monotonic(time_map: list[tuple[int, int]], num_samples: int) -> None:
    """Assert all time-map structural and monotonicity invariants."""
    assert len(time_map) >= 2
    assert time_map[0] == (0, 0)
    assert time_map[-1][0] == num_samples
    for i in range(1, len(time_map)):
        prev_src, prev_tgt = time_map[i - 1]
        cur_src, cur_tgt = time_map[i]
        assert isinstance(cur_src, int) and isinstance(cur_tgt, int)
        assert cur_src > prev_src, f"Source not strictly increasing at index {i}: {prev_src} -> {cur_src}"
        assert cur_tgt > prev_tgt, f"Target not strictly increasing at index {i}: {prev_tgt} -> {cur_tgt}"


def test_standard_4_4_tempo_drift() -> None:
    """Drifting 4/4 bars (115 -> 120 -> 125 BPM) should warp to exact steady 120 BPM grid."""
    sr = 44100
    # Bar durations for 4 beats at 115, 120, 125, 120 BPM
    bar_bpms = [115.0, 120.0, 125.0, 120.0]
    downbeats: list[float] = []
    beats: list[float] = []
    t = 0.0
    for bpm in bar_bpms:
        downbeats.append(t)
        beat_dur = 60.0 / bpm
        for b in range(4):
            beats.append(t + b * beat_dur)
        t += 4.0 * beat_dur

    num_samples = int(round(t * sr))
    beatmap = build_beatmap(
        source_file="classic_rock.wav",
        sample_rate=sr,
        num_samples=num_samples,
        beats=beats,
        downbeats=downbeats,
        target_bpm=120.0,
    )

    assert len(beatmap.bars) == 4
    assert all(bar.beats == 4 for bar in beatmap.bars)
    assert all(not bar.flagged and bar.warp for bar in beatmap.bars)
    assert beatmap.detected_median_bpm == pytest.approx(120.0, abs=0.1)

    time_map = build_timemap(beatmap, target_bpm=120.0)
    _assert_strictly_monotonic(time_map, num_samples)

    # At 120 BPM, each 4/4 bar is exactly 2.0 seconds = 88200 samples
    expected_bar_samples = 2 * sr
    # Anchors: (0, 0), bar1_end, bar2_end, bar3_end, (num_samples, total_tgt)
    assert len(time_map) == 5
    for bar_idx in range(1, 5):
        assert time_map[bar_idx][1] == pytest.approx(bar_idx * expected_bar_samples, abs=2)


def test_stray_2_4_bar_handling() -> None:
    """A stray 2/4 bar inside a 4/4 song should preserve its 2-beat length and not be flagged."""
    sr = 44100
    bpm = 120.0
    beat_dur = 60.0 / bpm  # 0.5s

    # Bar 0: 4/4 (0.0 -> 2.0)
    # Bar 1: 2/4 (2.0 -> 3.0)
    # Bar 2: 4/4 (3.0 -> 5.0)
    # Bar 3: 4/4 (5.0 -> 7.0)
    bar_beats_spec = [4, 2, 4, 4]
    downbeats: list[float] = []
    beats: list[float] = []
    t = 0.0
    for n_beats in bar_beats_spec:
        downbeats.append(t)
        for b in range(n_beats):
            beats.append(t + b * beat_dur)
        t += n_beats * beat_dur

    num_samples = int(round(t * sr))
    beatmap = build_beatmap(
        source_file="stray_2_4.wav",
        sample_rate=sr,
        num_samples=num_samples,
        beats=beats,
        downbeats=downbeats,
        target_bpm=125.0,
    )

    assert [bar.beats for bar in beatmap.bars] == [4, 2, 4, 4]
    assert all(not bar.flagged and bar.warp for bar in beatmap.bars)
    assert beatmap.detected_median_bpm == pytest.approx(120.0, abs=0.05)

    time_map = build_timemap(beatmap, target_bpm=125.0)
    _assert_strictly_monotonic(time_map, num_samples)

    # At 125 BPM, 1 beat = 0.48s -> 4/4 bar = 1.92s, 2/4 bar = 0.96s
    tgt_beat_samples = (60.0 / 125.0) * sr
    bar0_delta = time_map[1][1] - time_map[0][1]
    bar1_delta = time_map[2][1] - time_map[1][1]
    bar2_delta = time_map[3][1] - time_map[2][1]

    assert bar0_delta == pytest.approx(4 * tgt_beat_samples, abs=2)
    assert bar1_delta == pytest.approx(2 * tgt_beat_samples, abs=2)
    assert bar2_delta == pytest.approx(4 * tgt_beat_samples, abs=2)


def test_unwarped_rubato_intro() -> None:
    """Rubato intro bar (>20% slower than median) is flagged, unwarped 1:1, and followed by warped bars."""
    sr = 44100
    # Pre-roll of 0.5s, then:
    # Bar 0: rubato intro at 70 BPM (4 beats = 3.4286s) -> >20% below 120 BPM
    # Bars 1..3: steady 120 BPM (4 beats = 2.0s each)
    t = 0.5
    bar_bpms = [70.0, 120.0, 120.0, 120.0]
    downbeats: list[float] = []
    beats: list[float] = []
    for bpm in bar_bpms:
        downbeats.append(t)
        beat_dur = 60.0 / bpm
        for b in range(4):
            beats.append(t + b * beat_dur)
        t += 4.0 * beat_dur

    num_samples = int(round(t * sr))
    beatmap = build_beatmap(
        source_file="rubato_intro.wav",
        sample_rate=sr,
        num_samples=num_samples,
        beats=beats,
        downbeats=downbeats,
        target_bpm=130.0,
    )

    assert beatmap.bars[0].flagged is True
    assert beatmap.bars[0].warp is False
    assert all(not bar.flagged and bar.warp for bar in beatmap.bars[1:])

    time_map = build_timemap(beatmap, target_bpm=130.0)
    _assert_strictly_monotonic(time_map, num_samples)

    # Pre-roll: (0, 0) -> (0.5s, 0.5s) is 1:1
    preroll_src, preroll_tgt = time_map[1]
    assert preroll_src == int(round(0.5 * sr))
    assert preroll_tgt == preroll_src

    # Bar 0 (rubato, warp=False): advances 1:1 with source delta
    bar1_src, bar1_tgt = time_map[2]
    assert (bar1_tgt - preroll_tgt) == (bar1_src - preroll_src)

    # Bar 1 (warp=True): warps to 4 beats at 130 BPM
    bar2_src, bar2_tgt = time_map[3]
    expected_warped_bar = int(round(4.0 * (60.0 / 130.0) * sr))
    assert (bar2_tgt - bar1_tgt) == pytest.approx(expected_warped_bar, abs=2)


def test_monotonicity_clamping_with_messy_manual_edits() -> None:
    """Out-of-order, duplicate, negative, or past-end manual bar edits still yield a strictly monotonic map."""
    sr = 44100
    num_samples = 10 * sr

    # Deliberately messy manually edited BeatMap:
    # - Negative start_sec (-0.2)
    # - Out-of-order bars (4.0 before 2.0)
    # - Duplicate timestamp (2.0 twice)
    # - Bar beyond num_samples (12.0)
    beatmap = BeatMap(
        source_file="edited.wav",
        sample_rate=sr,
        num_samples=num_samples,
        detected_median_bpm=120.0,
        target_bpm=120.0,
        bars=[
            Bar(index=0, start_sec=-0.2, beats=4, local_bpm=120.0, warp=True),
            Bar(index=1, start_sec=4.0, beats=4, local_bpm=120.0, warp=True),
            Bar(index=2, start_sec=2.0, beats=4, local_bpm=120.0, warp=True),
            Bar(index=3, start_sec=2.0, beats=4, local_bpm=120.0, warp=True),
            Bar(index=4, start_sec=12.0, beats=4, local_bpm=120.0, warp=True),
        ],
    )

    time_map = build_timemap(beatmap)
    _assert_strictly_monotonic(time_map, num_samples)

    # Also test extreme target BPM where rounded tgt delta would otherwise collapse to 0
    tiny_map = BeatMap(
        source_file="tiny.wav",
        sample_rate=100,
        num_samples=50,
        detected_median_bpm=120.0,
        target_bpm=1_000_000.0,
        bars=[
            Bar(index=0, start_sec=0.0, beats=1, local_bpm=120.0, warp=True),
            Bar(index=1, start_sec=0.2, beats=1, local_bpm=120.0, warp=True),
            Bar(index=2, start_sec=0.4, beats=1, local_bpm=120.0, warp=True),
        ],
    )
    clamped = build_timemap(tiny_map)
    _assert_strictly_monotonic(clamped, 50)


def test_tail_sample_mapping_warped_and_unwarped() -> None:
    """Tail after the last downbeat maps to num_samples accurately for both warp=True and warp=False."""
    sr = 44100
    # 2 bars: bar 0 at 0.0s (2.0s long @ 120 BPM), bar 1 at 2.0s with 3.0s of audio remaining
    num_samples = 5 * sr
    beatmap_warped_tail = BeatMap(
        source_file="tail.wav",
        sample_rate=sr,
        num_samples=num_samples,
        detected_median_bpm=120.0,
        target_bpm=150.0,
        bars=[
            Bar(index=0, start_sec=0.0, beats=4, local_bpm=120.0, warp=True),
            Bar(index=1, start_sec=2.0, beats=4, local_bpm=120.0, warp=True),
        ],
    )

    tm_warped = build_timemap(beatmap_warped_tail, target_bpm=150.0)
    _assert_strictly_monotonic(tm_warped, num_samples)
    # Bar 0: 4 beats @ 150 BPM = 1.6s; Tail: 3.0s * (120 / 150) = 2.4s -> total = 4.0s
    assert tm_warped[-1] == (num_samples, int(round(4.0 * sr)))

    # Now mark final bar unwarped (e.g., free-time fadeout/outro)
    beatmap_unwarped_tail = BeatMap(
        source_file="tail.wav",
        sample_rate=sr,
        num_samples=num_samples,
        detected_median_bpm=120.0,
        target_bpm=150.0,
        bars=[
            Bar(index=0, start_sec=0.0, beats=4, local_bpm=120.0, warp=True),
            Bar(index=1, start_sec=2.0, beats=4, local_bpm=120.0, warp=False),
        ],
    )

    tm_unwarped = build_timemap(beatmap_unwarped_tail, target_bpm=150.0)
    _assert_strictly_monotonic(tm_unwarped, num_samples)
    # Bar 0: 1.6s; Tail: 3.0s unwarped 1:1 -> total = 4.6s
    assert tm_unwarped[-1] == (num_samples, int(round(4.6 * sr)))


def test_beatmap_utf8_json_roundtrip_and_bar_target_starts(tmp_path: Path) -> None:
    """BeatMap saves/loads with UTF-8 encoding and computes aligned target bar starts."""
    sr = 44100
    beatmap = BeatMap(
        source_file=r"C:\Music\Café Rock — Live.wav",
        sample_rate=sr,
        num_samples=6 * sr,
        detected_median_bpm=118.5,
        target_bpm=120.0,
        bars=[
            Bar(index=0, start_sec=0.0, beats=4, local_bpm=118.5, warp=True, flagged=False),
            Bar(index=1, start_sec=2.025, beats=4, local_bpm=118.5, warp=True, flagged=False),
            Bar(index=2, start_sec=4.05, beats=4, local_bpm=118.5, warp=True, flagged=False),
        ],
    )

    json_path = tmp_path / "beatmap.json"
    beatmap.save(json_path)
    loaded = BeatMap.load(json_path)

    assert loaded.source_file == beatmap.source_file
    assert loaded.sample_rate == sr
    assert loaded.num_samples == 6 * sr
    assert len(loaded.bars) == 3

    starts = compute_bar_target_starts(loaded, target_bpm=120.0)
    assert len(starts) == 3
    assert starts[0][1] == pytest.approx(0.0, abs=1e-4)
    assert starts[1][1] == pytest.approx(2.0, abs=1e-4)
    assert starts[2][1] == pytest.approx(4.0, abs=1e-4)


def test_build_bars_rejects_empty_downbeats() -> None:
    """build_bars_from_detections raises ValueError if no downbeats are found."""
    with pytest.raises(ValueError, match="No downbeats"):
        build_bars_from_detections(beats=[0.5, 1.0], downbeats=[], duration_sec=5.0)
