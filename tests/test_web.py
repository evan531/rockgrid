"""API and job-manager tests for the rockgrid web application."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from rockgrid.models import STEM_NAMES
from rockgrid.web.app import create_app
from rockgrid.web.jobs import JobManager, compute_waveform_peaks, sanitize_filename


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 44100) -> bytes:
    """Create a valid stereo WAV byte buffer."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float32) / sr
    tone = 0.2 * np.sin(2.0 * np.pi * 220.0 * t)
    stereo = np.stack([tone, tone], axis=-1)
    buf = io.BytesIO()
    sf.write(buf, stereo, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _wait_for_job_status(client: TestClient, job_id: str, targets: set[str], timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    last = {}
    while time.time() < deadline:
        res = client.get(f"/api/jobs/{job_id}")
        assert res.status_code == 200
        last = res.json()
        if last["status"] in targets:
            return last
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not reach {targets} in {timeout}s (last={last})")


def test_sanitize_filename() -> None:
    assert sanitize_filename("../../evil/path/my song!.wav") == "my song_.wav"
    assert sanitize_filename("Golden Slumbers (2009).mp3") == "Golden Slumbers _2009_.mp3"
    assert sanitize_filename("--dangerous-flag.wav") == "dangerous-flag.wav"


def test_compute_waveform_peaks(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(_make_wav_bytes(duration_sec=1.0, sr=44100))

    wf = compute_waveform_peaks(wav_path, num_buckets=200)
    assert wf["sample_rate"] == 44100
    assert wf["duration_sec"] == pytest.approx(1.0, abs=0.01)
    assert len(wf["peaks"]) == 200
    assert max(wf["peaks"]) == pytest.approx(1.0, abs=0.01)


def test_health_and_index(tmp_path: Path) -> None:
    manager = JobManager(jobs_root=tmp_path)
    client = TestClient(create_app(manager))

    index_res = client.get("/")
    assert index_res.status_code == 200
    assert "rockgrid" in index_res.text

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.headers.get("x-content-type-options") == "nosniff"
    assert health_res.headers.get("referrer-policy") == "no-referrer"
    body = health_res.json()
    assert "ffmpeg" in body and "rubberband" in body and "max_upload_mb" in body


def test_security_limits_upload_size_rate_queue_and_duration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify streaming 413 size cap, 429 rate limit, 503 queue cap, and 400 duration cap."""
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    # 1. Oversized upload -> 413 Payload Too Large and partial folder cleaned up
    small_mgr = JobManager(jobs_root=tmp_path / "size", max_upload_mb=1, rate_limit_max=10)
    client_size = TestClient(create_app(small_mgr))
    big_payload = b"0" * (1024 * 1024 + 100)
    res_413 = client_size.post(
        "/api/jobs/analyze",
        files={"file": ("huge.wav", big_payload, "audio/wav")},
    )
    assert res_413.status_code == 413
    assert list((tmp_path / "size").iterdir()) == []

    # 2. Excessive audio duration -> 400 Bad Request
    dur_mgr = JobManager(jobs_root=tmp_path / "dur", max_duration_sec=1, rate_limit_max=10)
    client_dur = TestClient(create_app(dur_mgr))
    wav_2s = _make_wav_bytes(duration_sec=2.0, sr=44100)
    res_400 = client_dur.post(
        "/api/jobs/analyze",
        files={"file": ("long.wav", wav_2s, "audio/wav")},
    )
    assert res_400.status_code == 400
    assert "exceeds" in res_400.json()["detail"].lower()

    # 3. Per-IP rate limit -> 429 Too Many Requests
    rl_mgr = JobManager(jobs_root=tmp_path / "rl", rate_limit_max=1, rate_limit_window_sec=600)
    client_rl = TestClient(create_app(rl_mgr))
    # First request consumes the single slot (fails extension check after rate limit check)
    client_rl.post(
        "/api/jobs/analyze",
        files={"file": ("a.txt", b"x", "text/plain")},
    )
    res_429 = client_rl.post(
        "/api/jobs/analyze",
        files={"file": ("b.wav", wav_2s, "audio/wav")},
    )
    assert res_429.status_code == 429

    # 4. Queue full -> 503 Service Unavailable
    q_mgr = JobManager(jobs_root=tmp_path / "queue", max_queue_depth=0, rate_limit_max=10)
    client_q = TestClient(create_app(q_mgr))
    res_503 = client_q.post(
        "/api/jobs/analyze",
        files={"file": ("song.wav", wav_2s, "audio/wav")},
    )
    assert res_503.status_code == 503


def test_upload_rejects_unsupported_extension(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")
    manager = JobManager(jobs_root=tmp_path)
    client = TestClient(create_app(manager))

    res = client.post(
        "/api/jobs/analyze",
        files={"file": ("notes.txt", b"not audio", "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported audio format" in res.json()["detail"]


def test_full_analyze_edit_render_download_flow(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Exercise upload -> analyze -> waveform -> beatmap edit -> render -> ZIP download."""
    monkeypatch.setattr("shutil.which", lambda name: f"/usr/bin/{name}")

    sr = 44100
    wav_bytes = _make_wav_bytes(duration_sec=4.0, sr=sr)

    def fake_separate_stems(audio_path: Path, stems_dir: Path, device: str = "auto") -> dict[str, Path]:
        stems_dir.mkdir(parents=True, exist_ok=True)
        out: dict[str, Path] = {}
        for stem in STEM_NAMES:
            p = stems_dir / f"{stem}.wav"
            p.write_bytes(wav_bytes)
            out[stem] = p
        return out

    def fake_detect_beats(audio_path: Path, device: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        beats = np.arange(0.0, 4.0, 0.5, dtype=np.float64)
        downbeats = np.array([0.0, 2.0], dtype=np.float64)
        return beats, downbeats

    def fake_warp_audio(audio: np.ndarray, sample_rate: int, time_map: list[tuple[int, int]]) -> np.ndarray:
        target_len = int(time_map[-1][1])
        return np.zeros((target_len, 2), dtype=np.float32)

    monkeypatch.setattr("rockgrid.web.jobs.separate_stems", fake_separate_stems)
    monkeypatch.setattr("rockgrid.web.jobs.detect_beats", fake_detect_beats)
    monkeypatch.setattr("rockgrid.preview.warp_audio", fake_warp_audio)
    monkeypatch.setattr("rockgrid.warp.warp_audio", fake_warp_audio)

    manager = JobManager(jobs_root=tmp_path)
    client = TestClient(create_app(manager))

    # 1. Upload & Analyze
    up_res = client.post(
        "/api/jobs/analyze",
        files={"file": ("classic_rock.wav", wav_bytes, "audio/wav")},
        data={"bpm": "125", "track_drums": "false"},
    )
    assert up_res.status_code == 200
    job_id = up_res.json()["job_id"]
    assert len(job_id) >= 32

    job = _wait_for_job_status(client, job_id, {"ready", "error"})
    assert job["status"] == "ready", f"Unexpected error: {job.get('error')}"
    assert job["beatmap"]["target_bpm"] == pytest.approx(125.0)
    assert len(job["beatmap"]["bars"]) == 2
    assert job["preview_url"] is not None

    # 2. Fetch waveform & preview audio
    wf_res = client.get(f"/api/jobs/{job_id}/waveform?buckets=150")
    assert wf_res.status_code == 200
    assert len(wf_res.json()["peaks"]) == 150

    prev_res = client.get(f"/api/jobs/{job_id}/audio/preview")
    assert prev_res.status_code == 200
    assert len(prev_res.content) > 44

    # 3. Edit beatmap (toggle bar 0 warp=False, update target BPM to 128)
    edited_bars = job["beatmap"]["bars"]
    edited_bars[0]["warp"] = False
    edit_res = client.put(
        f"/api/jobs/{job_id}/beatmap",
        json={"target_bpm": 128.0, "bars": edited_bars, "regenerate_preview": True},
    )
    assert edit_res.status_code == 200
    job = _wait_for_job_status(client, job_id, {"ready", "done", "error"})
    assert job["status"] == "ready"
    assert job["beatmap"]["target_bpm"] == pytest.approx(128.0)
    assert job["beatmap"]["bars"][0]["warp"] is False

    # 4. Render all 4 stems + download ZIP & individual stem
    ren_res = client.post(f"/api/jobs/{job_id}/render", json={"bpm": 128.0})
    assert ren_res.status_code == 200
    job = _wait_for_job_status(client, job_id, {"done", "error"})
    assert job["status"] == "done", f"Unexpected render error: {job.get('error')}"
    assert len(job["rendered_stems"]) == 4
    assert job["zip_url"] is not None

    stem_res = client.get(f"/api/jobs/{job_id}/download/stem/drums")
    assert stem_res.status_code == 200
    assert len(stem_res.content) > 44

    zip_res = client.get(f"/api/jobs/{job_id}/download/zip")
    assert zip_res.status_code == 200
    with zipfile.ZipFile(io.BytesIO(zip_res.content)) as zf:
        names = set(zf.namelist())
        assert "beatmap.json" in names
        assert "drums_128bpm.wav" in names
        assert "vocals_128bpm.wav" in names
        assert "bass_128bpm.wav" in names
        assert "other_128bpm.wav" in names
