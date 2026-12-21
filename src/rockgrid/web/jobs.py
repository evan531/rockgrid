"""Background job queue, workspace lifecycle, and audio helpers for the rockgrid web app."""

from __future__ import annotations

import logging
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import threading
import time
import zipfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from rockgrid.beats import detect_beats
from rockgrid.models import STEM_NAMES, Bar, BeatMap
from rockgrid.preview import render_preview_click
from rockgrid.stems import load_audio, probe_audio_duration, separate_stems
from rockgrid.timemap import build_beatmap, build_timemap, compute_bar_target_starts
from rockgrid.warp import format_bpm_tag, render_stems

logger = logging.getLogger(__name__)

ALLOWED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".aiff", ".aif"}
)


class QueueFullError(RuntimeError):
    """Raised when the background processing queue is at capacity."""


class RateLimitError(RuntimeError):
    """Raised when a client IP exceeds the upload rate limit."""


class PayloadTooLargeError(ValueError):
    """Raised when an uploaded file exceeds max_upload_mb."""


def sanitize_filename(filename: str) -> str:
    """Return a safe single-segment filename without path traversal or leading hyphens."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", base).strip(" .").lstrip(" .-")
    return cleaned or "track.wav"


def _sanitize_error_for_client(exc: Exception) -> str:
    """Return a safe, user-facing error message without leaking internal paths/commands."""
    if isinstance(exc, subprocess.TimeoutExpired):
        return "Processing timed out. Try a shorter audio clip."
    if isinstance(exc, ValueError):
        return str(exc)
    if isinstance(exc, FileNotFoundError):
        return "Required audio file could not be read."
    return "Audio processing failed. Please verify the file is a valid audio track."


def compute_waveform_peaks(wav_path: Path, num_buckets: int = 1000) -> dict[str, Any]:
    """Downsample a WAV file into normalized amplitude buckets for canvas rendering."""
    if not wav_path.exists():
        raise FileNotFoundError(f"Audio file not found: {wav_path}")

    info = sf.info(str(wav_path))
    total_frames = int(info.frames)
    sr = int(info.samplerate)
    duration_sec = total_frames / sr if sr > 0 else 0.0

    if total_frames == 0 or num_buckets <= 0:
        return {"duration_sec": duration_sec, "sample_rate": sr, "peaks": []}

    data, _ = sf.read(str(wav_path), dtype="float32", always_2d=True)
    mono = np.mean(np.abs(data), axis=1)

    buckets = min(num_buckets, total_frames)
    chunk_size = total_frames / buckets
    peaks: list[float] = []
    for i in range(buckets):
        start = int(i * chunk_size)
        end = max(start + 1, int((i + 1) * chunk_size))
        peaks.append(round(float(np.max(mono[start:end])), 4))

    max_peak = max(peaks) if peaks else 1.0
    if max_peak > 0:
        peaks = [round(p / max_peak, 4) for p in peaks]

    return {
        "duration_sec": round(duration_sec, 4),
        "sample_rate": sr,
        "peaks": peaks,
    }


@dataclass
class JobRecord:
    """Tracks the lifecycle of a single web analysis/render workspace."""

    job_id: str
    track_name: str
    input_path: Path
    workspace_dir: Path
    requested_bpm: float | None = None
    track_drums: bool = False
    device: str = "auto"
    status: str = "queued"  # queued | analyzing | ready | updating_preview | rendering | done | error
    stage: str = "Queued"
    progress: int = 0
    error: str | None = None
    preview_version: int = 0
    rendered_bpm: float | None = None
    rendered_files: dict[str, Path] = field(default_factory=dict)
    zip_path: Path | None = None
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)

    def touch(self) -> None:
        self.updated_at = time.time()

    def to_status_dict(self) -> dict[str, Any]:
        beatmap_path = self.workspace_dir / "beatmap.json"
        beatmap_data: dict[str, Any] | None = None
        bar_target_starts: list[float] = []

        if beatmap_path.exists():
            try:
                bm = BeatMap.load(beatmap_path)
                beatmap_data = bm.to_dict()
                bar_target_starts = [
                    round(t, 4) for _, t in compute_bar_target_starts(bm)
                ]
            except Exception:
                beatmap_data = None

        preview_path = self.workspace_dir / "preview_click.wav"
        has_preview = preview_path.exists()

        rendered_stems: list[dict[str, str]] = []
        for stem in STEM_NAMES:
            p = self.rendered_files.get(stem)
            if p is not None and p.exists():
                rendered_stems.append(
                    {
                        "stem": stem,
                        "filename": p.name,
                        "download_url": f"/api/jobs/{self.job_id}/download/stem/{stem}",
                    }
                )

        return {
            "job_id": self.job_id,
            "track_name": self.track_name,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "error": self.error,
            "track_drums": self.track_drums,
            "preview_version": self.preview_version,
            "preview_url": (
                f"/api/jobs/{self.job_id}/audio/preview?v={self.preview_version}"
                if has_preview
                else None
            ),
            "waveform_url": (
                f"/api/jobs/{self.job_id}/waveform?v={self.preview_version}"
                if has_preview
                else None
            ),
            "beatmap": beatmap_data,
            "bar_target_starts": bar_target_starts,
            "rendered_bpm": self.rendered_bpm,
            "rendered_stems": rendered_stems,
            "zip_url": (
                f"/api/jobs/{self.job_id}/download/zip"
                if self.zip_path is not None and self.zip_path.exists()
                else None
            ),
        }


class JobManager:
    """Single-worker background job manager with quotas, rate limits, and TTL cleanup."""

    def __init__(
        self,
        jobs_root: Path | None = None,
        max_upload_mb: int | None = None,
        max_duration_sec: int | None = None,
        max_queue_depth: int | None = None,
        ttl_seconds: int | None = None,
        rate_limit_max: int | None = None,
        rate_limit_window_sec: int | None = None,
        default_device: str | None = None,
    ) -> None:
        env_root = os.environ.get("ROCKGRID_JOBS_DIR")
        self.jobs_root = (
            jobs_root
            if jobs_root is not None
            else Path(env_root)
            if env_root
            else Path(tempfile.gettempdir()) / "rockgrid_web_jobs"
        )
        self.jobs_root.mkdir(parents=True, exist_ok=True)

        self.max_upload_mb = (
            max_upload_mb
            if max_upload_mb is not None
            else int(os.environ.get("ROCKGRID_MAX_UPLOAD_MB", "60"))
        )
        self.max_duration_sec = (
            max_duration_sec
            if max_duration_sec is not None
            else int(os.environ.get("ROCKGRID_MAX_DURATION_SEC", "600"))
        )
        self.max_queue_depth = (
            max_queue_depth
            if max_queue_depth is not None
            else int(os.environ.get("ROCKGRID_MAX_QUEUE_DEPTH", "4"))
        )
        self.ttl_seconds = (
            ttl_seconds
            if ttl_seconds is not None
            else int(os.environ.get("ROCKGRID_JOB_TTL_SECONDS", "3600"))
        )
        self.rate_limit_max = (
            rate_limit_max
            if rate_limit_max is not None
            else int(os.environ.get("ROCKGRID_RATE_LIMIT_MAX", "5"))
        )
        self.rate_limit_window_sec = (
            rate_limit_window_sec
            if rate_limit_window_sec is not None
            else int(os.environ.get("ROCKGRID_RATE_LIMIT_WINDOW_SEC", "600"))
        )
        self.default_device = (
            default_device
            if default_device is not None
            else os.environ.get("ROCKGRID_DEVICE", "auto")
        )

        self._jobs: dict[str, JobRecord] = {}
        self._ip_hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="rockgrid-job")

        self._sweep_orphaned_directories()

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def _sweep_orphaned_directories(self) -> None:
        """Remove stale job folders left behind from previous process runs."""
        now = time.time()
        for child in self.jobs_root.iterdir():
            if not child.is_dir():
                continue
            try:
                age = now - child.stat().st_mtime
                if age > self.ttl_seconds:
                    shutil.rmtree(child, ignore_errors=True)
            except OSError:
                pass

    def active_queue_count(self) -> int:
        with self._lock:
            return sum(
                1
                for j in self._jobs.values()
                if j.status in {"queued", "analyzing", "updating_preview", "rendering"}
            )

    def check_rate_limit(self, client_ip: str) -> None:
        """Enforce a sliding-window per-IP upload limit."""
        if self.rate_limit_max <= 0:
            return
        now = time.time()
        cutoff = now - self.rate_limit_window_sec
        with self._lock:
            bucket = self._ip_hits.setdefault(client_ip, deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.rate_limit_max:
                raise RateLimitError(
                    f"Rate limit exceeded: max {self.rate_limit_max} uploads per "
                    f"{self.rate_limit_window_sec // 60} minutes."
                )
            bucket.append(now)

    def cleanup_expired_jobs(self) -> int:
        """Delete expired job workspaces from disk to keep free hosting storage clean."""
        now = time.time()
        expired_ids: list[str] = []
        with self._lock:
            for job_id, job in self._jobs.items():
                is_busy = job.status in {"queued", "analyzing", "updating_preview", "rendering"}
                if not is_busy and (now - job.updated_at) > self.ttl_seconds:
                    expired_ids.append(job_id)

            for job_id in expired_ids:
                self._jobs.pop(job_id)
                shutil.rmtree(self.jobs_root / job_id, ignore_errors=True)

        return len(expired_ids)

    def get_job(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def prepare_upload(self, original_filename: str) -> tuple[str, Path, Path]:
        """Validate extension and queue capacity, returning (job_id, input_path, workspace_dir)."""
        self.cleanup_expired_jobs()

        safe_name = sanitize_filename(original_filename)
        ext = Path(safe_name).suffix.lower()
        if ext not in ALLOWED_AUDIO_EXTENSIONS:
            raise ValueError(
                f"Unsupported audio format '{ext}'. Supported: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}"
            )

        if self.active_queue_count() >= self.max_queue_depth:
            raise QueueFullError(
                f"Server is busy ({self.max_queue_depth} jobs queued). Please retry in a minute."
            )

        job_id = secrets.token_urlsafe(24)
        job_dir = self.jobs_root / job_id
        input_dir = job_dir / "input"
        workspace_dir = job_dir / "workspace"
        input_dir.mkdir(parents=True, exist_ok=True)
        workspace_dir.mkdir(parents=True, exist_ok=True)

        return job_id, input_dir / safe_name, workspace_dir

    def abort_upload(self, job_id: str) -> None:
        """Clean up a partially written upload directory."""
        shutil.rmtree(self.jobs_root / job_id, ignore_errors=True)

    def submit_analyze_job(
        self,
        job_id: str,
        input_path: Path,
        workspace_dir: Path,
        bpm: float | None = None,
        track_drums: bool = False,
        device: str | None = None,
    ) -> JobRecord:
        """Validate audio duration and enqueue Stage 1 analysis."""
        try:
            duration_sec = probe_audio_duration(input_path)
        except Exception as exc:
            self.abort_upload(job_id)
            raise ValueError("Uploaded file is not a readable audio track.") from exc

        if duration_sec > self.max_duration_sec:
            self.abort_upload(job_id)
            max_min = self.max_duration_sec / 60.0
            raise ValueError(
                f"Audio duration ({duration_sec / 60.0:.1f} min) exceeds the {max_min:.0f}-minute limit."
            )

        record = JobRecord(
            job_id=job_id,
            track_name=input_path.stem,
            input_path=input_path,
            workspace_dir=workspace_dir,
            requested_bpm=bpm,
            track_drums=track_drums,
            device=device or self.default_device,
            status="queued",
            stage="Queued for analysis...",
            progress=5,
        )

        with self._lock:
            self._jobs[job_id] = record

        self._executor.submit(self._run_analyze_task, job_id)
        return record

    def _render_preview_for_job(self, job: JobRecord, beatmap: BeatMap) -> Path:
        """Render preview_click.wav, handling sample-rate mismatches via stem summing."""
        preview_path = job.workspace_dir / "preview_click.wav"
        stems_dir = job.workspace_dir / "stems"

        mix_audio, mix_sr = load_audio(job.input_path)
        if mix_sr == beatmap.sample_rate:
            return render_preview_click(
                audio_path=job.input_path,
                beatmap=beatmap,
                output_path=preview_path,
                target_bpm=beatmap.target_bpm,
                loaded_audio=(mix_audio, mix_sr),
            )

        summed = np.zeros((beatmap.num_samples, 2), dtype=np.float32)
        for stem in STEM_NAMES:
            stem_data, _ = sf.read(str(stems_dir / f"{stem}.wav"), dtype="float32", always_2d=True)
            if stem_data.shape[1] == 1:
                stem_data = np.repeat(stem_data, 2, axis=1)
            length = min(beatmap.num_samples, stem_data.shape[0])
            summed[:length] += stem_data[:length, :2]

        with tempfile.TemporaryDirectory(prefix="rockgrid_web_mix_") as tmp_dir:
            tmp_mix = Path(tmp_dir) / "mix.wav"
            sf.write(str(tmp_mix), summed, beatmap.sample_rate, subtype="FLOAT")
            return render_preview_click(
                audio_path=tmp_mix,
                beatmap=beatmap,
                output_path=preview_path,
                target_bpm=beatmap.target_bpm,
            )

    def _run_analyze_task(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if job is None:
            return

        try:
            job.status = "analyzing"
            job.stage = "1/4 Separating 4 stems with Demucs (htdemucs)..."
            job.progress = 15
            job.touch()

            stems_dir = job.workspace_dir / "stems"
            stem_paths = separate_stems(
                audio_path=job.input_path,
                stems_dir=stems_dir,
                device=job.device,
            )

            drums_info = sf.info(str(stem_paths["drums"]))
            sample_rate = int(drums_info.samplerate)
            num_samples = int(drums_info.frames)

            job.stage = (
                "2/4 Detecting beats & downbeats (isolated drums)..."
                if job.track_drums
                else "2/4 Detecting beats & downbeats with beat_this..."
            )
            job.progress = 55
            job.touch()

            beat_source = stem_paths["drums"] if job.track_drums else job.input_path
            beats, downbeats = detect_beats(audio_path=beat_source, device=job.device)

            job.stage = "3/4 Building bar-anchored beatmap..."
            job.progress = 75
            job.touch()

            beatmap = build_beatmap(
                source_file=job.input_path.name,
                sample_rate=sample_rate,
                num_samples=num_samples,
                beats=beats,
                downbeats=downbeats,
                target_bpm=job.requested_bpm,
            )
            beatmap.save(job.workspace_dir / "beatmap.json")

            job.stage = "4/4 Rendering click-track preview..."
            job.progress = 85
            job.touch()

            self._render_preview_for_job(job, beatmap)

            job.preview_version += 1
            job.status = "ready"
            job.stage = "Analysis complete! Audit the click track or render stems."
            job.progress = 100
            job.error = None
            job.touch()
        except Exception as exc:
            logger.exception("Analysis failed for job %s", job_id)
            job.status = "error"
            job.stage = "Analysis failed"
            job.error = _sanitize_error_for_client(exc)
            job.touch()

    def update_beatmap(
        self,
        job_id: str,
        target_bpm: float,
        bars_payload: list[dict[str, Any]],
        regenerate_preview: bool = True,
    ) -> JobRecord:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.status in {"queued", "analyzing", "updating_preview", "rendering"}:
            raise RuntimeError("Job is currently busy; wait for the active step to finish.")

        beatmap_path = job.workspace_dir / "beatmap.json"
        if not beatmap_path.exists():
            raise FileNotFoundError("beatmap.json does not exist yet for this job.")

        if target_bpm <= 0:
            raise ValueError("target_bpm must be positive.")

        existing = BeatMap.load(beatmap_path)
        new_bars = [
            Bar(
                index=idx,
                start_sec=float(item["start_sec"]),
                beats=max(1, int(item["beats"])),
                local_bpm=float(item.get("local_bpm", existing.detected_median_bpm)),
                warp=bool(item.get("warp", True)),
                flagged=bool(item.get("flagged", False)),
            )
            for idx, item in enumerate(bars_payload)
        ]

        updated = BeatMap(
            source_file=existing.source_file,
            sample_rate=existing.sample_rate,
            num_samples=existing.num_samples,
            detected_median_bpm=existing.detected_median_bpm,
            target_bpm=float(target_bpm),
            bars=new_bars,
        )

        build_timemap(updated, target_bpm=updated.target_bpm)
        updated.save(beatmap_path)
        job.touch()

        if regenerate_preview:
            job.status = "updating_preview"
            job.stage = "Regenerating click preview with updated beatmap..."
            job.progress = 50
            job.error = None
            job.touch()
            self._executor.submit(self._run_preview_refresh_task, job_id)

        return job

    def _run_preview_refresh_task(self, job_id: str) -> None:
        job = self.get_job(job_id)
        if job is None:
            return
        try:
            beatmap = BeatMap.load(job.workspace_dir / "beatmap.json")
            self._render_preview_for_job(job, beatmap)
            job.preview_version += 1
            job.status = "done" if job.zip_path and job.zip_path.exists() else "ready"
            job.stage = "Preview updated! Ready to audit or render."
            job.progress = 100
            job.error = None
            job.touch()
        except Exception as exc:
            logger.exception("Preview update failed for job %s", job_id)
            job.status = "error"
            job.stage = "Preview update failed"
            job.error = _sanitize_error_for_client(exc)
            job.touch()

    def start_render_job(self, job_id: str, bpm: float | None = None) -> JobRecord:
        job = self.get_job(job_id)
        if job is None:
            raise KeyError(f"Job '{job_id}' not found.")
        if job.status in {"queued", "analyzing", "updating_preview", "rendering"}:
            raise RuntimeError("Job is currently busy; wait for the active step to finish.")

        beatmap_path = job.workspace_dir / "beatmap.json"
        if not beatmap_path.exists():
            raise FileNotFoundError("beatmap.json does not exist yet for this job.")

        if bpm is not None and bpm <= 0:
            raise ValueError("bpm must be positive.")

        job.status = "rendering"
        job.stage = "Warping all 4 stems with Rubber Band R3..."
        job.progress = 20
        job.error = None
        job.touch()

        self._executor.submit(self._run_render_task, job_id, bpm)
        return job

    def _run_render_task(self, job_id: str, bpm: float | None) -> None:
        job = self.get_job(job_id)
        if job is None:
            return

        try:
            beatmap_path = job.workspace_dir / "beatmap.json"
            beatmap = BeatMap.load(beatmap_path)
            effective_bpm = float(bpm) if bpm is not None else float(beatmap.target_bpm)

            if bpm is not None and abs(effective_bpm - beatmap.target_bpm) > 1e-6:
                beatmap.target_bpm = effective_bpm
                beatmap.save(beatmap_path)

            outputs = render_stems(
                workspace_dir=job.workspace_dir,
                beatmap=beatmap,
                target_bpm=effective_bpm,
            )

            job.stage = "Packaging 4 stems into ZIP archive..."
            job.progress = 85
            job.touch()

            bpm_tag = format_bpm_tag(effective_bpm)
            safe_track = sanitize_filename(job.track_name)
            zip_path = job.workspace_dir / "rendered" / f"{safe_track}_{bpm_tag}bpm_stems.zip"
            with zipfile.ZipFile(zip_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
                for stem in STEM_NAMES:
                    stem_file = outputs[stem]
                    zf.write(stem_file, arcname=stem_file.name)
                zf.write(beatmap_path, arcname="beatmap.json")

            job.rendered_bpm = effective_bpm
            job.rendered_files = outputs
            job.zip_path = zip_path
            job.status = "done"
            job.stage = f"Rendered all 4 stems at {bpm_tag} BPM!"
            job.progress = 100
            job.error = None
            job.touch()
        except Exception as exc:
            logger.exception("Render failed for job %s", job_id)
            job.status = "error"
            job.stage = "Render failed"
            job.error = _sanitize_error_for_client(exc)
            job.touch()
