"""FastAPI web application for rockgrid (local and Hugging Face Spaces)."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rockgrid import __version__
from rockgrid.models import STEM_NAMES
from rockgrid.web.jobs import (
    JobManager,
    PayloadTooLargeError,
    QueueFullError,
    RateLimitError,
    compute_waveform_peaks,
)

STATIC_DIR = Path(__file__).resolve().parent / "static"
UPLOAD_CHUNK_BYTES = 1024 * 1024  # 1 MB streaming chunks


class BarPayload(BaseModel):
    index: int = 0
    start_sec: float
    beats: int = Field(ge=1, le=32)
    local_bpm: float = 120.0
    warp: bool = True
    flagged: bool = False


class BeatMapUpdateRequest(BaseModel):
    target_bpm: float = Field(gt=0)
    bars: list[BarPayload]
    regenerate_preview: bool = True


class RenderRequest(BaseModel):
    bpm: float | None = Field(default=None, gt=0)


def _detect_compute_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _extract_client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def create_app(job_manager: JobManager | None = None) -> FastAPI:
    """Create and configure the rockgrid FastAPI application."""
    manager = job_manager or JobManager()

    app = FastAPI(
        title="rockgrid",
        version=__version__,
        description="Quantize variable-tempo classic rock recordings into steady-BPM DAW stems.",
    )
    app.state.job_manager = manager

    @app.middleware("http")
    async def add_security_headers(request: Request, call_next: Any) -> Response:
        response: Response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend assets not found.")
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        ffmpeg_ok = shutil.which("ffmpeg") is not None
        rubberband_ok = shutil.which("rubberband") is not None
        return {
            "status": "ok" if (ffmpeg_ok and rubberband_ok) else "missing_binaries",
            "version": __version__,
            "ffmpeg": ffmpeg_ok,
            "rubberband": rubberband_ok,
            "device": _detect_compute_device(),
            "queue_depth": manager.active_queue_count(),
            "max_queue_depth": manager.max_queue_depth,
            "max_upload_mb": manager.max_upload_mb,
            "max_duration_sec": manager.max_duration_sec,
        }

    @app.post("/api/jobs/analyze")
    async def create_analyze_job(
        request: Request,
        file: UploadFile = File(...),
        bpm: float | None = Form(default=None),
        track_drums: bool = Form(default=False),
    ) -> dict[str, Any]:
        if shutil.which("ffmpeg") is None or shutil.which("rubberband") is None:
            raise HTTPException(
                status_code=503,
                detail="Server is missing ffmpeg or rubberband binaries on PATH.",
            )

        if bpm is not None and bpm <= 0:
            raise HTTPException(status_code=400, detail="Target BPM must be positive.")

        try:
            manager.check_rate_limit(_extract_client_ip(request))
            job_id, input_path, workspace_dir = manager.prepare_upload(
                file.filename or "upload.wav"
            )
        except RateLimitError as exc:
            raise HTTPException(status_code=429, detail=str(exc)) from exc
        except QueueFullError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        # Stream upload to disk in bounded 1 MB chunks to prevent RAM exhaustion
        max_bytes = manager.max_upload_bytes
        total_written = 0
        try:
            with input_path.open("wb") as dst:
                while True:
                    chunk = await file.read(UPLOAD_CHUNK_BYTES)
                    if not chunk:
                        break
                    total_written += len(chunk)
                    if total_written > max_bytes:
                        raise PayloadTooLargeError(
                            f"File exceeds the {manager.max_upload_mb} MB upload limit."
                        )
                    dst.write(chunk)

            if total_written == 0:
                raise ValueError("Uploaded file is empty.")

            job = manager.submit_analyze_job(
                job_id=job_id,
                input_path=input_path,
                workspace_dir=workspace_dir,
                bpm=bpm,
                track_drums=track_drums,
            )
        except PayloadTooLargeError as exc:
            manager.abort_upload(job_id)
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            manager.abort_upload(job_id)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            manager.abort_upload(job_id)
            raise HTTPException(status_code=500, detail="Failed to store uploaded file.") from exc
        finally:
            await file.close()

        return job.to_status_dict()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str) -> dict[str, Any]:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found or expired.")
        return job.to_status_dict()

    @app.put("/api/jobs/{job_id}/beatmap")
    def update_beatmap(job_id: str, payload: BeatMapUpdateRequest) -> dict[str, Any]:
        try:
            job = manager.update_beatmap(
                job_id=job_id,
                target_bpm=payload.target_bpm,
                bars_payload=[b.model_dump() for b in payload.bars],
                regenerate_preview=payload.regenerate_preview,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return job.to_status_dict()

    @app.post("/api/jobs/{job_id}/render")
    def render_job(job_id: str, payload: RenderRequest | None = None) -> dict[str, Any]:
        if shutil.which("rubberband") is None:
            raise HTTPException(
                status_code=503,
                detail="Server is missing rubberband binary on PATH.",
            )
        requested_bpm = payload.bpm if payload is not None else None
        try:
            job = manager.start_render_job(job_id=job_id, bpm=requested_bpm)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        return job.to_status_dict()

    @app.get("/api/jobs/{job_id}/audio/preview")
    def get_preview_audio(job_id: str) -> FileResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        preview_path = job.workspace_dir / "preview_click.wav"
        if not preview_path.exists():
            raise HTTPException(status_code=404, detail="Preview click track not ready yet.")
        return FileResponse(
            path=str(preview_path),
            media_type="audio/wav",
            filename=f"{job.track_name}_preview_click.wav",
            headers={"Cache-Control": "no-store"},
        )

    @app.get("/api/jobs/{job_id}/waveform")
    def get_waveform(
        job_id: str,
        buckets: int = Query(default=1000, ge=100, le=3000),
    ) -> dict[str, Any]:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        preview_path = job.workspace_dir / "preview_click.wav"
        if not preview_path.exists():
            raise HTTPException(status_code=404, detail="Preview audio not ready yet.")
        return compute_waveform_peaks(preview_path, num_buckets=buckets)

    @app.get("/api/jobs/{job_id}/download/stem/{stem}")
    def download_stem(job_id: str, stem: str) -> FileResponse:
        if stem not in STEM_NAMES:
            raise HTTPException(status_code=400, detail=f"Invalid stem '{stem}'.")
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        stem_path = job.rendered_files.get(stem)
        if stem_path is None or not stem_path.exists():
            raise HTTPException(status_code=404, detail=f"Rendered stem '{stem}' not found.")
        return FileResponse(
            path=str(stem_path),
            media_type="audio/wav",
            filename=stem_path.name,
        )

    @app.get("/api/jobs/{job_id}/download/zip")
    def download_zip(job_id: str) -> FileResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found.")
        if job.zip_path is None or not job.zip_path.exists():
            raise HTTPException(status_code=404, detail="Rendered ZIP archive not ready yet.")
        return FileResponse(
            path=str(job.zip_path),
            media_type="application/zip",
            filename=job.zip_path.name,
        )

    return app


app = create_app()
