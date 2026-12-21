# rockgrid (Real Tempo)

A native Windows Python 3.10+ CLI tool that takes variable-tempo classic rock recordings (recorded without a click track), separates them into 4 stems with **Demucs**, detects beats and downbeats with **`beat_this`**, and time-warps every stem to a steady target BPM using **Rubber Band (R3)** for remixing in a DAW.

Warping is anchored to **bar downbeats** rather than individual beats to preserve the drummer's micro-groove/pocket, and automatically flags rubato/free-time bars (>20% tempo deviation) so intros, breakdowns, and endings aren't mangled.

---

## Native Windows Setup (PowerShell)

### 1. Install Required System Binaries

#### FFmpeg
Install FFmpeg via `winget`:
```powershell
winget install Gyan.FFmpeg
```
Restart PowerShell after installing so `ffmpeg.exe` is on your `PATH`.

#### Rubber Band CLI (`rubberband.exe`)
1. Download the Windows CLI zip from [https://breakfastquay.com/rubberband/](https://breakfastquay.com/rubberband/).
2. Extract it to a permanent folder (for example, `C:\Tools\rubberband`).
3. Add that folder to your User `PATH`:
   ```powershell
   $rbDir = "C:\Tools\rubberband"
   [Environment]::SetEnvironmentVariable(
       "Path",
       [Environment]::GetEnvironmentVariable("Path", "User") + ";$rbDir",
       "User"
   )
   ```
4. Restart PowerShell and verify both binaries are found:
   ```powershell
   where.exe ffmpeg
   where.exe rubberband
   ```

### 2. Create a Python Virtual Environment & Install `rockgrid`

Run these commands from the **repository root directory** (where `pyproject.toml` is located):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

> **Note on `beat-this`:** If `beat-this` is unavailable on PyPI for your environment, install it directly from GitHub:
> ```powershell
> pip install "beat-this @ git+https://github.com/CPJKU/beat_this.git"
> ```

> **Optional CUDA GPU Acceleration (NVIDIA):**
> For significantly faster Demucs separation and `beat_this` inference on NVIDIA GPUs, install the CUDA-enabled PyTorch wheel before (or after) installing `rockgrid`. Check [https://pytorch.org/get-started/locally/](https://pytorch.org/get-started/locally/) for the latest index URL, e.g.:
> ```powershell
> pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu124
> ```

---

## Usage

Before running `rockgrid` in a new PowerShell window, activate the virtual environment from the repository root:

```powershell
.\.venv\Scripts\Activate.ps1
```

### Quickest Way: One-Shot (`run`)
Separates stems, detects beats/downbeats, generates `preview_click.wav`, and immediately renders all 4 warped stems:

```powershell
rockgrid run "C:\Music\Classic Rock\song.wav" --bpm 120
```

### Two-Stage Workflow (Audit Before Rendering)

#### Stage 1: Analyze (`analyze`)
Separates raw stems into `<workspace>/stems/`, detects beats/downbeats, writes an editable `beatmap.json`, and renders `preview_click.wav` so you can audit tempo lock:

```powershell
rockgrid analyze "C:\Music\Classic Rock\song.wav" --bpm 120 --out .\workspaces
```

> **Note:** The files inside `stems/` are the **raw, unwarped** Demucs stems. Run Stage 2 (`render`) to generate the warped stems for your DAW.

Options:
- `--bpm FLOAT`: Target BPM (defaults to the song's detected median BPM).
- `--out DIR`: Output parent directory (default: `workspaces`). Creates `<out>/<track_name>/`.
- `--device auto|cuda|cpu`: Inference device for Demucs and `beat_this` (default: `auto`).
- `--track-drums`: Run `beat_this` on the isolated `drums.wav` stem instead of the original mix.

#### Stage 2: Audit & Edit `beatmap.json`, then Render (`render`)
Listen to `<workspace>/preview_click.wav`. If needed, open `<workspace>/beatmap.json` in any text editor to adjust `start_sec`, `beats` (e.g., stray 2/4 or 3/4 bars), or toggle `"warp": true/false` on rubato sections.

Then render all 4 warped stems with the exact same sample-aligned time map (without re-running Demucs or `beat_this`):

```powershell
rockgrid render ".\workspaces\song"
```

Pass `--bpm <FLOAT>` to re-render at a different target BPM without re-analyzing:

```powershell
rockgrid render ".\workspaces\song" --bpm 124
```

Rendered 24-bit stereo WAVs are written to `<workspace>/rendered/`:
- `rendered/vocals_<bpm>bpm.wav`
- `rendered/drums_<bpm>bpm.wav`
- `rendered/bass_<bpm>bpm.wav`
- `rendered/other_<bpm>bpm.wav`

All 4 stems have identical sample lengths so they line up cleanly when dragged into a DAW playlist.

---

## Importing into a DAW (FL Studio, Ableton, etc.)

1. **Use the `rendered/` folder (not `stems/`):** Drag all 4 `*_bpm.wav` files from `rendered/` onto your DAW playlist/arrangement view.
2. **Set your DAW project tempo** to match `target_bpm` in `beatmap.json`.
3. **Disable DAW auto-warping / stretching:** The stems are already warped to the exact target BPM.
   - *FL Studio:* Make sure Playlist **Stretch** (`Shift+M`) is **OFF** and each clip's **TIME** knob is set to `(none)`.
   - *Ableton Live:* Turn **Warp** off on each clip.
4. **Line up the first downbeat:** If the original song has a lead-in before Bar 1 (see `bars[0].start_sec` in `beatmap.json`), select all 4 stems together and trim or nudge them so the first downbeat aligns with Bar `1.1.1` (or `2.1.1`).

---

## Web App (Local & Free Public Hosting)

### Run the Web UI Locally
With `.venv` activated (uses your local NVIDIA GPU automatically if CUDA PyTorch is installed):

```powershell
rockgrid ui
```

This opens the DAW-style web app at `http://127.0.0.1:7860` where you can drag-and-drop songs, audition `preview_click.wav` on an interactive waveform, edit bars/rubato flags, and download all 4 rendered stems as a `.zip`.

### Deploy Online for Free (Hugging Face Spaces)
This repo includes a ready-to-deploy [Dockerfile](Dockerfile) configured for **Hugging Face Spaces (Free CPU tier: 2 vCPU, 16 GB RAM, no credit card required)**:

1. Create a free account at [huggingface.co](https://huggingface.co) and click **New Space**.
2. Choose a name (e.g., `rockgrid`), select **Docker** as the SDK (**Blank** template), and select **CPU basic · 2 vCPU · 16 GB · FREE**.
3. Clone your new Space repo (or add it as a git remote) and push this repository's files (`Dockerfile`, `.dockerignore`, `pyproject.toml`, `src/`, and `README.md` with the Space's YAML header at the top).
4. Hugging Face automatically builds the Docker container (installing `ffmpeg`, `rubberband-cli`, PyTorch, Demucs, `beat_this`, and `rockgrid`) and publishes your live public URL at `https://<your-username>-rockgrid.hf.space`.

Environment variables supported by the web server:
- `ROCKGRID_MAX_UPLOAD_MB` (default `60`)
- `ROCKGRID_MAX_DURATION_SEC` (default `600`, i.e. 10 minutes)
- `ROCKGRID_MAX_QUEUE_DEPTH` (default `4` concurrent/queued jobs)
- `ROCKGRID_RATE_LIMIT_MAX` / `ROCKGRID_RATE_LIMIT_WINDOW_SEC` (default `5` uploads per `600` seconds per IP)
- `ROCKGRID_JOB_TTL_SECONDS` (default `3600`)
- `ROCKGRID_DEVICE` (`auto`, `cpu`, or `cuda`)

---

## Running Tests

```powershell
pytest
```
