FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# System audio binaries required by rockgrid (ffmpeg, rubberband-cli, libsndfile)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    rubberband-cli \
    libsndfile1 \
    git \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces requires running as non-root UID 1000
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user \
    PATH="/home/user/.local/bin:$PATH" \
    TORCH_HOME=/home/user/.cache/torch \
    HF_HOME=/home/user/.cache/huggingface \
    ROCKGRID_JOBS_DIR=/tmp/rockgrid_jobs \
    ROCKGRID_MAX_UPLOAD_MB=60 \
    ROCKGRID_MAX_DURATION_SEC=600 \
    ROCKGRID_MAX_QUEUE_DEPTH=4 \
    ROCKGRID_RATE_LIMIT_MAX=5 \
    ROCKGRID_RATE_LIMIT_WINDOW_SEC=600 \
    ROCKGRID_JOB_TTL_SECONDS=3600 \
    ROCKGRID_DEVICE=auto

WORKDIR /home/user/app

# Install CPU PyTorch first for a leaner image on free CPU Spaces
RUN pip install --user --no-cache-dir torch torchaudio --index-url https://download.pytorch.org/whl/cpu

COPY --chown=user:user pyproject.toml README.md ./
COPY --chown=user:user src ./src

# Install beat-this (falling back to GitHub if unavailable on PyPI) and rockgrid
RUN (pip install --user --no-cache-dir beat-this || pip install --user --no-cache-dir "beat-this @ git+https://github.com/CPJKU/beat_this.git") \
    && pip install --user --no-cache-dir .

EXPOSE 7860

CMD ["uvicorn", "rockgrid.web.app:app", "--host", "0.0.0.0", "--port", "7860"]
