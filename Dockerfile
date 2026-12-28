# Base image: official PyTorch runtime. torch 2.8.0 matches the validated
# CPU build (2.8.0+cpu); the CUDA 12.8 variant supports RTX 3060 (sm_86)
# and needs a Windows NVIDIA driver new enough for CUDA 12.8 (update the
# driver; check with nvidia-smi). Tag verified to exist on Docker Hub.
FROM pytorch/pytorch:2.8.0-cuda12.8-cudnn9-runtime

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/data/models/hf \
    MODELSCOPE_CACHE=/data/models/modelscope

# ffmpeg: audio decode + silence detection.
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first for layer caching; models are NOT baked into the
# image, they download at first run into the /data/models volume.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/
COPY tests/ ./tests/

# Runs as root: on Windows/WSL2 bind mounts a non-root user frequently
# cannot write to ./output and ./models. The container maps no ports and
# only sees the three mounted directories, which limits the exposure.
# To run non-root anyway, uncomment `user:` in docker-compose.yml.
ENTRYPOINT ["python", "/app/src/align.py"]
CMD ["--help"]
