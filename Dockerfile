# EZ-VC RunPod Serverless image.
# Base: RunPod's PyTorch 2.4.0 / CUDA 12.4 image — matches the working Pod env.
FROM runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    HF_HOME=/runpod-volume/hf_cache

# System deps. sentencepiece needs cmake/protobuf at build time. ffmpeg for audio I/O.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential cmake pkg-config \
        libprotobuf-dev protobuf-compiler \
        libsndfile1 ffmpeg \
        ca-certificates curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone EZ-VC fork (BigVGAN submodule recursively).
# If you have your own fork, change the URL.
ARG EZ_VC_REPO=https://github.com/EZ-VC/EZ-VC.git
RUN git clone --recursive ${EZ_VC_REPO} /app/ez-vc

WORKDIR /app/ez-vc

# Install order matters — locked from the working Pod recipe:
#   1. transformers/tokenizers BEFORE the editable install (avoids torch 2.4 + transformers 4.50 infer_schema crash)
#   2. editable install of f5-tts
#   3. espnet ssl branch (XEUS)
#   4. force-reinstall numpy 1.26.4 LAST (espnet downgrades it)
RUN pip install --upgrade pip && \
    pip install sentencepiece && \
    pip install 'transformers<4.50' 'tokenizers<0.20' && \
    pip install -e . && \
    pip install 'espnet @ git+https://github.com/wanchichen/espnet.git@ssl' && \
    pip install --force-reinstall 'numpy==1.26.4' && \
    pip install runpod==1.7.7 soundfile librosa

# Copy the serverless handler into the image.
COPY handler.py /app/handler.py

# utils_xeus.py opens "xeus/char_map.json" with a relative path at import time —
# the handler chdirs here before importing, but setting WORKDIR helps if you exec into the container.
WORKDIR /app/ez-vc/src/f5_tts/infer

CMD ["python", "/app/handler.py"]
