#!/usr/bin/env bash

source "/workspace/SemanticAnon/.venv/bin/activate"

export LD_LIBRARY_PATH="/workspace/SemanticAnon/.venv/lib/python3.11/site-packages/nvidia/cublas/lib:/workspace/SemanticAnon/.venv/lib/python3.11/site-packages/nvidia/cudnn/lib:/workspace/SemanticAnon/.venv/lib/python3.11/site-packages/nvidia/cuda_runtime/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Keep temporary caches on ephemeral container storage.
export XDG_CACHE_HOME="/root/.cache"
export UV_CACHE_DIR="/root/.cache/uv"
export PIP_CACHE_DIR="/root/.cache/pip"
export HF_HOME="/root/.cache/huggingface"
export TORCH_HOME="/root/.cache/torch"
export HF_HOME="/root/.cache/huggingface"
export HUGGINGFACE_HUB_CACHE="/root/.cache/huggingface/hub"
export TRANSFORMERS_CACHE="/root/.cache/huggingface/hub"

# uv executable.
export PATH="/root/.local/bin:$PATH"
