FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ARG HYPERFLARE_REPO=https://github.com/yatesdr/flare-local-inference.git
ARG HYPERFLARE_REV=02ba76299910
ARG RECIPES_REPO=https://github.com/nero-/hyperflare-recipes.git
ARG RECIPES_REV=3b19a3e0f1e3
ARG FLASHINFER_REV=6aff33c4a6

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH="/root/.cargo/bin:/usr/local/cuda/bin:${PATH}" \
    UV_PYTHON_PREFERENCE=only-system \
    HF_HUB_DISABLE_XET=1

RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build pkg-config protobuf-compiler \
      libssl-dev python3 python3-dev python3-venv liburing-dev \
      git curl ca-certificates clang libclang-dev zstd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable

WORKDIR /opt

# Clone pinned Hyperflare engine (PR #732) and recipes (PR #167)
RUN git clone --filter=blob:none "${HYPERFLARE_REPO}" /opt/hyperflare-inference \
    && git -C /opt/hyperflare-inference checkout "${HYPERFLARE_REV}" \
    && git clone --filter=blob:none "${RECIPES_REPO}" /opt/hyperflare-recipes \
    && git -C /opt/hyperflare-recipes checkout "${RECIPES_REV}"

# Build native Rust `flare` binary (Helios runtime, zero Python dependency at serve time)
COPY patches/flare_response_metrics.py /opt/patches/flare_response_metrics.py
RUN python3 /opt/patches/flare_response_metrics.py \
    && cargo build --release --manifest-path /opt/hyperflare-inference/flare-cli/Cargo.toml \
    && cp /opt/hyperflare-inference/flare-cli/target/release/flare /usr/local/bin/flare \
    && rm -rf /opt/hyperflare-inference/flare-cli/target /root/.cargo/registry /root/.cargo/git

# Point recipes at local hyperflare-inference (PR #732) and Qwen4-ready FlashInfer commit
RUN FLASHINFER_REV="${FLASHINFER_REV}" python3 - <<'PY'
import os, re
from pathlib import Path

fi_rev = os.environ["FLASHINFER_REV"]
fi_line = f'flashinfer-python = {{ git = "https://github.com/local-inference-lab/flashinfer.git", rev = "{fi_rev}" }}'

inf_pp = Path("/opt/hyperflare-inference/pyproject.toml")
inf_pp.write_text(re.sub(r'flashinfer-python\s*=\s*\{[^\n]+\}', fi_line, inf_pp.read_text()))

rec_pp = Path("/opt/hyperflare-recipes/pyproject.toml")
t = rec_pp.read_text()
t = re.sub(r'ignition\s*=\s*\{[^\n]+\}', 'ignition = { path = "/opt/hyperflare-inference", editable = true }', t)
t = re.sub(r'flashinfer-python\s*=\s*\{[^\n]+\}', fi_line, t)
rec_pp.write_text(t)
PY

# Sync Python preparation environment (PyTorch+cu132, FlashInfer/b12x, flare-heliopause, recipes)
WORKDIR /opt/hyperflare-recipes
RUN uv sync --no-install-project --extra test \
    && uv sync --extra test \
    && uv cache clean

ENV PATH="/opt/hyperflare-recipes/.venv/bin:${PATH}"
WORKDIR /opt/hyperflare-recipes
