FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ARG HYPERFLARE_REPO=https://github.com/NVIDIA/hyperflare-inference.git
ARG HYPERFLARE_REV=7e8da3b6503e103d7f388d4e15e7f0bd6e1fb91d
ARG HYPERFLARE_PR736_REV=644d34ddf79097401855fbecdf89aaefb94ae4ef

ARG RECIPES_REPO=https://github.com/local-inference-lab/hyperflare-recipes.git
ARG RECIPES_PR167_REV=3b19a3e0f1e3eeaca9f09891a90a267f3245867b
ARG RECIPES_PR160_REV=08435fcecad3e8ca3d0da571feed043bdf224538
ARG RECIPES_PR166_REV=1ded66db0beb852855ef7ffde49e85be0892e42c
ARG RECIPES_PR170_REV=a81105a508abf1e14c3bd4227db6e14bc46f0308

ARG FLASHINFER_REV=fe69d2ee71ad54f5e49baf80dc58481642381a71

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

COPY patches/inference_pr736_tests.patch /opt/patches/inference_pr736_tests.patch
COPY patches/recipes_pr166_merge.patch /opt/patches/recipes_pr166_merge.patch
COPY patches/recipes_pr170_kimi3.patch /opt/patches/recipes_pr170_kimi3.patch
COPY patches/flare_response_metrics.py /opt/patches/flare_response_metrics.py

# Clone Hyperflare main (v0.6.2 + PRs #732, #734, #742, #746, #749) and merge pinned PR #736 (VMM snapshot zeroing)
RUN git clone --filter=blob:none "${HYPERFLARE_REPO}" /opt/hyperflare-inference \
    && cd /opt/hyperflare-inference \
    && git config user.name "build" && git config user.email "build@local" \
    && git checkout "${HYPERFLARE_REV}" \
    && git fetch origin "${HYPERFLARE_PR736_REV}" \
    && (git merge --no-commit FETCH_HEAD || true) \
    && git checkout --ours -- helios/src/server/runtime/phase_tests.rs \
    && git apply /opt/patches/inference_pr736_tests.patch \
    && git add helios/src/server/runtime/phase_tests.rs \
    && test -z "$(git diff --name-only --diff-filter=U)" \
    && git commit -m "Merge PR #736"

# Clone Hyperflare recipes PR #167 (Qwen4-35B) and merge pinned PRs #160 (SM120 prefill), #166 (DFlash2 fusion + M-RoPE), #170 (SM120 PDL HC + GDN)
RUN git clone --filter=blob:none "${RECIPES_REPO}" /opt/hyperflare-recipes \
    && cd /opt/hyperflare-recipes \
    && git config user.name "build" && git config user.email "build@local" \
    && git fetch origin "${RECIPES_PR167_REV}" \
    && git checkout FETCH_HEAD \
    && git fetch origin "${RECIPES_PR160_REV}" \
    && git merge --no-edit FETCH_HEAD \
    && git fetch origin "${RECIPES_PR166_REV}" \
    && (git merge --no-commit FETCH_HEAD || true) \
    && git checkout HEAD -- \
         hyperflare_recipes/components/dflash2_geometry.py \
         hyperflare_recipes/recipes/qwen38/bootstrap.py \
         hyperflare_recipes/recipes/qwen38/recipe.py \
         hyperflare_recipes/recipes/qwen38/draft_config.py \
    && git apply /opt/patches/recipes_pr166_merge.patch \
    && git add \
         hyperflare_recipes/components/dflash2_geometry.py \
         hyperflare_recipes/recipes/qwen38/bootstrap.py \
         hyperflare_recipes/recipes/qwen38/recipe.py \
         hyperflare_recipes/recipes/qwen38/draft_config.py \
    && test -z "$(git diff --name-only --diff-filter=U)" \
    && git commit -m "Merge PR #166" \
    && git fetch origin "${RECIPES_PR170_REV}" \
    && (git merge --no-commit FETCH_HEAD || true) \
    && git checkout HEAD -- hyperflare_recipes/recipes/kimi3/bootstrap.py \
    && git apply /opt/patches/recipes_pr170_kimi3.patch \
    && git add hyperflare_recipes/recipes/kimi3/bootstrap.py \
    && test -z "$(git diff --name-only --diff-filter=U)" \
    && git commit -m "Merge PR #170"

# Build native Rust `flare` binary (Helios runtime, zero Python dependency at serve time)
RUN python3 /opt/patches/flare_response_metrics.py \
    && cargo build --release --manifest-path /opt/hyperflare-inference/flare-cli/Cargo.toml \
    && cp /opt/hyperflare-inference/flare-cli/target/release/flare /usr/local/bin/flare \
    && rm -rf /opt/hyperflare-inference/flare-cli/target /root/.cargo/registry /root/.cargo/git

# Point recipes at local hyperflare-inference and pinned FlashInfer main (#230/#218/#214)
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
