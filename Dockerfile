FROM nvidia/cuda:13.2.1-devel-ubuntu24.04

ARG HYPERFLARE_REPO=https://github.com/NVIDIA/hyperflare-inference.git
ARG HYPERFLARE_REV=20560244975e772ffc41d9a93ca3fcaf6e8276fd
ARG HYPERFLARE_PR736_REV=bb64202f99fad460208d372478cb7f27ef715170

ARG RECIPES_REPO=https://github.com/local-inference-lab/hyperflare-recipes.git
ARG RECIPES_REV=ad286977fa7c2466c56d0861332a8215991173b7
ARG RECIPES_PR166_REV=0adbc868ec91c4d034205683116e3d521f8fdac1
ARG RECIPES_PR202_REV=a78d2b4c50a99d2b17eaf2910779673b6551300e

ARG FLASHINFER_REV=519d04bb32ce0dd8e866fc7051c8d4a95b7c94dc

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
COPY patches/flare_response_metrics.py /opt/patches/flare_response_metrics.py

# Clone Hyperflare main (incl. merged #757 cold-admission retry, #759 b12x device-constant allocator) and merge pinned PR #736 (VMM snapshot zeroing)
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

# Clone Hyperflare recipes main (incl. merged #167, #160, #170/#203, #182, staged compile, packed verification) and merge pinned PRs #166 (DFlash2 fusion + sparse top-k verify) and #202 (allow_pinned=True on retired transient pools)
RUN git clone --filter=blob:none "${RECIPES_REPO}" /opt/hyperflare-recipes \
    && cd /opt/hyperflare-recipes \
    && git config user.name "build" && git config user.email "build@local" \
    && git checkout "${RECIPES_REV}" \
    && git fetch origin "${RECIPES_PR166_REV}" \
    && (git merge --no-commit FETCH_HEAD || true) \
    && git checkout HEAD -- hyperflare_recipes/recipes/qwen38/bootstrap.py \
    && git apply /opt/patches/recipes_pr166_merge.patch \
    && git add hyperflare_recipes/recipes/qwen38/bootstrap.py \
    && test -z "$(git diff --name-only --diff-filter=U)" \
    && git commit -m "Merge PR #166" \
    && git fetch origin "${RECIPES_PR202_REV}" \
    && git merge --no-edit FETCH_HEAD

# Build native Rust `flare` binary (Helios runtime, zero Python dependency at serve time)
RUN python3 /opt/patches/flare_response_metrics.py \
    && cargo build --release --manifest-path /opt/hyperflare-inference/flare-cli/Cargo.toml \
    && cp /opt/hyperflare-inference/flare-cli/target/release/flare /usr/local/bin/flare \
    && rm -rf /opt/hyperflare-inference/flare-cli/target /root/.cargo/registry /root/.cargo/git

# Point recipes at local hyperflare-inference and pinned FlashInfer main + PR #245 (incl. #236 nvfp4_decode_tc OOB fix, #211 BF16 GEMV split-K, #241 SM120 decode MoE PDL, #245 bundle pickling)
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
