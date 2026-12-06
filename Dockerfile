# syntax=docker/dockerfile:1

FROM nvidia/cuda:13.2.1-devel-ubuntu24.04 AS base

ENV DEBIAN_FRONTEND=noninteractive \
    CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:${PATH}" \
    UV_PYTHON_PREFERENCE=only-system \
    UV_LINK_MODE=copy \
    HF_HUB_DISABLE_XET=1

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    rm -f /etc/apt/apt.conf.d/docker-clean \
    && echo 'Binary::apt::APT::Keep-Downloaded-Packages "true";' > /etc/apt/apt.conf.d/keep-cache \
    && apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake ninja-build \
      python3 python3-dev python3-venv \
      git curl ca-certificates zstd

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /usr/local/bin/

WORKDIR /opt


FROM base AS rust-base

RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
      pkg-config protobuf-compiler libssl-dev liburing-dev \
      clang libclang-dev

ENV PATH="/root/.cargo/bin:${PATH}"

RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
      | sh -s -- -y --profile minimal --default-toolchain stable


FROM rust-base AS hyperflare-src

ARG HYPERFLARE_REPO=https://github.com/NVIDIA/hyperflare-inference.git
ARG HYPERFLARE_REV=20560244975e772ffc41d9a93ca3fcaf6e8276fd
ARG HYPERFLARE_PR736_REV=bb64202f99fad460208d372478cb7f27ef715170

COPY patches/inference_pr736_tests.patch /opt/patches/inference_pr736_tests.patch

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


FROM hyperflare-src AS heliopause-builder

# Prebuild the Rust/PyO3 flare-heliopause wheel so the final image needs no Rust toolchain
RUN --mount=type=cache,id=hyperflare-cargo-home,target=/cargo-cache,sharing=locked \
    --mount=type=cache,id=heliopause-target,target=/tmp/heliopause-target \
    --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    CARGO_HOME=/cargo-cache \
    CARGO_TARGET_DIR=/tmp/heliopause-target \
    uv build --wheel --out-dir /out/wheels /opt/hyperflare-inference/heliopause


FROM hyperflare-src AS flare-builder

COPY patches/flare_response_metrics.py /opt/patches/flare_response_metrics.py

# Build native Rust `flare` binary (Helios runtime, zero Python dependency at serve time)
RUN --mount=type=cache,id=hyperflare-cargo-home,target=/cargo-cache,sharing=locked \
    --mount=type=cache,id=flare-target,target=/tmp/flare-target \
    python3 /opt/patches/flare_response_metrics.py \
    && CARGO_HOME=/cargo-cache \
       CARGO_TARGET_DIR=/tmp/flare-target \
       cargo build --release --manifest-path /opt/hyperflare-inference/flare-cli/Cargo.toml \
    && install -Dm755 /tmp/flare-target/release/flare /out/flare


FROM base AS recipes-src

ARG RECIPES_REPO=https://github.com/local-inference-lab/hyperflare-recipes.git
ARG RECIPES_REV=ad286977fa7c2466c56d0861332a8215991173b7

# Clone Hyperflare recipes main (incl. merged #167, #160, #170/#203, #182, staged compile, packed verification)
RUN git clone --filter=blob:none "${RECIPES_REPO}" /opt/hyperflare-recipes \
    && cd /opt/hyperflare-recipes \
    && git checkout "${RECIPES_REV}"

ARG RECIPES_PR166_REV=0adbc868ec91c4d034205683116e3d521f8fdac1
ARG RECIPES_PR202_REV=a78d2b4c50a99d2b17eaf2910779673b6551300e

COPY patches/recipes_pr166_merge.patch /opt/patches/recipes_pr166_merge.patch

# Merge pinned PRs #166 (DFlash2 fusion + sparse top-k verify) and #202 (allow_pinned=True on retired transient pools)
RUN cd /opt/hyperflare-recipes \
    && git config user.name "build" && git config user.email "build@local" \
    && git fetch origin "${RECIPES_PR166_REV}" \
    && (git merge --no-commit FETCH_HEAD || true) \
    && git checkout HEAD -- hyperflare_recipes/recipes/qwen38/bootstrap.py \
    && git apply /opt/patches/recipes_pr166_merge.patch \
    && git add hyperflare_recipes/recipes/qwen38/bootstrap.py \
    && test -z "$(git diff --name-only --diff-filter=U)" \
    && git commit -m "Merge PR #166" \
    && git fetch origin "${RECIPES_PR202_REV}" \
    && git merge --no-edit FETCH_HEAD


FROM base AS final

# Copy only the Python preparation package from hyperflare-inference (no Rust sources or target artifacts)
COPY --from=hyperflare-src /opt/hyperflare-inference/pyproject.toml /opt/hyperflare-inference/LICENSE /opt/hyperflare-inference/NOTICE /opt/hyperflare-inference/
COPY --from=hyperflare-src /opt/hyperflare-inference/helios/licenses/PyTorch.txt /opt/hyperflare-inference/helios/licenses/PyTorch.txt
COPY --from=hyperflare-src /opt/hyperflare-inference/ignition /opt/hyperflare-inference/ignition

# Copy only dependency manifests from hyperflare-recipes first so code-only recipe changes keep the .venv layer cached
COPY --from=recipes-src /opt/hyperflare-recipes/pyproject.toml /opt/hyperflare-recipes/uv.lock /opt/hyperflare-recipes/

ARG FLASHINFER_REV=519d04bb32ce0dd8e866fc7051c8d4a95b7c94dc

# Point recipes at local ignition, prebuilt flare-heliopause wheel, and pinned FlashInfer main + PR #245
RUN --mount=type=bind,from=heliopause-builder,source=/out/wheels,target=/opt/wheels \
    FLASHINFER_REV="${FLASHINFER_REV}" python3 - <<'PY'
import os, re
from pathlib import Path

fi_rev = os.environ["FLASHINFER_REV"]
fi_line = f'flashinfer-python = {{ git = "https://github.com/local-inference-lab/flashinfer.git", rev = "{fi_rev}" }}'
wheels = sorted(Path("/opt/wheels").glob("flare_heliopause-*.whl"))
assert len(wheels) == 1, f"expected 1 flare-heliopause wheel, found {wheels}"
hp_line = f'flare-heliopause = {{ path = "{wheels[0]}" }}'

inf_pp = Path("/opt/hyperflare-inference/pyproject.toml")
t = inf_pp.read_text()
t = re.sub(r'flare-heliopause\s*=\s*\{[^\n]+\}', hp_line, t)
t = re.sub(r'flashinfer-python\s*=\s*\{[^\n]+\}', fi_line, t)
inf_pp.write_text(t)

rec_pp = Path("/opt/hyperflare-recipes/pyproject.toml")
t = rec_pp.read_text()
t = re.sub(r'ignition\s*=\s*\{[^\n]+\}', 'ignition = { path = "/opt/hyperflare-inference", editable = true }', t)
t = re.sub(r'flashinfer-python\s*=\s*\{[^\n]+\}', fi_line, t)
rec_pp.write_text(t)
PY

# Sync Python preparation dependencies (PyTorch+cu132, FlashInfer/b12x, prebuilt flare-heliopause, ignition)
WORKDIR /opt/hyperflare-recipes
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=bind,from=heliopause-builder,source=/out/wheels,target=/opt/wheels \
    uv sync --no-install-project --extra test

# Install hyperflare-recipes editably (kept editable for runtime patches like radixark_ple_scale.py)
COPY --from=recipes-src /opt/hyperflare-recipes/LICENSE /opt/hyperflare-recipes/NOTICE /opt/hyperflare-recipes/
COPY --from=recipes-src /opt/hyperflare-recipes/hyperflare_recipes /opt/hyperflare-recipes/hyperflare_recipes
RUN --mount=type=cache,id=uv-cache,target=/root/.cache/uv \
    --mount=type=bind,from=heliopause-builder,source=/out/wheels,target=/opt/wheels \
    uv sync --frozen --extra test

# Copy native Rust `flare` binary last so Rust-only changes never invalidate Python layers
COPY --from=flare-builder /out/flare /usr/local/bin/flare

ENV PATH="/opt/hyperflare-recipes/.venv/bin:${PATH}"
