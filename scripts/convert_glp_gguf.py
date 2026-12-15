#!/usr/bin/env python3
"""Download and/or convert a GLP v1 control-vector GGUF into a Hyperflare safetensors sidecar.

Designed for msuiche/Qwen4-35B-A3B-msuiche-cyber-GLP-L39 (qwen4-perlayer-glp.gguf) and any compatible
GLP spec v1 rank-1 projective control vector targeting Qwen4's 8192-d
residual_stream_post_layer hook.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import struct
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

_DIR_RE = re.compile(r"^direction\.([0-9]+)$")

# GGML tensor element types we support for control vectors.
_GGML_TYPE_F32 = 0
_GGML_TYPE_F16 = 1
_GGML_TYPE_BF16 = 30


def _read_u32(buf: memoryview, off: int) -> tuple[int, int]:
    return struct.unpack_from("<I", buf, off)[0], off + 4


def _read_u64(buf: memoryview, off: int) -> tuple[int, int]:
    return struct.unpack_from("<Q", buf, off)[0], off + 8


def _read_str(buf: memoryview, off: int) -> tuple[str, int]:
    n, off = _read_u64(buf, off)
    return bytes(buf[off : off + n]).decode("utf-8"), off + n


def _read_val(buf: memoryview, off: int, vtype: int):
    if vtype == 0:
        return struct.unpack_from("<B", buf, off)[0], off + 1
    if vtype == 1:
        return struct.unpack_from("<b", buf, off)[0], off + 1
    if vtype == 2:
        return struct.unpack_from("<H", buf, off)[0], off + 2
    if vtype == 3:
        return struct.unpack_from("<h", buf, off)[0], off + 2
    if vtype == 4:
        return struct.unpack_from("<I", buf, off)[0], off + 4
    if vtype == 5:
        return struct.unpack_from("<i", buf, off)[0], off + 4
    if vtype == 6:
        return struct.unpack_from("<f", buf, off)[0], off + 4
    if vtype == 7:
        return bool(buf[off]), off + 1
    if vtype == 8:
        return _read_str(buf, off)
    if vtype == 9:
        elem_type, count = struct.unpack_from("<IQ", buf, off)
        off += 12
        values = []
        for _ in range(count):
            val, off = _read_val(buf, off, elem_type)
            values.append(val)
        return values, off
    if vtype == 10:
        return struct.unpack_from("<Q", buf, off)[0], off + 8
    if vtype == 11:
        return struct.unpack_from("<q", buf, off)[0], off + 8
    if vtype == 12:
        return struct.unpack_from("<d", buf, off)[0], off + 8
    raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")


def parse_gguf(path: Path) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    raw = path.read_bytes()
    buf = memoryview(raw)
    if bytes(buf[:4]) != b"GGUF":
        raise ValueError(f"{path} is not a GGUF file")
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", buf, 4)
    if version not in (2, 3):
        raise ValueError(f"Unsupported GGUF version {version} in {path}")
    off = 24

    metadata: dict[str, object] = {}
    for _ in range(n_kv):
        key, off = _read_str(buf, off)
        vtype, off = _read_u32(buf, off)
        val, off = _read_val(buf, off, vtype)
        metadata[key] = val

    tensor_infos: list[tuple[str, tuple[int, ...], int, int]] = []
    for _ in range(n_tensors):
        name, off = _read_str(buf, off)
        ndims, off = _read_u32(buf, off)
        dims = tuple(struct.unpack_from(f"<{ndims}Q", buf, off))
        off += 8 * ndims
        ttype, toff = struct.unpack_from("<IQ", buf, off)
        off += 12
        tensor_infos.append((name, dims, ttype, toff))

    alignment = int(metadata.get("general.alignment", 32))
    data_start = ((off + alignment - 1) // alignment) * alignment

    tensors: dict[str, torch.Tensor] = {}
    for name, dims, ttype, toff in tensor_infos:
        numel = math.prod(dims)
        start = data_start + toff
        if ttype == _GGML_TYPE_F32:
            nbytes = numel * 4
            t = torch.frombuffer(bytearray(raw[start : start + nbytes]), dtype=torch.float32)
        elif ttype == _GGML_TYPE_F16:
            nbytes = numel * 2
            t = torch.frombuffer(bytearray(raw[start : start + nbytes]), dtype=torch.float16).float()
        elif ttype == _GGML_TYPE_BF16:
            nbytes = numel * 2
            t = torch.frombuffer(bytearray(raw[start : start + nbytes]), dtype=torch.bfloat16).float()
        else:
            raise ValueError(f"Unsupported GGML tensor dtype {ttype} for {name!r}")
        tensors[name] = t.reshape(dims).clone()

    return metadata, tensors


def convert_glp_gguf(
    gguf_path: Path,
    out_path: Path,
    *,
    expected_width: int = 8192,
    strength: float = 1.0,
    expected_sha256: str | None = None,
) -> None:
    if not gguf_path.is_file():
        raise FileNotFoundError(f"GLP GGUF not found: {gguf_path}")
    if not math.isfinite(strength) or strength <= 0.0:
        raise ValueError(f"strength must be finite and positive (got {strength})")

    file_sha256 = hashlib.sha256(gguf_path.read_bytes()).hexdigest()
    if expected_sha256 and file_sha256 != expected_sha256.lower():
        raise ValueError(
            f"SHA-256 mismatch for {gguf_path}: expected {expected_sha256}, got {file_sha256}"
        )

    metadata, tensors = parse_gguf(gguf_path)

    arch = metadata.get("general.architecture")
    if arch != "controlvector":
        raise ValueError(f"Expected general.architecture='controlvector', got {arch!r}")

    hook = metadata.get("glp.hook_point")
    if hook is not None and hook != "residual_stream_post_layer":
        raise ValueError(
            f"Unsupported glp.hook_point={hook!r}; expected 'residual_stream_post_layer'"
        )
    mode = metadata.get("glp.mode")
    if mode is not None and mode != "project":
        raise ValueError(f"Unsupported glp.mode={mode!r}; expected 'project'")

    out_tensors: dict[str, torch.Tensor] = {}
    layers_found: list[int] = []
    for name, vec in sorted(tensors.items()):
        m = _DIR_RE.match(name)
        if m is None:
            raise ValueError(f"Unexpected tensor {name!r} in GLP GGUF (expected direction.<layer>)")
        layer = int(m.group(1))
        if vec.shape != (expected_width,):
            raise ValueError(
                f"{name} has shape {tuple(vec.shape)}; expected ({expected_width},)"
            )
        vec_f32 = vec.float().contiguous()
        if not bool(torch.isfinite(vec_f32).all()):
            raise ValueError(f"{name} contains non-finite values")
        norm = float(vec_f32.norm().item())
        if abs(norm - 1.0) >= 2e-3:
            raise ValueError(f"{name} must be unit-norm (got {norm:.6f})")
        out_tensors[f"layers.{layer}.direction"] = vec_f32
        out_tensors[f"layers.{layer}.strength"] = torch.tensor(strength, dtype=torch.float32)
        layers_found.append(layer)

    if not layers_found:
        raise ValueError(f"No direction.<layer> tensors found in {gguf_path}")

    layers_found.sort()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_file(
        out_tensors,
        str(out_path),
        metadata={
            "format": "hyperflare.qwen4.residual_post_layer.v1",
            "source_gguf": gguf_path.name,
            "source_gguf_sha256": file_sha256,
            "glp_spec_version": str(metadata.get("glp.spec_version", "")),
            "glp_hook_point": str(hook or "residual_stream_post_layer"),
            "glp_content_sha256": str(metadata.get("glp.content_sha256", "")),
            "layers": ",".join(str(i) for i in layers_found),
        },
    )
    print(
        f"Converted {gguf_path.name} -> {out_path} "
        f"({len(layers_found)} layers: {layers_found[0]}..{layers_found[-1]}, "
        f"width={expected_width}, strength={strength})"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gguf", type=Path, help="Local GLP GGUF file to convert")
    ap.add_argument("--repo", help="Hugging Face repo to download GLP GGUF from")
    ap.add_argument("--revision", help="Pinned Hugging Face revision SHA")
    ap.add_argument("--filename", default="qwen4-perlayer-glp.gguf", help="GGUF filename in HF repo")
    ap.add_argument("--download-dir", type=Path, help="Directory for downloaded GGUF")
    ap.add_argument("--output", type=Path, required=True, help="Output .safetensors sidecar path")
    ap.add_argument("--width", type=int, default=8192, help="Expected residual vector width")
    ap.add_argument("--strength", type=float, default=1.0, help="Per-layer base strength multiplier")
    ap.add_argument("--sha256", help="Optional expected SHA-256 of the source GGUF")
    args = ap.parse_args()

    gguf_path = args.gguf
    if gguf_path is None:
        if not (args.repo and args.revision and args.download_dir):
            ap.error("Provide either --gguf or all of --repo, --revision, and --download-dir")
        from huggingface_hub import hf_hub_download

        args.download_dir.mkdir(parents=True, exist_ok=True)
        gguf_path = Path(
            hf_hub_download(
                repo_id=args.repo,
                revision=args.revision,
                filename=args.filename,
                local_dir=str(args.download_dir),
            )
        )

    convert_glp_gguf(
        gguf_path,
        args.output,
        expected_width=args.width,
        strength=args.strength,
        expected_sha256=args.sha256,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
