"""Fit Swift corrections inside a new, disposable calibrated overlay."""

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path
import re
import struct

from safetensors import safe_open
import torch

from correct_mxfp8 import correct, dequantize
from merge_swift import (EXPERT_COUNT, NVIDIA_SHARDS, PREFIX, attention_keys, merge,
                         read_json, shard_tensors, weight_map)

SPLITS = ("train", "selection", "check")


def down_scales(old, peaks, counts):
    """Cover new peaks and narrow extreme inherited ranges on well sampled routes."""
    if not (torch.isfinite(peaks).all() and (peaks >= 0).all() and (counts >= 0).all()):
        raise ValueError("invalid calibration statistics")
    # E2M1 and E4M3 saturate at 6 and 448. Power-of-two reductions preserve
    # the rounding grid for blocks in the normal range.
    limit = old * (448 * 6)
    ratio = (8 * peaks / limit).clamp(1 / 32, 1)
    reduced = old * torch.exp2(torch.ceil(ratio.log2()))
    selected = torch.where((counts >= 32) & (limit >= 4096), reduced, old)
    # Match CUDA scalar division by using the rounded FP32 reciprocal.
    return torch.maximum(selected, peaks * (1.0 / (448 * 6)))


def fit_attention(weight, samples, selection=None, check=None):
    if selection is None and check is None:
        if samples.shape != (8192, weight.shape[1]):
            raise ValueError("expected 8192 reference activations per projection")
        samples, selection, check = samples.split([4096, 2048, 2048])
    for batch in (samples, selection, check):
        if (batch is None or batch.ndim != 2 or not batch.shape[0]
                or batch.shape[1] != weight.shape[1] or not batch.is_floating_point()
                or not torch.isfinite(batch).all()):
            raise ValueError("expected nonempty finite reference activations matching the weight width")
    candidate = correct(weight, samples)
    before, after = (dequantize(t) - weight.float() for t in (weight, candidate))

    def error(diff, inputs):
        return (diff @ inputs.float().T).square().sum().item()

    keep = error(after, selection) < error(before, selection)
    return (candidate if keep else None, error(before, check),
            error(after if keep else before, check))


def validate_experts(stats, *, legacy):
    tokens = stats["tokens"]
    if (type(tokens) is not int or tokens < 1 or (legacy and tokens != 8192)
            or stats["expert_mode"] != "w4a16" or len(stats["layers"]) != 40):
        raise ValueError("expected a complete W4A16 reference")
    for layer, block in enumerate(stats["layers"]):
        rows = block["experts"]
        if (block["layer"] != layer or [r["expert"] for r in rows] != list(range(EXPERT_COUNT))
                or any(type(r["count"]) is not int or not 0 <= r["count"] <= tokens for r in rows)
                or sum(r["count"] for r in rows) != tokens * 8):
            raise ValueError(f"invalid expert routing at layer {layer}")
        if any(not math.isfinite(r["down_amax"]) or r["down_amax"] < 0 for r in rows):
            raise ValueError(f"invalid expert peak at layer {layer}")


def load_traces(stack, samples, keys):
    split = any((samples / name).exists() for name in SPLITS)
    paths = [samples / name for name in SPLITS] if split else [samples]
    stats = [read_json(path / "experts.json") for path in paths]
    if split:
        hashes = [trace.get("tokens_sha256", "") for trace in stats]
        if len(set(hashes)) != len(hashes) or any(
            not re.fullmatch(r"[a-f0-9]{64}", digest) for digest in hashes
        ):
            raise ValueError("calibration splits require distinct tokens_sha256 digests")
    activations = []
    for path, trace in zip(paths, stats, strict=True):
        validate_experts(trace, legacy=not split)
        handle = stack.enter_context(safe_open(path / "attention.safetensors", "pt"))
        if set(handle.keys()) != keys:
            raise ValueError("attention sample keys differ from the Swift projections")
        shapes = [handle.get_slice(key).get_shape() for key in keys]
        if any(len(shape) != 2 for shape in shapes):
            raise ValueError(f"expected attention matrices in {path}")
        rows = {shape[0] for shape in shapes}
        if len(rows) != 1 or not 1 <= next(iter(rows)) <= trace["tokens"]:
            raise ValueError(f"invalid attention row counts in {path}")
        activations.append(handle)
    return stats[0], activations


def update_scales(shards, stats):
    changed = 0
    for layer, block in enumerate(stats["layers"]):
        rows = block["experts"]
        entries = [shards[f"{PREFIX}layers.{layer}.mlp.experts.{i}.down_proj.input_scale"]
                   for i in range(EXPERT_COUNT)]
        old = []
        for file, tensor in entries:
            file.seek(tensor.offset)
            old.append(struct.unpack("<f", file.read(4))[0])
        scales = down_scales(torch.tensor(old), torch.tensor([r["down_amax"] for r in rows]),
                             torch.tensor([r["count"] for r in rows]))
        for prev, value, (file, tensor) in zip(old, scales.tolist(), entries, strict=True):
            if prev != value:
                file.seek(tensor.offset)
                file.write(struct.pack("<f", value))
                changed += 1
    return changed


def recalibrate(nvidia, swift, output, samples):
    index = weight_map(nvidia)
    keys = attention_keys()
    changed = 0
    before = after = 0.
    with ExitStack() as stack:
        stats, activations = load_traces(stack, samples, {k.removesuffix(".weight") for k in keys})
        merge(nvidia, swift, output, "calibrated")
        shards = {}
        for name in NVIDIA_SHARDS:
            path = output / name
            tensors = shard_tensors(path, {k for k, v in index.items() if v == name})
            file = stack.enter_context(path.open("r+b"))
            shards.update({key: (file, t) for key, t in tensors.items()})
        scales = update_scales(shards, stats)
        for key in sorted(keys):
            file, tensor = shards[key]
            file.seek(tensor.offset)
            data = bytearray(file.read(tensor.size))
            weight = torch.frombuffer(data, dtype=torch.bfloat16).reshape(tensor.shape).cuda()
            inputs = [trace.get_tensor(key.removesuffix(".weight")).cuda() for trace in activations]
            candidate, orig, adjusted = fit_attention(weight, *inputs)
            if candidate is not None:
                file.seek(tensor.offset)
                file.write(candidate.contiguous().cpu().view(torch.uint8).numpy().tobytes())
                changed += 1
            before += orig
            after += adjusted
    return {"down_scales": scales, "projections": changed,
            "projection_sse_before": before, "projection_sse_after": after}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("nvidia", "swift", "output", "samples"):
        parser.add_argument("--" + name, type=Path, required=True)
    print(json.dumps(recalibrate(**vars(parser.parse_args())), allow_nan=False))
