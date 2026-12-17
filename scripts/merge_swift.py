#!/usr/bin/env python3
"""Build a weight overlay for the NVIDIA or Swift Qwen4 checkpoint."""

import argparse
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import stat
import struct

PREFIX = "model.language_model."
INDEX = "model.safetensors.index.json"
TOKENIZER = ("tiktoken.model", "tokenizer_config.json", "tokenization_qwen4.py",
             "encoding_qwen4.py")
NVIDIA_SHARDS = {f"model-{i:05d}-of-00004.safetensors" for i in (2, 3, 4)}
LAYER_TYPES = ["linear_attention"] * 3 + ["full_attention"]
SWIFT_SHARDS = {"rest-000.safetensors", "rest-001.safetensors"}
PROJECTIONS = {
    "linear_attention": ("linear_attn", ("in_proj_qkv", "in_proj_z", "out_proj")),
    "full_attention": ("self_attn", ("q_proj", "k_proj", "v_proj", "o_proj")),
}
DTYPE_SIZE = {"BF16": 2, "F32": 4, "F8_E4M3": 1, "I64": 8, "U8": 1}
CHUNK = 8 * 1024 * 1024
EXPERT_COUNT = 256
NVIDIA_EXPERT_FIELDS = ("weight", "weight_scale", "weight_scale_2", "input_scale")
SWIFT_EXPERT_FIELDS = ("weight_packed", "weight_scale", "weight_global_scale")


@dataclass(frozen=True)
class Tensor:
    dtype: str
    shape: tuple[int, ...]
    offset: int
    size: int


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key {key}")
        result[key] = value
    return result


def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=unique_object)


def weight_map(root):
    index = read_json(root / INDEX)["weight_map"]
    for name in set(index.values()):
        if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*\.safetensors", name):
            raise ValueError(f"{root}: invalid shard name {name!r}")
    return index


def shard_tensors(path, expected_keys):
    if not stat.S_ISREG(path.lstat().st_mode):
        raise ValueError(f"{path}: expected a regular shard file")
    with path.open("rb") as stream:
        header_size, = struct.unpack("<Q", stream.read(8))
        if not 0 < header_size <= 100_000_000:
            raise ValueError(f"{path}: invalid header size {header_size}")
        header = json.loads(stream.read(header_size), object_pairs_hook=unique_object)
        payload_size = os.fstat(stream.fileno()).st_size - 8 - header_size
    header.pop("__metadata__", None)
    if header.keys() != expected_keys:
        raise ValueError(f"{path}: header keys do not match index")
    tensors = {}
    cursor = 0
    for name, info in sorted(header.items(), key=lambda item: item[1]["data_offsets"]):
        dtype = info["dtype"]
        shape = info["shape"]
        start, end = info["data_offsets"]
        if (type(start) is not int or type(end) is not int
                or not isinstance(shape, list)
                or any(type(dim) is not int or dim < 0 for dim in shape)
                or dtype not in DTYPE_SIZE or start != cursor or end > payload_size
                or end - start != math.prod(shape) * DTYPE_SIZE[dtype]):
            raise ValueError(f"{path}: invalid tensor geometry for {name}")
        tensors[name] = Tensor(dtype, tuple(shape), 8 + header_size + start, end - start)
        cursor = end
    if cursor != payload_size:
        raise ValueError(f"{path}: header does not cover payload")
    return tensors


def attention_keys():
    keys = set()
    for layer, kind in enumerate(LAYER_TYPES * 10):
        module, projections = PROJECTIONS[kind]
        for projection in projections:
            keys.add(f"{PREFIX}layers.{layer}.{module}.{projection}.weight")
    return keys


def expert_layout(config, nvidia_index, swift_index):
    hidden, expert = config["hidden_size"], config["moe_intermediate_size"]
    if config["num_experts"] != EXPERT_COUNT or any(
        type(dim) is not int or dim <= 0 or dim % 16 for dim in (hidden, expert)
    ):
        raise ValueError("incompatible Qwen4 routed expert configuration")
    layout = {
        f"{PREFIX}layers.{layer}.mlp.experts.{expert_id}.{projection}_proj":
            (expert, hidden) if projection != "down" else (hidden, expert)
        for layer in range(40)
        for expert_id in range(EXPERT_COUNT)
        for projection in ("gate", "up", "down")
    }
    key_sets = []
    for fields, index in ((NVIDIA_EXPERT_FIELDS, nvidia_index), (SWIFT_EXPERT_FIELDS, swift_index)):
        expected = {f"{stem}.{field}" for stem in layout for field in fields}
        found = {key for key in index if key.startswith(f"{PREFIX}layers.")
                 and ".mlp.experts." in key}
        if expected != found:
            missing = sorted(expected - found)
            extra = sorted(found - expected)
            raise ValueError(f"unexpected expert tensor keys: missing {missing[:1]}, extra {extra[:1]}")
        key_sets.append(expected)
    return layout, *key_sets


def positive_scalar(stream, tensor, shape, key):
    if tensor.dtype != "F32" or tensor.shape != shape:
        raise ValueError(f"invalid expert scale geometry for {key}")
    stream.seek(tensor.offset)
    value, = struct.unpack("<f", stream.read(4))
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"expert scale must be positive and finite: {key}")
    return value


def add_experts(groups, layout, base_root, donor_root, base_index, donor_index,
                base_headers, donor_headers):
    max_error = 0.0
    with ExitStack() as stack:
        base_files = {name: stack.enter_context((base_root / name).open("rb"))
                      for name in base_headers}
        donor_files = {name: stack.enter_context((donor_root / name).open("rb"))
                       for name in donor_headers}
        for stem, (rows, cols) in layout.items():
            base = {field: base_headers[base_index[f"{stem}.{field}"]][f"{stem}.{field}"]
                    for field in NVIDIA_EXPERT_FIELDS}
            donor = {field: donor_headers[donor_index[f"{stem}.{field}"]][f"{stem}.{field}"]
                     for field in SWIFT_EXPERT_FIELDS}
            for dest, source, dtype, shape in (
                ("weight", "weight_packed", "U8", (rows, cols // 2)),
                ("weight_scale", "weight_scale", "F8_E4M3", (rows, cols // 16)),
            ):
                if any(tensor.dtype != dtype or tensor.shape != shape
                       for tensor in (base[dest], donor[source])):
                    raise ValueError(f"invalid expert tensor geometry for {stem}.{dest}")
                groups[base_index[f"{stem}.{dest}"]].append(
                    (donor_index[f"{stem}.{source}"], base[dest], donor[source])
                )
            input_key, second_key, global_key = (
                f"{stem}.{field}" for field in ("input_scale", "weight_scale_2", "weight_global_scale")
            )
            positive_scalar(base_files[base_index[input_key]], base["input_scale"], (), input_key)
            second = positive_scalar(base_files[base_index[second_key]], base["weight_scale_2"],
                                     (), second_key)
            global_scale = positive_scalar(donor_files[donor_index[global_key]],
                                           donor["weight_global_scale"], (1,), global_key)
            error = abs(second * global_scale - 1.0)
            if error > 1e-6:
                raise ValueError(f"incompatible expert global scales for {stem}: error {error:.8g}")
            max_error = max(max_error, error)
    return {"expert_projections": len(layout), "max_global_scale_error": max_error}


def plan_overlay(nvidia, swift, mode, attention_weights=None):
    base_config, donor_config = (read_json(root / "config.json")["text_config"]
                                 for root in (nvidia, swift))
    donor_config.pop("ple_embedding_dtype", None)
    if (base_config != donor_config or base_config["num_hidden_layers"] != 40
            or base_config["layer_types"] != LAYER_TYPES * 10):
        raise ValueError("incompatible Qwen4 text configuration")

    tokenizer_hashes = {}
    for name in TOKENIZER:
        base = (nvidia / name).read_bytes()
        if base != (swift / name).read_bytes():
            raise ValueError(f"tokenizer mismatch for {name}")
        tokenizer_hashes[name] = hashlib.sha256(base).hexdigest()

    if attention_weights is not None and mode != "attention":
        raise ValueError("--attention-weights is only supported with --mode attention")

    nvidia_index, swift_index = map(weight_map, (nvidia, swift))
    keys = attention_keys()
    for root, index, allowed in ((nvidia, nvidia_index, NVIDIA_SHARDS),
                                 (swift, swift_index, SWIFT_SHARDS)):
        if not keys <= index.keys():
            raise ValueError(f"{root}: missing attention projection keys")
        shards = {index[key] for key in keys}
        if shards != allowed:
            raise ValueError(f"{root}: unexpected attention shards: {sorted(shards)}")

    nvidia_keys, swift_keys = keys, keys
    if mode == "calibrated":
        layout, nvidia_experts, swift_experts = expert_layout(base_config, nvidia_index, swift_index)
        nvidia_keys = keys | nvidia_experts
        swift_keys = keys | swift_experts
        if {nvidia_index[key] for key in nvidia_keys} != NVIDIA_SHARDS:
            raise ValueError("unexpected NVIDIA expert shards")
    sources = [(nvidia, nvidia_index, nvidia_keys), (swift, swift_index, swift_keys)]
    if mode == "reverse":
        sources.reverse()
    (base_root, base_index, _), (donor_root, donor_index, _) = sources
    headers = []
    for root, index, selected in sources:
        selected_files = {index[key] for key in selected}
        by_file = defaultdict(set)
        for key, shard in index.items():
            if shard in selected_files:
                by_file[shard].add(key)
        headers.append({shard: shard_tensors(root / shard, names)
                        for shard, names in by_file.items()})
    base_headers, donor_headers = headers

    override_file = None
    override_tensors = None
    if attention_weights is not None:
        override_file = attention_weights.resolve(strict=True)
        override_tensors = shard_tensors(override_file, keys)

    groups = defaultdict(list)
    for key in sorted(keys):
        base_file = base_index[key]
        base = base_headers[base_file][key]
        if override_tensors is not None:
            donor_path = override_file
            donor = override_tensors[key]
        else:
            donor_file = donor_index[key]
            donor_path = donor_root / donor_file
            donor = donor_headers[donor_file][key]
        if (base.dtype != "BF16" or donor.dtype != "BF16" or base.shape != donor.shape
                or base.size != donor.size or not base.size):
            raise ValueError(f"incompatible BF16 tensor {key}")
        groups[base_file].append((donor_path, base, donor))
    metadata = {"tokenizer_sha256": tokenizer_hashes}
    if override_file is not None:
        metadata["attention_weights"] = str(override_file)
    if mode == "calibrated":
        expert_groups = defaultdict(list)
        metadata.update(add_experts(expert_groups, layout, base_root, donor_root, base_index, donor_index,
                                    base_headers, donor_headers))
        for shard_name, rows in expert_groups.items():
            for donor_file, base_t, donor_t in rows:
                groups[shard_name].append((donor_root / donor_file, base_t, donor_t))
    return base_root, donor_root, groups, metadata


def apply_shard(base, patched, ranges, donors):
    shutil.copyfile(base, patched)
    changed_tensors = 0
    replaced_bytes = 0
    with patched.open("r+b") as output:
        for donor_file, base_tensor, donor_tensor in sorted(ranges, key=lambda row: row[1].offset):
            donor = donors[donor_file]
            donor.seek(donor_tensor.offset)
            output.seek(base_tensor.offset)
            remaining = base_tensor.size
            changed = False
            while remaining:
                nbytes = min(CHUNK, remaining)
                data = donor.read(nbytes)
                previous = output.read(nbytes)
                if len(data) != nbytes or len(previous) != nbytes:
                    raise ValueError(f"short tensor read from {donor.name} or {patched.name}")
                if data != previous:
                    output.seek(-nbytes, os.SEEK_CUR)
                    output.write(data)
                    changed = True
                remaining -= nbytes
            if changed:
                changed_tensors += 1
                replaced_bytes += base_tensor.size
        output.flush()
        os.fsync(output.fileno())
        output.seek(0)
        digest = hashlib.sha256()
        while chunk := output.read(CHUNK):
            digest.update(chunk)
    return {"changed_tensors": changed_tensors, "changed_tensor_bytes": replaced_bytes,
            "sha256": digest.hexdigest()}


def merge(nvidia, swift, output, mode, dry_run=False, attention_weights=None):
    nvidia, swift, output = (path.resolve(strict=True) for path in (nvidia, swift, output))
    if nvidia == swift or output.is_relative_to(nvidia) or output.is_relative_to(swift):
        raise ValueError("output must be outside both source directories")
    if any(output.iterdir()):
        raise ValueError(f"output directory must be empty: {output}")

    base_root, donor_root, groups, metadata = plan_overlay(
        nvidia, swift, mode, attention_weights=attention_weights
    )
    report = {
        "mode": mode, "nvidia": str(nvidia), "swift": str(swift), "output": str(output),
        "base": str(base_root), "donor": str(donor_root), "dry_run": dry_run, **metadata,
        "shards": {name: {"selected_tensors": len(ranges),
                          "selected_bytes": sum(base.size for _, base, _ in ranges)}
                   for name, ranges in sorted(groups.items())},
    }
    if dry_run:
        return report

    required = sum((base_root / name).stat().st_size for name in groups)
    if shutil.disk_usage(output).free < required:
        raise ValueError(f"need {required:,} free bytes in {output} for temporary shards")

    with ExitStack() as stack:
        staging = output / ".merge-swift"
        staging.mkdir()
        stack.callback(shutil.rmtree, staging)
        if set(output.iterdir()) != {staging}:
            raise ValueError(f"output directory must be empty: {output}")
        donor_paths = {path for ranges in groups.values() for path, _, _ in ranges}
        donors = {path: stack.enter_context(path.open("rb")) for path in donor_paths}
        for name, summary in report["shards"].items():
            summary.update(apply_shard(base_root / name, staging / name, groups[name], donors))
        published = []
        try:
            for name, summary in report["shards"].items():
                if not summary["changed_tensors"]:
                    continue
                os.link(staging / name, output / name)
                published.append(output / name)
        except OSError:
            for path in published:
                path.unlink()
            raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nvidia", required=True, type=Path)
    parser.add_argument("--swift", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="existing empty directory")
    parser.add_argument("--mode", required=True, choices=("attention", "reverse", "calibrated"),
                        help="copy attention into NVIDIA or Swift, or copy Swift experts into calibrated NVIDIA")
    parser.add_argument("--attention-weights", type=Path, default=None,
                        help="optional single safetensors file supplying all 130 BF16 attention weights (mode=attention only)")
    parser.add_argument("--dry-run", action="store_true", help="validate and report without copying")
    args = parser.parse_args()
    try:
        report = merge(args.nvidia, args.swift, args.output, args.mode, args.dry_run,
                       attention_weights=args.attention_weights)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, struct.error) as error:
        parser.exit(1, f"merge_swift: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
