#!/usr/bin/env python3
"""Collect activation statistics from the pinned Hyperflare Qwen4 reference."""

import argparse
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

from safetensors import safe_open
from safetensors.torch import save_file
import torch
import torch.nn.functional as F

from hyperflare_recipes.recipes.qwen38.checkpoint import inspect_qwen38_checkpoint
from hyperflare_recipes.recipes.qwen38.checkpoint_schema import PLE_PREFIX, TEXT_PREFIX
from hyperflare_recipes.reference.qwen38_decoder import CanonicalTextReference
from hyperflare_recipes.reference.qwen38_quant import (
    CheckpointTensors,
    _FP4_VALUES,
    _nvfp4_activation_unscaled,
)


ATTENTION = {
    "linear_attn": ("in_proj_qkv", "in_proj_z", "out_proj"),
    "self_attn": ("q_proj", "k_proj", "v_proj", "o_proj"),
}


class MappedCheckpoint(CheckpointTensors):
    """Expose read-only mapped tensors so PLE can gather sparse rows on the CPU."""

    def mapped(self, name):
        shard = self.manifest.tensors[name].shard
        if shard not in self._files:
            self._files[shard] = self._stack.enter_context(
                safe_open(self.manifest.snapshot / shard, framework="pt", device="cpu")
            )
        return self._files[shard].get_tensor(name)


def unpack_nvfp4(packed, scales, lut):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2).long()
    return (lut[codes].unflatten(-1, (-1, 16)) * scales[..., None]).flatten(-2)


class PleRows(torch.nn.Module):
    def __init__(self, owner):
        super().__init__()
        self.owner = owner
        self.register_buffer("weight", torch.empty(0, device="meta"))

    def forward(self, ids):
        reader = self.owner.reader
        geometry = self.owner.manifest.geometry
        prefix = f"{PLE_PREFIX}.ngram_embedding"
        rows = geometry.ple_rows_per_plane
        unique, inverse = ids.cpu().flatten().unique(sorted=True, return_inverse=True)
        planes, counts = (unique // rows).unique_consecutive(return_counts=True)
        fp8 = f"{prefix}.weight_scale" in self.owner.manifest.tensors
        weights, scales = [], []
        for plane, group in zip(planes.tolist(), unique.split(counts.tolist()), strict=True):
            stem = f"{prefix}.shard_{plane}"
            local = group % rows
            weight_bytes = reader.mapped(f"{stem}.weight").view(torch.uint8)
            weights.append(weight_bytes.index_select(0, local))
            if not fp8:
                scale_bytes = reader.mapped(f"{stem}.weight_scale").view(torch.uint8)
                scales.append(scale_bytes.index_select(0, local))
        weight = torch.cat(weights).to(ids.device)
        if fp8:
            global_scale = reader.mapped(f"{prefix}.weight_scale").to(ids.device, torch.bfloat16)
            decoded = weight.view(torch.float8_e4m3fn).to(torch.bfloat16) * global_scale
        else:
            block_scale = torch.cat(scales).view(torch.float8_e4m3fn).to(ids.device).float()
            global_scale = reader.mapped(f"{prefix}.weight_scale_2").to(ids.device)
            lut = torch.tensor(_FP4_VALUES, device=ids.device)
            decoded = (unpack_nvfp4(weight, block_scale, lut) * global_scale).to(torch.bfloat16)
        return decoded[inverse.to(ids.device)].reshape(*ids.shape, geometry.ple_embedding_width)


def fp32_mm(source, weight):
    # E2M1 × E4M3 products fit exactly in BF16 before the checkpoint's global scale.
    if source.is_cuda:
        return torch.mm(source, weight.T, out_dtype=torch.float32)
    return source.float() @ weight.float().T


class RoutedExperts(torch.nn.Module):
    def __init__(self, reference, layer, mode, sample_rows):
        super().__init__()
        geometry = reference.manifest.geometry
        self.reader = reference.reader
        self.prefix = f"{TEXT_PREFIX}.layers.{layer}.mlp.experts"
        self.mode = mode
        self.weights = {}
        self.valid = None
        self.counts = [0] * geometry.num_experts
        self.lut = torch.tensor(_FP4_VALUES, dtype=torch.bfloat16, device=reference.device)
        shapes = (geometry.num_experts, sample_rows)
        self.maxima = torch.zeros((geometry.num_experts, 2), device=reference.device)
        self.priorities = torch.full(shapes, torch.inf, device=reference.device)
        self.gate_up = torch.zeros((*shapes, geometry.hidden_size), dtype=torch.bfloat16,
                                   device=reference.device)
        self.down = torch.zeros((*shapes, geometry.moe_intermediate_size), dtype=torch.bfloat16,
                                device=reference.device)
        self.rng = torch.Generator(device=reference.device).manual_seed(layer)

    def load(self, expert, projection):
        key = (expert, projection)
        if key not in self.weights:
            stem = f"{self.prefix}.{expert}.{projection}_proj"
            device = self.lut.device
            packed = self.reader.mapped(f"{stem}.weight").to(device)
            scales = self.reader.mapped(f"{stem}.weight_scale").to(device).to(torch.bfloat16)
            weight = unpack_nvfp4(packed, scales, self.lut)
            weight_scale = self.reader.mapped(f"{stem}.weight_scale_2").to(device)
            input_scale = (self.reader.mapped(f"{stem}.input_scale").to(device)
                           if self.mode == "w4a4" else None)
            self.weights[key] = (weight, weight_scale, input_scale)
        return self.weights[key]

    def project(self, source, expert, projection):
        weight, alpha, input_scale = self.load(expert, projection)
        if input_scale is not None:
            source = _nvfp4_activation_unscaled(source, input_scale).to(torch.bfloat16)
            alpha = alpha / input_scale.reciprocal()
        return fp32_mm(source, weight) * alpha

    def observe(self, expert, source, down_input):
        self.counts[expert] += source.shape[0]
        maximum = torch.stack((source.abs().amax(), down_input.abs().amax()))
        self.maxima[expert] = torch.maximum(self.maxima[expert], maximum)
        sample_rows = self.priorities.shape[1]
        if sample_rows:
            priority = torch.rand(source.shape[0], device=source.device, generator=self.rng)
            candidates = torch.cat((self.priorities[expert], priority))
            priorities, keep = candidates.topk(sample_rows, largest=False)
            self.priorities[expert] = priorities
            self.gate_up[expert] = torch.cat((self.gate_up[expert], source))[keep]
            self.down[expert] = torch.cat((self.down[expert], down_input))[keep]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        output = torch.zeros_like(hidden_states)
        valid = self.valid
        top_k = top_k_index.shape[1]
        expert_ids = top_k_index[valid].flatten()
        order = expert_ids.argsort(stable=True)
        counts = torch.bincount(expert_ids, minlength=len(self.counts)).tolist()
        rows = valid[order // top_k]
        positions = order % top_k
        offset = 0
        for expert, count in enumerate(counts):
            if not count:
                continue
            stop = offset + count
            tokens, slots = rows[offset:stop], positions[offset:stop]
            offset = stop
            source = hidden_states[tokens]
            gate = self.project(source, expert, "gate")
            up = self.project(source, expert, "up")
            down_input = (F.silu(gate) * up).to(torch.bfloat16)
            self.observe(expert, source, down_input)
            down = self.project(down_input, expert, "down").to(hidden_states.dtype)
            weighted = down * top_k_weights[tokens, slots, None]
            output.index_add_(0, tokens, weighted.to(output.dtype))
        return output

    def summary(self):
        return [
            {"expert": expert, "count": count, "gate_up_amax": gate, "down_amax": down}
            for expert, (count, (gate, down)) in enumerate(zip(
                self.counts, self.maxima.tolist(), strict=True
            ))
        ]


@dataclass
class Batch:
    ids: torch.Tensor
    hidden: torch.Tensor
    mask: torch.Tensor
    causal: torch.Tensor
    positions: tuple[torch.Tensor, torch.Tensor]
    valid: torch.Tensor
    attention_rows: torch.Tensor


def read_sequences(path, vocabulary):
    sequences = json.loads(path.read_text())
    if not isinstance(sequences, list) or not sequences or any(
        not isinstance(row, list) or not row
        or any(type(token) is not int or not 0 <= token < vocabulary for token in row)
        for row in sequences
    ):
        raise ValueError(f"{path} must contain a nonempty JSON array of nonempty token ID arrays")
    return sequences


def grouped_sequences(sequences, max_tokens):
    group = []
    for row in sorted(sequences, key=len, reverse=True):
        if len(row) > max_tokens:
            raise ValueError(f"sequence length {len(row)} exceeds --max-batch-tokens {max_tokens}")
        if group and len(group[0]) * (len(group) + 1) > max_tokens:
            yield group
            group = []
        group.append(row)
    if group:
        yield group


def prepare_batches(reference, sequences, max_tokens, attention_rows):
    model, device = reference.model, reference.device
    eos = model.config.eos_token_id
    if isinstance(eos, list):
        eos = eos[0]
    tokens = sum(map(len, sequences))
    samples = torch.linspace(0, tokens - 1, min(attention_rows, tokens), dtype=torch.float64).long()
    offset = 0
    for group in grouped_sequences(sequences, max_tokens):
        length = len(group[0])
        ids = torch.tensor([row + [eos] * (length - len(row)) for row in group], device=device)
        sequence_lengths = torch.tensor([len(row) for row in group], device=device)
        positions = torch.arange(length, device=device)
        mask = positions < sequence_lengths[:, None]
        valid = mask.flatten().nonzero().flatten()
        sample = samples[(samples >= offset) & (samples < offset + valid.numel())] - offset
        sampled_rows = valid[sample.to(device)]
        offset += valid.numel()
        hidden = model.embed_tokens(ids)
        rotary_ids = positions.view(1, 1, -1).expand(3, len(group), -1)
        rotary = model.rotary_emb(hidden, rotary_ids)
        visible = mask[:, None, None, :] & (positions[:, None] >= positions[None, :])
        causal = torch.zeros(visible.shape, dtype=hidden.dtype, device=device)
        causal.masked_fill_(~visible, torch.finfo(hidden.dtype).min)
        yield Batch(ids, hidden.repeat(1, 1, model.config.hc_count), mask, causal, rotary,
                    valid, sampled_rows)


def install_indexer_shortcut(layer):
    indexer = layer.self_attn.indexer
    full_forward = indexer.forward

    def select(hidden_states, position_embeddings, attention_mask, past_key_values):
        # If every complete block fits, QSA keeps every visible token and the tail.
        if attention_mask.shape[-1] // indexer.compress_ratio <= indexer.block_topk:
            return attention_mask == 0
        return full_forward(hidden_states, position_embeddings, attention_mask, past_key_values)

    indexer.forward = select


@torch.inference_mode()
def collect(args):
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("use an empty directory for each activation trace")
    manifest = inspect_qwen38_checkpoint(args.model)
    sequences = read_sequences(args.tokens, manifest.geometry.vocab_size)
    # Hash token IDs independently of whitespace in the input JSON.
    encoded = (json.dumps(sequences, separators=(",", ":")) + "\n").encode()
    stats = {"expert_mode": args.expert_mode, "sequences": len(sequences),
             "tokens_sha256": hashlib.sha256(encoded).hexdigest(),
             "tokens": sum(map(len, sequences)), "routed_rows": args.routed_rows, "layers": []}
    attention = {}
    routed = {}
    reference = CanonicalTextReference(manifest, device=args.device)
    reference.model.layers[1].ple.ple_embedding.ngram_embedding = PleRows(reference)
    start = time.monotonic()
    with MappedCheckpoint(manifest, byte_budget=1 << 40) as reader:
        reference._reader = reader
        batches = list(prepare_batches(reference, sequences, args.max_batch_tokens, args.attention_rows))
        for index, layer in enumerate(reference.model.layers):
            prefix = f"{TEXT_PREFIX}.layers.{index}"
            experts = RoutedExperts(reference, index, args.expert_mode, args.routed_rows)
            original_experts = layer.mlp.experts
            layer.mlp.experts = experts
            module_name = "linear_attn" if hasattr(layer, "linear_attn") else "self_attn"
            if module_name == "self_attn":
                install_indexer_shortcut(layer)
            handles = []
            samples = {}
            for projection in ATTENTION[module_name]:
                name = f"{prefix}.{module_name}.{projection}"
                samples[name] = []

                def observe(module, inputs, name=name):
                    if batch.attention_rows.numel():
                        source = inputs[0]
                        rows = source.reshape(-1, source.shape[-1])[batch.attention_rows]
                        samples[name].append(rows.cpu())

                module = getattr(getattr(layer, module_name), projection)
                handles.append(module.register_forward_pre_hook(observe))
            for batch in batches:
                experts.valid = batch.valid
                batch.hidden = layer(batch.hidden, position_embeddings=batch.positions,
                                     attention_mask=batch.causal, conv_mask=batch.mask,
                                     ple_input_ids=batch.ids)
            for handle in handles:
                handle.remove()
            attention.update({name: torch.cat(parts) for name, parts in samples.items() if parts})
            summary = experts.summary()
            expected = stats["tokens"] * manifest.geometry.num_experts_per_tok
            if sum(item["count"] for item in summary) != expected or not torch.isfinite(experts.maxima).all():
                raise ValueError(f"invalid expert activation statistics for layer {index}")
            stats["layers"].append({"layer": index, "experts": summary})
            if args.routed_rows:
                routed[f"layer.{index}.gate_up"] = experts.gate_up.cpu()
                routed[f"layer.{index}.down"] = experts.down.cpu()
            layer.mlp.experts = original_experts
            del experts
            print(f"{index + 1}/{len(reference.model.layers)} layers, {time.monotonic() - start:.1f}s", flush=True)
        reference._reader = None
    if attention:
        save_file(attention, args.output / "attention.safetensors")
    if routed:
        save_file(routed, args.output / "routed.safetensors")
    (args.output / "experts.json").write_text(json.dumps(stats, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tokens", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--expert-mode", choices=("w4a16", "w4a4"), default="w4a16")
    parser.add_argument("--max-batch-tokens", type=int, default=4096)
    parser.add_argument("--attention-rows", type=int, default=8192)
    parser.add_argument("--routed-rows", type=int, default=32)
    args = parser.parse_args()
    if args.max_batch_tokens < 1 or args.attention_rows < 0 or not 0 <= args.routed_rows <= 32:
        parser.error("require --max-batch-tokens ≥ 1, --attention-rows ≥ 0 and --routed-rows in [0, 32]")
    collect(args)


if __name__ == "__main__":
    main()
