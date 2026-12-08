"""Enable 8192-d post-layer residual GLP steering and configurable default scale in Hyperflare qwen38.

Patches /opt/hyperflare-recipes/hyperflare_recipes at export time so:
1. SteeringSidecar supports rank-1 post-layer residual sidecars
   (`layers.<N>.direction` FP32/BF16[residual_width] + scalar `layers.<N>.strength`)
   while keeping upstream rank-2 attention-output sidecars intact.
2. QwenDecoder disables cross-layer `mlp_hc` combine-mix/norm fusion on layers
   with a post-layer residual direction and applies `steer_residual` right after
   `mlp_hc.combine_runtime`, before layer_outputs, context_capture, layer N+1's
   `attn_hc.mix_runtime`, or `final_mixer`.
3. `bind_steering_contract` uses `STEERING_DEFAULT` (in [0.0, 1.0], default 0.5
   when this patch is run with STEERING_DEFAULT=0.5) as the core_parameter default,
   while still allowing per-request overrides via `core_parameters.steering_scale`.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

ROOT = Path("/opt/hyperflare-recipes/hyperflare_recipes")
QWEN = ROOT / "recipes" / "qwen38"


def _patch_steering_module() -> None:
    p = QWEN / "steering.py"
    t = p.read_text()
    if "steer_residual" in t:
        return

    new_source = '''# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""Prepared attention-output and post-layer residual steering constants for Qwen decoder layers."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import re

from safetensors.torch import load as load_safetensors
import torch

from hyperflare_recipes.components.steering import load_sidecar_layers, project_subspace_steering
from ignition.preparation.persistent import persistent_copy
from ignition.preparation.tensor_metadata import record_numeric_tensor

SUBSPACE_RANK = 2
_ATTN_KEY_RE = re.compile(r"^layers\\.([0-9]+)\\.(strength|basis)$")
_RESIDUAL_KEY_RE = re.compile(r"^layers\\.([0-9]+)\\.(strength|direction)$")


@dataclass(frozen=True)
class LayerSteering:
    strength: float
    basis: torch.Tensor


@dataclass(frozen=True)
class SteeringSidecar:
    layers: Mapping[int, LayerSteering]
    sha256: bytes
    hook: str = "attn_out"

    @classmethod
    def load(
        cls,
        path: str | Path,
        device: torch.device,
        *,
        hidden_size: int,
        residual_width: int | None = None,
        layer_count: int | None = None,
    ) -> SteeringSidecar:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise ValueError(f"steering sidecar is not a file: {resolved}")
        raw_keys = set(load_safetensors(resolved.read_bytes()).keys())
        is_residual = any(k.endswith(".direction") for k in raw_keys)

        if is_residual:
            width = hidden_size * 4 if residual_width is None else residual_width
            any_effective = False

            def _validate_residual_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
                nonlocal any_effective
                prefix = f"layers.{layer}"
                strength_t = tensors[f"{prefix}.strength"]
                direction_t = tensors[f"{prefix}.direction"]
                if strength_t.dtype != torch.float32 or strength_t.shape != torch.Size([]):
                    raise ValueError(f"{prefix}.strength must be a scalar FP32 tensor")
                if direction_t.dtype not in (torch.float32, torch.bfloat16) or direction_t.shape not in (
                    (width,),
                    (1, width),
                ):
                    raise ValueError(f"{prefix}.direction must be FP32/BF16[{width}]")
                strength = float(strength_t.item())
                dir_fp32 = direction_t.float().reshape(1, width)
                if not math.isfinite(strength) or strength < 0.0 or not bool(torch.isfinite(dir_fp32).all()):
                    raise ValueError(f"{prefix} contains non-finite or negative-strength steering values")
                norm = float(dir_fp32[0].norm().item())
                if norm > 0.0:
                    if abs(norm - 1.0) >= 2e-3:
                        raise ValueError(f"{prefix}.direction must be zero or unit-norm (got {norm})")
                    if strength > 0.0:
                        any_effective = True
                elif strength > 0.0:
                    raise ValueError(f"{prefix} has positive strength ({strength}) with an all-zero direction")
                basis_dev = persistent_copy(dir_fp32.to(device=device, non_blocking=False).contiguous())
                record_numeric_tensor(basis_dev)
                return LayerSteering(strength=strength, basis=basis_dev)

            layers, digest = load_sidecar_layers(
                resolved,
                _RESIDUAL_KEY_RE,
                ("strength", "direction"),
                _validate_residual_layer,
                label="Qwen residual GLP",
                layer_count=layer_count,
            )
            if not any_effective:
                raise ValueError(
                    "Qwen residual steering sidecar must contain at least one positive-strength layer with a unit direction"
                )
            return cls(layers, digest, hook="residual_post_layer")

        any_effective = False

        def _validate_layer(layer: int, tensors: dict[str, torch.Tensor]) -> LayerSteering:
            nonlocal any_effective
            prefix = f"layers.{layer}"
            strength_t = tensors[f"{prefix}.strength"]
            basis_t = tensors[f"{prefix}.basis"]
            if strength_t.dtype != torch.float32 or strength_t.shape != torch.Size([]):
                raise ValueError(f"{prefix}.strength must be a scalar FP32 tensor")
            if basis_t.dtype not in (torch.float32, torch.bfloat16) or basis_t.shape != (SUBSPACE_RANK, hidden_size):
                raise ValueError(f"{prefix}.basis must be FP32/BF16[{SUBSPACE_RANK}, {hidden_size}]")
            strength = float(strength_t.item())
            basis_fp32 = basis_t.float()
            if not math.isfinite(strength) or strength < 0.0 or not bool(torch.isfinite(basis_fp32).all()):
                raise ValueError(f"{prefix} contains non-finite or negative-strength steering values")
            nonzero_rows = 0
            for r in range(SUBSPACE_RANK):
                row_norm = float(basis_fp32[r].norm().item())
                if row_norm > 0.0:
                    if abs(row_norm - 1.0) >= 2e-3:
                        raise ValueError(f"{prefix}.basis[{r}] must be zero or unit-norm (got {row_norm})")
                    nonzero_rows += 1
            if strength > 0.0 and nonzero_rows == 0:
                raise ValueError(f"{prefix} has positive strength ({strength}) with an all-zero basis")
            if strength > 0.0 and nonzero_rows > 0:
                any_effective = True
            dot = float((basis_fp32[0] @ basis_fp32[1]).abs().item())
            if dot >= 2e-3:
                raise ValueError(f"{prefix}.basis rows must be orthogonal (got |dot|={dot})")
            basis_dev = persistent_copy(basis_fp32.to(device=device, non_blocking=False).contiguous())
            record_numeric_tensor(basis_dev)
            return LayerSteering(strength=strength, basis=basis_dev)

        layers, digest = load_sidecar_layers(
            resolved,
            _ATTN_KEY_RE,
            ("strength", "basis"),
            _validate_layer,
            label="Qwen",
            layer_count=layer_count,
        )
        if not any_effective:
            raise ValueError("Qwen steering sidecar must contain at least one positive-strength layer with a unit basis")
        return cls(layers, digest, hook="attn_out")


def steer_attention(
    output: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled rank-2 subspace removal to replicated attention output."""
    return project_subspace_steering(output, steering.basis, steering.strength, token_scale)


def steer_residual(
    residual: torch.Tensor, steering: LayerSteering, token_scale: torch.Tensor
) -> torch.Tensor:
    """Apply scaled rank-1 GLP projection to the post-layer widened residual stream."""
    return project_subspace_steering(residual, steering.basis, steering.strength, token_scale)
'''
    p.write_text(new_source)


def _patch_decoder() -> None:
    p = QWEN / "decoder.py"
    t = p.read_text()
    if "steer_residual" in t:
        return

    replacements = [
        (
            "from .steering import SteeringSidecar, steer_attention",
            "from .steering import SteeringSidecar, steer_attention, steer_residual",
        ),
        (
            """        steering = None if steering_sidecar is None else SteeringSidecar.load(
            steering_sidecar, device, hidden_size=g.hidden_size, layer_count=len(layers)
        )""",
            """        steering = None if steering_sidecar is None else SteeringSidecar.load(
            steering_sidecar, device, hidden_size=g.hidden_size,
            residual_width=g.residual_width, layer_count=len(layers)
        )""",
        ),
        (
            """            if index != 0 and ((self.sample and not self._single_row_final_mixer) or index + 1 < len(self.layers)):""",
            """            residual_steered = (
                getattr(self.weights, "steering", None) is not None
                and self.weights.steering.hook == "residual_post_layer"
                and index in self.weights.steering.layers
            )
            if (not residual_steered
                    and index != 0
                    and ((self.sample and not self._single_row_final_mixer) or index + 1 < len(self.layers))):""",
        ),
        (
            """        if self.row_shard_dma:
            residual, hidden = self._run_row_shard_dma(runtime, residual, capture, token_scale=token_scale)""",
            """        if steering is not None and steering.hook == "residual_post_layer" and (self.row_shard_dma or self.pipelined_prefill):
            raise NotImplementedError("residual_post_layer steering is only implemented for single-GPU non-pipelined decode/prefill")
        if self.row_shard_dma:
            residual, hidden = self._run_row_shard_dma(runtime, residual, capture, token_scale=token_scale)""",
        ),
        (
            """                layer_steering = None if steering is None else steering.layers.get(index)
                if layer_steering is not None:
                    block_scale = torch.index_select(token_scale, 0, last_idx) if is_single_row_tail else token_scale
                    block = steer_attention(block, layer_steering, block_scale)""",
            """                layer_steering = None if steering is None else steering.layers.get(index)
                if layer_steering is not None and steering.hook == "attn_out":
                    block_scale = torch.index_select(token_scale, 0, last_idx) if is_single_row_tail else token_scale
                    block = steer_attention(block, layer_steering, block_scale)""",
        ),
        (
            """                mlp_uses_combine_only = (
                    index == 0 or ((not self.sample or self._single_row_final_mixer) and index + 1 == len(self.layers))
                )""",
            """                residual_layer_steering = (
                    layer_steering if (layer_steering is not None and steering.hook == "residual_post_layer") else None
                )
                mlp_uses_combine_only = (
                    index == 0
                    or residual_layer_steering is not None
                    or ((not self.sample or self._single_row_final_mixer) and index + 1 == len(self.layers))
                )""",
        ),
        (
            """                    else:
                        residual, normalized = mlp_hc.combine_norm_runtime(residual, block, injection)
                if self.layer_outputs is not None:""",
            """                    else:
                        residual, normalized = mlp_hc.combine_norm_runtime(residual, block, injection)
                if residual_layer_steering is not None:
                    res_scale = torch.index_select(token_scale, 0, last_idx) if is_single_row_tail else token_scale
                    residual = steer_residual(residual, residual_layer_steering, res_scale)
                    normalized = None
                    prefetched_mix = None
                if self.layer_outputs is not None:""",
        ),
    ]

    for old, new in replacements:
        count = t.count(old)
        assert count == 1, f"decoder.py anchor mismatch (count={count}): {old[:80]!r}"
        t = t.replace(old, new)

    p.write_text(t)


def _patch_steering_default() -> None:
    raw = os.environ.get("STEERING_DEFAULT", "0.0").strip()
    default_val = float(raw)
    if not math.isfinite(default_val) or not (0.0 <= default_val <= 1.0):
        raise ValueError(f"STEERING_DEFAULT must be within [0.0, 1.0], got {raw!r}")

    p = ROOT / "components" / "steering.py"
    t = p.read_text()
    old = "    return (c.core_parameter(STEERING_PARAMETER, 0.0, minimum=0.0, maximum=1.0),)"
    new = f"    return (c.core_parameter(STEERING_PARAMETER, {default_val!r}, minimum=0.0, maximum=1.0),)"
    if new in t:
        return
    if old in t:
        assert t.count(old) == 1, "components/steering.py anchor not unique"
        t = t.replace(old, new)
    else:
        import re

        t, n = re.subn(
            r"return \(c\.core_parameter\(STEERING_PARAMETER, [^,]+, minimum=0\.0, maximum=1\.0\),\)",
            new.strip(),
            t,
        )
        assert n == 1, "components/steering.py core_parameter line not found"
    p.write_text(t)


def main() -> None:
    _patch_steering_module()
    _patch_decoder()
    _patch_steering_default()
    print(f"glp_residual_steering: patched (STEERING_DEFAULT={os.environ.get('STEERING_DEFAULT', '0.0')})")


if __name__ == "__main__":
    main()
