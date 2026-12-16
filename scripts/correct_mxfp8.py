"""Calibrate BF16 checkpoint weights for Hyperflare's MXFP8 conversion."""

import math

import torch


GROUP_SIZE = 32
CHUNK_SIZE = 128
FP8_MAX = torch.finfo(torch.float8_e4m3fn).max


def _scales(blocks):
    # Match b12x quantize_mxfp8_rows_torch's UE8M0 scale selection.
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    ratio = torch.where(maximum > 0, maximum / FP8_MAX, 1.0)
    return torch.exp2(ratio.log2().ceil().clamp(-127, 127))


def _round(weights, scales):
    values = (weights / scales).clamp(-FP8_MAX, FP8_MAX)
    return values.to(torch.float8_e4m3fn).float() * scales


def dequantize(weight):
    """Simulate the values obtained by packing BF16 rows with the stock loader."""
    blocks = weight.float().reshape(*weight.shape[:-1], -1, GROUP_SIZE)
    return _round(blocks, _scales(blocks)).reshape(weight.shape)


def _correct_rows(weight, inverse_factor):
    rows, width = weight.shape
    original = weight.float()
    working = original.clone()
    corrected = torch.empty_like(weight)
    scales = _scales(original.reshape(rows, -1, GROUP_SIZE)).squeeze(-1)
    inverse_diagonal = inverse_factor.diagonal().reciprocal()

    for start in range(0, width, CHUNK_SIZE):
        stop = min(start + CHUNK_SIZE, width)
        block = working[:, start:stop].contiguous()
        errors = torch.empty_like(block)
        for offset in range(stop - start):
            column = start + offset
            current = block[:, offset]
            rounded = _round(current, scales[:, column // GROUP_SIZE])
            corrected[:, column] = rounded
            error = (current - rounded) * inverse_diagonal[column]
            errors[:, offset] = error
            block[:, offset + 1:].addcmul_(
                error[:, None], inverse_factor[column, column + 1:stop], value=-1
            )
        working[:, stop:].addmm_(errors, inverse_factor[start:stop, stop:], alpha=-1)

    # Score the actual round trip. A new block maximum can change the scale
    # computed at load time, and the original rows remain available as fallback.
    def loss(encoded):
        residual = original - dequantize(encoded)
        whitened = torch.linalg.solve_triangular(
            inverse_factor, residual, upper=True, left=False
        )
        return whitened.square().sum(dim=1)

    improved = loss(corrected) < loss(weight)
    return torch.where(improved[:, None], corrected, weight)


@torch.no_grad()
def correct(weight, inputs, *, damping=0.1):
    """Return BF16 rows with lower calibration error after stock MXFP8 packing.

    `weight` has shape [outputs, inputs] with a K32-aligned input width.
    `inputs` contains representative pre-projection activations [samples, inputs]
    on the same device. The GPTQ objective uses the uncentered input covariance
    plus diagonal damping and accepts corrections independently for each row.
    """
    if (weight.ndim != 2 or min(weight.shape) <= 0 or weight.shape[1] % GROUP_SIZE
            or weight.dtype != torch.bfloat16):
        raise ValueError("weight must be a nonempty BF16 matrix with K32-aligned input width")
    if (inputs.ndim != 2 or inputs.shape[0] == 0 or inputs.shape[1] != weight.shape[1]
            or not inputs.is_floating_point() or inputs.device != weight.device):
        raise ValueError("inputs must be a nonempty floating matrix matching the weight width and device")
    if not math.isfinite(damping) or damping <= 0:
        raise ValueError("damping must be positive and finite")
    activations = inputs.float()
    if not bool(torch.isfinite(weight).all() and torch.isfinite(activations).all()):
        raise ValueError("weight and inputs must be finite")

    maximum = activations.abs().max()
    if not bool(maximum > 0):
        return weight.clone()
    activations = activations / maximum
    covariance = activations.T @ activations / activations.shape[0]
    diagonal = covariance.diagonal()
    diagonal.add_(damping * diagonal.mean())
    covariance_factor = torch.linalg.cholesky(covariance)
    inverse_factor = torch.linalg.cholesky(torch.cholesky_inverse(covariance_factor), upper=True)

    corrected = torch.empty_like(weight, memory_format=torch.contiguous_format)
    row_chunk = 8192 if weight.is_cuda else 1024
    for start in range(0, weight.shape[0], row_chunk):
        stop = start + row_chunk
        corrected[start:stop] = _correct_rows(weight[start:stop], inverse_factor)
    return corrected
