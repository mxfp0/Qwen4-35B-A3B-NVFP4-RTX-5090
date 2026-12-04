"""Install the low-M FP8-weight GEMV module and route FP8-converted unquantized linears to it."""
from pathlib import Path

ROOT = Path("/sgl-workspace/sglang/python/sglang")
KERNEL = '"""Low-M BF16 x FP8-weight GEMV with per-output-channel scales; split-K partials are summed in a fixed order."""\nimport torch\nimport triton\nimport triton.language as tl\n\n\n@triton.jit\ndef _fp8_partial_kernel(x_ptr, w_ptr, s_ptr, out_ptr, ws_ptr, M, N, K, stride_x, stride_w, stride_o,\n                        K_PER: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr,\n                        SPLIT: tl.constexpr):\n    pid_n = tl.program_id(0)\n    pid_k = tl.program_id(1)\n    offs_n = pid_n * BN + tl.arange(0, BN)\n    offs_m = tl.arange(0, MP)\n    acc = tl.zeros((MP, BN), dtype=tl.float32)\n    k_start = pid_k * K_PER\n    for k0 in range(0, K_PER, BK):\n        offs_k = k_start + k0 + tl.arange(0, BK)\n        w = tl.load(w_ptr + offs_n[:, None] * stride_w + offs_k[None, :], mask=offs_n[:, None] < N, other=0.0)\n        x = tl.load(x_ptr + offs_m[:, None] * stride_x + offs_k[None, :], mask=offs_m[:, None] < M, other=0.0)\n        acc += tl.dot(x, tl.trans(w.to(tl.bfloat16)), out_dtype=tl.float32)\n    if SPLIT:\n        ws = ws_ptr + pid_k * MP * N + offs_m[:, None] * N + offs_n[None, :]\n        tl.store(ws, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))\n    else:\n        scale = tl.load(s_ptr + offs_n, mask=offs_n < N, other=0.0)\n        acc = acc * scale[None, :]\n        tl.store(out_ptr + offs_m[:, None] * stride_o + offs_n[None, :], acc.to(out_ptr.dtype.element_ty),\n                 mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))\n\n\n@triton.jit\ndef _fp8_reduce_kernel(ws_ptr, s_ptr, out_ptr, M, N, stride_o, SPLITS: tl.constexpr, MP: tl.constexpr,\n                       BLOCK: tl.constexpr):\n    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    m = offs // N\n    n = offs % N\n    mask = offs < M * N\n    acc = tl.zeros((BLOCK,), dtype=tl.float32)\n    for s in tl.static_range(SPLITS):\n        acc += tl.load(ws_ptr + s * MP * N + m * N + n, mask=mask, other=0.0)\n    acc = acc * tl.load(s_ptr + n, mask=mask, other=0.0)\n    tl.store(out_ptr + m * stride_o + n, acc.to(out_ptr.dtype.element_ty), mask=mask)\n\n\ndef _config(n, k, bn, bk, device):\n    ctas = 4 * torch.cuda.get_device_properties(device).multi_processor_count\n    tiles = triton.cdiv(n, bn)\n    splits = 1\n    while tiles * splits < ctas and k // (splits * 2) >= bk and (k // (splits * 2)) % bk == 0:\n        splits *= 2\n    return splits\n\n\ndef fp8_gemv(x, weight, scale, bn=None, bk=256, num_warps=4):\n    lead = x.shape[:-1]\n    x2 = x.reshape(-1, x.shape[-1])\n    m, k = x2.shape\n    n = weight.shape[0]\n    bn = bn or (64 if n >= 8192 else 32 if n >= 64 else 16)\n    splits = _config(n, k, bn, bk, x.device)\n    mp = 16 if m <= 16 else 32\n    out = torch.empty((m, n), device=x.device, dtype=x.dtype)\n    ws = torch.empty((splits, mp, n), device=x.device, dtype=torch.float32) if splits > 1 else out\n    _fp8_partial_kernel[(triton.cdiv(n, bn), splits)](\n        x2, weight, scale, out, ws, m, n, k, x2.stride(0), weight.stride(0), out.stride(0),\n        K_PER=k // splits, BN=bn, BK=bk, MP=mp, SPLIT=splits > 1, num_warps=num_warps)\n    if splits > 1:\n        block = 256\n        _fp8_reduce_kernel[(triton.cdiv(m * n, block),)](ws, scale, out, m, n, out.stride(0), SPLITS=splits,\n                                                          MP=mp, BLOCK=block)\n    return out.view(*lead, n)\n\n\ndef quantize(weight):\n    q = torch.empty(weight.shape, dtype=torch.float8_e4m3fn, device=weight.device)\n    scale = torch.empty(weight.shape[0], dtype=torch.float32, device=weight.device)\n    for rows in range(0, weight.shape[0], 16384):\n        w = weight[rows:rows + 16384].float()\n        s = w.abs().amax(dim=1).clamp(min=1e-12) / torch.finfo(torch.float8_e4m3fn).max\n        q[rows:rows + 16384] = (w / s[:, None]).to(torch.float8_e4m3fn)\n        scale[rows:rows + 16384] = s\n    return q, scale\n\n\ndef linear(x, weight, scale):\n    m = x.numel() // x.shape[-1]\n    if m <= 32 and x.stride(-1) == 1:\n        return fp8_gemv(x.contiguous() if x.dim() > 2 else x, weight, scale)\n    deq = (weight.to(torch.float32) * scale[:, None]).to(x.dtype)\n    return torch.nn.functional.linear(x, deq)\n\n\ndef eligible(weight):\n    return weight.dtype == torch.bfloat16 and weight.dim() == 2 and weight.shape[1] % 256 == 0 and weight.is_cuda\n'
(ROOT / "kernels/ops/gemm/fp8_dense_gemv.py").write_text(KERNEL)
srt = ROOT / "srt"


def patch(path, anchor, new, tag):
    text = path.read_text()
    if tag in text:
        return
    assert text.count(anchor) == 1, f"{path.name}: anchor not found"
    path.write_text(text.replace(anchor, new))


patch(srt / "layers/quantization/unquant.py",
      """        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.
""",
      """        fp8_weight = getattr(layer, "fp8_dense_weight", None)
        if fp8_weight is not None:
            from sglang.kernels.ops.gemm import fp8_dense_gemv

            out = fp8_dense_gemv.linear(x, fp8_weight, layer.fp8_dense_scale)
            return out if bias is None else out + bias
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.
""", "fp8_dense_weight")
print("fp8_kernel: installed")
