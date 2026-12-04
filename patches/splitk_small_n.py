"""Route narrow low-M BF16 projections (N < 2048) to a split-K GEMV on SM12x."""
from pathlib import Path

ROOT = Path("/sgl-workspace/sglang/python/sglang")
KERNEL = '"""Split-K low-M BF16 GEMV: cuBLAS underfills SM12x on narrow projections; partials sum in a fixed order."""\nimport torch\nimport triton\nimport triton.language as tl\n\n\n@triton.jit\ndef _partial_kernel(x_ptr, w_ptr, ws_ptr, M, N, K, stride_x, stride_w, K_PER: tl.constexpr,\n                    BN: tl.constexpr, BK: tl.constexpr, MP: tl.constexpr):\n    pid_n = tl.program_id(0)\n    pid_k = tl.program_id(1)\n    offs_n = pid_n * BN + tl.arange(0, BN)\n    offs_m = tl.arange(0, MP)\n    acc = tl.zeros((MP, BN), dtype=tl.float32)\n    k_start = pid_k * K_PER\n    for k0 in range(0, K_PER, BK):\n        offs_k = k_start + k0 + tl.arange(0, BK)\n        w = tl.load(w_ptr + offs_n[:, None] * stride_w + offs_k[None, :],\n                    mask=(offs_n[:, None] < N) & (offs_k[None, :] < K), other=0.0)\n        x = tl.load(x_ptr + offs_m[:, None] * stride_x + offs_k[None, :],\n                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0.0)\n        acc += tl.dot(x, tl.trans(w), out_dtype=tl.float32)\n    ws = ws_ptr + pid_k * MP * N + offs_m[:, None] * N + offs_n[None, :]\n    tl.store(ws, acc, mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))\n\n\n@triton.jit\ndef _reduce_kernel(ws_ptr, out_ptr, M, N, stride_o, SPLITS: tl.constexpr, MP: tl.constexpr, BLOCK: tl.constexpr):\n    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)\n    m = offs // N\n    n = offs % N\n    mask = offs < M * N\n    acc = tl.zeros((BLOCK,), dtype=tl.float32)\n    for s in tl.static_range(SPLITS):\n        acc += tl.load(ws_ptr + s * MP * N + m * N + n, mask=mask, other=0.0)\n    tl.store(out_ptr + m * stride_o + n, acc.to(out_ptr.dtype.element_ty), mask=mask)\n\n\ndef _config(n, k):\n    bn = 32 if n >= 64 else 16\n    tiles = triton.cdiv(n, bn)\n    splits = 1\n    while tiles * splits < 340 and k // (splits * 2) >= 256:\n        splits *= 2\n    return bn, splits\n\n\ndef splitk_gemv(x, weight):\n    lead = x.shape[:-1]\n    x2 = x.reshape(-1, x.shape[-1])\n    m, k = x2.shape\n    n = weight.shape[0]\n    bn, splits = _config(n, k)\n    mp = 16 if m <= 16 else 32\n    k_per = k // splits\n    ws = torch.empty((splits, mp, n), device=x.device, dtype=torch.float32)\n    out = torch.empty((m, n), device=x.device, dtype=x.dtype)\n    _partial_kernel[(triton.cdiv(n, bn), splits)](x2, weight, ws, m, n, k, x2.stride(0), weight.stride(0),\n                                                  K_PER=k_per, BN=bn, BK=128, MP=mp, num_warps=4)\n    block = 256\n    _reduce_kernel[(triton.cdiv(m * n, block),)](ws, out, m, n, out.stride(0), SPLITS=splits, MP=mp, BLOCK=block)\n    return out.view(*lead, n)\n\n\ndef applies(x, weight):\n    m = x.numel() // x.shape[-1]\n    n, k = weight.shape\n    return (x.is_cuda and x.dtype == weight.dtype == torch.bfloat16 and m <= 32 and n < 2048\n            and k % 256 == 0 and x.stride(-1) == 1 and weight.stride(1) == 1)\n'
(ROOT / "kernels/ops/gemm/splitk_small_n_gemv.py").write_text(KERNEL)
path = ROOT / "srt/layers/quantization/unquant.py"
text = path.read_text()
old = """        # SM12x auto path; hopper_bf16_gemv is the opt-in gemv backend's 1-row kernel.
        if _sm12x_bf16_gemv_eligible(x, layer.weight, bias):"""
new = """        # SM12x auto path; hopper_bf16_gemv is the opt-in gemv backend's 1-row kernel.
        if bias is None and _splitk_small_n.applies(x, layer.weight):
            return _splitk_small_n.splitk_gemv(x, layer.weight)
        if _sm12x_bf16_gemv_eligible(x, layer.weight, bias):"""
if "_splitk_small_n" not in text:
    assert text.count(old) == 1, "unquant.py anchor not found"
    text = text.replace(old, new)
    text += "\n\nfrom sglang.kernels.ops.gemm import splitk_small_n_gemv as _splitk_small_n\n"
    path.write_text(text)
print("splitk_small_n: patched unquant.py")
