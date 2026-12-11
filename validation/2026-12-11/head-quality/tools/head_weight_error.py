"""Exact weight-space error of the production MXFP8 head conversion against the BF16 checkpoint head (CPU)."""
import json, struct, sys

import torch

shard = sys.argv[1]
with open(shard, "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]
    hdr = json.loads(fh.read(n))
    meta = hdr["lm_head.weight"]
    assert meta["dtype"] == "BF16", meta
    start, end = meta["data_offsets"]
    fh.seek(8 + n + start)
    raw = fh.read(end - start)
W = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(meta["shape"])
rows, cols = W.shape
Wf = W.float()


def mxfp8_production(w_bf16):
    from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch

    out = torch.empty(w_bf16.shape, dtype=torch.float32)
    for s in range(0, rows, 8192):
        blk = quantize_mxfp8_rows_torch(w_bf16[s:s + 8192].contiguous())
        scale_u8 = blk.scale_rows.view(torch.uint8).reshape(-1, cols // 32).to(torch.int32)
        scale = torch.pow(2.0, (scale_u8 - 127).float())
        out[s:s + 8192] = blk.values.float() * scale.repeat_interleave(32, dim=1)
    return out


def mxfp8_reference(wf):
    b = wf.reshape(rows, cols // 32, 32)
    m = b.abs().amax(dim=2, keepdim=True).clamp_min(1e-30)
    e = torch.ceil(torch.log2(m / 448.0))
    s = torch.pow(2.0, e)
    return ((b / s).to(torch.float8_e4m3fn).float() * s).reshape(rows, cols)


def int8_block32(wf):
    b = wf.reshape(rows, cols // 32, 32)
    s = (b.abs().amax(dim=2, keepdim=True) / 127.0).clamp_min(1e-30)
    return (torch.round(b / s).clamp(-127, 127) * s).reshape(rows, cols)


def report(name, wq):
    err = wq - Wf
    rel_rows = err.norm(dim=1) / Wf.norm(dim=1).clamp_min(1e-30)
    out = {
        "format": name,
        "rel_fro_error_pct": round(100 * float(err.norm() / Wf.norm()), 4),
        "row_rel_error_pct": {q: round(100 * float(torch.quantile(rel_rows[::8], p)), 4)
                              for q, p in (("p50", 0.5), ("p95", 0.95), ("p99", 0.99), ("max", 1.0))},
        "snr_db": round(float(20 * torch.log10(Wf.norm() / err.norm())), 2),
    }
    # logit error for hidden states drawn as real head rows (unit-norm token directions) and as Gaussian noise
    g = torch.Generator().manual_seed(0)
    idx = torch.randint(0, rows, (256,), generator=g)
    for label, h in (("h=head_rows", Wf[idx] / Wf[idx].norm(dim=1, keepdim=True)),
                     ("h=gaussian", torch.nn.functional.normalize(torch.randn(256, cols, generator=g), dim=1))):
        z, zq = h @ Wf.T, h @ wq.T
        zc = z - z.mean(dim=1, keepdim=True)
        d = zq - z
        out[label] = {"logit_err_rel_to_centered_rms_pct": round(100 * float(d.std() / zc.std()), 4)}
    return out


res = {"shape": [rows, cols], "bf16_mantissa_note": "BF16 itself rounds to 8 significant bits (rel. step 2^-8)"}
try:
    prod = mxfp8_production(W)
    res["mxfp8_production"] = report("MXFP8 E4M3 block-32 pow2 scale (b12x quantize_mxfp8_rows_torch)", prod)
    res["production_equals_reference_impl"] = bool(torch.equal(prod, mxfp8_reference(Wf)))
except Exception as exc:  # production quantizer may need CUDA
    res["mxfp8_production_error"] = repr(exc)[:300]
    res["mxfp8_reference"] = report("MXFP8 E4M3 block-32 pow2 scale (reference reimplementation)", mxfp8_reference(Wf))
res["int8_block32_q8_0_like"] = report("INT8 block-32 linear scale (GGUF Q8_0-like)", int8_block32(Wf))
print(json.dumps(res, indent=1))
