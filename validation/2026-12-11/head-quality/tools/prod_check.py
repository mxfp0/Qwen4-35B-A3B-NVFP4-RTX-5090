import json, struct, torch
shard = "/m/model-00003-of-00007.safetensors"
with open(shard, "rb") as fh:
    n = struct.unpack("<Q", fh.read(8))[0]; hdr = json.loads(fh.read(n)); meta = hdr["lm_head.weight"]
    s, e = meta["data_offsets"]; fh.seek(8 + n + s); raw = fh.read(e - s)
W = torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).reshape(meta["shape"])
from b12x.quantization.mxfp8 import quantize_mxfp8_rows_torch
rows, cols = W.shape; mism = 0; err2 = 0.0; w2 = 0.0
for st in range(0, rows, 8192):
    w = W[st:st + 8192].cuda().contiguous()
    blk = quantize_mxfp8_rows_torch(w)
    sc = blk.scale_rows.view(torch.uint8).reshape(-1, cols // 32).to(torch.int32)
    prod = blk.values.float() * torch.pow(2.0, (sc - 127).float()).repeat_interleave(32, dim=1)
    wf = w.float(); b = wf.reshape(-1, cols // 32, 32); m = b.abs().amax(dim=2, keepdim=True).clamp_min(1e-30)
    s2 = torch.pow(2.0, torch.ceil(torch.log2(m / 448.0)))
    ref = ((b / s2).to(torch.float8_e4m3fn).float() * s2).reshape(-1, cols)
    mism += int((prod != ref).sum()); err2 += float(((prod - wf) ** 2).sum()); w2 += float((wf ** 2).sum())
print(json.dumps({"elements": rows * cols, "production_vs_reference_mismatched_elements": mism,
                  "production_rel_fro_error_pct": round(100 * (err2 / w2) ** 0.5, 4)}))
