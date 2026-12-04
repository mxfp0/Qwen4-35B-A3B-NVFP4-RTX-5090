"""FP8 per-channel drafter linears; draft numerics only move acceptance since the target verifies. Needs fp8_kernel.py first."""
from pathlib import Path

path = Path("/sgl-workspace/sglang/python/sglang/srt/model_executor/model_runner_components/load_model_utils.py")
text = path.read_text()
anchor = "    monkey_patch_vllm_parallel_state(reverse=True)\n\n    return LoadedModel("
if "_fp8_draft(model)" not in text:
    assert text.count(anchor) == 1, "load_model_utils anchor not found"
    text = text.replace(anchor, """    if is_draft_worker:
        _fp8_draft(model)
""" + anchor)
    text += '''

def _fp8_draft(model):
    import re

    from sglang.kernels.ops.gemm import fp8_dense_gemv
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    count = size = 0
    for name, module in model.named_modules():
        weight = getattr(module, "weight", None)
        # These are read directly as plain BF16 matrices (draft KV materialization, context projection).
        if (weight is None or re.search(r"(lm_head|qkv_proj|kernel_projection|(^|\\.)fc)$", name) or weight.stride(0) == 0
                or not isinstance(getattr(module, "quant_method", None), UnquantizedLinearMethod)
                or not fp8_dense_gemv.eligible(weight)):
            continue
        module.fp8_dense_weight, module.fp8_dense_scale = fp8_dense_gemv.quantize(weight.data)
        weight.data = torch.empty(1, dtype=weight.dtype, device=weight.device).expand(weight.shape)
        count += 1
        size += weight.numel() * 2
    torch.cuda.empty_cache()
    print(f"FP8_DRAFT: {count} linears, {size / 2**30:.3f} GiB bf16 -> fp8", flush=True)
'''
    path.write_text(text)
print("fp8_draft: patched")
