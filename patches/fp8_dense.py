"""FP8 (per-output-channel) dense BF16 projections: FP8_DENSE=gdn,attn,shared. Needs fp8_kernel.py first."""
from pathlib import Path

ROOT = Path("/sgl-workspace/sglang/python/sglang")


def patch(path, anchor, new, tag):
    text = path.read_text()
    if tag in text:
        return
    assert text.count(anchor) == 1, f"{path.name}: anchor not found"
    path.write_text(text.replace(anchor, new))


srt = ROOT / "srt"
patch(srt / "models/qwen3_5.py",
      """    def _forward_input_proj(self, hidden_states: torch.Tensor):
""",
      """    def _forward_input_proj(self, hidden_states: torch.Tensor):
        fp8_fused = getattr(self, "fp8_dense_fused", None)
        if fp8_fused is not None and not isinstance(hidden_states, tuple):
            from sglang.kernels.ops.gemm import fp8_dense_gemv

            out = fp8_dense_gemv.linear(hidden_states, *fp8_fused)
            width = self._fused_in_proj_qkvz_width
            return out[:, :width], out[:, width:]
""", "fp8_dense_fused")
patch(srt / "model_executor/model_runner_components/load_model_utils.py",
      "    monkey_patch_vllm_parallel_state(reverse=True)\n\n    return LoadedModel(",
      """    if not is_draft_worker:
        _fp8_dense(model)
    monkey_patch_vllm_parallel_state(reverse=True)

    return LoadedModel(""", "_fp8_dense(model)")
text = (srt / "model_executor/model_runner_components/load_model_utils.py").read_text()
if "def _fp8_dense" not in text:
    text += '''

def _fp8_dense(model):
    import os
    import re

    from sglang.kernels.ops.gemm import fp8_dense_gemv
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    groups = {
        "gdn": r"linear_attn\\.(in_proj_qkvz|in_proj_ba|out_proj)$",
        "attn": r"self_attn\\.(qkv_proj|o_proj)$",
        "shared": r"shared_expert\\.\\w+$",
    }
    wanted = [g for g in os.environ.get("FP8_DENSE", "").split(",") if g]
    if not wanted:
        return
    # Same shape and dtype, one element of storage: the projections never read these again.
    meta = lambda w: torch.empty(1, dtype=w.dtype, device=w.device).expand(w.shape)
    stats = {}

    def note(group, weight):
        count, size = stats.get(group, (0, 0))
        stats[group] = (count + 1, size + weight.numel())

    for name, module in model.named_modules():
        fused = getattr(module, "_fused_in_proj_weight", None)
        if "gdn" in wanted and fused is not None and fp8_dense_gemv.eligible(fused):
            module.fp8_dense_fused = fp8_dense_gemv.quantize(fused)
            module._fused_in_proj_weight = None
            for proj in (module.in_proj_qkvz, module.in_proj_ba):
                proj.weight.data = meta(proj.weight)
            note("gdn-fused", fused)
            continue
        group = next((g for g in wanted if re.search(groups[g], name)), None)
        weight = getattr(module, "weight", None)
        if (group is None or weight is None or weight.stride(0) == 0
                or not isinstance(getattr(module, "quant_method", None), UnquantizedLinearMethod)
                or not fp8_dense_gemv.eligible(weight)):
            continue
        module.fp8_dense_weight, module.fp8_dense_scale = fp8_dense_gemv.quantize(weight.data)
        weight.data = meta(weight)
        note(group, module.fp8_dense_weight)
    torch.cuda.empty_cache()
    for g, (count, size) in stats.items():
        print(f"FP8_DENSE {g}: {count} tensors, {size * 2 / 2**30:.3f} GiB bf16 -> fp8", flush=True)
'''
    (srt / "model_executor/model_runner_components/load_model_utils.py").write_text(text)
print("fp8_dense: patched")
