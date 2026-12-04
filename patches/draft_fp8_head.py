"""FP8 copy of the target lm_head for DFlash draft candidates only; the target verifies with the BF16 head. Needs fp8_kernel.py first."""
from pathlib import Path

srt = Path("/sgl-workspace/sglang/python/sglang/srt")


def patch(path, anchor, new, tag):
    text = path.read_text()
    if tag in text:
        return
    assert text.count(anchor) == 1, f"{path.name}: anchor not found"
    path.write_text(text.replace(anchor, new))


patch(srt / "models/dflash.py",
      """    if not use_quant_head:
        weight = lm_head.weight
        h = hidden.to(weight.dtype)
""",
      """    if not use_quant_head:
        weight = lm_head.weight
        h = hidden.to(weight.dtype)
        fp8_head = getattr(lm_head, "draft_fp8_head", None)
        if fp8_head is not None and h.dim() == 2 and h.shape[0] <= 32:
            from sglang.kernels.ops.gemm import fp8_dense_gemv

            return fp8_dense_gemv.fp8_gemv(h.contiguous(), fp8_head[0][:num_org], fp8_head[1][:num_org])
""", "draft_fp8_head")
patch(srt / "model_executor/model_runner_components/load_model_utils.py",
      "    monkey_patch_vllm_parallel_state(reverse=True)\n\n    return LoadedModel(",
      """    if not is_draft_worker and getattr(model, "lm_head", None) is not None:
        from sglang.kernels.ops.gemm import fp8_dense_gemv

        model.lm_head.draft_fp8_head = fp8_dense_gemv.quantize(model.lm_head.weight.data)
        print("DRAFT_FP8_HEAD: quantized", tuple(model.lm_head.weight.shape), flush=True)
    monkey_patch_vllm_parallel_state(reverse=True)

    return LoadedModel(""", "draft_fp8_head")
print("draft_fp8_head: patched")
