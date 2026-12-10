"""Convert BF16 GDN/QSA dense projections to MXFP8 online during Qwen4 export.

Matches the exact 130 dense projections quantized to MXFP8 in
JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid:
  - 30 GDN layers: linear_attn.{in_proj_qkv, in_proj_z, out_proj}
  - 10 QSA layers: self_attn.{q_proj, k_proj, v_proj, o_proj}
Leaves in_proj_a/in_proj_b, indexer.index_qk_proj, shared_expert, router,
hyper-connections, vision, embeddings, and lm_head in BF16.
"""
from pathlib import Path

p = Path("/opt/hyperflare-recipes/hyperflare_recipes/recipes/qwen38/weights.py")
t = p.read_text()

old_imp = "from hyperflare_recipes.components.weights import DirectWeightLoader, _aligned_range"
new_imp = "from hyperflare_recipes.components.weights import DirectWeightLoader, _aligned_range, quantize_bf16_linear_as_mxfp8"
if new_imp not in t:
    assert t.count(old_imp) == 1, "weights.py import anchor not found"
    t = t.replace(old_imp, new_imp)

old_gdn = '''        result = {
            "in_proj_qkvz": self.load_linear_group(qkvz_parts, row_ranges=(*qkv, value)),
            "in_proj_ba": self.load_linear_group(ba_parts, row_ranges=(heads, heads)),
            "out_proj": self.load_linear(f"{prefix}.out_proj", columns=value),
        }'''

new_gdn = '''        def _mxfp8_if_bf16(w):
            import torch
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16:
                return quantize_bf16_linear_as_mxfp8(w)
            return w

        qkvz_bf16 = all(self.linear_format(part) == "bfloat16" for part in qkvz_parts)
        out_bf16 = self.linear_format(f"{prefix}.out_proj") == "bfloat16"
        result = {
            "in_proj_qkvz": _mxfp8_if_bf16(self.load_linear_group(qkvz_parts, row_ranges=(*qkv, value), temporary=qkvz_bf16)),
            "in_proj_ba": self.load_linear_group(ba_parts, row_ranges=(heads, heads)),
            "out_proj": _mxfp8_if_bf16(self.load_linear(f"{prefix}.out_proj", columns=value, temporary=out_bf16)),
        }'''

if "qkvz_bf16" not in t:
    assert t.count(old_gdn) == 1, "weights.py load_gdn_projections anchor not found"
    t = t.replace(old_gdn, new_gdn)

old_qsa = '''        out = {
            "qkv_proj": self.load_linear_group(
                tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj")),
                row_ranges=(self.shard.partition(g.qsa_q_proj_width), kv, kv)),
            "o_proj": self.load_linear(f"{prefix}.o_proj", columns=self.shard.partition(g.qsa_o_proj_width)),
            "indexer.index_qk_proj": self.load_linear(f"{prefix}.indexer.index_qk_proj"),
        }'''

new_qsa = '''        def _mxfp8_if_bf16(w):
            import torch
            if isinstance(w, torch.Tensor) and w.dtype == torch.bfloat16:
                return quantize_bf16_linear_as_mxfp8(w)
            return w

        qkv_parts = tuple(f"{prefix}.{name}" for name in ("q_proj", "k_proj", "v_proj"))
        qkv_bf16 = all(self.linear_format(part) == "bfloat16" for part in qkv_parts)
        o_bf16 = self.linear_format(f"{prefix}.o_proj") == "bfloat16"
        out = {
            "qkv_proj": _mxfp8_if_bf16(self.load_linear_group(
                qkv_parts,
                row_ranges=(self.shard.partition(g.qsa_q_proj_width), kv, kv),
                temporary=qkv_bf16)),
            "o_proj": _mxfp8_if_bf16(self.load_linear(
                f"{prefix}.o_proj",
                columns=self.shard.partition(g.qsa_o_proj_width),
                temporary=o_bf16)),
            "indexer.index_qk_proj": self.load_linear(f"{prefix}.indexer.index_qk_proj"),
        }'''

if "qkv_bf16" not in t:
    assert t.count(old_qsa) == 1, "weights.py load_qsa_projections anchor not found"
    t = t.replace(old_qsa, new_qsa)

p.write_text(t)
print("patch_online_mxfp8_dense: patched")
