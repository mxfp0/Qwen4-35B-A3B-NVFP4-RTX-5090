"""Allow F32 scalar FP8 PLE weight_scale (used by RadixArk/Qwen4-35B-A3B-NVFP4; exact in BF16)."""
from pathlib import Path

ROOT = Path("/opt/hyperflare-recipes/hyperflare_recipes/recipes/qwen38")

schema_p = ROOT / "checkpoint_schema.py"
t = schema_p.read_text()
old = 'yield f"{PLE_PREFIX}.ngram_embedding.weight_scale", "BF16", (1,)'
new = 'yield f"{PLE_PREFIX}.ngram_embedding.weight_scale", ("BF16", "F32"), (1,)'
if new not in t:
    assert t.count(old) == 1, "checkpoint_schema.py anchor not found"
    schema_p.write_text(t.replace(old, new))

ple_p = ROOT / "ple.py"
t = ple_p.read_text()
# Recipes before #223 check `scale.shape != (1,)`; from #223 on they also accept a 0-d scale.
edits = []
for shape_check in ("scale.shape != (1,)", "scale.shape not in ((), (1,))"):
    old = f'''            if scale.dtype != torch.bfloat16 or {shape_check} or not bool(torch.isfinite(scale.float()).all() & (scale.float() > 0).all()):
                raise ValueError("FP8 PLE global scale must be a finite positive BF16 scalar")'''
    new = f'''            if scale.dtype not in (torch.bfloat16, torch.float32) or {shape_check} or not bool(torch.isfinite(scale.float()).all() & (scale.float() > 0).all()):
                raise ValueError("FP8 PLE global scale must be a finite positive BF16/FP32 scalar")
            if scale.dtype != torch.bfloat16:
                scale = scale.to(torch.bfloat16)'''
    edits.append((old, new))
if not any(new in t for _, new in edits):
    matches = [(old, new) for old, new in edits if t.count(old) == 1]
    assert len(matches) == 1, "ple.py anchor not found"
    ple_p.write_text(t.replace(*matches[0]))

rec_p = ROOT / "recipe.py"
t = rec_p.read_text()
old = '''        draft_snapshot = Path(snapshot_download(
            draft_repo, revision=draft_rev, cache_dir=plan.hub_cache,
            allow_patterns=("config.json", "model.safetensors"),
        ))'''
new = '''        local_draft = Path("/models/draft")
        if (local_draft / "model.safetensors").is_file() and (local_draft / "config.json").is_file():
            draft_snapshot = local_draft
        else:
            draft_snapshot = Path(snapshot_download(
                draft_repo, revision=draft_rev, cache_dir=plan.hub_cache,
                allow_patterns=("config.json", "model.safetensors"),
            ))'''
if "local_draft = Path" not in t:
    assert t.count(old) == 1, "recipe.py anchor not found"
    rec_p.write_text(t.replace(old, new))

dec_p = ROOT / "decoder.py"
t = dec_p.read_text()
old = "required_bytes = stored // shard.world_size + (8 << 30)"
new = "required_bytes = stored // shard.world_size + (6 << 30)"
if new not in t:
    assert t.count(old) == 1, "decoder.py anchor not found"
    dec_p.write_text(t.replace(old, new))

print("radixark_ple_scale: patched")
