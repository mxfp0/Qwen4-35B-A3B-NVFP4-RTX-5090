"""Enable the gfx95-only, non-causal DFlash split-KV kernel on CUDA with a causal mask: the Qwen4 drafter is causal."""
from pathlib import Path

ROOT = Path("/sgl-workspace/sglang/python/sglang/kernels/ops/attention")


def patch(path, pairs):
    text = path.read_text()
    for old, new in pairs:
        if text.count(old) == 1:
            text = text.replace(old, new)
        else:
            assert new in text, f"{path.name}: anchor not found: {old[:60]!r}"
    path.write_text(text)


patch(ROOT / "extend_attention.py", [
    ("""_use_dflash_block_splitkv = (
    _is_gfx95 or _gfx1250_try_gfx95()
) and envs.SGLANG_ROCM_MUSE_DFLASH_SPLITKV.get()""", "_use_dflash_block_splitkv = True"),
    ("""        and q_extend.shape[0] == batch_size * 8
        and not is_causal
""", """        and q_extend.shape[0] == batch_size * 8
"""),
    ("""            block_n=64 if wide else 128,
        )
        return""", """            block_n=64 if wide else 128,
            causal=bool(is_causal),
        )
        return"""),
])
patch(ROOT / "dflash_block_splitkv.py", [
    ("""    BN: tl.constexpr,
):
    qb, seq = tl.program_id(0), tl.program_id(1)""", """    BN: tl.constexpr,
    CAUSAL: tl.constexpr,
):
    qb, seq = tl.program_id(0), tl.program_id(1)"""),
    ("""        score = tl.where(valid_q[:, None] & (c[None, :] < qlen), score, float("-inf"))""",
     """        keep = valid_q[:, None] & (c[None, :] < qlen)
        if CAUSAL:
            keep &= c[None, :] <= qr[:, None]
        score = tl.where(keep, score, float("-inf"))"""),
    ("""    block_n=128,
):
    kvh = ke.shape[1]""", """    block_n=128,
    causal=False,
):
    kvh = ke.shape[1]"""),
    ("""        score = tl.dot(q.to(k.dtype), k) * (SCALE * 1.4426950408889634) * KS""",
     """        score = tl.dot(q, k.to(tl.bfloat16)) * (SCALE * 1.4426950408889634) * KS"""),
    ("""        block_n,
        num_warps=4,
        num_stages=1,
        matrix_instr_nonkdim=16,
    )""", """        block_n,
        causal,
        num_warps=4,
        num_stages=1,
    )"""),
])
print("dflash_splitkv_cuda: patched")
