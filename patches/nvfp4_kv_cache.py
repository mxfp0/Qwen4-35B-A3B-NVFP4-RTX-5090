#!/usr/bin/env python3
"""Patch b12x and hyperflare-recipes for inline 144-byte NVFP4 QSA KV cache on SM120.

Inline per-token-head layout for head_dim=256 (torch.uint8, 16-byte aligned):
  bytes [0..127]   : 256 packed E2M1 nibbles (2 elements/byte, low nibble first)
  bytes [128..143] : 16 block-16 FP8 E4M3FN scales (1 scale per 16 elements)

Quantization formula matches Qwen4 / SGLang #55684 (fp4_e4m3_block16):
  scale = fp8_e4m3fn(clamp(amax * (1/6), 2^-9, 448.0))
  q     = e2m1_rn_satfinite(div_rn_f32(x, float(scale)))
"""
from __future__ import annotations

import pathlib
import sys


def patch_file(path: pathlib.Path, edits: list[tuple[str, str]]) -> None:
    text = path.read_text()
    for idx, (old, new) in enumerate(edits):
        if new in text and old not in text:
            continue
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{path}: edit #{idx} expected 1 match, found {count}.\nTARGET:\n{old[:300]}"
            )
        text = text.replace(old, new, 1)
    path.write_text(text)
    print(f"[patched] {path}")


def main() -> None:
    import b12x

    bp = pathlib.Path(b12x.__file__).parent
    rp = pathlib.Path("/opt/hyperflare-recipes/hyperflare_recipes")

    # 1. b12x/_lib/intrinsics/packed.py: add SM120 nvfp4x16 -> bf16x16 exact dequant
    patch_file(
        bp / "_lib/intrinsics/packed.py",
        [
            (
                """@dsl_user_op
def nvfp4_pair_to_bf16x2_sm120(""",
                """@dsl_user_op
def nvfp4x16_to_bfloat2x8_sm120(
    packed_lo: Uint32, packed_hi: Uint32, scale: Uint32, *, loc=None, ip=None
) -> Tuple[Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32, Uint32]:
    \"\"\"Decode 16 packed E2M1 nibbles (2 x u32) and 1 E4M3 scale byte to 8 x bf16x2 on SM120a.

    Every finite E2M1 * E4M3 product is exactly representable in BF16.
    \"\"\"
    result = llvm.inline_asm(
        llvm.StructType.get_literal([T.i32()] * 8),
        [
            Uint32(packed_lo).ir_value(loc=loc, ip=ip),
            Uint32(packed_hi).ir_value(loc=loc, ip=ip),
            Uint32(scale).ir_value(loc=loc, ip=ip),
        ],
        \"\"\"
        {
            .reg .b8 q0, q1, q2, q3, q4, q5, q6, q7;
            .reg .b16 sf;
            .reg .b32 sf_pair, factors, t, v0, v1, v2, v3, v4, v5, v6, v7;
            shl.b32 sf_pair, $10, 8;
            or.b32 sf_pair, $10, sf_pair;
            cvt.u16.u32 sf, sf_pair;
            cvt.rn.bf16x2.e4m3x2 factors, sf;

            cvt.u8.u32 q0, $8;
            shr.u32 t, $8, 8;
            cvt.u8.u32 q1, t;
            shr.u32 t, $8, 16;
            cvt.u8.u32 q2, t;
            shr.u32 t, $8, 24;
            cvt.u8.u32 q3, t;

            cvt.u8.u32 q4, $9;
            shr.u32 t, $9, 8;
            cvt.u8.u32 q5, t;
            shr.u32 t, $9, 16;
            cvt.u8.u32 q6, t;
            shr.u32 t, $9, 24;
            cvt.u8.u32 q7, t;

            cvt.rn.bf16x2.e2m1x2 v0, q0;
            cvt.rn.bf16x2.e2m1x2 v1, q1;
            cvt.rn.bf16x2.e2m1x2 v2, q2;
            cvt.rn.bf16x2.e2m1x2 v3, q3;
            cvt.rn.bf16x2.e2m1x2 v4, q4;
            cvt.rn.bf16x2.e2m1x2 v5, q5;
            cvt.rn.bf16x2.e2m1x2 v6, q6;
            cvt.rn.bf16x2.e2m1x2 v7, q7;

            mul.bf16x2 $0, v0, factors;
            mul.bf16x2 $1, v1, factors;
            mul.bf16x2 $2, v2, factors;
            mul.bf16x2 $3, v3, factors;
            mul.bf16x2 $4, v4, factors;
            mul.bf16x2 $5, v5, factors;
            mul.bf16x2 $6, v6, factors;
            mul.bf16x2 $7, v7, factors;
        }
        \"\"\",
        "=r,=r,=r,=r,=r,=r,=r,=r,r,r,r",
        has_side_effects=False,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return tuple(
        Uint32(llvm.extractvalue(T.i32(), result, [i], loc=loc, ip=ip))
        for i in range(8)
    )


@dsl_user_op
def nvfp4_pair_to_bf16x2_sm120(""",
            ),
        ],
    )

    # 2. b12x/attention/paged_decode/_kv_write.py: add kv_nvfp4 support
    patch_file(
        bp / "attention/paged_decode/_kv_write.py",
        [
            (
                """from cutlass import Float32, Int32, Uint32, const_expr
from cutlass.cutlass_dsl import Int64

from b12x._lib.intrinsics.conversion import cvt_f32x4_to_e4m3x4
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    st_global_v4_u32,
    u32_as_f32,
)""",
                """from cutlass import Float32, Int32, Uint8, Uint32, const_expr
from cutlass.cutlass_dsl import Int64

from b12x._lib.intrinsics.conversion import (
    cvt_f32_to_e4m3,
    cvt_f32x4_to_e4m3x4,
    fp8_e4m3_to_f32,
)
from b12x._lib.intrinsics.math import fmax_f32, fmin_f32
from b12x._lib.intrinsics.memory import (
    get_ptr_as_int64,
    ld_global_v4_u32,
    st_global_u8,
    st_global_u64,
    st_global_v4_u32,
    u32_as_f32,
)
from b12x._lib.intrinsics.quantization import max_abs_16, quantize_and_pack_16_div_rn""",
            ),
            (
                """    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim_k: int,
        head_dim_v: int,
        page_size: int,
        kv_fp8: bool,
    ):
        self.page_size = int(page_size)
        self.kv_fp8 = bool(kv_fp8)
        # Source (BF16) elements per 16-byte destination store.
        self.vec = 16 if self.kv_fp8 else 8
        self.cache_elem_bytes = 1 if self.kv_fp8 else 2""",
                """    def __init__(
        self,
        *,
        num_kv_heads: int,
        head_dim_k: int,
        head_dim_v: int,
        page_size: int,
        kv_fp8: bool,
        kv_nvfp4: bool = False,
    ):
        self.page_size = int(page_size)
        self.head_dim_k = int(head_dim_k)
        self.head_dim_v = int(head_dim_v)
        self.kv_fp8 = bool(kv_fp8)
        self.kv_nvfp4 = bool(kv_nvfp4)
        self.vec_16 = self.kv_fp8 or self.kv_nvfp4
        # Source (BF16) elements per vector: 16 for FP8/NVFP4, 8 for BF16.
        self.vec = 16 if self.vec_16 else 8
        self.cache_elem_bytes = 1 if self.vec_16 else 2""",
            ),
            (
                """            for i in cutlass.range_constexpr(self.iters):
                if Int32(tidx) + Int32(i * KV_WRITE_THREADS) < Int32(self.total_vecs):
                    head64 = Int64(heads[i])
                    dst = cutlass.select_(
                        is_key[i],
                        k_row + (head64 * Int64(k_cache.stride[2]) + cols[i]) * eb,
                        v_row + (head64 * Int64(v_cache.stride[2]) + cols[i]) * eb,
                    )
                    self._store(dst, rows[i], cutlass.select_(is_key[i], k_s, v_s))""",
                """            for i in cutlass.range_constexpr(self.iters):
                if Int32(tidx) + Int32(i * KV_WRITE_THREADS) < Int32(self.total_vecs):
                    head64 = Int64(heads[i])
                    if const_expr(self.kv_nvfp4):
                        head_base = cutlass.select_(
                            is_key[i],
                            k_row + head64 * Int64(k_cache.stride[2]),
                            v_row + head64 * Int64(v_cache.stride[2]),
                        )
                        scale_off = cutlass.select_(
                            is_key[i],
                            Int64(self.head_dim_k // 2),
                            Int64(self.head_dim_v // 2),
                        )
                        self._store_nvfp4(head_base, cols[i], scale_off, rows[i])
                    else:
                        dst = cutlass.select_(
                            is_key[i],
                            k_row + (head64 * Int64(k_cache.stride[2]) + cols[i]) * eb,
                            v_row + (head64 * Int64(v_cache.stride[2]) + cols[i]) * eb,
                        )
                        self._store(dst, rows[i], cutlass.select_(is_key[i], k_s, v_s))""",
            ),
            (
                """    def _load(self, src: Int64):
        \"\"\"This thread's source vector: 8 BF16 values, or 16 for an FP8 store.\"\"\"
        a0, a1, a2, a3 = ld_global_v4_u32(src)
        if const_expr(self.kv_fp8):
            b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
            return a0, a1, a2, a3, b0, b1, b2, b3
        return a0, a1, a2, a3""",
                """    def _load(self, src: Int64):
        \"\"\"This thread's source vector: 8 BF16 values, or 16 for FP8/NVFP4.\"\"\"
        a0, a1, a2, a3 = ld_global_v4_u32(src)
        if const_expr(self.vec_16):
            b0, b1, b2, b3 = ld_global_v4_u32(src + Int64(16))
            return a0, a1, a2, a3, b0, b1, b2, b3
        return a0, a1, a2, a3

    @cute.jit
    def _store_nvfp4(self, head_base: Int64, col: Int64, scale_off: Int64, row):
        \"\"\"Quantize 16 BF16 values to inline block-16 NVFP4 (Qwen4 fp4_e4m3_block16).\"\"\"
        a0, a1, a2, a3, b0, b1, b2, b3 = row
        top = Uint32(0xFFFF0000)
        vals = cute.make_rmem_tensor((16,), Float32)
        vals[0] = u32_as_f32(a0 << Uint32(16))
        vals[1] = u32_as_f32(a0 & top)
        vals[2] = u32_as_f32(a1 << Uint32(16))
        vals[3] = u32_as_f32(a1 & top)
        vals[4] = u32_as_f32(a2 << Uint32(16))
        vals[5] = u32_as_f32(a2 & top)
        vals[6] = u32_as_f32(a3 << Uint32(16))
        vals[7] = u32_as_f32(a3 & top)
        vals[8] = u32_as_f32(b0 << Uint32(16))
        vals[9] = u32_as_f32(b0 & top)
        vals[10] = u32_as_f32(b1 << Uint32(16))
        vals[11] = u32_as_f32(b1 & top)
        vals[12] = u32_as_f32(b2 << Uint32(16))
        vals[13] = u32_as_f32(b2 & top)
        vals[14] = u32_as_f32(b3 << Uint32(16))
        vals[15] = u32_as_f32(b3 & top)
        amax = max_abs_16(vals)
        # Match Qwen4 / SGLang #55684: scale = fp8_e4m3(clamp(amax * (1/6), 2^-9, 448.0))
        scale_f32 = fmin_f32(
            fmax_f32(amax * Float32(1.0 / 6.0), Float32(2.0**-9)),
            Float32(448.0),
        )
        scale_u32 = cvt_f32_to_e4m3(scale_f32)
        scale_byte = Uint8(scale_u32 & Uint32(0xFF))
        scale_q = fp8_e4m3_to_f32(scale_u32)
        packed64 = quantize_and_pack_16_div_rn(vals, scale_q)
        st_global_u64(head_base + (col >> Int64(1)), packed64)
        st_global_u8(head_base + scale_off + (col >> Int64(4)), scale_byte)""",
            ),
        ],
    )

    # 3. b12x/attention/paged_kv_write/_tuning.py & _preparation.py
    patch_file(
        bp / "attention/paged_kv_write/_tuning.py",
        [
            (
                """        if self.kv_dtype not in ("bfloat16", "float8_e4m3fn"):
            raise ValueError("paged KV writes require BF16 or FP8 E4M3 caches")
        vector = 16 if self.kv_dtype == "float8_e4m3fn" else 8""",
                """        if self.kv_dtype not in ("bfloat16", "float8_e4m3fn", "uint8"):
            raise ValueError("paged KV writes require BF16, FP8 E4M3, or packed NVFP4 (uint8) caches")
        vector = 16 if self.kv_dtype in ("float8_e4m3fn", "uint8") else 8""",
            ),
        ],
    )

    patch_file(
        bp / "attention/paged_kv_write/_preparation.py",
        [
            (
                """    q = PagedKVWriteQuery(**dict(payload))
    fp8 = q.kv_dtype == "float8_e4m3fn"
    operands = tuple(
        make_fake_tensor(
            dtype,
            tuple(cute.sym_int(32) for _ in range(rank)),
            tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
            assumed_align=align,
        )
        for _, rank, dtype, align in _operands(fp8)
    )
    with torch.cuda.device(ordinal):
        return b12x_compile(
            PagedKVWriteKernel(
                num_kv_heads=q.num_kv_heads,
                head_dim_k=q.head_dim_k,
                head_dim_v=q.head_dim_v,
                page_size=q.page_size,
                kv_fp8=fp8,
            ),""",
                """    q = PagedKVWriteQuery(**dict(payload))
    fp8 = q.kv_dtype == "float8_e4m3fn"
    nvfp4 = q.kv_dtype == "uint8"
    operands = tuple(
        make_fake_tensor(
            dtype,
            tuple(cute.sym_int(32) for _ in range(rank)),
            tuple(cute.sym_int(64) for _ in range(rank - 1)) + (1,),
            assumed_align=align,
        )
        for _, rank, dtype, align in _operands(fp8 or nvfp4)
    )
    with torch.cuda.device(ordinal):
        return b12x_compile(
            PagedKVWriteKernel(
                num_kv_heads=q.num_kv_heads,
                head_dim_k=q.head_dim_k,
                head_dim_v=q.head_dim_v,
                page_size=q.page_size,
                kv_fp8=fp8,
                kv_nvfp4=nvfp4,
            ),""",
            ),
            (
                """        q = self.query
        fp8 = q.kv_dtype == "float8_e4m3fn"
        tensors = dict(
            key=key,
            value=value,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=slot_mapping,
        )
        for name, rank, _, align in _operands(fp8)[:5]:
            _check_layout(
                name, tensors[name], device=self.device, rank=rank, align=align
            )
        tokens = slot_mapping.numel()
        if slot_mapping.dtype != torch.int64:
            raise ValueError("slot_mapping must be contiguous int64 [T]")
        for name, rows, dim in (
            ("key", key, q.head_dim_k),
            ("value", value, q.head_dim_v),
        ):
            if rows.dtype != torch.bfloat16 or tuple(rows.shape[1:]) != (
                q.num_kv_heads,
                dim,
            ):
                raise ValueError(f"{name} must be BF16 [T, {q.num_kv_heads}, {dim}]")
            if rows.shape[0] < tokens:
                raise ValueError(f"{name} has fewer rows than slot_mapping")
        allowed = (torch.float8_e4m3fn, torch.uint8) if fp8 else (torch.bfloat16,)
        for name, cache, dim in (
            ("k_cache", k_cache, q.head_dim_k),
            ("v_cache", v_cache, q.head_dim_v),
        ):
            if tuple(cache.shape[1:]) != (q.page_size, q.num_kv_heads, dim):
                raise ValueError(f"{name} geometry differs from preparation")
            if cache.dtype not in allowed:
                raise ValueError(f"{name} dtype differs from preparation")
        if k_cache.shape[0] != v_cache.shape[0]:
            raise ValueError("K/V caches must have the same page count")
        if fp8:
            for name, scale in (("k_scale", k_scale), ("v_scale", v_scale)):
                if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
                    raise ValueError(f"{name} must be one float32 value")
                scale = scale.reshape(1)
                _check_layout(name, scale, device=self.device, rank=1, align=4)
                tensors[name] = scale
            tensors["k_cache"] = k_cache.view(torch.uint8)
            tensors["v_cache"] = v_cache.view(torch.uint8)
        else:
            unused = self.dummy_scale if dummy_scale is None else dummy_scale
            if unused is None or unused.dtype != torch.float32 or unused.numel() != 1:
                raise ValueError("BF16 cache write requires one float32 placeholder")
            unused = unused.reshape(1)
            _check_layout("dummy_scale", unused, device=self.device, rank=1, align=4)
            tensors["k_scale"] = tensors["v_scale"] = unused
        if not tokens:
            return
        args = []
        for name, _, dtype, align in _operands(fp8):""",
                """        q = self.query
        fp8 = q.kv_dtype == "float8_e4m3fn"
        nvfp4 = q.kv_dtype == "uint8"
        tensors = dict(
            key=key,
            value=value,
            k_cache=k_cache,
            v_cache=v_cache,
            slot_mapping=slot_mapping,
        )
        for name, rank, _, align in _operands(fp8 or nvfp4)[:5]:
            _check_layout(
                name, tensors[name], device=self.device, rank=rank, align=align
            )
        tokens = slot_mapping.numel()
        if slot_mapping.dtype != torch.int64:
            raise ValueError("slot_mapping must be contiguous int64 [T]")
        for name, rows, dim in (
            ("key", key, q.head_dim_k),
            ("value", value, q.head_dim_v),
        ):
            if rows.dtype != torch.bfloat16 or tuple(rows.shape[1:]) != (
                q.num_kv_heads,
                dim,
            ):
                raise ValueError(f"{name} must be BF16 [T, {q.num_kv_heads}, {dim}]")
            if rows.shape[0] < tokens:
                raise ValueError(f"{name} has fewer rows than slot_mapping")
        if fp8:
            allowed = (torch.float8_e4m3fn, torch.uint8)
        elif nvfp4:
            allowed = (torch.uint8,)
        else:
            allowed = (torch.bfloat16,)
        for name, cache, dim in (
            ("k_cache", k_cache, q.head_dim_k),
            ("v_cache", v_cache, q.head_dim_v),
        ):
            expected_dim = (dim // 2 + dim // 16) if nvfp4 else dim
            if tuple(cache.shape[1:]) != (q.page_size, q.num_kv_heads, expected_dim):
                raise ValueError(f"{name} geometry differs from preparation")
            if cache.dtype not in allowed:
                raise ValueError(f"{name} dtype differs from preparation")
        if k_cache.shape[0] != v_cache.shape[0]:
            raise ValueError("K/V caches must have the same page count")
        if fp8:
            for name, scale in (("k_scale", k_scale), ("v_scale", v_scale)):
                if scale is None or scale.dtype != torch.float32 or scale.numel() != 1:
                    raise ValueError(f"{name} must be one float32 value")
                scale = scale.reshape(1)
                _check_layout(name, scale, device=self.device, rank=1, align=4)
                tensors[name] = scale
            tensors["k_cache"] = k_cache.view(torch.uint8)
            tensors["v_cache"] = v_cache.view(torch.uint8)
        else:
            unused = self.dummy_scale if dummy_scale is None else dummy_scale
            if unused is None and k_scale is not None:
                unused = k_scale
            if unused is None or unused.dtype != torch.float32 or unused.numel() != 1:
                raise ValueError("BF16/NVFP4 cache write requires one float32 placeholder")
            unused = unused.reshape(1)
            _check_layout("dummy_scale", unused, device=self.device, rank=1, align=4)
            tensors["k_scale"] = tensors["v_scale"] = unused
        if not tokens:
            return
        args = []
        for name, _, dtype, align in _operands(fp8 or nvfp4):""",
            ),
        ],
    )

    # 4. b12x/attention/paged/_selected_forward.py: add inline NVFP4 loader
    patch_file(
        bp / "attention/paged/_selected_forward.py",
        [
            (
                """from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    Uint32,
    const_expr,
)""",
                """from cutlass import (
    BFloat16,
    Float32,
    Float8E4M3FN,
    Int32,
    Int64,
    Uint8,
    Uint32,
    const_expr,
)""",
            ),
            (
                """from b12x._lib.intrinsics.packed import fp8x4_e4m3_to_bfloat2x2_native_sm120
from b12x._lib.intrinsics.memory import (
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)""",
                """from b12x._lib.intrinsics.packed import (
    fp8x4_e4m3_to_bfloat2x2_native_sm120,
    nvfp4x16_to_bfloat2x8_sm120,
)
from b12x._lib.intrinsics.memory import (
    ld_global_nc_u8,
    ld_global_nc_v2_u32,
    ld_global_nc_v4_u32,
    shared_ptr_to_u32,
    st_shared_v4_u32,
)""",
            ),
            (
                """        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        direct_output: bool,""",
                """        q_heads: int,
        kv_heads: int,
        kv_is_fp8: bool,
        kv_is_nvfp4: bool = False,
        direct_output: bool,""",
            ),
            (
                """        self.kv_is_fp8 = bool(kv_is_fp8)
        self.direct_output = bool(direct_output)""",
                """        self.kv_is_fp8 = bool(kv_is_fp8)
        self.kv_is_nvfp4 = bool(kv_is_nvfp4)
        self.use_16elem_loader = self.kv_is_fp8 or self.kv_is_nvfp4
        self.direct_output = bool(direct_output)""",
            ),
            (
                "        self.qk_n_warps = 4 if (self.kv_warps >= 2 and self.kv_is_fp8) else 1",
                "        self.qk_n_warps = 4 if (self.kv_warps >= 2 and self.use_16elem_loader) else 1",
            ),
            (
                """        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    def _shared_layouts(""",
                """        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    @cute.jit
    def _load_nvfp4_vector_to_bf16_shared(
        self,
        source: cute.Pointer,
        source_base: Int64,
        destination: cute.Tensor,
        token: Int32,
        dimension_base: Int32,
    ) -> None:
        p0 = Uint32(0)
        p1 = Uint32(0)
        sf = Uint32(0)
        if source_base >= Int64(0):
            data_off = (dimension_base >> Int32(1)).to(Int64)
            scale_off = Int64(self.head_dim // 2) + (dimension_base >> Int32(4)).to(Int64)
            if const_expr(self.circular):
                data_addr = source_base + data_off
                scale_addr = source_base + scale_off
            else:
                data_addr = _pointer_as_int64(source, source_base + data_off)
                scale_addr = _pointer_as_int64(source, source_base + scale_off)
            p0, p1 = ld_global_nc_v2_u32(data_addr)
            sf = Uint32(ld_global_nc_u8(scale_addr))
        y00, y01, y10, y11, y20, y21, y30, y31 = nvfp4x16_to_bfloat2x8_sm120(
            p0, p1, sf
        )
        destination0 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx((token, dimension_base), destination.layout)
        )
        destination1 = shared_ptr_to_u32(
            destination.iterator
            + cute.crd2idx(
                (token, dimension_base + Int32(8)),
                destination.layout,
            )
        )
        st_shared_v4_u32(destination0, y00, y01, y10, y11)
        st_shared_v4_u32(destination1, y20, y21, y30, y31)

    def _shared_layouts(""",
            ),
            (
                "        if const_expr(not self.kv_is_fp8):",
                "        if const_expr(not self.use_16elem_loader):",
            ),
            (
                """                else:
                    self._load_fp8_vector_to_bf16_shared(
                        key_cache,
                        key_base,
                        shared_key,
                        token,
                        dimension_base,
                    )
                    self._load_fp8_vector_to_bf16_shared(
                        value_cache,
                        value_base,
                        shared_value,
                        token,
                        dimension_base,
                    )""",
                """                elif const_expr(self.kv_is_nvfp4):
                    self._load_nvfp4_vector_to_bf16_shared(
                        key_cache,
                        key_base,
                        shared_key,
                        token,
                        dimension_base,
                    )
                    self._load_nvfp4_vector_to_bf16_shared(
                        value_cache,
                        value_base,
                        shared_value,
                        token,
                        dimension_base,
                    )
                else:
                    self._load_fp8_vector_to_bf16_shared(
                        key_cache,
                        key_base,
                        shared_key,
                        token,
                        dimension_base,
                    )
                    self._load_fp8_vector_to_bf16_shared(
                        value_cache,
                        value_base,
                        shared_value,
                        token,
                        dimension_base,
                    )""",
            ),
            (
                """        request_id_type = Int32 if request_id_bits == 32 else Int64
        kv_type = Float8E4M3FN if kv_dtype == torch.float8_e4m3fn else BFloat16
        kernel = _SelectedPositionPagedForwardKernel(
            q_heads=q_heads,
            kv_heads=kv_heads,
            kv_is_fp8=kv_dtype == torch.float8_e4m3fn,
            direct_output=direct_output,""",
                """        request_id_type = Int32 if request_id_bits == 32 else Int64
        if kv_dtype == torch.float8_e4m3fn:
            kv_type = Float8E4M3FN
        elif kv_dtype == torch.uint8:
            kv_type = Uint8
        else:
            kv_type = BFloat16
        kernel = _SelectedPositionPagedForwardKernel(
            q_heads=q_heads,
            kv_heads=kv_heads,
            kv_is_fp8=kv_dtype == torch.float8_e4m3fn,
            kv_is_nvfp4=kv_dtype == torch.uint8,
            direct_output=direct_output,""",
            ),
            (
                """        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _pointer(partial_output, Float32),""",
                """        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if key_cache.dtype == torch.float8_e4m3fn:
            kv_type = Float8E4M3FN
        elif key_cache.dtype == torch.uint8:
            kv_type = Uint8
        else:
            kv_type = BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _pointer(partial_output, Float32),""",
            ),
            (
                """        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32),""",
                """        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if key_cache.dtype == torch.float8_e4m3fn:
            kv_type = Float8E4M3FN
        elif key_cache.dtype == torch.uint8:
            kv_type = Uint8
        else:
            kv_type = BFloat16
        run_compiled(
            raw,
            (
                _pointer(query, BFloat16),
                _pointer(key_cache, kv_type),
                _pointer(value_cache, kv_type),
                _pointer(k_descale, Float32)
                if k_descale is not None
                else _fake_pointer(Float32),
                _pointer(v_descale, Float32)
                if v_descale is not None
                else _fake_pointer(Float32),
                _pointer(block_table, Int32),
                _pointer(request_ids, request_id_type),
                _pointer(selected_positions, Int32),
                _pointer(query_positions, Int64),
                _fake_pointer(Float32),""",
            ),
        ],
    )

    # 5. b12x/attention/qsa/_sparse_gqa.py, _sparse_gqa_cute_config.py, _tuning.py, _contract.py
    patch_file(
        bp / "attention/qsa/_sparse_gqa.py",
        [
            (
                """    if cache_dim != head_dim:
        raise ValueError("key_cache head dimension must match query")
    if q_heads % kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("key_cache must be BF16 or FP8 E4M3FN")""",
                """    expected_cache_dim = (
        head_dim // 2 + head_dim // 16 if key_cache.dtype == torch.uint8 else head_dim
    )
    if cache_dim != expected_cache_dim:
        raise ValueError("key_cache head dimension must match query")
    if q_heads % kv_heads:
        raise ValueError("q_heads must be divisible by kv_heads")
    if key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8):
        raise TypeError("key_cache must be BF16, FP8 E4M3FN, or packed NVFP4 (uint8)")""",
            ),
            (
                """        from ..paged._selected_forward import (
            BFloat16,
            Float8E4M3FN,
            Float32,
            Int32,
            Int64,
            _fake_pointer,
            _pointer,
            current_cuda_stream,
            run_compiled,
        )

        direct = rows > split_row_limit(int(key_cache.shape[2]))
        raw = _prepared["direct" if direct else "split"]
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        kv_type = Float8E4M3FN if key_cache.dtype == torch.float8_e4m3fn else BFloat16""",
                """        from ..paged._selected_forward import (
            BFloat16,
            Float8E4M3FN,
            Float32,
            Int32,
            Int64,
            Uint8,
            _fake_pointer,
            _pointer,
            current_cuda_stream,
            run_compiled,
        )

        direct = rows > split_row_limit(int(key_cache.shape[2]))
        raw = _prepared["direct" if direct else "split"]
        request_id_type = Int32 if request_ids.dtype == torch.int32 else Int64
        if key_cache.dtype == torch.float8_e4m3fn:
            kv_type = Float8E4M3FN
        elif key_cache.dtype == torch.uint8:
            kv_type = Uint8
        else:
            kv_type = BFloat16""",
            ),
        ],
    )

    patch_file(
        bp / "attention/qsa/_sparse_gqa_cute_config.py",
        [
            (
                """        and int(key_cache.shape[0]) > 0
        and int(key_cache.shape[3]) == head_dim
        and int(selected_positions.shape[0]) >= rows
    ):
        return False
    if not query.is_cuda:
        return False
    if (
        query.dtype != torch.bfloat16
        or key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn)""",
                """        and int(key_cache.shape[0]) > 0
        and int(key_cache.shape[3])
        == (head_dim // 2 + head_dim // 16 if key_cache.dtype == torch.uint8 else head_dim)
        and int(selected_positions.shape[0]) >= rows
    ):
        return False
    if not query.is_cuda:
        return False
    if (
        query.dtype != torch.bfloat16
        or key_cache.dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8)""",
            ),
        ],
    )

    patch_file(
        bp / "attention/qsa/_tuning.py",
        [
            (
                '    if query.kv_dtype not in ("bfloat16", "float8_e4m3fn"):',
                '    if query.kv_dtype not in ("bfloat16", "float8_e4m3fn", "uint8"):',
            ),
        ],
    )

    patch_file(
        bp / "attention/qsa/_contract.py",
        [
            (
                """    if kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        raise TypeError("QSA main KV cache dtype must be BF16 or FP8 E4M3FN")""",
                """    if kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8):
        raise TypeError("QSA main KV cache dtype must be BF16, FP8 E4M3FN, or packed NVFP4 (uint8)")""",
            ),
            (
                "    main_page_shape = (int(main_page_size), int(kv_heads), int(head_dim))",
                "    cache_head_dim = (int(head_dim) // 2 + int(head_dim) // 16) if kv_dtype == torch.uint8 else int(head_dim)\n    main_page_shape = (int(main_page_size), int(kv_heads), cache_head_dim)",
            ),
            (
                """        if self.kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn):
            raise TypeError("QSA main KV cache dtype must be BF16 or FP8 E4M3FN")""",
                """        if self.kv_dtype not in (torch.bfloat16, torch.float8_e4m3fn, torch.uint8):
            raise TypeError("QSA main KV cache dtype must be BF16, FP8 E4M3FN, or packed NVFP4 (uint8)")""",
            ),
            (
                """        "main_k_cache": (
            caps.num_main_cache_pages,
            caps.main_page_size,
            caps.kv_heads,
            caps.head_dim,
        ),
        "main_v_cache": (
            caps.num_main_cache_pages,
            caps.main_page_size,
            caps.kv_heads,
            caps.head_dim,
        ),""",
                """        "main_k_cache": (
            caps.num_main_cache_pages,
            caps.main_page_size,
            caps.kv_heads,
            (caps.head_dim // 2 + caps.head_dim // 16)
            if caps.kv_dtype == torch.uint8
            else caps.head_dim,
        ),
        "main_v_cache": (
            caps.num_main_cache_pages,
            caps.main_page_size,
            caps.kv_heads,
            (caps.head_dim // 2 + caps.head_dim // 16)
            if caps.kv_dtype == torch.uint8
            else caps.head_dim,
        ),""",
            ),
            (
                """        main_k = empty(
            (
                caps.num_main_cache_pages,
                caps.main_page_size,
                caps.kv_heads,
                caps.head_dim,
            ),
            caps.kv_dtype,
            "main_k_cache",
        )""",
                """        main_cache_dim = (
            caps.head_dim // 2 + caps.head_dim // 16
            if caps.kv_dtype == torch.uint8
            else caps.head_dim
        )
        main_k = empty(
            (
                caps.num_main_cache_pages,
                caps.main_page_size,
                caps.kv_heads,
                main_cache_dim,
            ),
            caps.kv_dtype,
            "main_k_cache",
        )""",
            ),
            (
                """    if main_k_cache.ndim != 4 or tuple(main_k_cache.shape[1:]) != (
        int(caps.main_page_size),
        int(caps.kv_heads),
        int(caps.head_dim),
    ):
        raise ValueError(
            "main_k_cache must have shape "
            f"[pages, {caps.main_page_size}, {caps.kv_heads}, {caps.head_dim}]"
        )""",
                """    expected_cache_dim = (
        int(caps.head_dim) // 2 + int(caps.head_dim) // 16
        if caps.kv_dtype == torch.uint8
        else int(caps.head_dim)
    )
    if main_k_cache.ndim != 4 or tuple(main_k_cache.shape[1:]) != (
        int(caps.main_page_size),
        int(caps.kv_heads),
        expected_cache_dim,
    ):
        raise ValueError(
            "main_k_cache must have shape "
            f"[pages, {caps.main_page_size}, {caps.kv_heads}, {expected_cache_dim}]"
        )""",
            ),
        ],
    )

    # 6. hyperflare-recipes: qwen38 state, attention, bootstrap, fixtures/qsa.py
    if rp.exists():
        patch_file(
            rp / "recipes/qwen38/state.py",
            [
                (
                    "            max_speculative_tokens=speculative_tokens, kv_dtype=torch.float8_e4m3fn,",
                    '            max_speculative_tokens=speculative_tokens, kv_dtype=(torch.uint8 if __import__("os").environ.get("QWEN4_KV_FORMAT", "fp8") == "nvfp4" else torch.float8_e4m3fn),',
                ),
            ],
        )
        patch_file(
            rp / "recipes/qwen38/attention.py",
            [
                (
                    "                                         max_speculative_tokens=draft_tokens, kv_dtype=torch.float8_e4m3fn)",
                    '                                         max_speculative_tokens=draft_tokens, kv_dtype=(torch.uint8 if __import__("os").environ.get("QWEN4_KV_FORMAT", "fp8") == "nvfp4" else torch.float8_e4m3fn))',
                ),
            ],
        )
        patch_file(
            rp / "recipes/qwen38/bootstrap.py",
            [
                (
                    '"kv_dtype": "float8_e4m3fn"',
                    '"kv_dtype": ("nvfp4_inline" if __import__("os").environ.get("QWEN4_KV_FORMAT", "fp8") == "nvfp4" else "float8_e4m3fn")',
                ),
            ],
        )
        patch_file(
            rp / "fixtures/qsa.py",
            [
                (
                    """                part.copy_(torch.randn(part.shape, dtype=torch.bfloat16, device=device,
                                       generator=generator).to(value.dtype))""",
                    """                if value.dtype == torch.uint8:
                    part.fill_(0x38)
                else:
                    part.copy_(torch.randn(part.shape, dtype=torch.bfloat16, device=device,
                                           generator=generator).to(value.dtype))""",
                ),
            ],
        )


if __name__ == "__main__":
    main()
