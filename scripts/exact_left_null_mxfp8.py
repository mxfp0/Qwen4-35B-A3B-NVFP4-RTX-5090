#!/usr/bin/env python3
"""Exact monotonic 1-coord-per-column ExactLeftNull (ELN) optimization on the
MXFP8 E4M3FN lattice, anchored to an initial MXFP8-aligned safetensors file
(e.g., from GPTQ-MXFP8), guaranteeing 0.0 MXFP8 round-trip error.
"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from safetensors import safe_open
from safetensors.torch import save_file
import torch

GROUP_SIZE = 32
FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)


def build_e4m3_lut() -> np.ndarray:
    vals = []
    for byte in range(256):
        v = torch.tensor([byte], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()
        if np.isfinite(v):
            vals.append(v)
    return np.array(sorted(set(vals)), dtype=np.float32)


E4M3_LUT = build_e4m3_lut()
MAX_IDX = len(E4M3_LUT) - 1


def mxfp8_scales_torch(w_f32: torch.Tensor) -> torch.Tensor:
    blocks = w_f32.reshape(*w_f32.shape[:-1], -1, GROUP_SIZE)
    maximum = blocks.abs().amax(dim=-1, keepdim=True)
    ratio = torch.where(maximum > 0, maximum / FP8_MAX, torch.ones_like(maximum))
    return torch.exp2(ratio.log2().ceil().clamp(-127, 127))


def dequantize_mxfp8(w_bf16: torch.Tensor) -> torch.Tensor:
    w_f32 = w_bf16.float()
    blocks = w_f32.reshape(*w_f32.shape[:-1], -1, GROUP_SIZE)
    scales = mxfp8_scales_torch(w_f32)
    q = (blocks / scales).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn).float() * scales
    return q.reshape(w_bf16.shape)


def weight_map(root: Path) -> dict[str, str]:
    idx = root / "model.safetensors.index.json"
    if idx.is_file():
        return json.loads(idx.read_text())["weight_map"]
    single = root / "model.safetensors"
    with safe_open(single, framework="pt", device="cpu") as f:
        return {k: "model.safetensors" for k in f.keys()}


def load_bf16(root: Path, wmap: dict[str, str], key: str) -> torch.Tensor:
    with safe_open(root / wmap[key], framework="pt", device="cpu") as f:
        return f.get_tensor(key)


def parse_layers(spec: str) -> set[int]:
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.update(range(int(lo), int(hi) + 1))
        else:
            out.add(int(part))
    return out


def exact_left_svd(dw: np.ndarray, rank: int) -> np.ndarray:
    m, n = dw.shape
    dw64 = dw.astype(np.float64)
    if m <= n:
        _, evecs = np.linalg.eigh(dw64 @ dw64.T)
        return evecs[:, -rank:][:, ::-1].astype(np.float32)
    _, evecs = np.linalg.eigh(dw64.T @ dw64)
    v = evecs[:, -rank:][:, ::-1]
    u = dw64 @ v
    u /= np.maximum(np.linalg.norm(u, axis=0, keepdims=True), 1e-30)
    return u.astype(np.float32)


def eln_optimize(q_init: np.ndarray, w_ft: np.ndarray, w_base: np.ndarray,
                 rank: int, gamma: float, max_iters: int = 60) -> tuple[torch.Tensor, dict]:
    rows, cols = q_init.shape
    nb = cols // GROUP_SIZE

    scales = mxfp8_scales_torch(torch.from_numpy(q_init)).numpy()
    scaled = np.clip(q_init.reshape(rows, nb, GROUP_SIZE) / scales, -FP8_MAX, FP8_MAX)
    idx0 = np.clip(np.searchsorted(E4M3_LUT, scaled), 0, MAX_IDX)
    idx_l = np.clip(idx0 - 1, 0, MAX_IDX)
    idx_init = np.where(
        np.abs(E4M3_LUT[idx_l] - scaled) < np.abs(E4M3_LUT[idx0] - scaled), idx_l, idx0
    ).astype(np.int16)

    # Lock sole block-max element so UE8M0 group-32 scale never shifts
    half_thresh = 0.5 * FP8_MAX
    above_half = np.abs(E4M3_LUT[idx_init]) > half_thresh
    is_sole_max = above_half & (above_half.sum(axis=-1, keepdims=True) == 1)

    idx_minus = np.clip(idx_init - 1, 0, MAX_IDX)
    idx_plus = np.clip(idx_init + 1, 0, MAX_IDX)
    idx_minus = np.where(is_sole_max & (np.abs(E4M3_LUT[idx_minus]) <= half_thresh), idx_init, idx_minus)
    idx_plus = np.where(is_sole_max & (np.abs(E4M3_LUT[idx_plus]) <= half_thresh), idx_init, idx_plus)

    val_init = (E4M3_LUT[idx_init] * scales).reshape(rows, cols)
    val_minus = (E4M3_LUT[idx_minus] * scales).reshape(rows, cols)
    val_plus = (E4M3_LUT[idx_plus] * scales).reshape(rows, cols)

    dw = w_ft - w_base
    dw_norm = float(np.linalg.norm(dw.astype(np.float64)))
    u = exact_left_svd(dw, rank)
    u_row_sq = np.sum(u ** 2, axis=1, keepdims=True)

    def sub_metrics(mat):
        e = (mat - w_ft).astype(np.float64)
        u_sq = float(np.sum((u.astype(np.float64).T @ e) ** 2))
        return u_sq, float(np.sqrt(u_sq) / max(dw_norm, 1e-30))

    u_sq_before, el_before = sub_metrics(val_init)

    cur = val_init.copy()
    proj = u.T @ (cur - w_ft)
    cols_idx = np.arange(cols)

    # Exact monotonic 1-coord-per-column descent (zero overshoot on narrow rows)
    for _ in range(max_iters):
        grad = u @ proj
        best_alt = cur.copy()
        best_gain = np.zeros((rows, cols), dtype=np.float32)
        for cand in (val_minus, val_init, val_plus):
            delta = cand - cur
            d_mse = (cand - val_init) ** 2 - (cur - val_init) ** 2
            d_sub = 2.0 * delta * grad + (delta ** 2) * u_row_sq
            gain = -(d_mse + gamma * d_sub)
            better = gain > best_gain
            best_gain = np.where(better, gain, best_gain)
            best_alt = np.where(better, cand, best_alt)
        best_r = np.argmax(best_gain, axis=0)
        best_g = best_gain[best_r, cols_idx]
        valid = best_g > 1e-12
        if not np.any(valid):
            break
        c_sel = cols_idx[valid]
        r_sel = best_r[valid]
        delta_sel = best_alt[r_sel, c_sel] - cur[r_sel, c_sel]
        cur[r_sel, c_sel] = best_alt[r_sel, c_sel]
        proj[:, c_sel] += u[r_sel].T * delta_sel[None, :]

    cur_bf16 = torch.from_numpy(cur).to(torch.bfloat16)
    rt = dequantize_mxfp8(cur_bf16)
    rt_err = float(torch.linalg.norm((rt - cur_bf16.float()).double()) / torch.linalg.norm(cur_bf16.double()))
    assert rt_err < 1e-6, f"MXFP8 round-trip error too high: {rt_err}"

    cur_final = cur_bf16.float().numpy()
    u_sq_after, el_after = sub_metrics(cur_final)
    e_rtn = dequantize_mxfp8(torch.from_numpy(w_ft).to(torch.bfloat16)).numpy() - w_ft
    dq_sq = float(np.sum((cur_final - val_init).astype(np.float64) ** 2))
    ertn_sq = float(np.sum(e_rtn.astype(np.float64) ** 2))

    return cur_bf16, {
        "shape": [rows, cols],
        "rank": rank,
        "gamma": gamma,
        "eL_dW_before": el_before,
        "eL_dW_after": el_after,
        "eL_dW_cut_pct": 100.0 * (1.0 - el_after / max(el_before, 1e-30)),
        "u_sq_rem_pct": 100.0 * u_sq_after / max(u_sq_before, 1e-30),
        "dq_sq_over_ertn_sq_pct": 100.0 * dq_sq / max(ertn_sq, 1e-30),
        "flips_pct": 100.0 * float(np.mean(cur_final != val_init)),
        "mxfp8_rt_err": rt_err,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, required=True, help="Base checkpoint dir")
    ap.add_argument("--ft", type=Path, required=True, help="Fine-tuned checkpoint dir")
    ap.add_argument("--init-mxfp8", type=Path, required=True, help="Initial MXFP8-aligned safetensors")
    ap.add_argument("--layers", required=True, help="Comma/range layer list (e.g. 36-39)")
    ap.add_argument("--gamma", type=float, default=20.0)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--narrow-rank", type=int, default=4, help="Rank cap when rows <= 512")
    ap.add_argument("--max-iters", type=int, default=60)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--report", type=Path, default=None)
    args = ap.parse_args()

    t0 = time.time()
    target_layers = parse_layers(args.layers)
    bmap, fmap = weight_map(args.base), weight_map(args.ft)
    out_tensors = {}
    report = {"gamma": args.gamma, "target_layers": sorted(target_layers), "matrices": {}}

    with safe_open(args.init_mxfp8, framework="pt", device="cpu") as f_init:
        for k in sorted(f_init.keys()):
            t_init = f_init.get_tensor(k)
            parts = k.split(".")
            layer = int(parts[parts.index("layers") + 1]) if "layers" in parts else -1
            if layer in target_layers:
                rank = args.narrow_rank if t_init.shape[0] <= 512 else args.rank
                w_base = load_bf16(args.base, bmap, k).float().numpy()
                w_ft = load_bf16(args.ft, fmap, k).float().numpy()
                t_opt, stats = eln_optimize(
                    t_init.float().numpy(), w_ft, w_base,
                    rank=rank, gamma=args.gamma, max_iters=args.max_iters
                )
                out_tensors[k] = t_opt
                report["matrices"][k] = stats
                print(f"[L{layer:02d}] {k.split('.')[-2]:12s} r={rank:2d} "
                      f"eL_dW {stats['eL_dW_before']:.3f}->{stats['eL_dW_after']:.3f} "
                      f"(-{stats['eL_dW_cut_pct']:.1f}%) u_rem={stats['u_sq_rem_pct']:.2f}% "
                      f"dQ/Ertn={stats['dq_sq_over_ertn_sq_pct']:.2f}% rt={stats['mxfp8_rt_err']:.1e}", flush=True)
            else:
                out_tensors[k] = t_init

    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_file(out_tensors, str(args.output))
    report["elapsed_s"] = round(time.time() - t0, 1)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Saved {len(out_tensors)} tensors to {args.output} in {report['elapsed_s']}s")


if __name__ == "__main__":
    main()
