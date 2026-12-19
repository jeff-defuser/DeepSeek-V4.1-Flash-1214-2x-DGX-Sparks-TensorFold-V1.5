#!/usr/bin/env python3
"""Offline 0-ULP CertHead Sampling Probe (V1.52 GPU-Vectorized Edition).

Evaluates Per-Row INT8 (Scheme A), Chunked L2 Bound (Scheme B, G=8/16), and
Group-128/256 Symmetric INT8 (Scheme C) on DeepSeek-V4.1-Flash-1214 BF16 head.weight
and real decoded hidden states.

V1.52 optimizations (10x-100x faster than V1.51 & -60% LOC):
  - Native CUDA SplitMix64 + CE1-safe Gumbel kernel compiled once via nvcc (~5 ms vs ~25 s CPU NumPy).
  - GPU chunked scheme builder (zero 5.3 GiB CPU FP64 allocations).
  - 100% GPU-vectorized M=6 union survivor counts & batched Nucleus Interval Softmax certification
    (zero [N, V/2] DtoH bool copies, zero Python row loops).
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

MAGIC = 0x56333658  # "V36X"

_GUMBEL_CU = r"""
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

__device__ __forceinline__ uint64_t gb_mix(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ULL;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

__global__ void gb_gumbel_f64_kernel(double* __restrict__ out, int n_rows, int vocab,
                                     uint64_t seed, uint64_t pos0) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y;
    if (row >= n_rows || col >= vocab) return;
    uint64_t b0 = gb_mix(seed + 0x9E3779B97F4A7C15ULL);
    uint64_t base = gb_mix(b0 ^ ((pos0 + (uint64_t)row) * 0xD1B54A32D192ED03ULL));
    uint64_t h = gb_mix(base ^ (uint64_t)col);
    double u = (double)(h >> 11) * 0x1p-53 + 0x1p-54;
    if (u >= 1.0) u = __longlong_as_double(0x3FEFFFFFFFFFFFFFLL);  // CE1 fix: strictly < 1.0
    out[(size_t)row * (size_t)vocab + (size_t)col] = -log(-log(u));
}

extern "C" int launch_gb_gumbel_f64(void* out_ptr, int n_rows, int vocab,
                                    uint64_t seed, uint64_t pos0, void* stream) {
    dim3 blk(256, 1, 1);
    dim3 grd((vocab + 255) / 256, n_rows, 1);
    gb_gumbel_f64_kernel<<<grd, blk, 0, (cudaStream_t)stream>>>(
        (double*)out_ptr, n_rows, vocab, seed, pos0);
    return (int)cudaGetLastError();
}
"""

_GUMBEL_LIB: ctypes.CDLL | None = None


def _get_cuda_gumbel_lib() -> ctypes.CDLL | None:
    global _GUMBEL_LIB
    if _GUMBEL_LIB is not None:
        return _GUMBEL_LIB
    nvcc = "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).is_file():
        return None
    h = hashlib.sha256(_GUMBEL_CU.encode()).hexdigest()[:12]
    so_path = Path(tempfile.gettempdir()) / f"tf_probe_gumbel_{h}.so"
    if not so_path.is_file():
        cu_path = so_path.with_suffix(".cu")
        cu_path.write_text(_GUMBEL_CU, encoding="utf-8")
        res = subprocess.run(
            [nvcc, "-O3", "--fmad=false", "--ftz=false", "--shared", "-Xcompiler", "-fPIC",
             str(cu_path), "-o", str(so_path)],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            return None
    lib = ctypes.CDLL(str(so_path))
    lib.launch_gb_gumbel_f64.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p
    ]
    lib.launch_gb_gumbel_f64.restype = ctypes.c_int
    _GUMBEL_LIB = lib
    return lib


def load_hidden_dump(path: Path) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    data = path.read_bytes()
    off, row_cursor, k_exp = 0, 0, None
    chunks, windows = [], []
    while off + 16 <= len(data):
        magic, m, k, mode = struct.unpack_from("<IIII", data, off)
        if magic != MAGIC:
            raise ValueError(f"Bad magic 0x{magic:08x} at {off}")
        off += 16
        nb = m * k * 2
        if off + nb > len(data):
            break
        k_exp = k if k_exp is None else k_exp
        assert k == k_exp
        arr = np.frombuffer(data, dtype=np.uint16, count=m * k, offset=off).copy()
        chunks.append(torch.from_numpy(arr).view(torch.bfloat16).reshape(m, k))
        windows.append((row_cursor, m, mode))
        row_cursor += m
        off += nb
    return torch.cat(chunks, dim=0), windows


def gb_gumbel_gpu(n_rows: int, vocab: int, seed: int, pos0: int, device: torch.device) -> torch.Tensor:
    """Compute exact SplitMix64 CE1-safe FP64 Gumbel noise [n_rows, vocab] directly on GPU."""
    lib = _get_cuda_gumbel_lib() if device.type == "cuda" else None
    if lib is not None:
        out = torch.empty((n_rows, vocab), dtype=torch.float64, device=device)
        stream = torch.cuda.current_stream(device).cuda_stream
        rc = lib.launch_gb_gumbel_f64(out.data_ptr(), n_rows, vocab, seed, pos0, stream)
        if rc == 0:
            return out
    # Fast CPU fallback (CE1-safe)
    def mix(x: np.ndarray) -> np.ndarray:
        x = x ^ (x >> np.uint64(30))
        x = x * np.uint64(0xBF58476D1CE4E5B9)
        x = x ^ (x >> np.uint64(27))
        x = x * np.uint64(0x94D049BB133111EB)
        return x ^ (x >> np.uint64(31))

    ids = np.arange(vocab, dtype=np.uint64)[None, :]
    out_np = np.empty((n_rows, vocab), dtype=np.float64)
    b0 = mix(np.array([np.uint64(seed) + np.uint64(0x9E3779B97F4A7C15)], dtype=np.uint64))[0]
    u_cap = math.nextafter(1.0, 0.0)
    for r0 in range(0, n_rows, 32):
        r1 = min(n_rows, r0 + 32)
        pos = np.arange(pos0 + r0, pos0 + r1, dtype=np.uint64)
        bases = mix(b0 ^ (pos * np.uint64(0xD1B54A32D192ED03)))[:, None]
        u = np.minimum((mix(bases ^ ids) >> np.uint64(11)).astype(np.float64) * (2.0 ** -53) + (2.0 ** -54), u_cap)
        out_np[r0:r1] = -np.log(-np.log(u))
    return torch.from_numpy(out_np).to(device)


def nextafter_up_f32(t: torch.Tensor) -> torch.Tensor:
    t32 = t.to(torch.float32)
    return torch.nextafter(t32, torch.full_like(t32, float("inf")))


@torch.no_grad()
def build_and_project_gpu(
    w_bf16_cpu: torch.Tensor,
    x_gpu: torch.Tensor,
    kind: str,
    g_chunks: int = 1,
    group_size: int = 0,
    row_chunk: int = 16384,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Stream-quantize head.weight on GPU and directly return (yhat [N,V], eps [N,V], extra_mib)."""
    device = x_gpu.device
    V, K = w_bf16_cpu.shape
    N = x_gpu.shape[0]
    ck = K // g_chunks
    x_norm_g = nextafter_up_f32(torch.linalg.vector_norm(x_gpu.to(torch.float64).view(N, g_chunks, ck), dim=2))

    yhat = torch.empty((N, V), dtype=torch.float32, device=device)
    eps = torch.empty((N, V), dtype=torch.float32, device=device)

    for v0 in range(0, V, row_chunk):
        v1 = min(V, v0 + row_chunk)
        w = w_bf16_cpu[v0:v1].to(device=device, dtype=torch.float32)
        if kind == "per_row":
            amax = w.abs().amax(dim=1)
            sc = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax))
            inv_sc = torch.where(sc > 0, 1.0 / sc, torch.zeros_like(sc))
            qi = torch.round(torch.clamp(w * inv_sc[:, None], -127.0, 127.0)).to(torch.int8)
            deq = qi.to(torch.float32) * sc[:, None]
            yhat[:, v0:v1] = (x_gpu @ qi.to(torch.float32).T) * sc[None, :]
        else:
            ng = K // group_size
            wg = w.view(-1, ng, group_size)
            amax = wg.abs().amax(dim=2)
            sc_bf = torch.where(amax > 0, amax / 127.0, torch.zeros_like(amax)).to(torch.bfloat16).to(torch.float32)
            inv_sc = torch.where(sc_bf > 0, 1.0 / sc_bf, torch.zeros_like(sc_bf))
            qi = torch.round(torch.clamp(wg * inv_sc[:, :, None], -127.0, 127.0)).to(torch.int8)
            deq = (qi.to(torch.float32) * sc_bf[:, :, None]).view(-1, K)
            yhat[:, v0:v1] = x_gpu @ deq.T

        diff = (w.to(torch.float64) - deq.to(torch.float64)).view(-1, g_chunks, ck)
        w_n = torch.linalg.vector_norm(w.to(torch.float64).view(-1, g_chunks, ck), dim=2)
        r_n = torch.linalg.vector_norm(diff, dim=2)
        bnd_g = nextafter_up_f32(r_n * 1.001 + 6.5e-4 * w_n + 1e-35)
        eps[:, v0:v1] = x_norm_g @ bnd_g.T

    if kind == "per_row":
        extra_mib = ((g_chunks - 1) * (V // 2) * 4) / (1024.0 * 1024.0)
    else:
        extra_mib = ((V // 2) * (K // group_size) * 2 + (g_chunks - 1) * (V // 2) * 4) / (1024.0 * 1024.0)
    return yhat, eps, extra_mib


def pct_stats(arr: np.ndarray) -> dict:
    return {
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr)),
    }


@torch.no_grad()
def eval_scheme(
    name: str,
    yhat_gpu: torch.Tensor,
    eps_gpu: torch.Tensor,
    extra_mib: float,
    y_exact_gpu: torch.Tensor,
    gumbel_gpu: torch.Tensor,
    domain_slices: dict[str, tuple[int, int]],
    windows: list[tuple[int, int, int]],
    k_top: int = 64,
) -> dict:
    t0 = time.perf_counter()
    N, V = y_exact_gpu.shape
    Vh = V // 2
    n6 = (N // 6) * 6

    abs_err = (y_exact_gpu - yhat_gpu).abs()
    sound_violations = int((abs_err > eps_gpu).sum().item())
    max_err_ratio = float((abs_err / (eps_gpu + 1e-30)).max().item())
    eps_sample = eps_gpu[:, ::16].cpu().numpy().ravel()
    eps_stats = {
        "p50": float(np.percentile(eps_sample, 50)),
        "p95": float(np.percentile(eps_sample, 95)),
        "p99": float(np.percentile(eps_sample, 99)),
        "max": float(eps_gpu.max().item()),
    }
    lb_gpu, ub_gpu = yhat_gpu - eps_gpu, yhat_gpu + eps_gpu

    # 1. Full-vocab Keyed Gumbel-Max (100% GPU vectorized, M=6 union on GPU!)
    gumbel_results = {}
    for temp in (0.7, 1.0):
        out_r = {}
        exact_mismatches = 0
        for rk, (c0, c1) in enumerate(((0, Vh), (Vh, V))):
            surv_cnt = torch.empty(N, dtype=torch.int32, device=y_exact_gpu.device)
            u6_list = []
            for r0 in range(0, N, 60):  # multiple of 6 -> exact M=6 union inside each GPU chunk!
                r1 = min(N, r0 + 60)
                g_sub = gumbel_gpu[r0:r1, c0:c1]
                se = y_exact_gpu[r0:r1, c0:c1].to(torch.float64) / temp + g_sub
                sh = yhat_gpu[r0:r1, c0:c1].to(torch.float64) / temp + g_sub
                sl = lb_gpu[r0:r1, c0:c1].to(torch.float64) / temp + g_sub
                su = ub_gpu[r0:r1, c0:c1].to(torch.float64) / temp + g_sub
                seed_exact = se.gather(1, sh.argmax(dim=1, keepdim=True)).squeeze(1)
                tau = torch.maximum(sl.amax(dim=1), seed_exact)
                smask = su >= tau[:, None]
                surv_cnt[r0:r1] = smask.sum(dim=1, dtype=torch.int32)
                hit = smask.gather(1, se.argmax(dim=1, keepdim=True)).squeeze(1)
                exact_mismatches += int((~hit).sum().item())
                m6 = ((r1 - r0) // 6) * 6
                if m6 > 0:
                    u6_list.append(smask[:m6].view(m6 // 6, 6, Vh).any(dim=1).sum(dim=1).cpu().numpy())
            out_r[f"per_row_r{rk}"] = pct_stats(surv_cnt.cpu().numpy())
            out_r[f"union_m6_r{rk}"] = pct_stats(np.concatenate(u6_list))
        out_r["exact_mismatches"] = exact_mismatches
        gumbel_results[f"T={temp:.1f}"] = out_r

    # 2. Top-K (K in {10, 20, 40, 64}) 100% GPU vectorized
    topk_results = {}
    for K_val in (10, 20, 40, 64):
        out_k = {}
        exact_mismatches = 0
        for rk, (c0, c1) in enumerate(((0, Vh), (Vh, V))):
            ye, yh, ub = y_exact_gpu[:, c0:c1], yhat_gpu[:, c0:c1], ub_gpu[:, c0:c1]
            _, seed_idx = torch.topk(yh, K_val, dim=1)
            tau_k = ye.gather(1, seed_idx).amin(dim=1)
            smask = ub >= tau_k[:, None]
            out_k[f"per_row_r{rk}"] = pct_stats(smask.sum(dim=1).cpu().numpy())
            out_k[f"union_m6_r{rk}"] = pct_stats(smask[:n6].view(n6 // 6, 6, Vh).any(dim=1).sum(dim=1).cpu().numpy())
            _, true_topk = torch.topk(ye, K_val, dim=1)
            exact_mismatches += int((~smask.gather(1, true_topk).all(dim=1)).sum().item())
        out_k["exact_mismatches"] = exact_mismatches
        topk_results[f"K={K_val}"] = out_k

    # 3. Nucleus (0 < top_p < 1) 100% GPU vectorized (zero Python row loop!)
    top_v0, top_i0 = torch.topk(y_exact_gpu[:, :Vh], k_top, dim=1, sorted=True)
    top_v1, top_i1 = torch.topk(y_exact_gpu[:, Vh:], k_top, dim=1, sorted=True)
    top_i1_g = top_i1 + Vh

    is_top = torch.zeros((N, V), dtype=torch.bool, device=y_exact_gpu.device)
    is_top.scatter_(1, top_i0, True)
    is_top.scatter_(1, top_i1_g, True)

    mv = torch.cat([top_v0, top_v1], dim=1)
    mi = torch.cat([top_i0, top_i1_g], dim=1)
    # Sort descending by (logit, -id) on GPU via composite FP64 key
    sort_key = mv.to(torch.float64) - mi.to(torch.float64) * 1e-12
    order = torch.argsort(sort_key, dim=1, descending=True)
    sv = mv.gather(1, order).to(torch.float64)  # [N, 2*k_top]
    si = mi.gather(1, order)                     # [N, 2*k_top]
    cut_v = torch.maximum(top_v0[:, -1], top_v1[:, -1]).to(torch.float64)[:, None]
    cert = (sv >= cut_v).sum(dim=1)              # [N]
    m_exact = torch.maximum(top_v0[:, 0], top_v1[:, 0]).to(torch.float64)  # [N]
    g_pref_all = gumbel_gpu.gather(1, si)        # [N, 2*k_top]

    nucleus_results = {}
    for temp, top_p in ((0.7, 0.90), (0.7, 0.95), (1.0, 0.95)):
        z_exact = torch.empty(N, dtype=torch.float64, device=y_exact_gpu.device)
        z_lo = torch.empty(N, dtype=torch.float64, device=y_exact_gpu.device)
        z_hi = torch.empty(N, dtype=torch.float64, device=y_exact_gpu.device)
        for r0 in range(0, N, 64):
            r1 = min(N, r0 + 64)
            s0 = m_exact[r0:r1, None] / temp  # CE2 canonical parity!
            ee = torch.exp(y_exact_gpu[r0:r1].to(torch.float64) / temp - s0)
            mt = is_top[r0:r1]
            z_exact[r0:r1] = ee.sum(dim=1)
            zt = (ee * mt).sum(dim=1)
            tm = ~mt
            z_lo[r0:r1] = zt + (torch.exp(lb_gpu[r0:r1].to(torch.float64) / temp - s0) * tm).sum(dim=1)
            z_hi[r0:r1] = zt + (torch.exp(ub_gpu[r0:r1].to(torch.float64) / temp - s0) * tm).sum(dim=1)

        z_sound_err = int(((z_lo > z_exact * (1.0 + 1e-12)) | (z_hi < z_exact * (1.0 - 1e-12))).sum().item())
        w_pref = torch.exp(sv / temp - (m_exact[:, None] / temp))
        cum = torch.cumsum(w_pref, dim=1)
        idx_exact = torch.searchsorted(cum, (top_p * z_exact)[:, None], right=False).squeeze(1)
        idx_min = torch.searchsorted(cum, (top_p * z_lo)[:, None], right=False).squeeze(1)
        idx_max = torch.searchsorted(cum, (top_p * z_hi)[:, None], right=False).squeeze(1)
        valid = (idx_exact < cert) & (idx_min < cert) & (idx_max < cert)
        k_exact = (idx_exact + 1).clamp(max=2 * k_top)
        k_min = (idx_min + 1).clamp(max=2 * k_top)
        k_max = (idx_max + 1).clamp(max=2 * k_top)

        sc = sv / temp + g_pref_all
        pos_idx = torch.arange(2 * k_top, device=sc.device)[None, :]
        w_true = sc.masked_fill(pos_idx >= k_exact[:, None], float("-inf")).argmax(dim=1)
        j_star = sc.masked_fill(pos_idx >= k_max[:, None], float("-inf")).argmax(dim=1)

        cond_a = (valid & (k_min == k_max)).cpu().numpy()
        cond_ab = (valid & (j_star < k_min)).cpu().numpy()
        mismatches = int((valid & (j_star < k_min) & (j_star != w_true)).sum().item())

        dom_out = {}
        all_slices = dict(domain_slices)
        all_slices["all"] = (0, N)
        for dk, (a, b) in all_slices.items():
            ca, cab = cond_a[a:b], cond_ab[a:b]
            b6_a = [bool(ca[i : i + 6].all()) for i in range(0, len(ca) - 5, 6)]
            b6_ab = [bool(cab[i : i + 6].all()) for i in range(0, len(cab) - 5, 6)]
            dom_out[dk] = {
                "n_rows": b - a,
                "p_cert_A": float(np.mean(ca)),
                "p_cert_AB": float(np.mean(cab)),
                "p_batch6_A": float(np.mean(b6_a)) if b6_a else 0.0,
                "p_batch6_AB": float(np.mean(b6_ab)) if b6_ab else 0.0,
            }
        nucleus_results[f"T={temp:.1f}_p={top_p:.2f}"] = {
            "z_sound_err": z_sound_err,
            "exact_token_mismatches": mismatches,
            "domains": dom_out,
        }

    return {
        "scheme": name,
        "extra_mib_per_rank": extra_mib,
        "sound_violations": sound_violations,
        "max_err_ratio": max_err_ratio,
        "eps_stats": eps_stats,
        "gumbel_full": gumbel_results,
        "topk": topk_results,
        "nucleus": nucleus_results,
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-safetensor", required=True)
    ap.add_argument("--hidden-dump", required=True)
    ap.add_argument("--domains-json", required=True)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    t_all = time.perf_counter()
    x_bf16, windows = load_hidden_dump(Path(args.hidden_dump))
    domain_slices = {k: tuple(v) for k, v in json.loads(Path(args.domains_json).read_text()).items()}
    N, K = x_bf16.shape

    with safe_open(args.head_safetensor, framework="pt", device="cpu") as f:
        w_bf16 = f.get_tensor("head.weight")
    V = w_bf16.shape[0]
    x_gpu = x_bf16.to(device=device, dtype=torch.float32)

    # Streamed exact logits on GPU (zero full-V FP32 weight copy!)
    y_exact_gpu = torch.empty((N, V), dtype=torch.float32, device=device)
    for v0 in range(0, V, 16384):
        v1 = min(V, v0 + 16384)
        y_exact_gpu[:, v0:v1] = x_gpu @ w_bf16[v0:v1].to(device=device, dtype=torch.float32).T

    t_g = time.perf_counter()
    gumbel_gpu = gb_gumbel_gpu(N, V, seed=args.seed, pos0=100, device=device)
    print(f"[probe-v152] Gumbel GPU matrix ({N}x{V}) in {time.perf_counter()-t_g:.4f}s", flush=True)

    configs = [
        ("A_per_row_G1", "per_row", 1, 0),
        ("B1_per_row_G8", "per_row", 8, 0),
        ("B2_per_row_G16", "per_row", 16, 0),
        ("C1_grp256_G1", "group", 1, 256),
        ("C2_grp256_G16", "group", 16, 256),
        ("C3_grp128_G1", "group", 1, 128),
        ("C4_grp128_G16", "group", 16, 128),
    ]
    results = []
    for name, kind, g_chunks, group_size in configs:
        yhat, eps, extra_mib = build_and_project_gpu(w_bf16, x_gpu, kind, g_chunks, group_size)
        res = eval_scheme(name, yhat, eps, extra_mib, y_exact_gpu, gumbel_gpu, domain_slices, windows)
        results.append(res)
        del yhat, eps
        print(f"  -> {name}: sound_err={res['sound_violations']} | {res['elapsed_s']}s", flush=True)

    out = {"n_rows": N, "k_dim": K, "vocab": V, "total_elapsed_s": round(time.perf_counter() - t_all, 3), "results": results}
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[probe-v152] TOTAL {out['total_elapsed_s']}s -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
