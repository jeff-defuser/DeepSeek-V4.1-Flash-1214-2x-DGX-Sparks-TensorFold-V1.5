#!/usr/bin/env python3
"""Offline 0-ULP CertHead Sampling Probe (Step 1A).

Evaluates Per-Row INT8 (Scheme A), Chunked L2 Bound (Scheme B, G=8/16), and
Group-128/256 Symmetric INT8 (Scheme C, single & chunked L2 bounds) on real
DeepSeek-V4.1-Flash-1214 BF16 head.weight and real decoded hidden states.

Measures:
  1. Error bound eps(m, v) distribution (P50 / P95 / P99) & soundness check
  2. Full-vocab Keyed Gumbel-Max (top_p=1.0) survivor counts (per-row & M=6 union)
  3. Top-K (K in {10, 20, 40, 64}) survivor counts (per-row & M=6 union)
  4. Nucleus (T=0.7/top_p=0.90, T=0.7/top_p=0.95, T=1.0/top_p=0.95) certification
     rates under Condition A (k_min == k_max) and Condition A+B (Gumbel-First),
     both per-row and M=6 full-batch pass rates, split by domain (code/prose/structured).
"""
from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open


MAGIC = 0x56333658  # "V36X"


def load_hidden_dump(path: Path) -> tuple[torch.Tensor, list[tuple[int, int, int]]]:
    """Load raw BF16 hidden states dumped by V36_DUMP_HEAD_X.

    Returns:
      x_bf16: [N, K] torch.bfloat16 tensor on CPU
      windows: list of (start_row, m, mode) for each speculative verify window
    """
    data = path.read_bytes()
    off = 0
    chunks: list[torch.Tensor] = []
    windows: list[tuple[int, int, int]] = []
    row_cursor = 0
    k_expected = None
    while off + 16 <= len(data):
        magic, m, k, mode = struct.unpack_from("<IIII", data, off)
        if magic != MAGIC:
            raise ValueError(f"Bad magic 0x{magic:08x} at offset {off}")
        off += 16
        nbytes = m * k * 2
        if off + nbytes > len(data):
            break
        if k_expected is None:
            k_expected = k
        elif k != k_expected:
            raise ValueError(f"Inconsistent K={k} vs {k_expected}")
        buf = np.frombuffer(data, dtype=np.uint16, count=m * k, offset=off).copy()
        t = torch.from_numpy(buf).view(torch.bfloat16).reshape(m, k)
        chunks.append(t)
        windows.append((row_cursor, m, mode))
        row_cursor += m
        off += nbytes
    if not chunks:
        raise ValueError(f"No valid records found in {path}")
    return torch.cat(chunks, dim=0), windows


def splitmix64_np(x: np.ndarray) -> np.ndarray:
    """Exact bit-for-bit match to dsv41_sampling_gpu::gb_mix (uint64)."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def gb_gumbel_matrix(n_rows: int, vocab: int, seed: int = 42, pos0: int = 100) -> np.ndarray:
    """Exact match to -log(-log(gb_uniform(gb_key_base(seed, pos), id))) in FP64."""
    ids = np.arange(vocab, dtype=np.uint64)[None, :]  # [1, V]
    out = np.empty((n_rows, vocab), dtype=np.float64)
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xD1B54A32D192ED03)
    s_u64 = np.uint64(seed)
    # Vectorize in chunks of 64 rows to stay memory-friendly
    base0 = splitmix64_np(np.array([s_u64 + c1], dtype=np.uint64))[0]
    for r0 in range(0, n_rows, 32):
        r1 = min(n_rows, r0 + 32)
        pos = np.arange(pos0 + r0, pos0 + r1, dtype=np.uint64)
        bases = splitmix64_np(base0 ^ (pos * c2))[:, None]  # [B, 1]
        h = splitmix64_np(bases ^ ids)
        u = (h >> np.uint64(11)).astype(np.float64) * (2.0 ** -53) + (2.0 ** -54)
        out[r0:r1] = -np.log(-np.log(u))
    return out


def nextafter_up_f32(t: torch.Tensor) -> torch.Tensor:
    return torch.nextafter(t.to(torch.float32), torch.full_like(t, float("inf"), dtype=torch.float32))


def build_scheme_per_row(w_bf16: torch.Tensor, g_chunks: int = 1) -> dict:
    """Build Per-Row INT8 (Scheme A if g_chunks==1, Scheme B if g_chunks>1)."""
    V, K = w_bf16.shape
    w_f64 = w_bf16.to(torch.float64)
    amax = w_f64.abs().amax(dim=1)  # [V]
    sc_f32 = torch.where(amax > 0, (amax / 127.0).to(torch.float32), torch.zeros_like(amax, dtype=torch.float32))
    sc_f64 = sc_f32.to(torch.float64)
    inv_sc = torch.where(sc_f32 > 0, 1.0 / sc_f32, torch.zeros_like(sc_f32)).to(torch.float64)
    qf = torch.clamp(w_f64 * inv_sc[:, None], -127.0, 127.0)
    qi = torch.round(qf).to(torch.int8)  # round-to-nearest-even matches __float2int_rn
    deq = qi.to(torch.float64) * sc_f64[:, None]
    diff = w_f64 - deq

    assert K % g_chunks == 0
    ck = K // g_chunks
    w_cg = w_f64.view(V, g_chunks, ck)
    d_cg = diff.view(V, g_chunks, ck)
    w_norm_g = torch.linalg.vector_norm(w_cg, dim=2)      # [V, G]
    res_norm_g = torch.linalg.vector_norm(d_cg, dim=2)    # [V, G]
    # Exact 0100 formula applied per chunk (when G=1, identical to 0100)
    bnd_g = res_norm_g * 1.001 + 6.5e-4 * w_norm_g + 1e-35
    bnd_g_f32 = nextafter_up_f32(bnd_g)

    # Extra VRAM per rank (V_local = 64640) vs Scheme A baseline
    # Scheme A has row_bound [V_local] FP32 (0.25 MiB). Extra for G>1 is (G-1)*V_local*4 bytes.
    extra_mib_per_rank = ((g_chunks - 1) * (V // 2) * 4) / (1024.0 * 1024.0)
    return {
        "kind": "per_row",
        "g_chunks": g_chunks,
        "qi": qi,
        "sc_f32": sc_f32,
        "bnd_g_f32": bnd_g_f32,
        "extra_mib_per_rank": extra_mib_per_rank,
    }


def build_scheme_group(w_bf16: torch.Tensor, group_size: int, g_chunks: int = 1, mma_err_coef: float = 6.5e-4) -> dict:
    """Build Group-B Symmetric INT8 (Scheme C) with single or chunked L2 bound."""
    V, K = w_bf16.shape
    assert K % group_size == 0
    n_groups = K // group_size
    w_f64 = w_bf16.to(torch.float64).view(V, n_groups, group_size)
    amax = w_f64.abs().amax(dim=2)  # [V, n_groups]
    # Store group scales in BF16 (2 B/group) or FP32 (4 B/group); test FP16/BF16 realistic + FP32
    sc_f32 = torch.where(amax > 0, (amax / 127.0).to(torch.float32), torch.zeros_like(amax, dtype=torch.float32))
    # Simulate BF16-stored scale (or FP16; BF16 is exact in BF16 MMA & zero overflow)
    sc_bf16 = sc_f32.to(torch.bfloat16)
    sc_use = sc_bf16.to(torch.float64)
    inv_sc = torch.where(sc_use > 0, 1.0 / sc_use, torch.zeros_like(sc_use))
    qf = torch.clamp(w_f64 * inv_sc[:, :, None], -127.0, 127.0)
    qi = torch.round(qf).to(torch.int8)
    deq = (qi.to(torch.float64) * sc_use[:, :, None]).view(V, K)
    diff = w_bf16.to(torch.float64) - deq

    assert K % g_chunks == 0
    ck = K // g_chunks
    w_cg = w_bf16.to(torch.float64).view(V, g_chunks, ck)
    d_cg = diff.view(V, g_chunks, ck)
    w_norm_g = torch.linalg.vector_norm(w_cg, dim=2)
    res_norm_g = torch.linalg.vector_norm(d_cg, dim=2)
    bnd_g = res_norm_g * 1.001 + mma_err_coef * w_norm_g + 1e-35
    bnd_g_f32 = nextafter_up_f32(bnd_g)

    # Extra VRAM per rank: group BF16 scales (V_local * n_groups * 2 B) + extra chunk bounds
    scale_bytes = (V // 2) * n_groups * 2
    bound_bytes = (g_chunks - 1) * (V // 2) * 4
    extra_mib_per_rank = (scale_bytes + bound_bytes) / (1024.0 * 1024.0)
    return {
        "kind": "group",
        "group_size": group_size,
        "g_chunks": g_chunks,
        "deq_f32": deq.to(torch.float32),  # exact dequantized weights for fast GPU matmul
        "bnd_g_f32": bnd_g_f32,
        "extra_mib_per_rank": extra_mib_per_rank,
    }


@torch.no_grad()
def compute_yhat_and_eps(scheme: dict, x_bf16: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute yhat [N, V] FP32 and eps [N, V] FP32 on GPU."""
    N, K = x_bf16.shape
    x_gpu = x_bf16.to(device=device, dtype=torch.float32)
    g = scheme["g_chunks"]
    ck = K // g
    x_norm_g = torch.linalg.vector_norm(x_gpu.to(torch.float64).view(N, g, ck), dim=2)
    x_norm_g = nextafter_up_f32(x_norm_g)  # [N, G]

    bnd_g = scheme["bnd_g_f32"].to(device)  # [V, G]
    eps = x_norm_g @ bnd_g.T                # [N, V] FP32

    if scheme["kind"] == "per_row":
        # Exact dequantized dot: (x @ qi.T) * sc
        qi_f32 = scheme["qi"].to(device=device, dtype=torch.float32)
        sc_f32 = scheme["sc_f32"].to(device=device, dtype=torch.float32)
        yhat = (x_gpu @ qi_f32.T) * sc_f32[None, :]
        del qi_f32, sc_f32
    else:
        deq_f32 = scheme["deq_f32"].to(device=device)
        yhat = x_gpu @ deq_f32.T
        del deq_f32
    del bnd_g, x_gpu
    return yhat, eps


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
    scheme: dict,
    x_bf16: torch.Tensor,
    y_exact_gpu: torch.Tensor,
    gumbel_cpu: np.ndarray,
    domain_slices: dict[str, tuple[int, int]],
    windows: list[tuple[int, int, int]],
    device: torch.device,
    k_top_per_rank: int = 64,
) -> dict:
    t0 = time.time()
    N, V = y_exact_gpu.shape
    V_half = V // 2

    yhat_gpu, eps_gpu = compute_yhat_and_eps(scheme, x_bf16, device)

    # 1. Soundness & error bound distribution
    abs_err = (y_exact_gpu - yhat_gpu).abs()
    sound_violations = int((abs_err > eps_gpu).sum().item())
    max_err_ratio = float((abs_err / (eps_gpu + 1e-30)).max().item())

    # Sample eps quantiles across all rows (subsampled 1/16 cols for speed if huge, or exact on GPU)
    eps_sample = eps_gpu[:, ::16].cpu().numpy().ravel()
    eps_stats = {
        "p50": float(np.percentile(eps_sample, 50)),
        "p95": float(np.percentile(eps_sample, 95)),
        "p99": float(np.percentile(eps_sample, 99)),
        "max": float(eps_gpu.max().item()),
    }
    lb_gpu = yhat_gpu - eps_gpu
    ub_gpu = yhat_gpu + eps_gpu

    # 2. Full-vocab Keyed Gumbel-Max (top_p=1.0) at T=0.7 and T=1.0 (per-rank)
    gumbel_results = {}
    g_gpu = torch.from_numpy(gumbel_cpu).to(device=device, dtype=torch.float32)  # used for survivor counting
    # Wait: use exact FP64 for threshold/exactness verification in row chunks so zero FP32 drift!
    for temp in (0.7, 1.0):
        surv_r0 = np.zeros(N, dtype=np.int32)
        surv_r1 = np.zeros(N, dtype=np.int32)
        union6_r0 = []
        union6_r1 = []
        exact_mismatches = 0

        # Process in batches of 128 rows in FP64 on GPU
        mask_r0_all = np.zeros((N, V_half), dtype=bool)
        mask_r1_all = np.zeros((N, V_half), dtype=bool)
        for r0 in range(0, N, 64):
            r1 = min(N, r0 + 64)
            g_blk = torch.from_numpy(gumbel_cpu[r0:r1]).to(device=device, dtype=torch.float64)
            ye = y_exact_gpu[r0:r1].to(torch.float64)
            yh = yhat_gpu[r0:r1].to(torch.float64)
            lb = lb_gpu[r0:r1].to(torch.float64)
            ub = ub_gpu[r0:r1].to(torch.float64)

            for rk, (c0, c1, surv_arr, mask_all) in enumerate((
                (0, V_half, surv_r0, mask_r0_all),
                (V_half, V, surv_r1, mask_r1_all),
            )):
                g_sub = g_blk[:, c0:c1]
                s_exact = ye[:, c0:c1] / temp + g_sub
                s_hat = yh[:, c0:c1] / temp + g_sub
                s_lb = lb[:, c0:c1] / temp + g_sub
                s_ub = ub[:, c0:c1] / temp + g_sub

                seed_idx = s_hat.argmax(dim=1, keepdim=True)
                seed_exact = s_exact.gather(1, seed_idx).squeeze(1)
                best_lb = s_lb.amax(dim=1)
                tau = torch.maximum(best_lb, seed_exact)

                surv_mask = s_ub >= tau[:, None]
                surv_arr[r0:r1] = surv_mask.sum(dim=1).cpu().numpy()
                mask_all[r0:r1] = surv_mask.cpu().numpy()

                # Verify true argmax is ALWAYS inside survivors
                true_idx = s_exact.argmax(dim=1, keepdim=True)
                hit = surv_mask.gather(1, true_idx).squeeze(1)
                exact_mismatches += int((~hit).sum().item())

        # Union survivor count across contiguous M=6 batches
        for i in range(0, N - 5, 6):
            union6_r0.append(int(mask_r0_all[i : i + 6].any(axis=0).sum()))
            union6_r1.append(int(mask_r1_all[i : i + 6].any(axis=0).sum()))

        gumbel_results[f"T={temp:.1f}"] = {
            "exact_mismatches": exact_mismatches,
            "per_row_r0": pct_stats(surv_r0),
            "per_row_r1": pct_stats(surv_r1),
            "union_m6_r0": pct_stats(np.array(union6_r0)),
            "union_m6_r1": pct_stats(np.array(union6_r1)),
        }
    del g_gpu

    # 3. Top-K (K in {10, 20, 40, 64}) per-rank survivor counts
    topk_results = {}
    for K_val in (10, 20, 40, 64):
        surv_r0 = np.zeros(N, dtype=np.int32)
        surv_r1 = np.zeros(N, dtype=np.int32)
        union6_r0 = []
        union6_r1 = []
        exact_mismatches = 0
        mask_r0_all = np.zeros((N, V_half), dtype=bool)
        mask_r1_all = np.zeros((N, V_half), dtype=bool)

        for r0 in range(0, N, 64):
            r1 = min(N, r0 + 64)
            ye = y_exact_gpu[r0:r1]
            yh = yhat_gpu[r0:r1]
            ub = ub_gpu[r0:r1]
            for c0, c1, surv_arr, mask_all in (
                (0, V_half, surv_r0, mask_r0_all),
                (V_half, V, surv_r1, mask_r1_all),
            ):
                # Coarse top-K seeds -> exact rescore -> K-th exact value as tau_K
                _, seed_idx = torch.topk(yh[:, c0:c1], K_val, dim=1)
                seed_exact = ye[:, c0:c1].gather(1, seed_idx)
                tau_k = seed_exact.amin(dim=1)  # exact K-th largest among seeds <= true K-th largest
                surv_mask = ub[:, c0:c1] >= tau_k[:, None]
                surv_arr[r0:r1] = surv_mask.sum(dim=1).cpu().numpy()
                mask_all[r0:r1] = surv_mask.cpu().numpy()

                # Verify all true top-K tokens are inside surv_mask
                _, true_topk = torch.topk(ye[:, c0:c1], K_val, dim=1)
                hits = surv_mask.gather(1, true_topk).all(dim=1)
                exact_mismatches += int((~hits).sum().item())

        for i in range(0, N - 5, 6):
            union6_r0.append(int(mask_r0_all[i : i + 6].any(axis=0).sum()))
            union6_r1.append(int(mask_r1_all[i : i + 6].any(axis=0).sum()))

        topk_results[f"K={K_val}"] = {
            "exact_mismatches": exact_mismatches,
            "per_row_r0": pct_stats(surv_r0),
            "per_row_r1": pct_stats(surv_r1),
            "union_m6_r0": pct_stats(np.array(union6_r0)),
            "union_m6_r1": pct_stats(np.array(union6_r1)),
        }

    # 4. Nucleus (0 < top_p < 1) exact Interval Softmax + Gumbel-First simulation
    # Precompute exact Top-K_top per rank (exact after certTopK rescore)
    top_v0, top_i0 = torch.topk(y_exact_gpu[:, :V_half], k_top_per_rank, dim=1, sorted=True)
    top_v1, top_i1 = torch.topk(y_exact_gpu[:, V_half:], k_top_per_rank, dim=1, sorted=True)
    top_i1_global = top_i1 + V_half

    # Build boolean mask of exact top-(2*K_top) tokens (their intervals collapse to exact values)
    is_top = torch.zeros((N, V), dtype=torch.bool, device=device)
    is_top.scatter_(1, top_i0, True)
    is_top.scatter_(1, top_i1_global, True)

    # Merged top 2*K_top tokens sorted descending by exact logit (tie-break smaller id)
    merged_v = torch.cat([top_v0, top_v1], dim=1)  # [N, 2*K_top]
    merged_i = torch.cat([top_i0, top_i1_global], dim=1)
    # Sort on CPU in FP64 with exact tie-break (higher logit, smaller id)
    mv_np = merged_v.cpu().numpy().astype(np.float64)
    mi_np = merged_i.cpu().numpy().astype(np.int64)
    # Rank cutoff: every un-transmitted token has logit <= cut_v
    r0_last_v = top_v0[:, -1].cpu().numpy().astype(np.float64)
    r1_last_v = top_v1[:, -1].cpu().numpy().astype(np.float64)
    r0_last_i = top_i0[:, -1].cpu().numpy().astype(np.int64)
    r1_last_i = top_i1_global[:, -1].cpu().numpy().astype(np.int64)

    # Global exact max per row
    m_exact_gpu = torch.maximum(top_v0[:, 0], top_v1[:, 0]).to(torch.float64)  # [N]

    nuc_configs = [(0.7, 0.90), (0.7, 0.95), (1.0, 0.95)]
    nucleus_results = {}

    for temp, top_p in nuc_configs:
        cfg_key = f"T={temp:.1f}_p={top_p:.2f}"
        # Compute Z_exact, Z_lo, Z_hi in FP64 on GPU in chunks
        z_exact_arr = np.zeros(N, dtype=np.float64)
        z_lo_arr = np.zeros(N, dtype=np.float64)
        z_hi_arr = np.zeros(N, dtype=np.float64)
        z_top_arr = np.zeros(N, dtype=np.float64)
        z_tail_lo_arr = np.zeros(N, dtype=np.float64)
        z_tail_hi_arr = np.zeros(N, dtype=np.float64)

        for r0 in range(0, N, 64):
            r1 = min(N, r0 + 64)
            me = m_exact_gpu[r0:r1, None]  # [B, 1]
            ye = y_exact_gpu[r0:r1].to(torch.float64)
            lb = lb_gpu[r0:r1].to(torch.float64)
            ub = ub_gpu[r0:r1].to(torch.float64)
            mt = is_top[r0:r1]

            e_exact = torch.exp((ye - me) / temp)
            z_exact_arr[r0:r1] = e_exact.sum(dim=1).cpu().numpy()

            z_top = (e_exact * mt).sum(dim=1)
            tail_mask = ~mt
            z_t_lo = (torch.exp((lb - me) / temp) * tail_mask).sum(dim=1)
            z_t_hi = (torch.exp((ub - me) / temp) * tail_mask).sum(dim=1)

            z_top_arr[r0:r1] = z_top.cpu().numpy()
            z_tail_lo_arr[r0:r1] = z_t_lo.cpu().numpy()
            z_tail_hi_arr[r0:r1] = z_t_hi.cpu().numpy()
            z_lo_arr[r0:r1] = (z_top + z_t_lo).cpu().numpy()
            z_hi_arr[r0:r1] = (z_top + z_t_hi).cpu().numpy()

        z_sound_err = int(((z_lo_arr > z_exact_arr * (1.0 + 1e-12)) | (z_hi_arr < z_exact_arr * (1.0 - 1e-12))).sum())

        cond_a = np.zeros(N, dtype=bool)
        cond_ab = np.zeros(N, dtype=bool)
        top64_insufficient = np.zeros(N, dtype=bool)
        k_hi_overflow = np.zeros(N, dtype=bool)
        exact_token_mismatches = 0

        me_np = m_exact_gpu.cpu().numpy()
        for r in range(N):
            # Sort merged 2*K_top by (-val, id)
            order = np.lexsort((mi_np[r], -mv_np[r]))
            sv = mv_np[r][order]
            si = mi_np[r][order]

            # Exact certified prefix length `cert` (all keys >= max(last0, last1))
            if (r0_last_v[r] > r1_last_v[r]) or (r0_last_v[r] == r1_last_v[r] and r0_last_i[r] < r1_last_i[r]):
                cut_v, cut_i = r0_last_v[r], r0_last_i[r]
            else:
                cut_v, cut_i = r1_last_v[r], r1_last_i[r]
            in_cert = (sv > cut_v) | ((sv == cut_v) & (si <= cut_i))
            cert = int(np.sum(in_cert))

            w = np.exp((sv[:cert] - me_np[r]) / temp)
            cum = np.cumsum(w)

            # True k_exact (using exact Z)
            idx_exact = np.searchsorted(cum, top_p * z_exact_arr[r], side="left")
            if idx_exact >= cert:
                top64_insufficient[r] = True
                continue
            k_exact = int(idx_exact) + 1  # 1-based count

            idx_min = np.searchsorted(cum, top_p * z_lo_arr[r], side="left")
            idx_max = np.searchsorted(cum, top_p * z_hi_arr[r], side="left")
            if idx_min >= cert or idx_max >= cert:
                k_hi_overflow[r] = True
                continue
            k_min = int(idx_min) + 1
            k_max = int(idx_max) + 1

            # Exact Gumbel scores on certified prefix
            g_pref = gumbel_cpu[r, si[:k_max]]
            sc_pref = sv[:k_max] / temp + g_pref
            true_winner_idx = int(np.argmax(sc_pref[:k_exact]))
            j_star = int(np.argmax(sc_pref[:k_max])) + 1  # 1-based

            if k_min == k_max:
                cond_a[r] = True
                cond_ab[r] = True
                if (j_star - 1) != true_winner_idx:
                    exact_token_mismatches += 1
            elif j_star <= k_min:
                cond_ab[r] = True
                if (j_star - 1) != true_winner_idx:
                    exact_token_mismatches += 1

        # Aggregate per domain and overall, including M=6 batch pass rate
        def summarize_slice(a: int, b: int) -> dict:
            ca = cond_a[a:b]
            cab = cond_ab[a:b]
            t64 = top64_insufficient[a:b]
            kho = k_hi_overflow[a:b]
            n_sub = b - a
            # Real M=6 contiguous chunks within this domain
            b6_a = [bool(ca[i : i + 6].all()) for i in range(0, n_sub - 5, 6)]
            b6_ab = [bool(cab[i : i + 6].all()) for i in range(0, n_sub - 5, 6)]
            # Also real speculative windows wholly inside [a, b) with m == 6
            real_m6_ab = [
                bool(cond_ab[st : st + wm].all())
                for (st, wm, _) in windows
                if st >= a and st + wm <= b and wm == 6
            ]
            # Real speculative windows of ANY size m >= 1 inside [a, b)
            real_any_ab = [
                bool(cond_ab[st : st + wm].all())
                for (st, wm, _) in windows
                if st >= a and st + wm <= b
            ]
            p_a = float(np.mean(ca))
            p_ab = float(np.mean(cab))
            return {
                "n_rows": n_sub,
                "p_cert_A": p_a,
                "p_cert_AB": p_ab,
                "p_top64_insufficient": float(np.mean(t64)),
                "p_khi_overflow": float(np.mean(kho)),
                "p_batch6_A": float(np.mean(b6_a)) if b6_a else 0.0,
                "p_batch6_AB": float(np.mean(b6_ab)) if b6_ab else 0.0,
                "n_batch6": len(b6_ab),
                "p_real_m6_AB": float(np.mean(real_m6_ab)) if real_m6_ab else None,
                "n_real_m6": len(real_m6_ab),
                "p_real_any_win_AB": float(np.mean(real_any_ab)) if real_any_ab else None,
                "n_real_any_win": len(real_any_ab),
                "z_ratio_p50": float(np.median(z_hi_arr[a:b] / z_lo_arr[a:b])),
                "z_ratio_p95": float(np.percentile(z_hi_arr[a:b] / z_lo_arr[a:b], 95)),
            }

        dom_out = {"all": summarize_slice(0, N)}
        for dname, (da, db) in domain_slices.items():
            dom_out[dname] = summarize_slice(da, db)
        # Mixed prose + code slice if both exist
        if "prose" in domain_slices and "code" in domain_slices:
            pa, pb = domain_slices["prose"]
            ca_s, cb_s = domain_slices["code"]
            idx_pc = np.concatenate([np.arange(pa, pb), np.arange(ca_s, cb_s)])
            ca_pc = cond_a[idx_pc]
            cab_pc = cond_ab[idx_pc]
            b6_pc_a = [bool(cond_a[i : i + 6].all()) for (da, db) in ((pa, pb), (ca_s, cb_s)) for i in range(da, db - 5, 6)]
            b6_pc_ab = [bool(cond_ab[i : i + 6].all()) for (da, db) in ((pa, pb), (ca_s, cb_s)) for i in range(da, db - 5, 6)]
            dom_out["prose_plus_code"] = {
                "n_rows": int(len(idx_pc)),
                "p_cert_A": float(np.mean(ca_pc)),
                "p_cert_AB": float(np.mean(cab_pc)),
                "p_batch6_A": float(np.mean(b6_pc_a)),
                "p_batch6_AB": float(np.mean(b6_pc_ab)),
                "n_batch6": len(b6_pc_ab),
            }

        nucleus_results[cfg_key] = {
            "z_sound_errors": z_sound_err,
            "exact_token_mismatches": exact_token_mismatches,
            "domains": dom_out,
        }

    del yhat_gpu, eps_gpu, lb_gpu, ub_gpu
    torch.cuda.empty_cache()
    elapsed = time.time() - t0
    return {
        "scheme": name,
        "extra_mib_per_rank": scheme["extra_mib_per_rank"],
        "sound_violations": sound_violations,
        "max_err_ratio": max_err_ratio,
        "eps_stats": eps_stats,
        "gumbel_full": gumbel_results,
        "topk": topk_results,
        "nucleus": nucleus_results,
        "elapsed_s": round(elapsed, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--head-safetensor", required=True, help="Path to model-00043-of-00048.safetensors")
    ap.add_argument("--hidden-dump", required=True, help="Path to probe_hidden.bin")
    ap.add_argument("--domains-json", required=True, help="JSON mapping domain -> [start_row, end_row]")
    ap.add_argument("--out-json", required=True, help="Output JSON report path")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"[probe] device={device}", flush=True)

    t0 = time.time()
    x_bf16, windows = load_hidden_dump(Path(args.hidden_dump))
    domain_slices = {k: tuple(v) for k, v in json.loads(Path(args.domains_json).read_text()).items()}
    N, K = x_bf16.shape
    print(f"[probe] loaded hidden states: shape={tuple(x_bf16.shape)}, windows={len(windows)}, domains={domain_slices}", flush=True)

    with safe_open(args.head_safetensor, framework="pt", device="cpu") as f:
        w_bf16 = f.get_tensor("head.weight")
    V, Kw = w_bf16.shape
    assert Kw == K, f"K mismatch: hidden {K} vs head.weight {Kw}"
    print(f"[probe] loaded head.weight: shape={tuple(w_bf16.shape)}, dtype={w_bf16.dtype} in {time.time()-t0:.1f}s", flush=True)

    # Exact canonical logits in FP32 on GPU (BF16 x @ BF16 W^T -> FP32)
    t1 = time.time()
    x_gpu = x_bf16.to(device=device, dtype=torch.float32)
    w_gpu = w_bf16.to(device=device, dtype=torch.float32)
    y_exact_gpu = x_gpu @ w_gpu.T  # [N, V] FP32
    del x_gpu, w_gpu
    torch.cuda.empty_cache()
    print(f"[probe] computed exact logits {tuple(y_exact_gpu.shape)} in {time.time()-t1:.2f}s", flush=True)

    t2 = time.time()
    gumbel_cpu = gb_gumbel_matrix(N, V, seed=args.seed, pos0=100)
    print(f"[probe] generated exact SplitMix64 Gumbel matrix in {time.time()-t2:.2f}s", flush=True)

    # Build and evaluate Schemes A, B (G=8, G=16), C (Group-256 & Group-128, G=1 & G=16)
    configs = [
        ("A_per_row_G1", lambda: build_scheme_per_row(w_bf16, g_chunks=1)),
        ("B1_per_row_G8", lambda: build_scheme_per_row(w_bf16, g_chunks=8)),
        ("B2_per_row_G16", lambda: build_scheme_per_row(w_bf16, g_chunks=16)),
        ("C1_grp256_G1", lambda: build_scheme_group(w_bf16, group_size=256, g_chunks=1)),
        ("C2_grp256_G16", lambda: build_scheme_group(w_bf16, group_size=256, g_chunks=16)),
        ("C3_grp128_G1", lambda: build_scheme_group(w_bf16, group_size=128, g_chunks=1)),
        ("C4_grp128_G16", lambda: build_scheme_group(w_bf16, group_size=128, g_chunks=16)),
    ]

    results = []
    for name, builder in configs:
        print(f"[probe] building & evaluating {name}...", flush=True)
        sch = builder()
        res = eval_scheme(name, sch, x_bf16, y_exact_gpu, gumbel_cpu, domain_slices, windows, device)
        results.append(res)
        del sch
        torch.cuda.empty_cache()
        n70 = res["nucleus"]["T=0.7_p=0.90"]["domains"]
        pc = n70.get("prose_plus_code", n70["all"])
        pr = n70.get("prose", n70["all"])
        print(
            f"  -> {name}: +{res['extra_mib_per_rank']:.2f} MiB/rank | eps_p50={res['eps_stats']['p50']:.4f} p95={res['eps_stats']['p95']:.4f} "
            f"| sound_err={res['sound_violations']} (max_ratio={res['max_err_ratio']:.3f}) "
            f"| T=0.7/p=0.90 prose+code: A={pc['p_cert_A']*100:.2f}% AB={pc['p_cert_AB']*100:.2f}% M6_AB={pc['p_batch6_AB']*100:.2f}% "
            f"| prose M6_AB={pr['p_batch6_AB']*100:.2f}% | gumbel_T0.7_r0_p95={res['gumbel_full']['T=0.7']['per_row_r0']['p95']:.1f} "
            f"| ({res['elapsed_s']}s)",
            flush=True,
        )

    out = {
        "n_rows": N,
        "k_dim": K,
        "vocab": V,
        "n_windows": len(windows),
        "window_size_hist": {str(m): sum(1 for _, wm, _ in windows if wm == m) for m in sorted({wm for _, wm, _ in windows})},
        "domains": domain_slices,
        "results": results,
    }
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[probe] wrote {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
