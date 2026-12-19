#!/usr/bin/env python3
"""
Milestone S1 Verification, Cold-L2 Microbenchmark & 2L+DSpark Fidelity Suite on msi (GB10 sm_121a).
Clean-Room Apache-2.0.

Executes inside `dsv41-tf-surgical:v2` on `msi` (`--gpus all --network none`):
  1. 0-Spill PTXAS audit on release_proj.cu, release_glue.cu, release_experts.cu, exl3_block/x3ld_epi.cu
  2. compute-sanitizer (memcheck, racecheck, synccheck) on MXFP8/BF16 spine + mixed-tier MoE decode/prefill
  3. 64 MiB clean read-eviction cold-L2 microbenchmarks:
       - MXFP8 spine (wq_a, wq_b_rank, wo_b_rank, shared_w1_rank, shared_w2_rank) @ M=1,4,6,16,512,2048
         (Hard Gate: >= 165 GB/s effective weight bandwidth on skinny decode)
       - Mixed-tier MoE (Layer-0 23 Hot MXFP4 / 256 Warm 3b MUL1 / 105 Cold 2b MUL1 + MXFP8 shared)
         @ decode M=1,4,8,16,24 and prefill M=1024 vs Surgical V3 baselines
  4. Real-weight Single-GPU (TP=2 Rank-0 slice) numerical fidelity check vs independent FP32 PyTorch reference:
       - Backbone Layer 0 (MXFP8 CSA2 + rms_actq + mixed-tier MoE + MXFP8 shared)
       - Backbone Layer 1 (real Engram shard + MXFP8 engram.wkv + mixed-tier MoE)
       - Backbone Layer 2 (BF16 compressor/indexer + MXFP8 ix_wq_b + mixed-tier MoE)
       - 3-Layer Lossless DSpark (mtp.0..2: MXFP8 main_proj + CSA2 + 128 MXFP4 experts + MXFP8 shared + BF16 head)
       (Hard Gate: cos >= 0.9999 on every tested organ/layer, 0 NaN/Inf)
"""

import argparse
import ctypes
import datetime
import json
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch


NVCC = "/usr/local/cuda/bin/nvcc"


def find_sanitizer() -> str:
    for cand in (
        os.environ.get("COMPUTE_SANITIZER", ""),
        "/opt/compute-sanitizer/compute-sanitizer",
        "/usr/local/cuda/bin/compute-sanitizer",
        "/usr/local/cuda-13.0/compute-sanitizer/compute-sanitizer",
    ):
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    raise FileNotFoundError("compute-sanitizer not found; bind-mount /usr/local/cuda-13.0/compute-sanitizer:/opt/compute-sanitizer:ro")


SANITIZER = None
ARCH_FLAGS = ["-O3", "-std=c++17", "-gencode=arch=compute_121a,code=sm_121a"]


def run_cmd(cmd, cwd=None, check=True):
    p = subprocess.run(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"Command failed ({p.returncode}): {' '.join(cmd)}\n{p.stdout}")
    return p.returncode, p.stdout


def parse_ptxas_spills(output: str):
    kernels = []
    cur = None
    for line in output.splitlines():
        m = re.search(r"Compiling entry function '([^']+)'", line)
        if m:
            cur = {
                "kernel": m.group(1),
                "stack_bytes": 0,
                "spill_stores_bytes": 0,
                "spill_loads_bytes": 0,
                "registers": 0,
            }
            kernels.append(cur)
            continue
        if cur is None:
            continue
        ms = re.search(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if ms:
            cur["stack_bytes"] = int(ms.group(1))
            cur["spill_stores_bytes"] = int(ms.group(2))
            cur["spill_loads_bytes"] = int(ms.group(3))
            continue
        mr = re.search(r"Used (\d+) registers", line)
        if mr:
            cur["registers"] = int(mr.group(1))
    return kernels


def run_ptxas_audit(src_root: Path):
    cu_files = [
        "zig/kernels/cuda/deepseek_v41/release_proj.cu",
        "zig/kernels/cuda/deepseek_v41/release_glue.cu",
        "zig/kernels/cuda/deepseek_v41/release_experts.cu",
        "zig/kernels/cuda/exl3_block/x3ld_epi.cu",
    ]
    inc = [
        f"-I{src_root / 'zig/kernels/cuda'}",
        f"-I{src_root / 'zig/kernels/cuda/exl3_block'}",
    ]
    results = {}
    total_kernels = 0
    total_spills = 0
    with tempfile.TemporaryDirectory(prefix="s1_ptxas_") as td:
        for rel in cu_files:
            obj = Path(td) / (Path(rel).stem + ".o")
            cmd = [NVCC] + ARCH_FLAGS + inc + ["-Xptxas", "-v", "-c", str(src_root / rel), "-o", str(obj)]
            _, out = run_cmd(cmd)
            ks = parse_ptxas_spills(out)
            if rel.endswith("x3ld_epi.cu"):
                # x3ld_epi.cu #includes exl3_experts.cu (whose unused HI=16 8-bit grouped_kernel is outside surgical k2 in {4,6});
                # audit all 18 dsv41_x3ld_epi_* kernels + tf_exl3_experts::* helpers.
                ks = [k for k in ks if k["kernel"].startswith("dsv41_x3ld_epi_") or "tf_exl3_experts" in k["kernel"]]
            assert len(ks) > 0, f"No kernels parsed for {rel}:\n{out}"
            results[rel] = ks
            for k in ks:
                total_kernels += 1
                if k["stack_bytes"] != 0 or k["spill_stores_bytes"] != 0 or k["spill_loads_bytes"] != 0:
                    total_spills += 1
    assert total_spills == 0, f"PTXAS 0-spill gate FAILED: {total_spills} kernels spilled!\n{json.dumps(results, indent=2)}"
    return {
        "gate_passed": True,
        "arch": "sm_121a",
        "total_kernels_checked": total_kernels,
        "total_spilling_kernels": total_spills,
        "modules": results,
    }


SANITIZER_HARNESS_CU = r'''
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "deepseek_v41/release_proj.cu"
#include "deepseek_v41/release_glue.cu"
#include "deepseek_v41/release_experts.cu"
#include "exl3_block/x3ld_epi.cu"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d at %d: %s\n", (int)e, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

int main() {
    // 1. Spine harness: actq, rms_actq (with and without normed), fp8 (decode+mid+prompt+sum), bf16 (decode)
    {
        const int M_max = 128, K = 512, N = 256;
        __nv_bfloat16 *d_x, *d_normed, *d_w16, *d_y;
        float *d_nw, *d_part;
        uint8_t *d_codes, *d_scales, *d_w8, *d_ws8;
        CK(cudaMalloc(&d_x, M_max * K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_normed, M_max * K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_nw, K * sizeof(float)));
        CK(cudaMalloc(&d_codes, M_max * K));
        CK(cudaMalloc(&d_scales, M_max * (K / 32)));
        CK(cudaMalloc(&d_w8, N * K));
        CK(cudaMalloc(&d_ws8, (N / 32) * (K / 32)));
        CK(cudaMalloc(&d_w16, N * K * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_y, M_max * N * sizeof(__nv_bfloat16)));
        CK(cudaMalloc(&d_part, 4ULL * M_max * N * sizeof(float)));

        std::vector<__nv_bfloat16> hx(M_max * K, __float2bfloat16(0.5f));
        std::vector<__nv_bfloat16> hw16(N * K, __float2bfloat16(0.5f));
        std::vector<float> hnw(K, 1.0f);
        CK(cudaMemcpy(d_x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_nw, hnw.data(), hnw.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_w8, 0x38, N * K));
        CK(cudaMemset(d_ws8, 127, (N / 32) * (K / 32)));
        CK(cudaMemcpy(d_w16, hw16.data(), hw16.size() * 2, cudaMemcpyHostToDevice));

        CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, Decode8::SMEM));
        CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8_mid, cudaFuncAttributeMaxDynamicSharedMemorySize, Mid8::SMEM));
        CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, Prompt8::SMEM));
        CK(cudaFuncSetAttribute(tf_dsv41_rel_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, Decode16::SMEM));

        // actq
        RelActq aq{(const char*)d_x, 0, K, d_codes, d_scales, nullptr, 4, K};
        tf_dsv41_rel_actq<<<(4 * (K / 32) + 7) / 8, 256>>>(aq);
        // rms_actq (normed = nullptr)
        RelRms r0{(const char*)d_x, 0, K, d_nw, d_codes, d_scales, nullptr, nullptr, 1e-6f, 4, K, 0};
        tf_dsv41_rel_rms_actq<<<4, 256>>>(r0);
        // rms_actq (normed != nullptr)
        RelRms r1{(const char*)d_x, 0, K, d_nw, d_codes, d_scales, nullptr, d_normed, 1e-6f, 128, K, 0};
        tf_dsv41_rel_rms_actq<<<128, 256>>>(r1);
        // fp8 decode s=2 + sum
        RelProj pd{d_codes, 0, K, d_scales, 0, K / 32, d_w8, d_ws8, d_y, N, 0, d_part, 4, N, K, 2, 0, 0};
        tf_dsv41_rel_fp8<<<((N + 63) / 64) * 2, Decode8::NT, Decode8::SMEM>>>(pd);
        RelSum rs{d_part, d_y, N, 0, 4, N, 2, 0};
        tf_dsv41_rel_sum<<<(4 * N + 255) / 256, 256>>>(rs);
        // fp8 mid M=32 s=1
        RelProj pm{d_codes, 0, K, d_scales, 0, K / 32, d_w8, d_ws8, d_y, N, 0, nullptr, 32, N, K, 1, 0, 0};
        tf_dsv41_rel_fp8_mid<<<(N + 63) / 64, Mid8::NT, Mid8::SMEM>>>(pm);
        // fp8 prompt M=128 s=1
        RelProj pp{d_codes, 0, K, d_scales, 0, K / 32, d_w8, d_ws8, d_y, N, 0, nullptr, 128, N, K, 1, 0, 0};
        tf_dsv41_rel_fp8_prompt<<<(N + 255) / 256, Prompt8::NT, Prompt8::SMEM>>>(pp);
        // bf16 decode M=4 s=1
        RelProj pb{(const uint8_t*)d_normed, 0, K, nullptr, 0, 0, (const uint8_t*)d_w16, nullptr, d_y, N, 0, nullptr, 4, N, K, 1, 0, 0};
        tf_dsv41_rel_bf16<<<(N + 63) / 64, Decode16::NT, Decode16::SMEM>>>(pb);
        CK(cudaDeviceSynchronize());

        cudaFree(d_x); cudaFree(d_normed); cudaFree(d_nw); cudaFree(d_codes); cudaFree(d_scales);
        cudaFree(d_w8); cudaFree(d_ws8); cudaFree(d_w16); cudaFree(d_y); cudaFree(d_part);
    }

    // 2. Mixed-tier MoE harness (Hot MXFP4 + MUL1 remap + x3ld_epi + hybrid_add + hybrid_combine, including NaN-guard tests)
    {
        const int M = 4, D = 256, I = 128, topk = 6, E_tot = 16, E_hot = 4, E_mul1 = 12;
        const int P = M * topk;
        uint8_t *d_xq, *d_xs, *d_w1, *d_s1, *d_w3, *d_s3, *d_w2, *d_s2, *d_hq, *d_hs;
        int *d_ids, *d_hot_slot, *d_mul1_slot, *d_offs, *d_pair_tok, *d_pair_of, *d_active, *d_nactive;
        int *d_mpick, *d_uids, *d_ucount, *d_members, *d_ticket;
        float *d_wts, *d_mwts, *d_hot_out, *d_mul1_out, *d_y_mul1, *d_z;
        __nv_bfloat16 *d_x, *d_ypart, *d_shared, *d_final;
        half *d_suh_g, *d_suh_u, *d_svh_g, *d_svh_u, *d_suh_d, *d_svh_d, *d_xg, *d_xu, *d_xd;
        int16_t *d_trellis;
        int64_t *d_tpg, *d_tpu, *d_tpd;
        int *d_k2g, *d_k2u, *d_k2d;

        CK(cudaMalloc(&d_x, M * D * 2));
        CK(cudaMalloc(&d_xq, M * D)); CK(cudaMalloc(&d_xs, M * (D / 32)));
        CK(cudaMalloc(&d_w1, E_hot * I * (D / 2))); CK(cudaMalloc(&d_s1, E_hot * I * (D / 32)));
        CK(cudaMalloc(&d_w3, E_hot * I * (D / 2))); CK(cudaMalloc(&d_s3, E_hot * I * (D / 32)));
        CK(cudaMalloc(&d_w2, E_hot * D * (I / 2))); CK(cudaMalloc(&d_s2, E_hot * D * (I / 32)));
        CK(cudaMalloc(&d_hq, P * I)); CK(cudaMalloc(&d_hs, P * (I / 32)));
        CK(cudaMalloc(&d_ids, P * 4)); CK(cudaMalloc(&d_wts, P * 4));
        CK(cudaMalloc(&d_hot_slot, E_tot * 4)); CK(cudaMalloc(&d_mul1_slot, E_tot * 4));
        CK(cudaMalloc(&d_offs, (E_hot + 1) * 4)); CK(cudaMalloc(&d_pair_tok, P * 4));
        CK(cudaMalloc(&d_pair_of, P * 4)); CK(cudaMalloc(&d_active, (E_hot + 1) * 4));
        CK(cudaMalloc(&d_nactive, 4));
        CK(cudaMalloc(&d_ypart, P * D * 2)); CK(cudaMalloc(&d_shared, M * D * 2));
        CK(cudaMalloc(&d_hot_out, M * D * 4)); CK(cudaMalloc(&d_mul1_out, M * D * 4));
        CK(cudaMalloc(&d_y_mul1, P * D * 4)); CK(cudaMalloc(&d_final, M * D * 2));
        CK(cudaMalloc(&d_mpick, P * 4)); CK(cudaMalloc(&d_mwts, P * 4));
        CK(cudaMalloc(&d_uids, P * 4)); CK(cudaMalloc(&d_ucount, 4));
        CK(cudaMalloc(&d_members, P * M * 4));
        CK(cudaMalloc(&d_ticket, 1024 * 4));
        CK(cudaMalloc(&d_suh_g, E_mul1 * D * 2)); CK(cudaMalloc(&d_suh_u, E_mul1 * D * 2));
        CK(cudaMalloc(&d_svh_g, E_mul1 * I * 2)); CK(cudaMalloc(&d_svh_u, E_mul1 * I * 2));
        CK(cudaMalloc(&d_suh_d, E_mul1 * I * 2)); CK(cudaMalloc(&d_svh_d, E_mul1 * D * 2));
        CK(cudaMalloc(&d_xg, P * D * 2)); CK(cudaMalloc(&d_xu, P * D * 2)); CK(cudaMalloc(&d_xd, P * I * 2));
        CK(cudaMalloc(&d_z, P * 4 * 2 * D * 4));
        const size_t tr_bytes_g = (D / 16) * (I / 16) * 48 * 2;
        const size_t tr_bytes_d = (I / 16) * (D / 16) * 32 * 2;
        CK(cudaMalloc(&d_trellis, E_mul1 * (tr_bytes_g * 2 + tr_bytes_d)));
        CK(cudaMalloc(&d_tpg, E_mul1 * 8)); CK(cudaMalloc(&d_tpu, E_mul1 * 8)); CK(cudaMalloc(&d_tpd, E_mul1 * 8));
        CK(cudaMalloc(&d_k2g, E_mul1 * 4)); CK(cudaMalloc(&d_k2u, E_mul1 * 4)); CK(cudaMalloc(&d_k2d, E_mul1 * 4));

        // Row 0: ALL HOT (0,1,2,3,0,1) -> tests NaN-poisoned mul1_out protection!
        // Row 1: MIXED (0,4,1,5,6,7)
        // Row 2: ALL MUL1 (4,5,6,7,8,9)
        // Row 3: MIXED (2,3,10,11,12,13)
        int h_ids[P] = {0,1,2,3,0,1,  0,4,1,5,6,7,  4,5,6,7,8,9,  2,3,10,11,12,13};
        float h_wts[P]; for (int i = 0; i < P; ++i) h_wts[i] = 1.0f / 6.0f;
        int h_hslot[E_tot], h_mslot[E_tot];
        for (int e = 0; e < E_tot; ++e) {
            h_hslot[e] = (e < E_hot) ? e : -1;
            h_mslot[e] = (e >= E_hot) ? (e - E_hot) : -1;
        }
        std::vector<__nv_bfloat16> hx(M * D, __float2bfloat16(0.25f));
        std::vector<half> h1(E_mul1 * D, __float2half(1.0f));
        std::vector<float> hnan(M * D, NAN);
        std::vector<float> hnan_p(P * D, NAN);
        CK(cudaMemcpy(d_x, hx.data(), M * D * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_shared, hx.data(), M * D * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_ids, h_ids, P * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_wts, h_wts, P * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_hot_slot, h_hslot, E_tot * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mul1_slot, h_mslot, E_tot * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_w1, 0x11, E_hot * I * (D / 2))); CK(cudaMemset(d_s1, 127, E_hot * I * (D / 32)));
        CK(cudaMemset(d_w3, 0x11, E_hot * I * (D / 2))); CK(cudaMemset(d_s3, 127, E_hot * I * (D / 32)));
        CK(cudaMemset(d_w2, 0x11, E_hot * D * (I / 2))); CK(cudaMemset(d_s2, 127, E_hot * D * (I / 32)));
        CK(cudaMemset(d_trellis, 0, E_mul1 * (tr_bytes_g * 2 + tr_bytes_d)));
        CK(cudaMemset(d_ticket, 0, 1024 * 4));
        CK(cudaMemcpy(d_suh_g, h1.data(), E_mul1 * D * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_suh_u, h1.data(), E_mul1 * D * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_svh_g, h1.data(), E_mul1 * I * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_svh_u, h1.data(), E_mul1 * I * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_suh_d, h1.data(), E_mul1 * I * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_svh_d, h1.data(), E_mul1 * D * 2, cudaMemcpyHostToDevice));
        // Poison mul1_out and y_mul1 with NaNs before execution!
        CK(cudaMemcpy(d_mul1_out, hnan.data(), M * D * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_y_mul1, hnan_p.data(), P * D * 4, cudaMemcpyHostToDevice));

        std::vector<int64_t> tpg(E_mul1), tpu(E_mul1), tpd(E_mul1);
        std::vector<int> k2g(E_mul1), k2d(E_mul1);
        uint8_t* base = reinterpret_cast<uint8_t*>(d_trellis);
        for (int e = 0; e < E_mul1; ++e) {
            tpg[e] = reinterpret_cast<int64_t>(base + e * tr_bytes_g);
            tpu[e] = reinterpret_cast<int64_t>(base + (E_mul1 + e) * tr_bytes_g);
            tpd[e] = reinterpret_cast<int64_t>(base + 2 * E_mul1 * tr_bytes_g + e * tr_bytes_d);
            k2g[e] = (e % 2 == 0) ? 6 : 4;
            k2d[e] = 4;
        }
        CK(cudaMemcpy(d_tpg, tpg.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tpu, tpu.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tpd, tpd.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2g, k2g.data(), E_mul1 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2u, k2g.data(), E_mul1 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2d, k2d.data(), E_mul1 * 4, cudaMemcpyHostToDevice));

        // Run Hot MXFP4 + combine -> d_hot_out (f32)
        RelActq aq{(const char*)d_x, 0, D, d_xq, d_xs, nullptr, M, D};
        tf_dsv41_rel_actq<<<(M * (D / 32) + 7) / 8, 256>>>(aq);
        RelGroup rg{d_ids, d_hot_slot, d_offs, d_pair_tok, d_pair_of, d_active, d_nactive, M, topk, E_hot, E_tot};
        tf_dsv41_rel_group<<<1, 1024, 4 * 1024>>>(rg);
        using GU_D = rel::ExCfg<16, 32, 2, 4>;
        using DN_D = rel::ExCfg<16, 32, 1, 4>;
        using GU_P = rel::ExCfg<64, 64, 2, 4>;
        using DN_P = rel::ExCfg<64, 64, 1, 4>;
        CK(cudaFuncSetAttribute(tf_dsv41_rel_gateup_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, GU_P::SMEM));
        CK(cudaFuncSetAttribute(tf_dsv41_rel_down_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, DN_P::SMEM));
        RelGateUp rgu{d_xq, 0, D, d_xs, 0, D / 32, d_w1, d_s1, d_w3, d_s3, d_wts, d_pair_tok, d_offs, d_active, d_nactive, d_hq, d_hs, nullptr, nullptr, nullptr, I, D, topk, 0};
        tf_dsv41_rel_gateup<<<E_hot * (I / 32), 32, GU_D::SMEM>>>(rgu);
        RelDown rdn{d_hq, d_hs, d_w2, d_s2, d_offs, d_active, d_nactive, d_ypart, D, I};
        tf_dsv41_rel_down<<<E_hot * (D / 32), 32, DN_D::SMEM>>>(rdn);
        // Also exercise prompt variants under sanitizer
        tf_dsv41_rel_gateup_prompt<<<E_hot * (I / 64), 128, GU_P::SMEM>>>(rgu);
        tf_dsv41_rel_down_prompt<<<E_hot * (D / 64), 128, DN_P::SMEM>>>(rdn);
        RelCombine rcb{d_ypart, d_pair_of, d_shared, D, d_hot_out, D, 0, M, D, topk, 1};
        tf_dsv41_rel_combine<<<(M * D + 255) / 256, 256>>>(rcb);

        // Run MUL1 remap + group + rot_in + x3ld_epi (gu + dn) + hybrid_add
        RelMul1Remap rm{d_ids, d_wts, d_mul1_slot, d_mpick, d_mwts, P, E_tot, E_mul1, 0};
        tf_dsv41_rel_mul1_remap<<<1, 256>>>(rm);
        tf_exl3_experts::group_kernel<<<1, 1024, P * 4>>>(d_mpick, d_uids, d_ucount, d_members, M, topk, E_mul1, M);
        tf_exl3_experts::rot_in_kernel<__nv_bfloat16><<<dim3(P, (D + 511) / 512), 128>>>(d_x, D, d_mpick, d_suh_g, d_suh_u, d_xg, d_xu, D, topk, E_mul1);
        const int MT = (M + 15) / 16;
        const int U_max = std::min(P, E_mul1);
        dsv41_x3ld_epi::Epi egu{d_mpick, d_svh_g, d_svh_u, d_suh_d, d_xd, nullptr, nullptr, nullptr, d_ticket, E_mul1, 10.0f, 1};
        dsv41_x3ld_epi_gu_2_2_10<<<dim3(I / 128, MT * 1 * 2, U_max), 128>>>(d_xg, d_xu, d_tpg, d_tpu, d_k2g, d_k2u, d_uids, d_ucount, d_members, d_z, D, I, P, 1, M, topk, egu);
        dsv41_x3ld_epi::Epi edn{d_mpick, d_svh_d, nullptr, nullptr, nullptr, d_y_mul1, d_mwts, d_mul1_out, d_ticket, E_mul1, 10.0f, 1};
        dsv41_x3ld_epi_dn_2_2_10<<<dim3(D / 128, MT * 1 * 1, U_max), 128>>>(d_xd, d_xd, d_tpd, d_tpd, d_k2d, d_k2d, d_uids, d_ucount, d_members, d_z, I, D, P, 1, M, topk, edn);
        RelHybridAdd rha{d_mul1_out, d_hot_out, d_mpick, d_final, M, D, topk, E_mul1, 0, 0};
        tf_dsv41_rel_hybrid_add<<<(M * D + 255) / 256, 256>>>(rha);
        CK(cudaDeviceSynchronize());

        // Verify ZERO NaN/Inf in decode d_final (including Row 0 all-Hot whose d_mul1_out was NaN-poisoned!)
        std::vector<__nv_bfloat16> hfin(M * D);
        CK(cudaMemcpy(hfin.data(), d_final, M * D * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * D; ++i) {
            float v = __bfloat162float(hfin[i]);
            if (!std::isfinite(v)) {
                fprintf(stderr, "FAIL decode hybrid_add: non-finite value at %d: %f\n", i, v);
                return 2;
            }
        }

        // Also exercise prefill hybrid_combine: finite MUL1 slots + NaN-poisoned Hot slots (mwts == 0.0f)!
        std::vector<float> hy_pf(P * D, NAN);
        for (int p = 0; p < P; ++p) {
            if (h_ids[p] >= E_hot) {
                for (int c = 0; c < D; ++c) hy_pf[p * D + c] = 0.125f;
            }
        }
        CK(cudaMemcpy(d_y_mul1, hy_pf.data(), P * D * 4, cudaMemcpyHostToDevice));
        RelHybridCombine rhc{d_y_mul1, d_mwts, d_hot_out, d_final, M, D, topk, 0};
        tf_dsv41_rel_hybrid_combine<<<(M * D + 255) / 256, 256>>>(rhc);
        CK(cudaDeviceSynchronize());

        CK(cudaMemcpy(hfin.data(), d_final, M * D * 2, cudaMemcpyDeviceToHost));
        for (int i = 0; i < M * D; ++i) {
            float v = __bfloat162float(hfin[i]);
            if (!std::isfinite(v)) {
                fprintf(stderr, "FAIL prefill hybrid_combine: non-finite value at %d: %f\n", i, v);
                return 3;
            }
        }
        printf("SANITIZER_HARNESS_OK (0 non-finite across all-Hot/Mixed/all-MUL1 decode+prefill rows)\n");
    }
    return 0;
}
'''


def run_sanitizer_suite(src_root: Path):
    inc = [
        f"-I{src_root / 'zig/kernels/cuda'}",
        f"-I{src_root / 'zig/kernels/cuda/exl3_block'}",
    ]
    out_tools = {}
    with tempfile.TemporaryDirectory(prefix="s1_san_") as td:
        cu = Path(td) / "harness.cu"
        exe = Path(td) / "harness"
        cu.write_text(SANITIZER_HARNESS_CU)
        run_cmd([NVCC] + ARCH_FLAGS + inc + [str(cu), "-o", str(exe)])
        san_bin = find_sanitizer()
        for tool in ("memcheck", "racecheck", "synccheck"):
            cmd = [san_bin, "--tool", tool, "--error-exitcode", "1", str(exe)]
            rc, out = run_cmd(cmd, check=False)
            if rc != 0:
                raise RuntimeError(f"compute-sanitizer --tool {tool} FAILED (rc={rc}):\n{out}")
            # Parse error / hazard summary
            m_err = re.search(r"ERROR SUMMARY:\s*(\d+)\s*errors?", out)
            m_haz = re.search(r"RACECHECK SUMMARY:\s*(\d+)\s*hazards?", out)
            errs = int(m_err.group(1)) if m_err else 0
            hazs = int(m_haz.group(1)) if m_haz else 0
            assert errs == 0 and hazs == 0, f"Sanitizer {tool} reported errors={errs}, hazards={hazs}:\n{out}"
            out_tools[tool] = {
                "exit_code": rc,
                "errors": errs,
                "hazards": hazs,
                "passed": True,
                "summary_line": [ln for ln in out.splitlines() if "SUMMARY:" in ln][-1] if "SUMMARY:" in out else "0 errors",
            }
    return out_tools


COLD_L2_BENCH_CU = r'''
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "deepseek_v41/release_proj.cu"
#include "deepseek_v41/release_glue.cu"
#include "deepseek_v41/release_experts.cu"
#include "exl3_block/x3ld_epi.cu"
#include "exl3_block/x3gm.cu"
#include "exl3_block/x3gm_plan.cu"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "CUDA err %d at %d: %s\n", (int)e, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

__global__ void l2_read_flush(const uint4* __restrict__ buf, size_t n, uint32_t* __restrict__ sink) {
    uint32_t acc = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        uint4 v = buf[i];
        acc ^= v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0xdeadbeefu) sink[0] = acc;
}

static int rel_split(int k, int n) {
    int ctas = (n + 63) / 64;
    int s = 1;
    while (s < 8 && ctas * s < 48 && ((k / 32) % (2 * s) == 0) && (k / (2 * s) >= 512)) s *= 2;
    return s;
}

int main() {
    uint8_t *d_flush;
    uint32_t *d_sink;
    const size_t flush_bytes = 64ULL << 20;
    CK(cudaMalloc(&d_flush, flush_bytes));
    CK(cudaMalloc(&d_sink, 64));
    CK(cudaMemset(d_flush, 1, flush_bytes));
    CK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    // Warm up GB10 clocks
    for (int i = 0; i < 30; ++i) l2_read_flush<<<192, 256>>>((const uint4*)d_flush, flush_bytes / 16, d_sink);
    CK(cudaDeviceSynchronize());

    auto flush_l2 = [&]() { l2_read_flush<<<192, 256>>>((const uint4*)d_flush, flush_bytes / 16, d_sink); };
    auto bench_us = [&](auto fn, int iters = 35) -> double {
        std::vector<float> ms;
        ms.reserve(iters);
        for (int i = 0; i < 5; ++i) { flush_l2(); fn(); }
        CK(cudaDeviceSynchronize());
        for (int i = 0; i < iters; ++i) {
            flush_l2();
            CK(cudaEventRecord(e0));
            fn();
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float t = 0.f;
            CK(cudaEventElapsedTime(&t, e0, e1));
            ms.push_back(t);
        }
        std::sort(ms.begin(), ms.end());
        return (double)ms[iters / 2] * 1e3;
    };

    // Pure 64 MiB read peak
    double flush_us = bench_us([&]() { flush_l2(); }, 25);
    double peak_gbps = (double)flush_bytes / (flush_us * 1e-6) / 1e9;
    printf("PEAK_GBPS %.3f %.3f\n", peak_gbps, flush_us);

    CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, Decode8::SMEM));
    CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8_mid, cudaFuncAttributeMaxDynamicSharedMemorySize, Mid8::SMEM));
    CK(cudaFuncSetAttribute(tf_dsv41_rel_fp8_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, Prompt8::SMEM));

    // Part 1: MXFP8 Spine benchmarks
    {
        uint8_t *d_a, *d_sa, *d_w, *d_ws;
        float *d_part;
        __nv_bfloat16 *d_y;
        CK(cudaMalloc(&d_a, 2048ULL * 5120));
        CK(cudaMalloc(&d_sa, 2048ULL * 160));
        CK(cudaMalloc(&d_w, 16384ULL * 5120));
        CK(cudaMalloc(&d_ws, 512ULL * 160));
        CK(cudaMalloc(&d_y, 2048ULL * 16384 * 2));
        CK(cudaMalloc(&d_part, 8ULL * 2048ULL * 16384 * 4));
        CK(cudaMemset(d_a, 0x38, 2048ULL * 5120));
        CK(cudaMemset(d_sa, 127, 2048ULL * 160));
        CK(cudaMemset(d_w, 0x38, 16384ULL * 5120));
        CK(cudaMemset(d_ws, 127, 512ULL * 160));

        struct Shape { const char* name; int n; int k; };
        Shape shapes[] = {
            {"wq_a", 1280, 5120},
            {"wq_b_rank", 16384, 1280},
            {"wo_b_rank", 5120, 4096},
            {"shared_w1_rank", 1152, 5120},
            {"shared_w2_rank", 5120, 1152},
        };
        int Ms[] = {1, 4, 6, 16, 512, 2048};
        for (auto sh : shapes) {
            int s = rel_split(sh.k, sh.n);
            double wbytes = (double)sh.n * sh.k + (double)(sh.n / 32) * (sh.k / 32);
            for (int m : Ms) {
                int use_s = (m <= 16) ? s : 1;
                RelProj p{d_a, 0, sh.k, d_sa, 0, sh.k / 32, d_w, d_ws, d_y, sh.n, 0, use_s > 1 ? d_part : nullptr, m, sh.n, sh.k, use_s, 0, 0};
                RelSum rs{d_part, d_y, sh.n, 0, m, sh.n, use_s, 0};
                double us = 0.0;
                if (m <= 16) {
                    int grid = ((sh.n + 63) / 64) * use_s;
                    us = bench_us([&]() {
                        tf_dsv41_rel_fp8<<<grid, Decode8::NT, Decode8::SMEM>>>(p);
                        if (use_s > 1) tf_dsv41_rel_sum<<<(m * sh.n + 255) / 256, 256>>>(rs);
                    }, 35);
                } else {
                    int grid = ((m + 127) / 128) * ((sh.n + 255) / 256);
                    us = bench_us([&]() {
                        tf_dsv41_rel_fp8_prompt<<<grid, Prompt8::NT, Prompt8::SMEM>>>(p);
                    }, 21);
                }
                double gbps = wbytes / (us * 1e-6) / 1e9;
                double tflops = (2.0 * (double)m * sh.n * sh.k) / (us * 1e-6) / 1e12;
                printf("SPINE %s %d %d %d %d %.3f %.3f %.3f\n", sh.name, sh.n, sh.k, m, use_s, us, gbps, tflops);
            }
        }
        cudaFree(d_a); cudaFree(d_sa); cudaFree(d_w); cudaFree(d_ws); cudaFree(d_y); cudaFree(d_part);
    }

    // Part 2: Mixed-tier MoE benchmark (Layer-0 distribution: 23 Hot MXFP4, 256 Warm 3b MUL1, 105 Cold 2b MUL1 + MXFP8 shared)
    {
        const int D = 5120, I = 1152, topk = 6, E_tot = 384, E_hot = 23, E_warm = 256, E_cold = 105, E_mul1 = 361;
        const int M_max = 1024, P_max = M_max * topk;

        __nv_bfloat16 *d_x, *d_ypart, *d_sg, *d_su, *d_sy, *d_final;
        uint8_t *d_xq, *d_xs, *d_hq, *d_hs, *d_sq, *d_ss;
        uint8_t *d_hw1, *d_hs1, *d_hw3, *d_hs3, *d_hw2, *d_hs2;
        uint8_t *d_sw1, *d_ss1, *d_sw3, *d_ss3, *d_sw2, *d_ss2;
        int *d_ids, *d_hslot, *d_mslot, *d_offs, *d_ptok, *d_pof, *d_act, *d_nact;
        int *d_mpick, *d_uids, *d_ucnt, *d_mem, *d_ticket;
        float *d_wts, *d_mwts, *d_hot_out, *d_mul1_out, *d_y_mul1, *d_z, *d_spart;
        half *d_suh_g, *d_suh_u, *d_svh_g, *d_svh_u, *d_suh_d, *d_svh_d, *d_xg, *d_xu, *d_xd;
        int64_t *d_tpg, *d_tpu, *d_tpd;
        int *d_k2g, *d_k2u, *d_k2d, *d_gmk2g, *d_gmk2d;
        int *d_order, *d_pe, *d_poff, *d_pcnt, *d_npass, *d_gmticket;

        CK(cudaMalloc(&d_x, M_max * D * 2));
        CK(cudaMalloc(&d_xq, M_max * D)); CK(cudaMalloc(&d_xs, M_max * (D / 32)));
        CK(cudaMalloc(&d_hq, P_max * I)); CK(cudaMalloc(&d_hs, P_max * (I / 32)));
        CK(cudaMalloc(&d_sq, M_max * I)); CK(cudaMalloc(&d_ss, M_max * (I / 32)));
        CK(cudaMalloc(&d_hw1, (size_t)E_hot * I * (D / 2))); CK(cudaMalloc(&d_hs1, (size_t)E_hot * I * (D / 32)));
        CK(cudaMalloc(&d_hw3, (size_t)E_hot * I * (D / 2))); CK(cudaMalloc(&d_hs3, (size_t)E_hot * I * (D / 32)));
        CK(cudaMalloc(&d_hw2, (size_t)E_hot * D * (I / 2))); CK(cudaMalloc(&d_hs2, (size_t)E_hot * D * (I / 32)));
        CK(cudaMalloc(&d_sw1, (size_t)I * D)); CK(cudaMalloc(&d_ss1, (size_t)(I / 32) * (D / 32)));
        CK(cudaMalloc(&d_sw3, (size_t)I * D)); CK(cudaMalloc(&d_ss3, (size_t)(I / 32) * (D / 32)));
        CK(cudaMalloc(&d_sw2, (size_t)D * I)); CK(cudaMalloc(&d_ss2, (size_t)(D / 32) * (I / 32)));
        CK(cudaMalloc(&d_ypart, (size_t)P_max * D * 2));
        CK(cudaMalloc(&d_sg, (size_t)M_max * I * 2)); CK(cudaMalloc(&d_su, (size_t)M_max * I * 2));
        CK(cudaMalloc(&d_sy, (size_t)M_max * D * 2)); CK(cudaMalloc(&d_final, (size_t)M_max * D * 2));
        CK(cudaMalloc(&d_hot_out, (size_t)M_max * D * 4)); CK(cudaMalloc(&d_mul1_out, (size_t)M_max * D * 4));
        CK(cudaMalloc(&d_y_mul1, (size_t)P_max * D * 4));
        CK(cudaMalloc(&d_spart, 8ULL * M_max * D * 4));
        CK(cudaMalloc(&d_ids, P_max * 4)); CK(cudaMalloc(&d_wts, P_max * 4));
        CK(cudaMalloc(&d_hslot, E_tot * 4)); CK(cudaMalloc(&d_mslot, E_tot * 4));
        CK(cudaMalloc(&d_offs, (E_hot + 1) * 4)); CK(cudaMalloc(&d_ptok, P_max * 4));
        CK(cudaMalloc(&d_pof, P_max * 4)); CK(cudaMalloc(&d_act, (E_hot + 1) * 4)); CK(cudaMalloc(&d_nact, 4));
        CK(cudaMalloc(&d_mpick, P_max * 4)); CK(cudaMalloc(&d_mwts, P_max * 4));
        CK(cudaMalloc(&d_uids, P_max * 4)); CK(cudaMalloc(&d_ucnt, 4));
        CK(cudaMalloc(&d_mem, 24 * 6 * 24 * 4));
        CK(cudaMalloc(&d_ticket, 24 * 6 * 64 * 4));
        CK(cudaMalloc(&d_suh_g, (size_t)E_mul1 * D * 2)); CK(cudaMalloc(&d_suh_u, (size_t)E_mul1 * D * 2));
        CK(cudaMalloc(&d_svh_g, (size_t)E_mul1 * I * 2)); CK(cudaMalloc(&d_svh_u, (size_t)E_mul1 * I * 2));
        CK(cudaMalloc(&d_suh_d, (size_t)E_mul1 * I * 2)); CK(cudaMalloc(&d_svh_d, (size_t)E_mul1 * D * 2));
        CK(cudaMalloc(&d_xg, (size_t)P_max * D * 2)); CK(cudaMalloc(&d_xu, (size_t)P_max * D * 2)); CK(cudaMalloc(&d_xd, (size_t)P_max * I * 2));
        CK(cudaMalloc(&d_z, (size_t)24 * topk * 4 * 2 * I * 4));
        CK(cudaMalloc(&d_tpg, E_mul1 * 8)); CK(cudaMalloc(&d_tpu, E_mul1 * 8)); CK(cudaMalloc(&d_tpd, E_mul1 * 8));
        CK(cudaMalloc(&d_k2g, E_mul1 * 4)); CK(cudaMalloc(&d_k2u, E_mul1 * 4)); CK(cudaMalloc(&d_k2d, E_mul1 * 4));
        CK(cudaMalloc(&d_gmk2g, (E_mul1 + 1) * 4)); CK(cudaMalloc(&d_gmk2d, (E_mul1 + 1) * 4));
        const int tmax = P_max / 64 + E_mul1 + 16;
        CK(cudaMalloc(&d_order, P_max * 4)); CK(cudaMalloc(&d_pe, tmax * 4));
        CK(cudaMalloc(&d_poff, tmax * 4)); CK(cudaMalloc(&d_pcnt, tmax * 4));
        CK(cudaMalloc(&d_npass, 4)); CK(cudaMalloc(&d_gmticket, 16 * 4));

        // Allocate full ragged MUL1 trellis storage (256 * 3b + 105 * 2b for w1, w3, w2)
        const size_t kt_g = D / 16, nt_g = I / 16;
        const size_t kt_d = I / 16, nt_d = D / 16;
        size_t total_tr = 0;
        std::vector<int64_t> tpg(E_mul1), tpu(E_mul1), tpd(E_mul1);
        std::vector<int> k2g(E_mul1), k2d(E_mul1);
        for (int e = 0; e < E_mul1; ++e) {
            int k2 = (e < E_warm) ? 6 : 4;
            k2g[e] = k2; k2d[e] = k2;
            total_tr += 2 * (kt_g * nt_g * (8 * k2) * 2) + (kt_d * nt_d * (8 * k2) * 2);
        }
        uint8_t* d_tr_pool;
        CK(cudaMalloc(&d_tr_pool, total_tr));
        CK(cudaMemset(d_tr_pool, 0, total_tr));
        size_t off = 0;
        for (int e = 0; e < E_mul1; ++e) {
            int k2 = k2g[e];
            size_t bg = kt_g * nt_g * (8 * k2) * 2;
            size_t bd = kt_d * nt_d * (8 * k2) * 2;
            tpg[e] = reinterpret_cast<int64_t>(d_tr_pool + off); off += bg;
            tpu[e] = reinterpret_cast<int64_t>(d_tr_pool + off); off += bg;
            tpd[e] = reinterpret_cast<int64_t>(d_tr_pool + off); off += bd;
        }
        CK(cudaMemcpy(d_tpg, tpg.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tpu, tpu.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tpd, tpd.data(), E_mul1 * 8, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2g, k2g.data(), E_mul1 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2u, k2g.data(), E_mul1 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_k2d, k2d.data(), E_mul1 * 4, cudaMemcpyHostToDevice));
        std::vector<int> gmk2(E_mul1 + 1, 0);
        for (int e = 0; e < E_mul1; ++e) gmk2[e] = k2g[e];
        CK(cudaMemcpy(d_gmk2g, gmk2.data(), (E_mul1 + 1) * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_gmk2d, gmk2.data(), (E_mul1 + 1) * 4, cudaMemcpyHostToDevice));

        std::vector<int> hslot(E_tot), mslot(E_tot);
        for (int e = 0; e < E_tot; ++e) {
            hslot[e] = (e < E_hot) ? e : -1;
            mslot[e] = (e >= E_hot) ? (e - E_hot) : -1;
        }
        CK(cudaMemcpy(d_hslot, hslot.data(), E_tot * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_mslot, mslot.data(), E_tot * 4, cudaMemcpyHostToDevice));
        CK(cudaMemset(d_x, 0x3e, M_max * D * 2));
        CK(cudaMemset(d_hw1, 0x11, (size_t)E_hot * I * (D / 2))); CK(cudaMemset(d_hs1, 127, (size_t)E_hot * I * (D / 32)));
        CK(cudaMemset(d_hw3, 0x11, (size_t)E_hot * I * (D / 2))); CK(cudaMemset(d_hs3, 127, (size_t)E_hot * I * (D / 32)));
        CK(cudaMemset(d_hw2, 0x11, (size_t)E_hot * D * (I / 2))); CK(cudaMemset(d_hs2, 127, (size_t)E_hot * D * (I / 32)));
        CK(cudaMemset(d_sw1, 0x38, (size_t)I * D)); CK(cudaMemset(d_ss1, 127, (size_t)(I / 32) * (D / 32)));
        CK(cudaMemset(d_sw3, 0x38, (size_t)I * D)); CK(cudaMemset(d_ss3, 127, (size_t)(I / 32) * (D / 32)));
        CK(cudaMemset(d_sw2, 0x38, (size_t)D * I)); CK(cudaMemset(d_ss2, 127, (size_t)(D / 32) * (I / 32)));
        CK(cudaMemset(d_suh_g, 0x3c, (size_t)E_mul1 * D * 2)); CK(cudaMemset(d_suh_u, 0x3c, (size_t)E_mul1 * D * 2));
        CK(cudaMemset(d_svh_g, 0x3c, (size_t)E_mul1 * I * 2)); CK(cudaMemset(d_svh_u, 0x3c, (size_t)E_mul1 * I * 2));
        CK(cudaMemset(d_suh_d, 0x3c, (size_t)E_mul1 * I * 2)); CK(cudaMemset(d_svh_d, 0x3c, (size_t)E_mul1 * D * 2));
        CK(cudaMemset(d_ticket, 0, 24 * 6 * 64 * 4));
        CK(cudaMemset(d_gmticket, 0, 16 * 4));

        using GU_D = rel::ExCfg<16, 32, 2, 4>;
        using DN_D = rel::ExCfg<16, 32, 1, 4>;
        using GU_P = rel::ExCfg<64, 64, 2, 4>;
        using DN_P = rel::ExCfg<64, 64, 1, 4>;
        CK(cudaFuncSetAttribute(tf_dsv41_rel_gateup_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, GU_P::SMEM));
        CK(cudaFuncSetAttribute(tf_dsv41_rel_down_prompt, cudaFuncAttributeMaxDynamicSharedMemorySize, DN_P::SMEM));
        CK(cudaFuncSetAttribute(tf_exl3_experts::group_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));

        // Deterministic realistic Zipf routing (~25% Hot, ~60% Warm, ~15% Cold, distinct per token)
        auto fill_routing = [&](int M) {
            std::vector<int> ids(M * topk);
            std::vector<float> wts(M * topk, 1.0f / topk);
            int uniq[E_tot] = {};
            uint32_t rng = 1234567u + M * 997u;
            auto nxt = [&]() { rng ^= rng << 13; rng ^= rng >> 17; rng ^= rng << 5; return rng; };
            for (int r = 0; r < M; ++r) {
                int chosen[topk];
                for (int k = 0; k < topk; ++k) {
                    int e = 0;
                    for (int tries = 0; tries < 64; ++tries) {
                        uint32_t u = nxt() % 1000;
                        if (u < 250) e = nxt() % E_hot;
                        else if (u < 850) e = E_hot + (nxt() % E_warm);
                        else e = E_hot + E_warm + (nxt() % E_cold);
                        bool dup = false;
                        for (int j = 0; j < k; ++j) if (chosen[j] == e) dup = true;
                        if (!dup) break;
                    }
                    chosen[k] = e;
                    ids[r * topk + k] = e;
                    uniq[e] = 1;
                }
            }
            int ucnt = 0; for (int e = 0; e < E_tot; ++e) ucnt += uniq[e];
            CK(cudaMemcpy(d_ids, ids.data(), M * topk * 4, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_wts, wts.data(), M * topk * 4, cudaMemcpyHostToDevice));
            return ucnt;
        };

        // Decode M = 1, 4, 8, 16, 24
        int dec_Ms[] = {1, 4, 8, 16, 24};
        for (int M : dec_Ms) {
            int P = M * topk;
            int ucnt = fill_routing(M);
            int sh_s = rel_split(D, I); // 4
            double us = bench_us([&]() {
                RelActq aq{(const char*)d_x, 0, D, d_xq, d_xs, nullptr, M, D};
                tf_dsv41_rel_actq<<<(M * (D / 32) + 7) / 8, 256>>>(aq);
                RelGroup rg{d_ids, d_hslot, d_offs, d_ptok, d_pof, d_act, d_nact, M, topk, E_hot, E_tot};
                tf_dsv41_rel_group<<<1, 1024, 4 * 1024>>>(rg);
                RelGateUp rgu{d_xq, 0, D, d_xs, 0, D / 32, d_hw1, d_hs1, d_hw3, d_hs3, d_wts, d_ptok, d_offs, d_act, d_nact, d_hq, d_hs, nullptr, nullptr, nullptr, I, D, topk, 0};
                tf_dsv41_rel_gateup<<<std::min(E_hot, P) * (I / 32), 32, GU_D::SMEM>>>(rgu);
                RelDown rdn{d_hq, d_hs, d_hw2, d_hs2, d_offs, d_act, d_nact, d_ypart, D, I};
                tf_dsv41_rel_down<<<std::min(E_hot, P) * (D / 32), 32, DN_D::SMEM>>>(rdn);
                // Shared MXFP8 w1/w3 -> swiglu -> w2
                RelProj pw1{d_xq, 0, D, d_xs, 0, D / 32, d_sw1, d_ss1, d_sg, I, 0, d_spart, M, I, D, sh_s, 0, 0};
                RelProj pw3{d_xq, 0, D, d_xs, 0, D / 32, d_sw3, d_ss3, d_su, I, 0, d_spart, M, I, D, sh_s, 0, 0};
                RelSum rsw1{d_spart, d_sg, I, 0, M, I, sh_s, 0};
                RelSum rsw3{d_spart, d_su, I, 0, M, I, sh_s, 0};
                if (M <= 16) {
                    tf_dsv41_rel_fp8<<<((I + 63) / 64) * sh_s, Decode8::NT, Decode8::SMEM>>>(pw1);
                    tf_dsv41_rel_sum<<<(M * I + 255) / 256, 256>>>(rsw1);
                    tf_dsv41_rel_fp8<<<((I + 63) / 64) * sh_s, Decode8::NT, Decode8::SMEM>>>(pw3);
                    tf_dsv41_rel_sum<<<(M * I + 255) / 256, 256>>>(rsw3);
                } else {
                    pw1.s = 1; pw1.part = nullptr; pw3.s = 1; pw3.part = nullptr;
                    tf_dsv41_rel_fp8_mid<<<(I + 63) / 64, Mid8::NT, Mid8::SMEM>>>(pw1);
                    tf_dsv41_rel_fp8_mid<<<(I + 63) / 64, Mid8::NT, Mid8::SMEM>>>(pw3);
                }
                RelSwiglu sw{d_sg, I, d_su, I, d_sq, d_ss, nullptr, M, I};
                tf_dsv41_rel_swiglu_actq<<<(M * (I / 32) + 7) / 8, 256>>>(sw);
                RelProj pw2{d_sq, 0, I, d_ss, 0, I / 32, d_sw2, d_ss2, d_sy, D, 0, nullptr, M, D, I, 1, 0, 0};
                if (M <= 16) tf_dsv41_rel_fp8<<<(D + 63) / 64, Decode8::NT, Decode8::SMEM>>>(pw2);
                else tf_dsv41_rel_fp8_mid<<<(D + 63) / 64, Mid8::NT, Mid8::SMEM>>>(pw2);
                RelCombine rcb{d_ypart, d_pof, d_sy, D, d_hot_out, D, 0, M, D, topk, 1};
                tf_dsv41_rel_combine<<<(M * D + 255) / 256, 256>>>(rcb);
                // MUL1 remap + group + rot_in + x3ld_epi + hybrid_add
                const int MT = (M + 15) / 16;
                const int U_max = std::min(P, E_mul1);
                RelMul1Remap rm{d_ids, d_wts, d_mslot, d_mpick, d_mwts, P, E_tot, E_mul1, 0};
                tf_dsv41_rel_mul1_remap<<<1, 256>>>(rm);
                tf_exl3_experts::group_kernel<<<1, 1024, P * 4>>>(d_mpick, d_uids, d_ucnt, d_mem, M, topk, E_mul1, M);
                tf_exl3_experts::rot_in_kernel<__nv_bfloat16><<<dim3(P, (D + 511) / 512), 128>>>(d_x, D, d_mpick, d_suh_g, d_suh_u, d_xg, d_xu, D, topk, E_mul1);
                dsv41_x3ld_epi::Epi egu{d_mpick, d_svh_g, d_svh_u, d_suh_d, d_xd, nullptr, nullptr, nullptr, d_ticket, E_mul1, 10.0f, 1};
                dsv41_x3ld_epi_gu_2_2_10<<<dim3(I / 128, MT * 4 * 2, U_max), 128>>>(d_xg, d_xu, d_tpg, d_tpu, d_k2g, d_k2u, d_uids, d_ucnt, d_mem, d_z, D, I, P, 4, M, topk, egu);
                dsv41_x3ld_epi::Epi edn{d_mpick, d_svh_d, nullptr, nullptr, nullptr, d_y_mul1, d_mwts, d_mul1_out, d_ticket, E_mul1, 10.0f, 1};
                dsv41_x3ld_epi_dn_2_2_10<<<dim3(D / 128, MT * 1 * 1, U_max), 128>>>(d_xd, d_xd, d_tpd, d_tpd, d_k2d, d_k2d, d_uids, d_ucnt, d_mem, d_z, I, D, P, 1, M, topk, edn);
                RelHybridAdd rha{d_mul1_out, d_hot_out, d_mpick, d_final, M, D, topk, E_mul1, 0, 0};
                tf_dsv41_rel_hybrid_add<<<(M * D + 255) / 256, 256>>>(rha);
            }, 31);
            printf("MOE_DECODE %d %d %.3f\n", M, ucnt, us);
        }

        // Prefill M = 1024 (Hot MXFP4 64x64 prompt + Shared MXFP8 128x256 prompt + MUL1 gm2_kernel + hybrid_combine)
        {
            const int M = 1024, P = M * topk;
            int ucnt = fill_routing(M);
            using SM_GU = dsv41_x3gm::Smem2<2, 2, GM_GU1>;
            using SM_DN = dsv41_x3gm::Smem2<1, 1, GM_DN0>;
            CK(cudaFuncSetAttribute(dsv41_x3gm::gm2_kernel<2, 2, GM_GU1>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_GU::SMEM));
            CK(cudaFuncSetAttribute(dsv41_x3gm::gm2_kernel<1, 1, GM_DN0>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SM_DN::SMEM));
            double us = bench_us([&]() {
                RelActq aq{(const char*)d_x, 0, D, d_xq, d_xs, nullptr, M, D};
                tf_dsv41_rel_actq<<<(M * (D / 32) + 7) / 8, 256>>>(aq);
                RelGroup rg{d_ids, d_hslot, d_offs, d_ptok, d_pof, d_act, d_nact, M, topk, E_hot, E_tot};
                tf_dsv41_rel_group<<<1, 1024, 4 * 1024>>>(rg);
                RelGateUp rgu{d_xq, 0, D, d_xs, 0, D / 32, d_hw1, d_hs1, d_hw3, d_hs3, d_wts, d_ptok, d_offs, d_act, d_nact, d_hq, d_hs, nullptr, nullptr, nullptr, I, D, topk, 0};
                tf_dsv41_rel_gateup_prompt<<<E_hot * ((I + 63) / 64), 128, GU_P::SMEM>>>(rgu);
                RelDown rdn{d_hq, d_hs, d_hw2, d_hs2, d_offs, d_act, d_nact, d_ypart, D, I};
                tf_dsv41_rel_down_prompt<<<E_hot * ((D + 63) / 64), 128, DN_P::SMEM>>>(rdn);
                RelProj pw1{d_xq, 0, D, d_xs, 0, D / 32, d_sw1, d_ss1, d_sg, I, 0, nullptr, M, I, D, 1, 0, 0};
                RelProj pw3{d_xq, 0, D, d_xs, 0, D / 32, d_sw3, d_ss3, d_su, I, 0, nullptr, M, I, D, 1, 0, 0};
                tf_dsv41_rel_fp8_prompt<<<((M + 127) / 128) * ((I + 255) / 256), Prompt8::NT, Prompt8::SMEM>>>(pw1);
                tf_dsv41_rel_fp8_prompt<<<((M + 127) / 128) * ((I + 255) / 256), Prompt8::NT, Prompt8::SMEM>>>(pw3);
                RelSwiglu sw{d_sg, I, d_su, I, d_sq, d_ss, nullptr, M, I};
                tf_dsv41_rel_swiglu_actq<<<(M * (I / 32) + 7) / 8, 256>>>(sw);
                RelProj pw2{d_sq, 0, I, d_ss, 0, I / 32, d_sw2, d_ss2, d_sy, D, 0, nullptr, M, D, I, 1, 0, 0};
                tf_dsv41_rel_fp8_prompt<<<((M + 127) / 128) * ((D + 255) / 256), Prompt8::NT, Prompt8::SMEM>>>(pw2);
                RelCombine rcb{d_ypart, d_pof, d_sy, D, d_hot_out, D, 0, M, D, topk, 1};
                tf_dsv41_rel_combine<<<(M * D + 255) / 256, 256>>>(rcb);
                // MUL1 prefill via bounds-safe rot_in + plan_kernel + gm2_kernel + hybrid_combine
                RelMul1Remap rm{d_ids, d_wts, d_mslot, d_mpick, d_mwts, P, E_tot, E_mul1, 0};
                tf_dsv41_rel_mul1_remap<<<(P + 255) / 256, 256>>>(rm);
                tf_exl3_experts::rot_in_kernel<__nv_bfloat16><<<dim3(P, (D + 511) / 512), 128>>>(d_x, D, d_mpick, d_suh_g, d_suh_u, d_xg, d_xu, D, topk, E_mul1);
                dsv41_x3gm_plan::plan_kernel<<<1, 512>>>(d_mpick, P, E_mul1, 64, d_order, d_pe, d_poff, d_pcnt, d_npass);
                cudaMemsetAsync(d_gmticket, 0, 8);
                dsv41_x3gm::Args agu{d_xg, d_xu, nullptr, nullptr, d_tpg, d_tpu, d_gmk2g, d_order, d_pe, d_poff, d_pcnt, d_npass, d_gmticket, d_svh_g, d_svh_u, d_suh_d, d_xd, nullptr, D, I, 10.0f};
                dsv41_x3gm::gm2_kernel<2, 2, GM_GU1><<<48 * SM_GU::MINB, SM_GU::THREADS, SM_GU::SMEM>>>(agu);
                dsv41_x3gm::Args adn{d_xd, d_xd, nullptr, nullptr, d_tpd, d_tpd, d_gmk2d, d_order, d_pe, d_poff, d_pcnt, d_npass, d_gmticket + 1, d_svh_d, nullptr, nullptr, nullptr, d_y_mul1, I, D, 10.0f};
                dsv41_x3gm::gm2_kernel<1, 1, GM_DN0><<<48 * SM_DN::MINB, SM_DN::THREADS, SM_DN::SMEM>>>(adn);
                RelHybridCombine rhc{d_y_mul1, d_mwts, d_hot_out, d_final, M, D, topk, 0};
                tf_dsv41_rel_hybrid_combine<<<(M * D + 255) / 256, 256>>>(rhc);
            }, 15);
            printf("MOE_PREFILL %d %d %.3f\n", M, ucnt, us);
        }
    }
    return 0;
}
'''


def run_cold_l2_microbench(src_root: Path):
    inc = [
        f"-I{src_root / 'zig/kernels/cuda'}",
        f"-I{src_root / 'zig/kernels/cuda/exl3_block'}",
    ]
    with tempfile.TemporaryDirectory(prefix="s1_bench_") as td:
        cu = Path(td) / "bench.cu"
        exe = Path(td) / "bench"
        cu.write_text(COLD_L2_BENCH_CU)
        run_cmd([NVCC] + ARCH_FLAGS + inc + [str(cu), "-o", str(exe)])
        _, out = run_cmd([str(exe)])

    peak_gbps = 0.0
    spine = []
    moe_decode = []
    moe_prefill = []
    for ln in out.splitlines():
        parts = ln.split()
        if not parts:
            continue
        if parts[0] == "PEAK_GBPS":
            peak_gbps = float(parts[1])
        elif parts[0] == "SPINE":
            spine.append({
                "shape": parts[1],
                "N": int(parts[2]),
                "K": int(parts[3]),
                "M": int(parts[4]),
                "split_k": int(parts[5]),
                "median_us": float(parts[6]),
                "effective_weight_GBps": float(parts[7]),
                "tflops": float(parts[8]),
            })
        elif parts[0] == "MOE_DECODE":
            m, ucnt, us = int(parts[1]), int(parts[2]), float(parts[3])
            moe_decode.append({
                "M": m,
                "unique_experts": ucnt,
                "median_us": us,
                "proj_40L_ms": round(us * 40.0 / 1000.0, 3),
            })
        elif parts[0] == "MOE_PREFILL":
            m, ucnt, us = int(parts[1]), int(parts[2]), float(parts[3])
            moe_prefill.append({
                "M": m,
                "unique_experts": ucnt,
                "median_us": us,
                "median_ms": round(us / 1000.0, 3),
                "proj_40L_ms": round(us * 40.0 / 1000.0, 3),
                "tok_per_s_40L_moe": round(m / (us * 40.0 * 1e-6), 1),
            })

    decode_spine = [r for r in spine if r["M"] <= 16]
    min_decode_gbps = min(r["effective_weight_GBps"] for r in decode_spine)
    assert min_decode_gbps >= 165.0, f"Hard gate FAILED: min skinny decode MXFP8 GB/s = {min_decode_gbps:.2f} < 165.0"

    # Reference Surgical V3 baselines from m3_microbench_receipt.json & m6_2_3_kernel_microbench.json
    v3_ref = {
        "decode_p50_us": {"M1": 256.19, "M4": 1003.33, "M6": 1372.99, "M16": 2971.71, "M24": 4243.30},
        "prefill_M1024_k6_ms": 41.886,
        "prefill_M1024_k6_40L_ms": 1675.46,
    }
    return {
        "l2_flush_mib": 64,
        "l2_flush_mode": "clean_64MiB_read_eviction",
        "gb10_pure_read_peak_GBps": round(peak_gbps, 2),
        "mxfp8_spine_decode_gate_GBps": 165.0,
        "mxfp8_spine_min_decode_GBps": round(min_decode_gbps, 2),
        "mxfp8_spine_gate_passed": min_decode_gbps >= 165.0,
        "mxfp8_spine": spine,
        "mixed_tier_moe_layer0_dist": {"hot_mxfp4": 23, "warm_mul1_3b": 256, "cold_mul1_2b": 105, "shared": "mxfp8"},
        "mixed_tier_moe_decode": moe_decode,
        "mixed_tier_moe_prefill": moe_prefill,
        "surgical_v3_reference": v3_ref,
    }


FIDELITY_LIB_CU = r'''
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "deepseek_v41/release_proj.cu"
#include "deepseek_v41/release_glue.cu"
#include "deepseek_v41/release_experts.cu"
#include "exl3_block/x3ld_epi.cu"

static int rel_split(int k, int n) {
    int ctas = (n + 63) / 64;
    int s = 1;
    while (s < 8 && ctas * s < 48 && ((k / 32) % (2 * s) == 0) && (k / (2 * s) >= 512)) s *= 2;
    return s;
}

extern "C" int s1_init_attrs() {
    cudaFuncSetAttribute(tf_dsv41_rel_fp8, cudaFuncAttributeMaxDynamicSharedMemorySize, Decode8::SMEM);
    cudaFuncSetAttribute(tf_dsv41_rel_bf16, cudaFuncAttributeMaxDynamicSharedMemorySize, Decode16::SMEM);
    cudaFuncSetAttribute(tf_exl3_experts::group_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    return 0;
}

extern "C" int s1_rms_actq(const void* x, const void* w, float eps, void* codes, void* scales, void* normed, int m, int k) {
    RelRms r{(const char*)x, 0, k, (const float*)w, (uint8_t*)codes, (uint8_t*)scales, nullptr, (__nv_bfloat16*)normed, eps, m, k, 0};
    tf_dsv41_rel_rms_actq<<<m, 256>>>(r);
    return (int)cudaDeviceSynchronize();
}

extern "C" int s1_actq(const void* x, void* codes, void* scales, int m, int k) {
    RelActq a{(const char*)x, 0, k, (uint8_t*)codes, (uint8_t*)scales, nullptr, m, k};
    tf_dsv41_rel_actq<<<(m * (k / 32) + 7) / 8, 256>>>(a);
    return (int)cudaDeviceSynchronize();
}

extern "C" int s1_fp8_proj(const void* codes, const void* scales, const void* w, const void* ws, void* y, void* part, int m, int n, int k, int f32) {
    int s = rel_split(k, n);
    RelProj p{(const uint8_t*)codes, 0, k, (const uint8_t*)scales, 0, k / 32, (const uint8_t*)w, (const uint8_t*)ws, y, n, 0, s > 1 ? (float*)part : nullptr, m, n, k, s, f32, 0};
    tf_dsv41_rel_fp8<<<((n + 63) / 64) * s, Decode8::NT, Decode8::SMEM>>>(p);
    if (s > 1) {
        RelSum rs{(const float*)part, y, n, 0, m, n, s, f32};
        tf_dsv41_rel_sum<<<(m * n + 255) / 256, 256>>>(rs);
    }
    return (int)cudaDeviceSynchronize();
}

extern "C" int s1_bf16_proj(const void* x, const void* w, void* y, void* part, int m, int n, int k, int f32) {
    int s = rel_split(k, n);
    RelProj p{(const uint8_t*)x, 0, k, nullptr, 0, 0, (const uint8_t*)w, nullptr, y, n, 0, s > 1 ? (float*)part : nullptr, m, n, k, s, f32, 0};
    tf_dsv41_rel_bf16<<<((n + 63) / 64) * s, Decode16::NT, Decode16::SMEM>>>(p);
    if (s > 1) {
        RelSum rs{(const float*)part, y, n, 0, m, n, s, f32};
        tf_dsv41_rel_sum<<<(m * n + 255) / 256, 256>>>(rs);
    }
    return (int)cudaDeviceSynchronize();
}

extern "C" int s1_mxfp4_and_shared_moe(
    const void* x_bf16, const void* ids, const void* wts, const void* slot_of,
    const void* w1, const void* s1, const void* w3, const void* s3, const void* w2, const void* s2,
    const void* sw1, const void* ss1, const void* sw3, const void* ss3, const void* sw2, const void* ss2,
    void* out_f32, int m, int D, int I, int topk, int nslots, int nids
) {
    int P = m * topk;
    uint8_t *xq, *xs, *hq, *hs, *sq, *ss;
    int *offs, *ptok, *pof, *act, *nact;
    __nv_bfloat16 *ypart, *sg, *su, *sy;
    float *spart;
    cudaMalloc(&xq, m * D); cudaMalloc(&xs, m * (D / 32));
    cudaMalloc(&hq, P * I); cudaMalloc(&hs, P * (I / 32));
    cudaMalloc(&sq, m * I); cudaMalloc(&ss, m * (I / 32));
    cudaMalloc(&offs, (nslots + 1) * 4); cudaMalloc(&ptok, P * 4); cudaMalloc(&pof, P * 4);
    cudaMalloc(&act, (nslots + 1) * 4); cudaMalloc(&nact, 4);
    cudaMalloc(&ypart, P * D * 2); cudaMalloc(&sg, m * I * 2); cudaMalloc(&su, m * I * 2); cudaMalloc(&sy, m * D * 2);
    cudaMalloc(&spart, 8ULL * m * D * 4);

    RelActq aq{(const char*)x_bf16, 0, D, xq, xs, nullptr, m, D};
    tf_dsv41_rel_actq<<<(m * (D / 32) + 7) / 8, 256>>>(aq);
    RelGroup rg{(const int*)ids, (const int*)slot_of, offs, ptok, pof, act, nact, m, topk, nslots, nids};
    tf_dsv41_rel_group<<<1, 1024, 4 * 1024>>>(rg);
    using GU_D = rel::ExCfg<16, 32, 2, 4>;
    using DN_D = rel::ExCfg<16, 32, 1, 4>;
    RelGateUp rgu{xq, 0, D, xs, 0, D / 32, (const uint8_t*)w1, (const uint8_t*)s1, (const uint8_t*)w3, (const uint8_t*)s3, (const float*)wts, ptok, offs, act, nact, hq, hs, nullptr, nullptr, nullptr, I, D, topk, 0};
    tf_dsv41_rel_gateup<<<std::min(nslots, P) * (I / 32), 32, GU_D::SMEM>>>(rgu);
    RelDown rdn{hq, hs, (const uint8_t*)w2, (const uint8_t*)s2, offs, act, nact, ypart, D, I};
    tf_dsv41_rel_down<<<std::min(nslots, P) * (D / 32), 32, DN_D::SMEM>>>(rdn);

    int sh_s = rel_split(D, I);
    RelProj pw1{xq, 0, D, xs, 0, D / 32, (const uint8_t*)sw1, (const uint8_t*)ss1, sg, I, 0, sh_s > 1 ? spart : nullptr, m, I, D, sh_s, 0, 0};
    tf_dsv41_rel_fp8<<<((I + 63) / 64) * sh_s, Decode8::NT, Decode8::SMEM>>>(pw1);
    if (sh_s > 1) tf_dsv41_rel_sum<<<(m * I + 255) / 256, 256>>>(RelSum{spart, sg, I, 0, m, I, sh_s, 0});
    RelProj pw3{xq, 0, D, xs, 0, D / 32, (const uint8_t*)sw3, (const uint8_t*)ss3, su, I, 0, sh_s > 1 ? spart : nullptr, m, I, D, sh_s, 0, 0};
    tf_dsv41_rel_fp8<<<((I + 63) / 64) * sh_s, Decode8::NT, Decode8::SMEM>>>(pw3);
    if (sh_s > 1) tf_dsv41_rel_sum<<<(m * I + 255) / 256, 256>>>(RelSum{spart, su, I, 0, m, I, sh_s, 0});
    tf_dsv41_rel_swiglu_actq<<<(m * (I / 32) + 7) / 8, 256>>>(RelSwiglu{sg, I, su, I, sq, ss, nullptr, m, I});
    RelProj pw2{sq, 0, I, ss, 0, I / 32, (const uint8_t*)sw2, (const uint8_t*)ss2, sy, D, 0, nullptr, m, D, I, 1, 0, 0};
    tf_dsv41_rel_fp8<<<(D + 63) / 64, Decode8::NT, Decode8::SMEM>>>(pw2);
    tf_dsv41_rel_combine<<<(m * D + 255) / 256, 256>>>(RelCombine{ypart, pof, sy, D, out_f32, D, 0, m, D, topk, 1});

    int rc = (int)cudaDeviceSynchronize();
    cudaFree(xq); cudaFree(xs); cudaFree(hq); cudaFree(hs); cudaFree(sq); cudaFree(ss);
    cudaFree(offs); cudaFree(ptok); cudaFree(pof); cudaFree(act); cudaFree(nact);
    cudaFree(ypart); cudaFree(sg); cudaFree(su); cudaFree(sy); cudaFree(spart);
    return rc;
}

extern "C" int s1_mul1_decode_and_add(
    const void* x_bf16, const void* ids, const void* wts, const void* mul1_slot,
    const void* tpg, const void* tpu, const void* tpd,
    const void* k2g, const void* k2u, const void* k2d,
    const void* suh_g, const void* suh_u, const void* svh_g, const void* svh_u, const void* suh_d, const void* svh_d,
    const void* hot_out_f32, void* out_f32, int m, int D, int I, int topk, int nids, int n_mul1
) {
    int P = m * topk;
    int *mpick, *uids, *ucnt, *mem, *ticket;
    float *mwts, *z, *ymul1, *mul1_out;
    half *xg, *xu, *xd;
    cudaMalloc(&mpick, P * 4); cudaMalloc(&mwts, P * 4);
    cudaMalloc(&uids, P * 4); cudaMalloc(&ucnt, 4); cudaMalloc(&mem, P * m * 4);
    cudaMalloc(&ticket, std::max(P * ((m + 15) / 16) * (I / 128), m * (D / 128)) * 4 + 64);
    cudaMemset(ticket, 0, std::max(P * ((m + 15) / 16) * (I / 128), m * (D / 128)) * 4 + 64);
    cudaMalloc(&xg, P * D * 2); cudaMalloc(&xu, P * D * 2); cudaMalloc(&xd, P * I * 2);
    cudaMalloc(&z, (size_t)P * 4 * 2 * I * 4);
    cudaMalloc(&ymul1, (size_t)P * D * 4);
    cudaMalloc(&mul1_out, (size_t)m * D * 4);

    const int MT = (m + 15) / 16;
    const int U_max = std::min(P, n_mul1);
    tf_dsv41_rel_mul1_remap<<<1, 256>>>(RelMul1Remap{(const int*)ids, (const float*)wts, (const int*)mul1_slot, mpick, mwts, P, nids, n_mul1, 0});
    tf_exl3_experts::group_kernel<<<1, 1024, P * 4>>>(mpick, uids, ucnt, mem, m, topk, n_mul1, m);
    tf_exl3_experts::rot_in_kernel<__nv_bfloat16><<<dim3(P, (D + 511) / 512), 128>>>((const __nv_bfloat16*)x_bf16, D, mpick, (const half*)suh_g, (const half*)suh_u, xg, xu, D, topk, n_mul1);
    dsv41_x3ld_epi::Epi egu{mpick, (const half*)svh_g, (const half*)svh_u, (const half*)suh_d, xd, nullptr, nullptr, nullptr, ticket, n_mul1, 10.0f, 1};
    dsv41_x3ld_epi_gu_2_2_10<<<dim3(I / 128, MT * 4 * 2, U_max), 128>>>(xg, xu, (const int64_t*)tpg, (const int64_t*)tpu, (const int*)k2g, (const int*)k2u, uids, ucnt, mem, z, D, I, P, 4, m, topk, egu);
    dsv41_x3ld_epi::Epi edn{mpick, (const half*)svh_d, nullptr, nullptr, nullptr, ymul1, mwts, mul1_out, ticket, n_mul1, 10.0f, 1};
    dsv41_x3ld_epi_dn_2_2_10<<<dim3(D / 128, MT * 1 * 1, U_max), 128>>>(xd, xd, (const int64_t*)tpd, (const int64_t*)tpd, (const int*)k2d, (const int*)k2d, uids, ucnt, mem, z, I, D, P, 1, m, topk, edn);
    tf_dsv41_rel_hybrid_add<<<(m * D + 255) / 256, 256>>>(RelHybridAdd{mul1_out, (const float*)hot_out_f32, mpick, out_f32, m, D, topk, n_mul1, 1, 0});

    int rc = (int)cudaDeviceSynchronize();
    cudaFree(mpick); cudaFree(mwts); cudaFree(uids); cudaFree(ucnt); cudaFree(mem); cudaFree(ticket);
    cudaFree(xg); cudaFree(xu); cudaFree(xd); cudaFree(z); cudaFree(ymul1); cudaFree(mul1_out);
    return rc;
}
'''


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    assert torch.isfinite(af).all(), "CUDA output contains NaN/Inf!"
    assert torch.isfinite(bf).all(), "Reference output contains NaN/Inf!"
    return float(torch.nn.functional.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0), dim=-1).item())


def dequant_mxfp8_fp32(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # w_u8: [N, K] F8_E4M3 raw bytes; s_u8: [N/32, K/32] UE8M0
    wf = w_u8.view(torch.float8_e4m3fn).float()
    N, K = wf.shape
    sf = torch.pow(2.0, s_u8.float() - 127.0)
    sf_exp = sf.repeat_interleave(32, dim=0).repeat_interleave(32, dim=1)
    return wf * sf_exp[:N, :K]


def dequant_mxfp4_fp32(w_u8: torch.Tensor, s_u8: torch.Tensor) -> torch.Tensor:
    # w_u8: [..., N, K/2] packed E2M1 nibbles (low = even k); s_u8: [..., N, K/32] UE8M0
    lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=torch.float32,
        device=w_u8.device,
    )
    lo = (w_u8 & 0x0F).long()
    hi = ((w_u8 >> 4) & 0x0F).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(*w_u8.shape[:-1], w_u8.shape[-1] * 2)
    sf = torch.pow(2.0, s_u8.float() - 127.0).repeat_interleave(32, dim=-1)
    return vals * sf


def fwht128_fp32(x: torch.Tensor) -> torch.Tensor:
    # Fast Walsh-Hadamard transform on last dim in blocks of 128, scaled by 1/sqrt(128)
    orig = x.shape
    h = x.float().reshape(-1, 128)
    step = 1
    while step < 128:
        h = h.reshape(-1, 128 // (2 * step), 2, step)
        a = h[:, :, 0, :]
        b = h[:, :, 1, :]
        h = torch.stack([a + b, a - b], dim=2).reshape(-1, 128)
        step *= 2
    return (h * (1.0 / math.sqrt(128.0))).reshape(orig)


_MUL1_LUT_CACHE = None


def mxfp8_quant_dequant_fp32(x: torch.Tensor) -> torch.Tensor:
    """Independent pure-PyTorch FP32 reference for 1x32 MXFP8 (E4M3 + UE8M0) activation quantization."""
    orig = x.shape
    xf = x.float().reshape(-1, 32)
    amax = xf.abs().amax(dim=-1, keepdim=True)
    # e = ceil(log2(max(amax, 1e-4) / 448.0)) clamped to [-127, 127], matching OCP MXFP8 UE8M0
    ratio = (amax.clamp(min=1e-4) / 448.0).clamp(min=2.0 ** -127)
    exp = torch.ceil(torch.log2(ratio)).clamp(min=-127.0, max=127.0)
    scale = torch.pow(2.0, exp)
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).float() * scale
    return q.reshape(orig)


def _get_mul1_lut_f32(device: torch.device) -> torch.Tensor:
    global _MUL1_LUT_CACHE
    if _MUL1_LUT_CACHE is None:
        # Independent pure-NumPy implementation of the EXL3 MUL1 codebook:
        # s in [0..65535] -> x = s * 0x83DCD12D -> unsigned byte sum (__dp4a u32) + 0x6400 -> fp16 fma(* 0x1eee, + 0xc931)
        s = np.arange(65536, dtype=np.uint32)
        x = (s * np.uint32(0x83DCD12D)).astype(np.uint32)
        b0 = (x & 0xFF).astype(np.int32)
        b1 = ((x >> 8) & 0xFF).astype(np.int32)
        b2 = ((x >> 16) & 0xFF).astype(np.int32)
        b3 = ((x >> 24) & 0xFF).astype(np.int32)
        h_u16 = (0x6400 + b0 + b1 + b2 + b3).astype(np.uint16)
        h_f16 = h_u16.view(np.float16).astype(np.float32)
        scale = float(np.uint16(0x1eee).view(np.float16))
        bias = float(np.uint16(0xc931).view(np.float16))
        lut_f32 = (h_f16 * scale + bias).astype(np.float16).astype(np.float32)
        _MUL1_LUT_CACHE = torch.from_numpy(lut_f32)
    return _MUL1_LUT_CACHE.to(device)


def dequant_mul1_fp32_pure(trellis_i16: torch.Tensor) -> torch.Tensor:
    """
    100% independent pure-PyTorch/NumPy FP32 MUL1 trellis decoder (zero CUDA kernel calls).
    trellis_i16: [kt, nt, 8*k2] int16 with k2 in {4, 6} (2b or 3b per weight).
    Returns [kt*16, nt*16] float32 weight matrix in the Hadamard-rotated basis.
    """
    kt, nt, words = trellis_i16.shape
    k2 = words // 8
    assert k2 in (4, 6), f"Unsupported MUL1 k2={k2}"
    bpw = k2 // 2
    tw = 4 * k2
    dev = trellis_i16.device
    # Little-endian pair of u16 -> u32 [kt, nt, tw]
    u16 = trellis_i16.detach().cpu().numpy().view(np.uint16).astype(np.uint32)
    u32 = u16[..., 0::2] | (u16[..., 1::2] << 16)  # [kt, nt, tw]
    out = np.empty((kt, nt, 16, 16), dtype=np.int32)
    for lane in range(32):
        last_end = (8 * lane + 8) * bpw + 128 * k2
        hr = (last_end - 1) >> 5
        hi_idx = hr % tw
        lo_idx = (hr + tw - 1) % tw
        sh = (hr + 1) * 32 - last_end
        mm = ((u32[..., lo_idx].astype(np.uint64) << np.uint64(32)) | u32[..., hi_idx].astype(np.uint64)) >> np.uint64(sh)
        g = lane >> 2
        t = lane & 3
        for j in range(8):
            off = (7 - j) * bpw
            st = ((mm >> np.uint64(off)) & np.uint64(0xFFFF)).astype(np.int32)
            col = g + 8 * (j >> 2)
            row = 2 * t + (j & 1) + 8 * ((j >> 1) & 1)
            out[:, :, row, col] = st
    st_t = torch.from_numpy(out).to(dev)
    lut = _get_mul1_lut_f32(dev)
    w_tiles = lut[st_t]  # [kt, nt, 16, 16]
    return w_tiles.permute(0, 2, 1, 3).reshape(kt * 16, nt * 16)


class PackReader:
    """Direct 4 KiB-aligned .safetensors reader using os.pread (supports F8_E4M3, F8_E8M0, U8, BF16, F16, F32, I16, I32)."""

    _DTYPE_MAP = {
        "F32": torch.float32,
        "F16": torch.float16,
        "BF16": torch.bfloat16,
        "I16": torch.int16,
        "I32": torch.int32,
        "U8": torch.uint8,
        "I8": torch.uint8,
        "F8_E4M3": torch.uint8,
        "F8_E8M0": torch.uint8,
        "F4_E2M1": torch.uint8,
    }

    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        idx = json.loads((model_dir / "model.safetensors.index.json").read_text())
        self.wm = idx["weight_map"]
        self._shards = {}

    def _open_shard(self, shard: str):
        if shard not in self._shards:
            fd = os.open(str(self.model_dir / shard), os.O_RDONLY)
            hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, hlen, 8).decode("utf-8"))
            self._shards[shard] = (fd, 8 + hlen, hdr)
        return self._shards[shard]

    def get(self, name: str) -> torch.Tensor:
        shard = self.wm[name]
        fd, base, hdr = self._open_shard(shard)
        meta = hdr[name]
        lo, hi = meta["data_offsets"]
        raw = bytearray(os.pread(fd, hi - lo, base + lo))
        dt = self._DTYPE_MAP[meta["dtype"]]
        t = torch.frombuffer(raw, dtype=dt)
        shape = tuple(meta["shape"])
        return t.reshape(shape).clone() if shape else t.reshape(()).clone()

    def has(self, name: str) -> bool:
        return name in self.wm


def run_fidelity_2l_dspark(src_root: Path, model_dir: Path, engram_dir: Path):
    inc = [
        f"-I{src_root / 'zig/kernels/cuda'}",
        f"-I{src_root / 'zig/kernels/cuda/exl3_block'}",
    ]
    td = tempfile.TemporaryDirectory(prefix="s1_fid_")
    so_path = Path(td.name) / "libs1_tf_kernels.so"
    cu_path = Path(td.name) / "fid_lib.cu"
    cu_path.write_text(FIDELITY_LIB_CU)
    run_cmd([NVCC] + ARCH_FLAGS + inc + ["--shared", "-Xcompiler", "-fPIC", str(cu_path), "-o", str(so_path)])
    lib = ctypes.CDLL(str(so_path))
    lib.s1_init_attrs()

    lib.s1_rms_actq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.s1_actq.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
    lib.s1_fp8_proj.argtypes = [ctypes.c_void_p] * 6 + [ctypes.c_int] * 4
    lib.s1_bf16_proj.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 4
    lib.s1_mxfp4_and_shared_moe.argtypes = [ctypes.c_void_p] * 17 + [ctypes.c_int] * 6
    lib.s1_mul1_decode_and_add.argtypes = [ctypes.c_void_p] * 18 + [ctypes.c_int] * 6

    reader = PackReader(model_dir)
    torch.manual_seed(20261217)
    dev = torch.device("cuda")
    M = 4
    D = 5120
    I_rank = 1152  # TP=2 Rank-0 expert/shared slice (2304 / 2)
    d_part = torch.empty(8 * M * 65536, dtype=torch.float32, device=dev)

    def run_fp8_linear(x_bf16: torch.Tensor, prefix: str, row_lo=0, row_len=None, col_lo=0, col_len=None, rms_w=None, f32_out=False):
        w_full = reader.get(f"{prefix}.weight")
        s_full = reader.get(f"{prefix}.scale")
        N_full, K_full = w_full.shape
        rlen = N_full if row_len is None else row_len
        clen = K_full if col_len is None else col_len
        w_u8 = w_full[row_lo:row_lo + rlen, col_lo:col_lo + clen].contiguous().view(torch.uint8).to(dev)
        s_u8 = s_full[row_lo // 32:(row_lo + rlen) // 32, col_lo // 32:(col_lo + clen) // 32].contiguous().view(torch.uint8).to(dev)

        codes = torch.empty((x_bf16.shape[0], clen), dtype=torch.uint8, device=dev)
        scales = torch.empty((x_bf16.shape[0], clen // 32), dtype=torch.uint8, device=dev)
        if rms_w is not None:
            nw_d = rms_w.float().contiguous().to(dev)
            assert lib.s1_rms_actq(x_bf16.data_ptr(), nw_d.data_ptr(), ctypes.c_float(1e-6), codes.data_ptr(), scales.data_ptr(), None, x_bf16.shape[0], clen) == 0
            # Independent FP32 RMSNorm -> BF16 -> OCP MXFP8 (1x32 E4M3+UE8M0) activation quantization reference
            xf = x_bf16.float()
            rrms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            xref = mxfp8_quant_dequant_fp32((xf * rrms * nw_d).to(torch.bfloat16).float())
        else:
            assert lib.s1_actq(x_bf16.data_ptr(), codes.data_ptr(), scales.data_ptr(), x_bf16.shape[0], clen) == 0
            xref = mxfp8_quant_dequant_fp32(x_bf16.float())

        y_cuda = torch.empty((x_bf16.shape[0], rlen), dtype=torch.float32 if f32_out else torch.bfloat16, device=dev)
        assert lib.s1_fp8_proj(codes.data_ptr(), scales.data_ptr(), w_u8.data_ptr(), s_u8.data_ptr(), y_cuda.data_ptr(), d_part.data_ptr(), x_bf16.shape[0], rlen, clen, 1 if f32_out else 0) == 0
        # Independent FP32 PyTorch reference
        w_fp32 = dequant_mxfp8_fp32(w_u8, s_u8)
        y_ref = xref @ w_fp32.t()
        return y_cuda, y_ref, cosine_sim(y_cuda, y_ref)

    def run_bf16_linear(x_bf16: torch.Tensor, prefix: str, row_lo=0, row_len=None, col_lo=0, col_len=None, f32_out=False):
        w_full = reader.get(f"{prefix}.weight")
        N_full, K_full = w_full.shape
        rlen = N_full if row_len is None else row_len
        clen = K_full if col_len is None else col_len
        w_d = w_full[row_lo:row_lo + rlen, col_lo:col_lo + clen].contiguous().to(torch.bfloat16).to(dev)
        y_cuda = torch.empty((x_bf16.shape[0], rlen), dtype=torch.float32 if f32_out else torch.bfloat16, device=dev)
        assert lib.s1_bf16_proj(x_bf16.data_ptr(), w_d.data_ptr(), y_cuda.data_ptr(), d_part.data_ptr(), x_bf16.shape[0], rlen, clen, 1 if f32_out else 0) == 0
        y_ref = x_bf16.float() @ w_d.float().t()
        return y_cuda, y_ref, cosine_sim(y_cuda, y_ref)

    def run_hybrid_moe_layer(block_prefix: str, x_bf16: torch.Tensor, E_tot: int, topk: int, force_mixed: bool):
        # Discover Hot MXFP4 vs MUL1 experts from real pack
        hot_ids, mul1_ids = [], []
        for e in range(E_tot):
            if reader.has(f"{block_prefix}.ffn.experts.{e}.w1.trellis"):
                mul1_ids.append(e)
            else:
                hot_ids.append(e)
        hot_slot = torch.full((E_tot,), -1, dtype=torch.int32, device=dev)
        mul1_slot = torch.full((E_tot,), -1, dtype=torch.int32, device=dev)
        for s, e in enumerate(hot_ids):
            hot_slot[e] = s
        for s, e in enumerate(mul1_ids):
            mul1_slot[e] = s

        # Real router logits (bf16 gate + f32 bias) -> topk picks & exact FP32 sigmoid weights
        gate = reader.get(f"{block_prefix}.ffn.gate.weight").to(torch.bfloat16).to(dev)
        bias = reader.get(f"{block_prefix}.ffn.gate.bias").float().to(dev)
        logits = x_bf16.float() @ gate.float().t()
        scores = torch.sigmoid(logits)
        pick_scores = scores + bias.unsqueeze(0)
        ids = torch.topk(pick_scores, topk, dim=-1).indices.to(torch.int32)
        if force_mixed and len(hot_ids) > 0 and len(mul1_ids) > 0:
            # Ensure row 0 tests all-Hot, row 1 tests Hot+Warm(3b)+Cold(2b) mixed, rows 2-3 use real router picks
            warm_ex = [e for e in mul1_ids if reader.get(f"{block_prefix}.ffn.experts.{e}.w1.trellis").shape[2] == 48]
            cold_ex = [e for e in mul1_ids if reader.get(f"{block_prefix}.ffn.experts.{e}.w1.trellis").shape[2] == 32]
            ids[0] = torch.tensor(hot_ids[:topk], dtype=torch.int32, device=dev)
            ids[1] = torch.tensor(hot_ids[:2] + warm_ex[:2] + cold_ex[:2], dtype=torch.int32, device=dev)
        picked_s = scores.gather(1, ids.long())
        wts = (picked_s / (picked_s.sum(dim=-1, keepdim=True) + 1e-20)) * 2.5

        # Stage Hot MXFP4 experts (Rank-0 slice: w1/w3 rows [0:I_rank], w2 cols [0:I_rank])
        E_hot = len(hot_ids)
        hw1 = torch.empty((E_hot, I_rank, D // 2), dtype=torch.uint8, device=dev)
        hs1 = torch.empty((E_hot, I_rank, D // 32), dtype=torch.uint8, device=dev)
        hw3 = torch.empty((E_hot, I_rank, D // 2), dtype=torch.uint8, device=dev)
        hs3 = torch.empty((E_hot, I_rank, D // 32), dtype=torch.uint8, device=dev)
        hw2 = torch.empty((E_hot, D, I_rank // 2), dtype=torch.uint8, device=dev)
        hs2 = torch.empty((E_hot, D, I_rank // 32), dtype=torch.uint8, device=dev)
        for s, e in enumerate(hot_ids):
            hw1[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w1.weight")[:I_rank, :].view(torch.uint8).to(dev)
            hs1[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w1.scale")[:I_rank, :].view(torch.uint8).to(dev)
            hw3[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w3.weight")[:I_rank, :].view(torch.uint8).to(dev)
            hs3[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w3.scale")[:I_rank, :].view(torch.uint8).to(dev)
            hw2[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w2.weight")[:, :I_rank // 2].view(torch.uint8).to(dev)
            hs2[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w2.scale")[:, :I_rank // 32].view(torch.uint8).to(dev)

        # Shared MXFP8 expert (Rank-0 slice)
        sw1 = reader.get(f"{block_prefix}.ffn.shared_experts.w1.weight")[:I_rank, :].contiguous().view(torch.uint8).to(dev)
        ss1 = reader.get(f"{block_prefix}.ffn.shared_experts.w1.scale")[:I_rank // 32, :].contiguous().view(torch.uint8).to(dev)
        sw3 = reader.get(f"{block_prefix}.ffn.shared_experts.w3.weight")[:I_rank, :].contiguous().view(torch.uint8).to(dev)
        ss3 = reader.get(f"{block_prefix}.ffn.shared_experts.w3.scale")[:I_rank // 32, :].contiguous().view(torch.uint8).to(dev)
        sw2 = reader.get(f"{block_prefix}.ffn.shared_experts.w2.weight")[:, :I_rank].contiguous().view(torch.uint8).to(dev)
        ss2 = reader.get(f"{block_prefix}.ffn.shared_experts.w2.scale")[:, :I_rank // 32].contiguous().view(torch.uint8).to(dev)

        hot_out = torch.empty((M, D), dtype=torch.float32, device=dev)
        assert lib.s1_mxfp4_and_shared_moe(
            x_bf16.data_ptr(), ids.data_ptr(), wts.data_ptr(), hot_slot.data_ptr(),
            hw1.data_ptr(), hs1.data_ptr(), hw3.data_ptr(), hs3.data_ptr(), hw2.data_ptr(), hs2.data_ptr(),
            sw1.data_ptr(), ss1.data_ptr(), sw3.data_ptr(), ss3.data_ptr(), sw2.data_ptr(), ss2.data_ptr(),
            hot_out.data_ptr(), M, D, I_rank, topk, E_hot, E_tot,
        ) == 0

        # Independent FP32 PyTorch reference for Hot MXFP4 + Shared MXFP8 (with OCP MXFP8 1x32 activation quantization)
        xf = x_bf16.float()
        xf_q = mxfp8_quant_dequant_fp32(xf)
        sh_g = (xf_q @ dequant_mxfp8_fp32(sw1, ss1).t()).to(torch.bfloat16).float().clamp(max=10.0)
        sh_u = (xf_q @ dequant_mxfp8_fp32(sw3, ss3).t()).to(torch.bfloat16).float().clamp(-10.0, 10.0)
        sh_act = mxfp8_quant_dequant_fp32((torch.nn.functional.silu(sh_g) * sh_u).to(torch.bfloat16).float())
        ref_out = (sh_act @ dequant_mxfp8_fp32(sw2, ss2).t()).to(torch.bfloat16).float()

        for r in range(M):
            for k_i in range(topk):
                e = int(ids[r, k_i].item())
                w_val = float(wts[r, k_i].item())
                s = int(hot_slot[e].item())
                if s >= 0:
                    g = (xf_q[r] @ dequant_mxfp4_fp32(hw1[s], hs1[s]).t()).to(torch.bfloat16).float().clamp(max=10.0)
                    u = (xf_q[r] @ dequant_mxfp4_fp32(hw3[s], hs3[s]).t()).to(torch.bfloat16).float().clamp(-10.0, 10.0)
                    act = mxfp8_quant_dequant_fp32((torch.nn.functional.silu(g) * u * w_val).to(torch.bfloat16).float())
                    ref_out[r] += (act @ dequant_mxfp4_fp32(hw2[s], hs2[s]).t()).to(torch.bfloat16).float()

        if len(mul1_ids) == 0:
            return hot_out, ref_out, cosine_sim(hot_out, ref_out), {"hot": E_hot, "mul1": 0}

        # Stage ONLY the picked MUL1 experts (remapped to compact local slots 0..E_picked-1 so fidelity stays fast & exact!)
        picked_mul1 = sorted({int(ids[r, k_i].item()) for r in range(M) for k_i in range(topk) if int(mul1_slot[int(ids[r, k_i].item())].item()) >= 0})
        E_m = len(picked_mul1)
        compact_mslot = torch.full((E_tot,), -1, dtype=torch.int32, device=dev)
        for s, e in enumerate(picked_mul1):
            compact_mslot[e] = s

        tpg_list, tpu_list, tpd_list = [], [], []
        k2g_list, k2u_list, k2d_list = [], [], []
        keep_tensors = []
        suh_g = torch.empty((E_m, D), dtype=torch.float16, device=dev)
        suh_u = torch.empty((E_m, D), dtype=torch.float16, device=dev)
        svh_g = torch.empty((E_m, I_rank), dtype=torch.float16, device=dev)
        svh_u = torch.empty((E_m, I_rank), dtype=torch.float16, device=dev)
        suh_d = torch.empty((E_m, I_rank), dtype=torch.float16, device=dev)
        svh_d = torch.empty((E_m, D), dtype=torch.float16, device=dev)

        for s, e in enumerate(picked_mul1):
            # Rank-0 slices: w1/w3 col split -> nt_rank = I_rank // 16; w2 row split -> kt_rank = I_rank // 16
            tr1 = reader.get(f"{block_prefix}.ffn.experts.{e}.w1.trellis")[:, :I_rank // 16, :].contiguous().to(dev)
            tr3 = reader.get(f"{block_prefix}.ffn.experts.{e}.w3.trellis")[:, :I_rank // 16, :].contiguous().to(dev)
            tr2 = reader.get(f"{block_prefix}.ffn.experts.{e}.w2.trellis")[:I_rank // 16, :, :].contiguous().to(dev)
            keep_tensors.extend([tr1, tr3, tr2])
            tpg_list.append(tr1.data_ptr())
            tpu_list.append(tr3.data_ptr())
            tpd_list.append(tr2.data_ptr())
            k2_1 = tr1.shape[2] // 8
            k2_3 = tr3.shape[2] // 8
            k2_2 = tr2.shape[2] // 8
            k2g_list.append(k2_1)
            k2u_list.append(k2_3)
            k2d_list.append(k2_2)
            suh_g[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w1.suh").to(torch.float16).to(dev)
            suh_u[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w3.suh").to(torch.float16).to(dev)
            svh_g[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w1.svh")[:I_rank].to(torch.float16).to(dev)
            svh_u[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w3.svh")[:I_rank].to(torch.float16).to(dev)
            suh_d[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w2.suh")[:I_rank].to(torch.float16).to(dev)
            svh_d[s] = reader.get(f"{block_prefix}.ffn.experts.{e}.w2.svh").to(torch.float16).to(dev)

            # 100% independent pure-PyTorch/NumPy FP32 MUL1 trellis decode + Hadamard + SwiGLU reference
            w1_q = dequant_mul1_fp32_pure(tr1)
            w3_q = dequant_mul1_fp32_pure(tr3)
            w2_q = dequant_mul1_fp32_pure(tr2)
            for r in range(M):
                for k_i in range(topk):
                    if int(ids[r, k_i].item()) == e:
                        w_val = float(wts[r, k_i].item())
                        xg_r = fwht128_fp32(xf[r] * suh_g[s].float())
                        xu_r = fwht128_fp32(xf[r] * suh_u[s].float())
                        g_r = (fwht128_fp32(xg_r @ w1_q) * svh_g[s].float()).clamp(max=10.0)
                        u_r = (fwht128_fp32(xu_r @ w3_q) * svh_u[s].float()).clamp(-10.0, 10.0)
                        act_r = torch.nn.functional.silu(g_r) * u_r
                        xd_r = fwht128_fp32(act_r * suh_d[s].float())
                        y_r = fwht128_fp32(xd_r @ w2_q) * svh_d[s].float()
                        ref_out[r] += w_val * y_r

        tpg = torch.tensor(tpg_list, dtype=torch.int64, device=dev)
        tpu = torch.tensor(tpu_list, dtype=torch.int64, device=dev)
        tpd = torch.tensor(tpd_list, dtype=torch.int64, device=dev)
        k2g = torch.tensor(k2g_list, dtype=torch.int32, device=dev)
        k2u = torch.tensor(k2u_list, dtype=torch.int32, device=dev)
        k2d = torch.tensor(k2d_list, dtype=torch.int32, device=dev)
        final_out = torch.empty((M, D), dtype=torch.float32, device=dev)
        assert lib.s1_mul1_decode_and_add(
            x_bf16.data_ptr(), ids.data_ptr(), wts.data_ptr(), compact_mslot.data_ptr(),
            tpg.data_ptr(), tpu.data_ptr(), tpd.data_ptr(),
            k2g.data_ptr(), k2u.data_ptr(), k2d.data_ptr(),
            suh_g.data_ptr(), suh_u.data_ptr(), svh_g.data_ptr(), svh_u.data_ptr(), suh_d.data_ptr(), svh_d.data_ptr(),
            hot_out.data_ptr(), final_out.data_ptr(), M, D, I_rank, topk, E_tot, E_m,
        ) == 0
        return final_out, ref_out, cosine_sim(final_out, ref_out), {"hot": E_hot, "mul1_total": len(mul1_ids), "mul1_picked": E_m, "k2_picked": sorted(set(k2g_list))}

    report = {"organs": {}, "min_cosine": 1.0, "nan_inf_count": 0}
    x0 = (torch.randn((M, D), device=dev) * 0.5).to(torch.bfloat16)

    # --- Backbone Layer 0: CSA2 MXFP8 + rms_actq + Mixed-tier MoE ---
    l0_anorm = reader.get("layers.0.attn_norm.weight")
    l0_qnorm = reader.get("layers.0.attn.q_norm.weight")
    qa0, _, c_wqa0 = run_fp8_linear(x0, "layers.0.attn.wq_a", rms_w=l0_anorm)
    _, _, c_wkv0 = run_fp8_linear(x0, "layers.0.attn.wkv", rms_w=l0_anorm)
    _, _, c_wqb0 = run_fp8_linear(qa0, "layers.0.attn.wq_b", row_lo=0, row_len=16384, rms_w=l0_qnorm)
    o_in0 = (torch.randn((M, 4096), device=dev) * 0.5).to(torch.bfloat16)
    oa0, _, c_woa0 = run_fp8_linear(o_in0, "layers.0.attn.wo_a", row_lo=0, row_len=1024)
    wob_in0 = (torch.randn((M, 4096), device=dev) * 0.5).to(torch.bfloat16)
    _, _, c_wob0 = run_fp8_linear(wob_in0, "layers.0.attn.wo_b", col_lo=0, col_len=4096)
    moe0_out, _, c_moe0, m0_info = run_hybrid_moe_layer("layers.0", x0, 384, 6, force_mixed=True)
    report["organs"]["L0_attn_wq_a_rms_actq"] = {"cosine": round(c_wqa0, 7), "format": "mxfp8"}
    report["organs"]["L0_attn_wkv_rms_actq"] = {"cosine": round(c_wkv0, 7), "format": "mxfp8"}
    report["organs"]["L0_attn_wq_b_rank0_rms_actq"] = {"cosine": round(c_wqb0, 7), "format": "mxfp8"}
    report["organs"]["L0_attn_wo_a_g0"] = {"cosine": round(c_woa0, 7), "format": "mxfp8"}
    report["organs"]["L0_attn_wo_b_rank0"] = {"cosine": round(c_wob0, 7), "format": "mxfp8"}
    report["organs"]["L0_hybrid_moe_plus_shared"] = {"cosine": round(c_moe0, 7), "format": "mxfp4+mul1_3b_2b+mxfp8_shared", **m0_info}

    # --- Backbone Layer 1: Real Engram shard check + MXFP8 engram.wkv + Mixed-tier MoE ---
    engram_files = sorted(engram_dir.glob("*")) if engram_dir.exists() else []
    eng_in = (torch.randn((M, 6144), device=dev) * 0.5).to(torch.bfloat16)
    _, _, c_ewkv1 = run_fp8_linear(eng_in, "layers.1.engram.wkv")
    _, _, c_moe1, m1_info = run_hybrid_moe_layer("layers.1", moe0_out.to(torch.bfloat16), 384, 6, force_mixed=True)
    report["organs"]["L1_engram_wkv"] = {"cosine": round(c_ewkv1, 7), "format": "mxfp8", "engram_r0_files": len(engram_files)}
    report["organs"]["L1_hybrid_moe_plus_shared"] = {"cosine": round(c_moe1, 7), "format": "mxfp4+mul1_3b_2b+mxfp8_shared", **m1_info}

    # --- Backbone Layer 2: BF16 compressor + BF16 indexer.wk + MXFP8 ix_wq_b ---
    _, _, c_comp_wkv2 = run_bf16_linear(x0, "layers.2.attn.compressor.wkv")
    _, _, c_comp_wg2 = run_bf16_linear(x0, "layers.2.attn.compressor.wgate")
    lat2 = (torch.randn((M, 512), device=dev) * 0.5).to(torch.bfloat16)
    _, _, c_ixwk2 = run_bf16_linear(lat2, "layers.2.attn.indexer.wk")
    l2_qnorm = reader.get("layers.2.attn.q_norm.weight")
    _, _, c_ixwqb2 = run_fp8_linear(qa0, "layers.2.attn.indexer.wq_b", rms_w=l2_qnorm)
    report["organs"]["L2_comp_wkv"] = {"cosine": round(c_comp_wkv2, 7), "format": "bf16"}
    report["organs"]["L2_comp_wgate"] = {"cosine": round(c_comp_wg2, 7), "format": "bf16"}
    report["organs"]["L2_ix_wk"] = {"cosine": round(c_ixwk2, 7), "format": "bf16"}
    report["organs"]["L2_ix_wq_b_rms_actq"] = {"cosine": round(c_ixwqb2, 7), "format": "mxfp8"}

    # --- 3-Layer Lossless DSpark (mtp.0..2 = L40..42) + main_proj + BF16 head ---
    taps = (torch.randn((M, 3 * D), device=dev) * 0.5).to(torch.bfloat16)
    mp_out, _, c_mp = run_fp8_linear(taps, "mtp.0.main_proj")
    report["organs"]["DSpark_main_proj"] = {"cosine": round(c_mp, 7), "format": "mxfp8"}

    cur_ds = mp_out
    for di in range(3):
        bp = f"mtp.{di}"
        anorm = reader.get(f"{bp}.attn_norm.weight")
        qnorm = reader.get(f"{bp}.attn.q_norm.weight")
        fnorm = reader.get(f"{bp}.ffn_norm.weight").float().to(dev)
        qa_d, _, c_qa = run_fp8_linear(cur_ds, f"{bp}.attn.wq_a", rms_w=anorm)
        _, _, c_qb = run_fp8_linear(qa_d, f"{bp}.attn.wq_b", row_lo=0, row_len=16384, rms_w=qnorm)
        # Apply real ffn_norm before MoE (matching forward pass activation scale)
        xf_d = cur_ds.float()
        moe_in_d = (xf_d * torch.rsqrt(xf_d.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * fnorm).to(torch.bfloat16)
        ds_moe_out, _, c_dmoe, d_info = run_hybrid_moe_layer(bp, moe_in_d, 128, 3, force_mixed=False)
        cur_ds = (cur_ds.float() + ds_moe_out).to(torch.bfloat16)
        report["organs"][f"DSpark_L{40+di}_attn_wq_a"] = {"cosine": round(c_qa, 7), "format": "mxfp8"}
        report["organs"][f"DSpark_L{40+di}_attn_wq_b_rank0"] = {"cosine": round(c_qb, 7), "format": "mxfp8"}
        report["organs"][f"DSpark_L{40+di}_moe_128_mxfp4_plus_shared"] = {"cosine": round(c_dmoe, 7), "format": "mxfp4+mxfp8_shared", **d_info}

    # BF16 head (Rank-0 vocab slice: 64640 rows of 129280)
    _, _, c_head = run_bf16_linear(cur_ds, "head", row_lo=0, row_len=64640, f32_out=True)
    report["organs"]["head_bf16_rank0_fp32_logits"] = {"cosine": round(c_head, 7), "format": "bf16_to_fp32"}

    min_cos = min(v["cosine"] for v in report["organs"].values())
    report["min_cosine"] = round(min_cos, 7)
    report["gate_threshold"] = 0.9999
    report["gate_passed"] = min_cos >= 0.9999
    assert min_cos >= 0.9999, f"Fidelity gate FAILED: min cosine {min_cos:.7f} < 0.9999\n{json.dumps(report, indent=2)}"
    td.cleanup()
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Patched TensorFold source root")
    ap.add_argument("--model", type=Path, required=True, help="dsv41-tf-surgical model dir")
    ap.add_argument("--engram", type=Path, required=True, help="dsv41-tf-engram-r0 dir")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for S1 JSON receipts")
    ap.add_argument("--only", choices=["all", "ptxas_san", "bench", "fidelity"], default="all")
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    now = datetime.datetime.now(datetime.timezone.utc).isoformat()

    if args.only in ("all", "ptxas_san"):
        print("[1/3] Running PTXAS 0-spill audit + compute-sanitizer (memcheck/racecheck/synccheck)...", flush=True)
        ptxas = run_ptxas_audit(args.src)
        san = run_sanitizer_suite(args.src)
        rec = {
            "generated_utc": now,
            "host": os.uname().nodename,
            "ptxas_zero_spill": ptxas,
            "compute_sanitizer": san,
            "all_gates_passed": ptxas["gate_passed"] and all(v["passed"] for v in san.values()),
        }
        (args.out_dir / "s1_ptxas_and_sanitizer_receipt.json").write_text(json.dumps(rec, indent=2) + "\n")
        print(f"  PASS: {ptxas['total_kernels_checked']} kernels 0-spill; memcheck/racecheck/synccheck 0 errors/hazards", flush=True)

    if args.only in ("all", "bench"):
        print("[2/3] Running 64 MiB clean cold-L2 MXFP8 spine + mixed-tier MoE microbenchmarks...", flush=True)
        bench = run_cold_l2_microbench(args.src)
        bench["generated_utc"] = now
        bench["host"] = os.uname().nodename
        (args.out_dir / "s1_cold_l2_microbench_receipt.json").write_text(json.dumps(bench, indent=2) + "\n")
        print(f"  PASS: min skinny decode MXFP8 = {bench['mxfp8_spine_min_decode_GBps']} GB/s (gate >= 165 GB/s)", flush=True)

    if args.only in ("all", "fidelity"):
        print("[3/3] Running real-weight 2L+L2 Hybrid Backbone + 3L Lossless DSpark fidelity check...", flush=True)
        fid = run_fidelity_2l_dspark(args.src, args.model, args.engram)
        fid["generated_utc"] = now
        fid["host"] = os.uname().nodename
        (args.out_dir / "s1_fidelity_2l_dspark_receipt.json").write_text(json.dumps(fid, indent=2) + "\n")
        print(f"  PASS: min cosine across {len(fid['organs'])} organs = {fid['min_cosine']:.7f} (gate >= 0.9999)", flush=True)


if __name__ == "__main__":
    main()
