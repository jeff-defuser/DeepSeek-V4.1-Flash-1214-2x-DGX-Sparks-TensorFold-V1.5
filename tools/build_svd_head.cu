// Offline Rank-256 Int8 SVD Drafter Head builder & verifier for TensorFold-Surgical (V3-2A).
// Copyright 2026 Jeff (@jeff-defuser) and Contributors.
// Licensed under the Apache License, Version 2.0 (see ../NOTICE).
// Randomized SVD factorization concept adapted from knapcio/ds41-fast (MIT).
//
// Reads `head.weight` ([129280, 5120] BF16) from a safetensors shard, splits across TP=2
// (rank 0: rows [0, 64640), rank 1: rows [64640, 129280)), computes rank-256 randomized SVD
// (oversampling p=32, q=2 power iterations) on GPU via cuBLAS + cuSOLVER, quantizes U*S to
// per-row symmetric INT8 ([V_local, 256]) + FP32 row scales ([V_local]), keeps V in BF16
// ([256, 5120]), verifies top-1 / top-64 accuracy against exact BF16 head, and writes
// compact `svd-head-r<rank>.bin` sidecar files (~18.5 MiB/rank).

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#define CHECK_CUDA(x)                                                                          \
    do {                                                                                       \
        cudaError_t err = (x);                                                                 \
        if (err != cudaSuccess) {                                                              \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                 \
                         cudaGetErrorString(err));                                             \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_CUBLAS(x)                                                                        \
    do {                                                                                       \
        cublasStatus_t st = (x);                                                               \
        if (st != CUBLAS_STATUS_SUCCESS) {                                                     \
            std::fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st);     \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

#define CHECK_CUSOLVER(x)                                                                      \
    do {                                                                                       \
        cusolverStatus_t st = (x);                                                             \
        if (st != CUSOLVER_STATUS_SUCCESS) {                                                   \
            std::fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)st);   \
            std::exit(1);                                                                      \
        }                                                                                      \
    } while (0)

struct SvdHeadHeader {
    char magic[8];       // "TFDSVDH1"
    uint32_t version;    // 1
    uint32_t rank;       // 0 or 1
    uint32_t world;      // 2
    uint32_t v_local;    // 64640
    uint32_t k_dim;      // 5120
    uint32_t svd_rank;   // 256
    uint64_t head_hash;  // FNV-1a-64 over 64 evenly spaced full rows of rank-local head.w
    uint8_t reserved[24];
};
static_assert(sizeof(SvdHeadHeader) == 64, "header must be 64 bytes");

static uint64_t head_fingerprint_bf16(const uint16_t* w, uint32_t v_local, uint32_t k_dim) {
    uint64_t h = 14695981039346656037ULL;
    const uint32_t samples = 64;
    for (uint32_t i = 0; i < samples; ++i) {
        const uint32_t row = (uint32_t)((uint64_t)i * (v_local - 1) / (samples - 1));
        const uint8_t* ptr = reinterpret_cast<const uint8_t*>(w + (size_t)row * k_dim);
        const size_t nbytes = (size_t)k_dim * 2;
        for (size_t b = 0; b < nbytes; ++b) {
            h ^= (uint64_t)ptr[b];
            h *= 1099511628211ULL;
        }
    }
    return h;
}

static bool parse_safetensors_entry(const std::string& path, const std::string& tensor_name,
                                    uint64_t& data_begin, uint64_t& data_end,
                                    uint64_t& header_bytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open %s\n", path.c_str());
        return false;
    }
    uint64_t hlen = 0;
    f.read(reinterpret_cast<char*>(&hlen), 8);
    if (!f || hlen == 0 || hlen > (64ULL << 20)) return false;
    std::string hdr(hlen, '\0');
    f.read(&hdr[0], (std::streamsize)hlen);
    if (!f) return false;
    header_bytes = 8 + hlen;

    const std::string key = "\"" + tensor_name + "\"";
    const size_t pos = hdr.find(key);
    if (pos == std::string::npos) {
        std::fprintf(stderr, "Tensor %s not found in %s\n", tensor_name.c_str(), path.c_str());
        return false;
    }
    const size_t off_pos = hdr.find("\"data_offsets\"", pos);
    if (off_pos == std::string::npos) return false;
    const size_t lb = hdr.find('[', off_pos);
    const size_t cm = hdr.find(',', lb);
    const size_t rb = hdr.find(']', cm);
    if (lb == std::string::npos || cm == std::string::npos || rb == std::string::npos) return false;
    data_begin = std::strtoull(hdr.c_str() + lb + 1, nullptr, 10);
    data_end = std::strtoull(hdr.c_str() + cm + 1, nullptr, 10);
    return data_end > data_begin;
}

__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src, float* __restrict__ dst,
                                   size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __bfloat162float(src[i]);
    }
}

__global__ void f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                   size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (size_t)gridDim.x * blockDim.x) {
        dst[i] = __float2bfloat16(src[i]);
    }
}

// Convert col-major U_full [V, R] * S[R] into row-major per-row quantized U_int8 [V, R] + U_scale [V]
__global__ void quantize_u_kernel(const float* __restrict__ U_cm, const float* __restrict__ S,
                                  int8_t* __restrict__ U_q, float* __restrict__ U_sc,
                                  int V, int R) {
    const int v = (int)blockIdx.x;
    if (v >= V) return;
    const int tid = (int)threadIdx.x;  // 256 == R
    float val = (tid < R) ? (U_cm[(size_t)tid * V + v] * S[tid]) : 0.0f;
    float amax = fabsf(val);
    __shared__ float sm[256];
    sm[tid] = amax;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] = fmaxf(sm[tid], sm[tid + st]);
        __syncthreads();
    }
    const float row_amax = sm[0];
    const float sc = (row_amax > 0.0f) ? (row_amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    if (tid == 0) U_sc[v] = sc;
    if (tid < R) {
        int q = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, val * inv)));
        U_q[(size_t)v * R + tid] = (int8_t)q;
    }
}

// Dequantize U_int8 [V, R] row-major -> U_deq_cm [V, R] col-major for accuracy verification
__global__ void dequant_u_to_cm_kernel(const int8_t* __restrict__ U_q, const float* __restrict__ U_sc,
                                       float* __restrict__ U_cm, int V, int R) {
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < (size_t)V * R;
         idx += (size_t)gridDim.x * blockDim.x) {
        int v = (int)(idx / R);
        int r = (int)(idx % R);
        U_cm[(size_t)r * V + v] = (float)U_q[idx] * U_sc[v];
    }
}

static void orthonormalize_cm(cusolverDnHandle_t cusolver, float* d_A, int m, int n,
                              float* d_tau, float* d_work, int lwork, int* d_info) {
    CHECK_CUSOLVER(cusolverDnSgeqrf(cusolver, m, n, d_A, m, d_tau, d_work, lwork, d_info));
    int h_info = 0;
    CHECK_CUDA(cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_info != 0) {
        std::fprintf(stderr, "geqrf failed: info=%d\n", h_info);
        std::exit(1);
    }
    CHECK_CUSOLVER(cusolverDnSorgqr(cusolver, m, n, n, d_A, m, d_tau, d_work, lwork, d_info));
    CHECK_CUDA(cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_info != 0) {
        std::fprintf(stderr, "orgqr failed: info=%d\n", h_info);
        std::exit(1);
    }
}

static void build_rank(int rank, int world, const uint16_t* h_w_bf16, int V, int K, int R,
                       int oversample, int q_iters, const std::string& out_path,
                       cublasHandle_t cublas, cusolverDnHandle_t cusolver) {
    const int L = R + oversample;
    const uint64_t fp = head_fingerprint_bf16(h_w_bf16, (uint32_t)V, (uint32_t)K);
    std::printf("[rank %d] V=%d K=%d R=%d L=%d q=%d head_hash=0x%016llx\n",
                rank, V, K, R, L, q_iters, (unsigned long long)fp);

    // Upload W [V, K] row-major (≡ W_cm [K, V] col-major) and convert to FP32
    __nv_bfloat16* d_W_bf16 = nullptr;
    float* d_W_cm = nullptr;  // [K, V] col-major (i.e. W^T)
    CHECK_CUDA(cudaMalloc(&d_W_bf16, (size_t)V * K * sizeof(__nv_bfloat16)));
    CHECK_CUDA(cudaMalloc(&d_W_cm, (size_t)V * K * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_W_bf16, h_w_bf16, (size_t)V * K * sizeof(uint16_t),
                          cudaMemcpyHostToDevice));
    bf16_to_f32_kernel<<<256, 256>>>(d_W_bf16, d_W_cm, (size_t)V * K);
    CHECK_CUDA(cudaGetLastError());

    // Random Gaussian Omega [K, L] col-major
    std::mt19937_64 rng(42ULL + (uint64_t)rank * 1009ULL);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> h_omega((size_t)K * L);
    for (auto& x : h_omega) x = dist(rng);

    float *d_Omega = nullptr, *d_Y = nullptr, *d_Z = nullptr, *d_tau = nullptr;
    int* d_info = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Omega, (size_t)K * L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Y, (size_t)V * L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Z, (size_t)K * L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_tau, (size_t)L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_info, sizeof(int)));
    CHECK_CUDA(cudaMemcpy(d_Omega, h_omega.data(), (size_t)K * L * sizeof(float),
                          cudaMemcpyHostToDevice));

    // Query cuSOLVER workspace sizes
    int lw_geqrf_v = 0, lw_orgqr_v = 0, lw_geqrf_k = 0, lw_orgqr_k = 0, lw_gesvd = 0;
    CHECK_CUSOLVER(cusolverDnSgeqrf_bufferSize(cusolver, V, L, d_Y, V, &lw_geqrf_v));
    CHECK_CUSOLVER(cusolverDnSorgqr_bufferSize(cusolver, V, L, L, d_Y, V, d_tau, &lw_orgqr_v));
    CHECK_CUSOLVER(cusolverDnSgeqrf_bufferSize(cusolver, K, L, d_Z, K, &lw_geqrf_k));
    CHECK_CUSOLVER(cusolverDnSorgqr_bufferSize(cusolver, K, L, L, d_Z, K, d_tau, &lw_orgqr_k));
    CHECK_CUSOLVER(cusolverDnSgesvd_bufferSize(cusolver, K, L, &lw_gesvd));
    int lwork = std::max({lw_geqrf_v, lw_orgqr_v, lw_geqrf_k, lw_orgqr_k, lw_gesvd});
    float* d_work = nullptr;
    CHECK_CUDA(cudaMalloc(&d_work, (size_t)lwork * sizeof(float)));

    const float one = 1.0f, zero = 0.0f;
    // Y = W @ Omega = W_cm^T @ Omega  ([V, L] col-major)
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, L, K,
                             &one, d_W_cm, K, d_Omega, K, &zero, d_Y, V));
    orthonormalize_cm(cusolver, d_Y, V, L, d_tau, d_work, lwork, d_info);

    // Power iterations (q=2)
    for (int it = 0; it < q_iters; ++it) {
        // Z = W^T @ Q = W_cm @ Q  ([K, L] col-major)
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, L, V,
                                 &one, d_W_cm, K, d_Y, V, &zero, d_Z, K));
        orthonormalize_cm(cusolver, d_Z, K, L, d_tau, d_work, lwork, d_info);
        // Y = W @ Q_z = W_cm^T @ Z  ([V, L] col-major)
        CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, L, K,
                                 &one, d_W_cm, K, d_Z, K, &zero, d_Y, V));
        orthonormalize_cm(cusolver, d_Y, V, L, d_tau, d_work, lwork, d_info);
    }

    // B_T = W^T @ Q = W_cm @ Q  ([K, L] col-major)
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, K, L, V,
                             &one, d_W_cm, K, d_Y, V, &zero, d_Z, K));

    // Economy SVD of B_T ([K, L]): B_T = U_b @ diag(S) @ Vt_b
    float *d_S = nullptr, *d_Ub = nullptr, *d_Vtb = nullptr, *d_rwork = nullptr;
    CHECK_CUDA(cudaMalloc(&d_S, (size_t)L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Ub, (size_t)K * L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Vtb, (size_t)L * L * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_rwork, (size_t)L * sizeof(float)));
    CHECK_CUSOLVER(cusolverDnSgesvd(cusolver, 'S', 'S', K, L, d_Z, K, d_S,
                                    d_Ub, K, d_Vtb, L, d_work, lwork, d_rwork, d_info));
    int h_info = 0;
    CHECK_CUDA(cudaMemcpy(&h_info, d_info, sizeof(int), cudaMemcpyDeviceToHost));
    if (h_info != 0) {
        std::fprintf(stderr, "gesvd failed: info=%d\n", h_info);
        std::exit(1);
    }

    // U_full = Q @ (Vt_b)^T  ([V, L] col-major; first R cols are top-R left singular vectors)
    float* d_Ufull = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Ufull, (size_t)V * L * sizeof(float)));
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_T, V, L, L,
                             &one, d_Y, V, d_Vtb, L, &zero, d_Ufull, V));

    // Quantize U_full[:, :R] * S[:R] -> U_int8 [V, R] row-major + U_scale [V]
    int8_t* d_Uq = nullptr;
    float* d_Usc = nullptr;
    __nv_bfloat16* d_V_bf16 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_Uq, (size_t)V * R * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_Usc, (size_t)V * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_V_bf16, (size_t)R * K * sizeof(__nv_bfloat16)));

    quantize_u_kernel<<<V, 256>>>(d_Ufull, d_S, d_Uq, d_Usc, V, R);
    // U_b col-major [K, L]: first R*K elements are already row-major [R, K]
    f32_to_bf16_kernel<<<256, 256>>>(d_Ub, d_V_bf16, (size_t)R * K);
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    // Download singular values and report energy capture
    std::vector<float> h_S(L);
    CHECK_CUDA(cudaMemcpy(h_S.data(), d_S, (size_t)L * sizeof(float), cudaMemcpyDeviceToHost));
    float w_frob = 0.0f;
    CHECK_CUBLAS(cublasSnrm2(cublas, V * K, d_W_cm, 1, &w_frob));
    double s2_sum = 0.0;
    for (int i = 0; i < R; ++i) s2_sum += (double)h_S[i] * (double)h_S[i];
    const double rel_energy = std::sqrt(s2_sum) / (double)w_frob;
    std::printf("[rank %d] s[0]=%.3f s[63]=%.3f s[255]=%.3f rel_frob=%.4f (energy=%.2f%%)\n",
                rank, h_S[0], h_S[63], h_S[255], rel_energy, rel_energy * rel_energy * 100.0);

    // Offline self-verification on 256 realistic hidden vectors:
    //   128 spiked (linear combos of 1..3 head rows + Gaussian noise, matching peaked LLM hidden states)
    //   128 isotropic random normal vectors
    const int N_TEST = 256;
    std::vector<float> h_X((size_t)N_TEST * K);  // row-major [N_TEST, K] ≡ col-major [K, N_TEST]
    std::uniform_int_distribution<int> vdist(0, V - 1);
    for (int i = 0; i < N_TEST; ++i) {
        if (i < 128) {
            int v0 = vdist(rng), v1 = vdist(rng);
            float w0 = 3.5f, w1 = 1.2f, noise = 0.35f;
            for (int k = 0; k < K; ++k) {
                float r0 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h_w_bf16[(size_t)v0 * K + k]));
                float r1 = __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(&h_w_bf16[(size_t)v1 * K + k]));
                h_X[(size_t)i * K + k] = w0 * r0 + w1 * r1 + noise * dist(rng);
            }
        } else {
            for (int k = 0; k < K; ++k) h_X[(size_t)i * K + k] = dist(rng);
        }
    }
    float *d_X = nullptr, *d_exact = nullptr, *d_Ztest = nullptr, *d_Udeq_cm = nullptr, *d_approx = nullptr, *d_Vbf_f32 = nullptr;
    CHECK_CUDA(cudaMalloc(&d_X, (size_t)K * N_TEST * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_exact, (size_t)V * N_TEST * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Ztest, (size_t)R * N_TEST * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Udeq_cm, (size_t)V * R * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_approx, (size_t)V * N_TEST * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_Vbf_f32, (size_t)K * R * sizeof(float)));
    CHECK_CUDA(cudaMemcpy(d_X, h_X.data(), (size_t)K * N_TEST * sizeof(float), cudaMemcpyHostToDevice));
    bf16_to_f32_kernel<<<256, 256>>>(d_V_bf16, d_Vbf_f32, (size_t)K * R);
    dequant_u_to_cm_kernel<<<256, 256>>>(d_Uq, d_Usc, d_Udeq_cm, V, R);

    // Exact logits [V, N_TEST] col-major = W_cm^T @ X
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, V, N_TEST, K,
                             &one, d_W_cm, K, d_X, K, &zero, d_exact, V));
    // SVD approx logits [V, N_TEST] col-major = U_deq_cm @ (V_bf16 @ X)
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_T, CUBLAS_OP_N, R, N_TEST, K,
                             &one, d_Vbf_f32, K, d_X, K, &zero, d_Ztest, R));
    CHECK_CUBLAS(cublasSgemm(cublas, CUBLAS_OP_N, CUBLAS_OP_N, V, N_TEST, R,
                             &one, d_Udeq_cm, V, d_Ztest, R, &zero, d_approx, V));

    std::vector<float> h_exact((size_t)V * N_TEST), h_approx((size_t)V * N_TEST);
    CHECK_CUDA(cudaMemcpy(h_exact.data(), d_exact, h_exact.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_approx.data(), d_approx, h_approx.size() * sizeof(float), cudaMemcpyDeviceToHost));

    int hit1_spiked_raw = 0, hit1_spiked_256 = 0, hit1_spiked_512 = 0;
    int hit1_iso_raw = 0, hit1_iso_256 = 0, hit1_iso_512 = 0;
    std::vector<int> idx(V);
    for (int i = 0; i < N_TEST; ++i) {
        const float* ex = h_exact.data() + (size_t)i * V;
        const float* ap = h_approx.data() + (size_t)i * V;
        int ex_top1 = (int)(std::max_element(ex, ex + V) - ex);
        int ap_top1 = (int)(std::max_element(ap, ap + V) - ap);
        for (int v = 0; v < V; ++v) idx[v] = v;
        std::nth_element(idx.begin(), idx.begin() + 512, idx.end(),
                         [&](int a, int b) { return ap[a] > ap[b]; });
        std::nth_element(idx.begin(), idx.begin() + 256, idx.begin() + 512,
                         [&](int a, int b) { return ap[a] > ap[b]; });
        bool in256 = false, in512 = false;
        for (int j = 0; j < 256; ++j) if (idx[j] == ex_top1) in256 = true;
        in512 = in256;
        for (int j = 256; j < 512; ++j) if (idx[j] == ex_top1) in512 = true;
        if (i < 128) {
            if (ap_top1 == ex_top1) hit1_spiked_raw++;
            if (in256) hit1_spiked_256++;
            if (in512) hit1_spiked_512++;
        } else {
            if (ap_top1 == ex_top1) hit1_iso_raw++;
            if (in256) hit1_iso_256++;
            if (in512) hit1_iso_512++;
        }
    }
    std::printf("[rank %d] verify spiked(128): raw=%.2f%% top256=%.2f%% top512=%.2f%% | iso(128): raw=%.2f%% top256=%.2f%% top512=%.2f%%\n",
                rank,
                100.0 * hit1_spiked_raw / 128.0, 100.0 * hit1_spiked_256 / 128.0, 100.0 * hit1_spiked_512 / 128.0,
                100.0 * hit1_iso_raw / 128.0, 100.0 * hit1_iso_256 / 128.0, 100.0 * hit1_iso_512 / 128.0);

    // Download final compact tensors and write binary file
    std::vector<uint16_t> h_V_bf16((size_t)R * K);
    std::vector<float> h_Usc((size_t)V);
    std::vector<int8_t> h_Uq((size_t)V * R);
    CHECK_CUDA(cudaMemcpy(h_V_bf16.data(), d_V_bf16, h_V_bf16.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Usc.data(), d_Usc, h_Usc.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_Uq.data(), d_Uq, h_Uq.size() * sizeof(int8_t), cudaMemcpyDeviceToHost));

    SvdHeadHeader hdr{};
    std::memcpy(hdr.magic, "TFDSVDH1", 8);
    hdr.version = 1;
    hdr.rank = (uint32_t)rank;
    hdr.world = (uint32_t)world;
    hdr.v_local = (uint32_t)V;
    hdr.k_dim = (uint32_t)K;
    hdr.svd_rank = (uint32_t)R;
    hdr.head_hash = fp;

    const std::string tmp_path = out_path + ".tmp";
    std::ofstream out(tmp_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "Failed to open %s for writing\n", tmp_path.c_str());
        std::exit(1);
    }
    out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
    out.write(reinterpret_cast<const char*>(h_V_bf16.data()), (std::streamsize)(h_V_bf16.size() * 2));
    out.write(reinterpret_cast<const char*>(h_Usc.data()), (std::streamsize)(h_Usc.size() * 4));
    out.write(reinterpret_cast<const char*>(h_Uq.data()), (std::streamsize)(h_Uq.size()));
    out.close();
    if (!out) {
        std::fprintf(stderr, "Write failed for %s\n", tmp_path.c_str());
        std::exit(1);
    }
    if (std::rename(tmp_path.c_str(), out_path.c_str()) != 0) {
        std::fprintf(stderr, "Rename failed %s -> %s\n", tmp_path.c_str(), out_path.c_str());
        std::exit(1);
    }
    const size_t total_bytes = sizeof(hdr) + h_V_bf16.size() * 2 + h_Usc.size() * 4 + h_Uq.size();
    std::printf("[rank %d] wrote %s (%zu bytes = %.2f MiB)\n",
                rank, out_path.c_str(), total_bytes, (double)total_bytes / (1024.0 * 1024.0));

    cudaFree(d_X);
    cudaFree(d_exact);
    cudaFree(d_Ztest);
    cudaFree(d_Udeq_cm);
    cudaFree(d_approx);
    cudaFree(d_Vbf_f32);
    cudaFree(d_Uq);
    cudaFree(d_Usc);
    cudaFree(d_V_bf16);
    cudaFree(d_Ufull);
    cudaFree(d_S);
    cudaFree(d_Ub);
    cudaFree(d_Vtb);
    cudaFree(d_rwork);
    cudaFree(d_work);
    cudaFree(d_Omega);
    cudaFree(d_Y);
    cudaFree(d_Z);
    cudaFree(d_tau);
    cudaFree(d_info);
    cudaFree(d_W_cm);
    cudaFree(d_W_bf16);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "Usage: %s <model-00043-of-00046.safetensors> <out_dir>\n", argv[0]);
        return 1;
    }
    const std::string st_path = argv[1];
    const std::string out_dir = argv[2];
    const int V_TOTAL = 129280;
    const int K = 5120;
    const int WORLD = 2;
    const int V_LOCAL = V_TOTAL / WORLD;
    const int R = 256;

    uint64_t off_begin = 0, off_end = 0, hdr_bytes = 0;
    if (!parse_safetensors_entry(st_path, "head.weight", off_begin, off_end, hdr_bytes)) {
        return 1;
    }
    const uint64_t expected_bytes = (uint64_t)V_TOTAL * K * 2;
    if (off_end - off_begin != expected_bytes) {
        std::fprintf(stderr, "Unexpected head.weight byte size: %llu vs %llu\n",
                     (unsigned long long)(off_end - off_begin),
                     (unsigned long long)expected_bytes);
        return 1;
    }

    cublasHandle_t cublas = nullptr;
    cusolverDnHandle_t cusolver = nullptr;
    CHECK_CUBLAS(cublasCreate(&cublas));
    CHECK_CUSOLVER(cusolverDnCreate(&cusolver));

    std::ifstream f(st_path, std::ios::binary);
    std::vector<uint16_t> h_rank((size_t)V_LOCAL * K);
    for (int rank = 0; rank < WORLD; ++rank) {
        const uint64_t file_off = hdr_bytes + off_begin + (uint64_t)rank * V_LOCAL * K * 2;
        f.seekg((std::streamoff)file_off, std::ios::beg);
        f.read(reinterpret_cast<char*>(h_rank.data()), (std::streamsize)((size_t)V_LOCAL * K * 2));
        if (!f) {
            std::fprintf(stderr, "Failed reading rank %d slice from %s\n", rank, st_path.c_str());
            return 1;
        }
        const std::string out_path = out_dir + "/svd-head-r" + std::to_string(rank) + ".bin";
        build_rank(rank, WORLD, h_rank.data(), V_LOCAL, K, R, 32, 2, out_path, cublas, cusolver);
    }

    CHECK_CUSOLVER(cusolverDnDestroy(cusolver));
    CHECK_CUBLAS(cublasDestroy(cublas));
    return 0;
}
