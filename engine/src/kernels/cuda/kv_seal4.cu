// src/kernels/cuda/kv_seal4.cu - Seal4/Seal2 Block-16 GPU codec & fused attention for CORE (sm_70-safe).
// Verbatim port of upstream q4lite/q4_sealkv_bw.cu (origin/main) on 2026-12-09, campaign
// qwen4-35b-16x256k-seal4 S4: namespace strata::q4lite -> strata::kernels, public fns renamed
// sealkv_* -> kv_seal4_*, internal kernels unchanged. Keep the math bit-identical to upstream.
#include "strata/kernels/kv_seal4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#else
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace strata::kernels {
namespace {

// Per-slot seal state table for the fused multi-slot kernels (passed by value: 10 x 16 pointers, < 4 KB params).
struct Seal4RunTab {
    int n_runs;
    uint8_t run_of_row[kSeal4MaxRows];
    const uint8_t* k_seal[kSeal4MaxRuns];
    const uint8_t* v_seal[kSeal4MaxRuns];
    const uint8_t* host_k_seal[kSeal4MaxRuns];
    const uint8_t* host_v_seal[kSeal4MaxRuns];
    const int32_t* page_table[kSeal4MaxRuns];
    const uint16_t* k_sink[kSeal4MaxRuns];
    const uint16_t* v_sink[kSeal4MaxRuns];
    const uint16_t* k_ring[kSeal4MaxRuns];
    const uint16_t* v_ring[kSeal4MaxRuns];
    const int32_t* sealed_until[kSeal4MaxRuns];
};

Seal4RunTab seal_tab_one(const KvSeal4State& st) {
    Seal4RunTab tab{};
    tab.n_runs = 1;
    tab.k_seal[0] = st.k_seal; tab.v_seal[0] = st.v_seal;
    tab.host_k_seal[0] = st.host_k_seal; tab.host_v_seal[0] = st.host_v_seal;
    tab.page_table[0] = st.page_table;
    tab.k_sink[0] = st.k_sink; tab.v_sink[0] = st.v_sink;
    tab.k_ring[0] = st.k_ring; tab.v_ring[0] = st.v_ring;
    tab.sealed_until[0] = st.sealed_until;
    return tab;
}

constexpr int kStepPos   = 0;
constexpr int kStepNKv   = 1;
constexpr int kStepWidth = 3;

__device__ __constant__ float c_lloyd2[4] = {-1.5104f, -0.4528f, 0.4528f, 1.5104f};
__device__ __constant__ float c_lloyd4[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};
// Midpoints between consecutive Lloyd-Max centroids for branchless/binary-search nearest-centroid quantization
__device__ __constant__ float c_mid2[3] = {-0.9816f, 0.0f, 0.9816f};
__device__ __constant__ float c_mid4[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
     0.0f,
     0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f
};

__device__ __forceinline__ float seal_sign(int d) {
    return (((static_cast<uint32_t>(d) * 0x9E3779B1u) >> 7) & 1u) ? -1.0f : 1.0f;
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float x) {
    return __half_as_ushort(__float2half_rn(x));
}
__device__ __forceinline__ float f16_bits_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

// Warp-register normalized FWHT-128: 32 lanes, lane l holds elements 4*l + {0,1,2,3}. Exact involution (H = H^T = H^-1).
__device__ __forceinline__ void warp_fwht128(float v[4], int lane) {
    { const float a = v[0], b = v[1]; v[0] = a + b; v[1] = a - b; }
    { const float a = v[2], b = v[3]; v[2] = a + b; v[3] = a - b; }
    { const float a = v[0], b = v[2]; v[0] = a + b; v[2] = a - b; }
    { const float a = v[1], b = v[3]; v[1] = a + b; v[3] = a - b; }
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool hi = (lane & mask) != 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o = __shfl_xor_sync(0xffffffffu, v[k], mask);
            v[k] = hi ? (o - v[k]) : (v[k] + o);
        }
    }
    constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128)
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= kNorm;
}

__device__ __forceinline__ uint32_t quant_lloyd2(float z) {
    uint32_t c = 0;
    c += (z >= c_mid2[0]);
    c += (z >= c_mid2[1]);
    c += (z >= c_mid2[2]);
    return c;
}

__device__ __forceinline__ uint32_t quant_lloyd4(float z) {
    // 4-step binary search over 15 sorted midpoints (exact nearest Lloyd-Max centroid)
    int lo = 0;
    if (z >= c_mid4[lo + 7]) lo += 8;
    if (z >= c_mid4[lo + 3]) lo += 4;
    if (z >= c_mid4[lo + 1]) lo += 2;
    if (z >= c_mid4[lo])     lo += 1;
    return static_cast<uint32_t>(lo);
}

__global__ void k_seal_reset(int32_t* sealed_until) {
    if (threadIdx.x == 0 && blockIdx.x == 0) *sealed_until = kSealSinkToks;
}

__global__ void k_seal_set_until(int32_t* sealed_until, int value) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int v = value < kSealSinkToks ? kSealSinkToks : (value & ~(kSealBlockToks - 1));
        *sealed_until = v;
    }
}

// Rewind the sealed boundary to an append's first position (see kv_seal4.hpp). Only ever lowers it, and
// never below the sink: blocks at or after the boundary are re-sealed from the ring by later appends.
__global__ void k_seal_rewind_host(int32_t* sealed_until, int pos0) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int reset = max(kSealSinkToks, pos0 & ~(kSealBlockToks - 1));
        if (reset < *sealed_until) *sealed_until = reset;
    }
}

__global__ void k_seal_rewind_dev(int32_t* sealed_until, const int32_t* __restrict__ steps, int step_stride) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int pos0 = steps[kStepPos];
        const int reset = max(kSealSinkToks, pos0 & ~(kSealBlockToks - 1));
        if (reset < *sealed_until) *sealed_until = reset;
    }
}

// One field write to whichever destinations exist (VRAM slot and/or host mirror). The encoded bytes are
// identical for both, so a streamed block is authoritative in exactly the same form in both places.
template <typename BlkT>
__device__ __forceinline__ void seal_put_scale(BlkT* d, uint16_t ms_h) { if (d) { d->mean_scale_f16 = ms_h; d->pad0 = 0; } }
template <typename BlkT>
__device__ __forceinline__ void seal_put_mean(BlkT* d, int idx, uint8_t v) { if (d) d->mean_q4[idx] = v; }
template <typename BlkT>
__device__ __forceinline__ void seal_put_std(BlkT* d, int idx, uint16_t v) { if (d) d->tok_std_f16[idx] = v; }
template <typename BlkT>
__device__ __forceinline__ void seal_put_code(BlkT* d, int idx, uint8_t v) { if (d) d->codes[idx] = v; }

// The VRAM-slot and host-mirror destinations of logical block `blk` (kvh, hf) of one pool. With no page
// table the slot is the block itself (fully resident, the upstream layout); a streamed block's slot comes
// from the residency map, and a non-resident block has no VRAM destination (host only, or neither).
template <typename BlkT>
__device__ __forceinline__ void seal_destinations(uint8_t* vram_pool, uint8_t* host_pool, const int32_t* page_table,
                                                  int blk, int nkv, int nhalf, int kvh, int hf, BlkT*& dst_vram, BlkT*& dst_host) {
    const int slot = page_table ? page_table[blk] : blk;
    dst_vram = (slot >= 0 && vram_pool) ? reinterpret_cast<BlkT*>(vram_pool) + ((size_t) slot * nkv + kvh) * nhalf + hf : nullptr;
    dst_host = host_pool ? reinterpret_cast<BlkT*>(host_pool) + ((size_t) blk * nkv + kvh) * nhalf + hf : nullptr;
}

// Write sink [0..127] and/or ring [max(pos0, end-256)..end) for host-known prefill range [pos0, pos0+N).
// The host_* mirrors (streamed states) receive the same fp16 values; null when fully resident.
__global__ void k_seal_write_sink_host(uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                                       uint16_t* __restrict__ hk_sink, uint16_t* __restrict__ hv_sink,
                                       const float* __restrict__ k, const float* __restrict__ v,
                                       int N, int pos0, int nkv, int hd) {
    const int n_sink = min(N, kSealSinkToks - pos0);
    if (n_sink <= 0) return;
    const size_t total = static_cast<size_t>(n_sink) * nkv * hd;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t t = i / w;
    const size_t r = i - t * w;
    const size_t dst = static_cast<size_t>(pos0 + static_cast<int>(t)) * w + r;
    const uint16_t kh = f32_to_f16_bits(k[i]);
    const uint16_t vh = f32_to_f16_bits(v[i]);
    k_sink[dst] = kh;
    v_sink[dst] = vh;
    if (hk_sink) hk_sink[dst] = kh;
    if (hv_sink) hv_sink[dst] = vh;
}

__global__ void k_seal_write_ring_host(uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                       uint16_t* __restrict__ hk_ring, uint16_t* __restrict__ hv_ring,
                                       const float* __restrict__ k, const float* __restrict__ v,
                                       int N, int pos0, int start_t, int nkv, int hd) {
    const int cnt = N - start_t;
    if (cnt <= 0) return;
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t total = static_cast<size_t>(cnt) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const size_t dt = i / w;
    const size_t r = i - dt * w;
    const int t = start_t + static_cast<int>(dt);
    const int c = pos0 + t;
    const size_t dst = static_cast<size_t>(c & (kSealRingToks - 1)) * w + r;
    const size_t src = static_cast<size_t>(t) * w + r;
    const uint16_t kh = f32_to_f16_bits(k[src]);
    const uint16_t vh = f32_to_f16_bits(v[src]);
    k_ring[dst] = kh;
    v_ring[dst] = vh;
    if (hk_ring) hk_ring[dst] = kh;
    if (hv_ring) hv_ring[dst] = vh;
}

// Seal a contiguous range of 16-token blocks [blk_begin, blk_end) during host prefill.
// Grid: (blk_end - blk_begin, nkv * nhalf * 2) where blockIdx.y encodes (is_v, kvh, hf).
// Block: 512 threads (16 warps = 16 tokens in the block).
template <int BITS>
__global__ void __launch_bounds__(512)
k_seal_encode_host(uint8_t* __restrict__ k_seal, uint8_t* __restrict__ v_seal,
                   uint8_t* __restrict__ host_k_seal, uint8_t* __restrict__ host_v_seal,
                   const int32_t* __restrict__ page_table,
                   const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                   const float* __restrict__ k_in, const float* __restrict__ v_in,
                   const int32_t* __restrict__ sealed_until,
                   int blk_begin, int pos0, int N, int nkv, int hd) {
    const int nhalf = hd / 128;
    const int blk = blk_begin + static_cast<int>(blockIdx.x);
    // Already sealed (the overlap block of a forward chunk, or everything below a rewind boundary the
    // append head already lowered): its bytes stand and must not be touched from possibly-stale ring data.
    if (sealed_until && (blk << 4) < *sealed_until) return;
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;   // token sub-index 0..15
    const int lane = tid & 31;   // 4 dims: 4*lane + 0..3
    const int c    = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * hd;

    float v[4];
    const float* in_ptr = is_v ? v_in : k_in;
    const uint16_t* ring_ptr = is_v ? v_ring : k_ring;
    if (c >= pos0 && c < pos0 + N) {
        const float* src = in_ptr + static_cast<size_t>(c - pos0) * w + kvh * hd + hf * 128 + lane * 4;
        const float4 f4 = *reinterpret_cast<const float4*>(src);
        v[0] = f4.x; v[1] = f4.y; v[2] = f4.z; v[3] = f4.w;
    } else {
        const uint16_t* src = ring_ptr + static_cast<size_t>(c & (kSealRingToks - 1)) * w + kvh * hd + hf * 128 + lane * 4;
        v[0] = f16_bits_to_f32(src[0]);
        v[1] = f16_bits_to_f32(src[1]);
        v[2] = f16_bits_to_f32(src[2]);
        v[3] = f16_bits_to_f32(src[3]);
    }

#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= seal_sign(lane * 4 + k);
    warp_fwht128(v, lane);

    __shared__ float sm_rot[16][128];
    __shared__ float sm_mu[128];
    __shared__ float sm_max[4];
    __shared__ float sm_mean_scale;

    sm_rot[warp][lane * 4 + 0] = v[0];
    sm_rot[warp][lane * 4 + 1] = v[1];
    sm_rot[warp][lane * 4 + 2] = v[2];
    sm_rot[warp][lane * 4 + 3] = v[3];
    __syncthreads();

    // First 128 threads compute per-channel mean across the 16 tokens
    float mu_d = 0.0f;
    if (tid < 128) {
#pragma unroll
        for (int t = 0; t < 16; ++t) mu_d += sm_rot[t][tid];
        mu_d *= (1.0f / 16.0f);
        sm_mu[tid] = mu_d;
        float am = fabsf(mu_d);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if ((tid & 31) == 0) sm_max[tid >> 5] = am;
    }
    __syncthreads();

    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    BlkT *dst_vram, *dst_host;
    seal_destinations<BlkT>(is_v ? v_seal : k_seal, is_v ? host_v_seal : host_k_seal, page_table, blk, nkv, nhalf, kvh, hf, dst_vram, dst_host);

    if (tid == 0) {
        const float max_abs = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
        const uint16_t ms_h = f32_to_f16_bits(ms);
        seal_put_scale(dst_vram, ms_h);
        seal_put_scale(dst_host, ms_h);
        sm_mean_scale = f16_bits_to_f32(ms_h);  // decode using the exact stored FP16 mean_scale!
    }
    __syncthreads();

    if (tid < 64) {
        const float ms = sm_mean_scale;
        const float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 1] * inv_ms + 7.5f))));
        seal_put_mean(dst_vram, tid, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_mean(dst_host, tid, static_cast<uint8_t>(q0 | (q1 << 4)));
        sm_mu[tid * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms;
        sm_mu[tid * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms;
    }
    __syncthreads();

    // Warp `warp` quantizes token `warp`'s residual using the reconstructed mu_hat
    float res[4];
    float var = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        res[k] = v[k] - sm_mu[lane * 4 + k];
        var += res[k] * res[k];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    const float std_v = sqrtf(var * (1.0f / 128.0f));
    const uint16_t std_h = f32_to_f16_bits(std_v);
    if (lane == 0) { seal_put_std(dst_vram, warp, std_h); seal_put_std(dst_host, warp, std_h); }
    const float std_q = f16_bits_to_f32(std_h);
    const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;

    if constexpr (BITS == 4) {
        const uint32_t q0 = quant_lloyd4(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd4(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd4(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd4(res[3] * inv_std);
        seal_put_code(dst_vram, warp * 64 + lane * 2 + 0, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_code(dst_host, warp * 64 + lane * 2 + 0, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_code(dst_vram, warp * 64 + lane * 2 + 1, static_cast<uint8_t>(q2 | (q3 << 4)));
        seal_put_code(dst_host, warp * 64 + lane * 2 + 1, static_cast<uint8_t>(q2 | (q3 << 4)));
    } else {
        const uint32_t q0 = quant_lloyd2(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd2(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd2(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd2(res[3] * inv_std);
        seal_put_code(dst_vram, warp * 32 + lane, static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)));
        seal_put_code(dst_host, warp * 32 + lane, static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)));
    }
}

__global__ void k_seal_advance_until(int32_t* sealed_until, int target) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        if (target > *sealed_until) *sealed_until = target;
    }
}

// Graph-capturable device-position append for n <= 16 tokens (writes sink if < 128 and always writes ring;
// the host_* mirrors receive the same values on streamed states)
__device__ __forceinline__ void seal_append_write_body(uint16_t* __restrict__ k_sink, uint16_t* __restrict__ v_sink,
                                        uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring,
                                        uint16_t* __restrict__ hk_sink, uint16_t* __restrict__ hv_sink,
                                        uint16_t* __restrict__ hk_ring, uint16_t* __restrict__ hv_ring,
                                        const float* __restrict__ k, const float* __restrict__ v,
                                        int n, const int32_t* __restrict__ steps, int step_stride, int nkv, int hd,
                                        int32_t* sealed_until) {
    // S9: the rewind fused in (was its own 1-thread launch per append; the encoder kernel that reads
    // sealed_until launches after this one on the same stream, so the lower is visible in time).
    if (sealed_until && threadIdx.x == 0 && blockIdx.x == 0) {
        const int pos0 = steps[kStepPos];
        const int reset = max(kSealSinkToks, pos0 & ~(kSealBlockToks - 1));
        if (reset < *sealed_until) *sealed_until = reset;
    }
    const size_t w = static_cast<size_t>(nkv) * hd;
    const size_t total = static_cast<size_t>(n) * w;
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int t = static_cast<int>(i / w);
    const size_t r = i - static_cast<size_t>(t) * w;
    const int c = steps[t * step_stride + kStepPos];
    if (c < 0) return;
    const uint16_t kh = f32_to_f16_bits(k[i]);
    const uint16_t vh = f32_to_f16_bits(v[i]);
    if (c < kSealSinkToks) {
        k_sink[static_cast<size_t>(c) * w + r] = kh;
        v_sink[static_cast<size_t>(c) * w + r] = vh;
        if (hk_sink) hk_sink[static_cast<size_t>(c) * w + r] = kh;
        if (hv_sink) hv_sink[static_cast<size_t>(c) * w + r] = vh;
    }
    const size_t ridx = static_cast<size_t>(c & (kSealRingToks - 1)) * w + r;
    k_ring[ridx] = kh;
    v_ring[ridx] = vh;
    if (hk_ring) hk_ring[ridx] = kh;
    if (hv_ring) hv_ring[ridx] = vh;
}

// Graph-capturable seal step after device-position append: checks if (end - 32) & ~15 > *sealed_until,
// seals at most 2 blocks (for n <= 16, at most 1 block crosses a 16-token boundary, 2 for safety) from ring!
// Grid: (2, nkv * nhalf * 2), Block: 512 threads.
template <int BITS>
__device__ __forceinline__ void
seal_encode_body(uint8_t* __restrict__ k_seal, uint8_t* __restrict__ v_seal,
                       uint8_t* __restrict__ host_k_seal, uint8_t* __restrict__ host_v_seal,
                       const int32_t* __restrict__ page_table,
                       const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                       const int32_t* __restrict__ sealed_until,
                       const int32_t* __restrict__ steps, int step_stride, int n, int nkv, int hd) {
    const int end_pos = steps[(n - 1) * step_stride + kStepPos] + 1;
    const int target = max(kSealSinkToks, (end_pos - kSealLagToks) & ~(kSealBlockToks - 1));
    const int cur = *sealed_until;
    const int blk = (cur >> 4) + static_cast<int>(blockIdx.x);
    if ((blk + 1) * kSealBlockToks > target) return;

    const int nhalf = hd / 128;
    const int y = static_cast<int>(blockIdx.y);
    const int is_v = y / (nkv * nhalf);
    const int rem  = y - is_v * (nkv * nhalf);
    const int kvh  = rem / nhalf;
    const int hf   = rem - kvh * nhalf;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c    = blk * kSealBlockToks + warp;
    const size_t w = static_cast<size_t>(nkv) * hd;

    const uint16_t* ring_ptr = is_v ? v_ring : k_ring;
    const uint16_t* src = ring_ptr + static_cast<size_t>(c & (kSealRingToks - 1)) * w + kvh * hd + hf * 128 + lane * 4;
    float v[4];
    v[0] = f16_bits_to_f32(src[0]);
    v[1] = f16_bits_to_f32(src[1]);
    v[2] = f16_bits_to_f32(src[2]);
    v[3] = f16_bits_to_f32(src[3]);
#pragma unroll
    for (int k = 0; k < 4; ++k) v[k] *= seal_sign(lane * 4 + k);
    warp_fwht128(v, lane);

    __shared__ float sm_rot[16][128];
    __shared__ float sm_mu[128];
    __shared__ float sm_max[4];
    __shared__ float sm_mean_scale;

    sm_rot[warp][lane * 4 + 0] = v[0];
    sm_rot[warp][lane * 4 + 1] = v[1];
    sm_rot[warp][lane * 4 + 2] = v[2];
    sm_rot[warp][lane * 4 + 3] = v[3];
    __syncthreads();

    if (tid < 128) {
        float mu_d = 0.0f;
#pragma unroll
        for (int t = 0; t < 16; ++t) mu_d += sm_rot[t][tid];
        mu_d *= (1.0f / 16.0f);
        sm_mu[tid] = mu_d;
        float am = fabsf(mu_d);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        if ((tid & 31) == 0) sm_max[tid >> 5] = am;
    }
    __syncthreads();

    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    BlkT *dst_vram, *dst_host;
    seal_destinations<BlkT>(is_v ? v_seal : k_seal, is_v ? host_v_seal : host_k_seal, page_table, blk, nkv, nhalf, kvh, hf, dst_vram, dst_host);

    if (tid == 0) {
        const float max_abs = fmaxf(fmaxf(sm_max[0], sm_max[1]), fmaxf(sm_max[2], sm_max[3]));
        const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
        const uint16_t ms_h = f32_to_f16_bits(ms);
        seal_put_scale(dst_vram, ms_h);
        seal_put_scale(dst_host, ms_h);
        sm_mean_scale = f16_bits_to_f32(ms_h);
    }
    __syncthreads();

    if (tid < 64) {
        const float ms = sm_mean_scale;
        const float inv_ms = (ms > 0.0f) ? (1.0f / ms) : 0.0f;
        const int q0 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 0] * inv_ms + 7.5f))));
        const int q1 = max(0, min(15, static_cast<int>(rintf(sm_mu[tid * 2 + 1] * inv_ms + 7.5f))));
        seal_put_mean(dst_vram, tid, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_mean(dst_host, tid, static_cast<uint8_t>(q0 | (q1 << 4)));
        sm_mu[tid * 2 + 0] = (static_cast<float>(q0) - 7.5f) * ms;
        sm_mu[tid * 2 + 1] = (static_cast<float>(q1) - 7.5f) * ms;
    }
    __syncthreads();

    float res[4];
    float var = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        res[k] = v[k] - sm_mu[lane * 4 + k];
        var += res[k] * res[k];
    }
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) var += __shfl_xor_sync(0xffffffffu, var, off);
    const float std_v = sqrtf(var * (1.0f / 128.0f));
    const uint16_t std_h = f32_to_f16_bits(std_v);
    if (lane == 0) { seal_put_std(dst_vram, warp, std_h); seal_put_std(dst_host, warp, std_h); }
    const float std_q = f16_bits_to_f32(std_h);
    const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;

    if constexpr (BITS == 4) {
        const uint32_t q0 = quant_lloyd4(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd4(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd4(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd4(res[3] * inv_std);
        seal_put_code(dst_vram, warp * 64 + lane * 2 + 0, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_code(dst_host, warp * 64 + lane * 2 + 0, static_cast<uint8_t>(q0 | (q1 << 4)));
        seal_put_code(dst_vram, warp * 64 + lane * 2 + 1, static_cast<uint8_t>(q2 | (q3 << 4)));
        seal_put_code(dst_host, warp * 64 + lane * 2 + 1, static_cast<uint8_t>(q2 | (q3 << 4)));
    } else {
        const uint32_t q0 = quant_lloyd2(res[0] * inv_std);
        const uint32_t q1 = quant_lloyd2(res[1] * inv_std);
        const uint32_t q2 = quant_lloyd2(res[2] * inv_std);
        const uint32_t q3 = quant_lloyd2(res[3] * inv_std);
        seal_put_code(dst_vram, warp * 32 + lane, static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)));
        seal_put_code(dst_host, warp * 32 + lane, static_cast<uint8_t>(q0 | (q1 << 2) | (q2 << 4) | (q3 << 6)));
    }
}

// Single-state kernels (bodies above) and the multi-run variants: one launch covers every slot-run of a
// batched append (grid.y / grid.z / thread = run) instead of 3 launches per slot per layer.
__global__ void k_seal_append_dev_write(uint16_t* k_sink, uint16_t* v_sink, uint16_t* k_ring, uint16_t* v_ring,
                                        uint16_t* hk_sink, uint16_t* hv_sink, uint16_t* hk_ring, uint16_t* hv_ring,
                                        const float* k, const float* v, int n, const int32_t* steps, int step_stride,
                                        int nkv, int hd, int32_t* sealed_until) {
    seal_append_write_body(k_sink, v_sink, k_ring, v_ring, hk_sink, hv_sink, hk_ring, hv_ring, k, v, n, steps, step_stride,
                           nkv, hd, sealed_until);
}

template <int BITS>
__global__ void __launch_bounds__(512)
k_seal_encode_dev_step(uint8_t* k_seal, uint8_t* v_seal, uint8_t* host_k_seal, uint8_t* host_v_seal, const int32_t* page_table,
                       const uint16_t* k_ring, const uint16_t* v_ring, const int32_t* sealed_until,
                       const int32_t* steps, int step_stride, int n, int nkv, int hd) {
    seal_encode_body<BITS>(k_seal, v_seal, host_k_seal, host_v_seal, page_table, k_ring, v_ring, sealed_until, steps,
                           step_stride, n, nkv, hd);
}

struct Seal4AppendTab {
    int n_runs;
    int row0[kSeal4MaxRuns];
    int n[kSeal4MaxRuns];
    uint8_t* k_seal[kSeal4MaxRuns]; uint8_t* v_seal[kSeal4MaxRuns];
    uint8_t* host_k_seal[kSeal4MaxRuns]; uint8_t* host_v_seal[kSeal4MaxRuns];
    const int32_t* page_table[kSeal4MaxRuns];
    uint16_t* k_sink[kSeal4MaxRuns]; uint16_t* v_sink[kSeal4MaxRuns];
    uint16_t* k_ring[kSeal4MaxRuns]; uint16_t* v_ring[kSeal4MaxRuns];
    uint16_t* hk_sink[kSeal4MaxRuns]; uint16_t* hv_sink[kSeal4MaxRuns];
    uint16_t* hk_ring[kSeal4MaxRuns]; uint16_t* hv_ring[kSeal4MaxRuns];
    int32_t* sealed_until[kSeal4MaxRuns];
};

__global__ void k_seal_append_runs_write(const Seal4AppendTab tab, const float* k, const float* v, const int32_t* steps,
                                         int step_stride, int nkv, int hd) {
    const int r = static_cast<int>(blockIdx.y);
    const size_t w = static_cast<size_t>(nkv) * hd;
    const int row0 = tab.row0[r];
    seal_append_write_body(tab.k_sink[r], tab.v_sink[r], tab.k_ring[r], tab.v_ring[r], tab.hk_sink[r], tab.hv_sink[r],
                           tab.hk_ring[r], tab.hv_ring[r], k + row0 * w, v + row0 * w, tab.n[r],
                           steps + row0 * step_stride, step_stride, nkv, hd, tab.sealed_until[r]);
}

template <int BITS>
__global__ void __launch_bounds__(512)
k_seal_encode_runs(const Seal4AppendTab tab, const int32_t* steps, int step_stride, int nkv, int hd) {
    const int r = static_cast<int>(blockIdx.z);
    seal_encode_body<BITS>(tab.k_seal[r], tab.v_seal[r], tab.host_k_seal[r], tab.host_v_seal[r], tab.page_table[r],
                           tab.k_ring[r], tab.v_ring[r], tab.sealed_until[r], steps + tab.row0[r] * step_stride,
                           step_stride, tab.n[r], nkv, hd);
}

__global__ void k_seal_advance_runs(const Seal4AppendTab tab, const int32_t* steps, int step_stride) {
    const int r = static_cast<int>(threadIdx.x);
    if (r >= tab.n_runs) return;
    const int32_t* st = steps + tab.row0[r] * step_stride;
    const int end_pos = st[(tab.n[r] - 1) * step_stride + kStepPos] + 1;
    const int target = max(kSealSinkToks, (end_pos - kSealLagToks) & ~(kSealBlockToks - 1));
    int32_t* su = tab.sealed_until[r];
    const int cur = *su;
    const int next = min(target, cur + 2 * kSealBlockToks);
    if (next > cur) *su = next;
}

__global__ void k_seal_advance_dev(int32_t* sealed_until, const int32_t* steps, int step_stride, int n) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int end_pos = steps[(n - 1) * step_stride + kStepPos] + 1;
        const int target = max(kSealSinkToks, (end_pos - kSealLagToks) & ~(kSealBlockToks - 1));
        const int cur = *sealed_until;
        const int next = min(target, cur + 2 * kSealBlockToks);
        if (next > cur) *sealed_until = next;
    }
}

// Reconstruct 4 rotated dims for lane `lane` of token `sub` (0..15) from a SealBlock<BITS>
template <int BITS>
__device__ __forceinline__ void decode_seal_lane4(const void* blk_ptr, int sub, int lane, float out[4]) {
    using BlkT = typename std::conditional<BITS == 2, SealBlock2, SealBlock4>::type;
    const BlkT* blk = reinterpret_cast<const BlkT*>(blk_ptr);
    const float ms = f16_bits_to_f32(blk->mean_scale_f16);
    const float st = f16_bits_to_f32(blk->tok_std_f16[sub]);
    const uint8_t m01 = blk->mean_q4[lane * 2 + 0];
    const uint8_t m23 = blk->mean_q4[lane * 2 + 1];
    const float mu0 = (static_cast<float>(m01 & 0x0Fu) - 7.5f) * ms;
    const float mu1 = (static_cast<float>(m01 >> 4) - 7.5f) * ms;
    const float mu2 = (static_cast<float>(m23 & 0x0Fu) - 7.5f) * ms;
    const float mu3 = (static_cast<float>(m23 >> 4) - 7.5f) * ms;
    if constexpr (BITS == 4) {
        const uint8_t b01 = blk->codes[sub * 64 + lane * 2 + 0];
        const uint8_t b23 = blk->codes[sub * 64 + lane * 2 + 1];
        out[0] = fmaf(st, c_lloyd4[b01 & 0x0Fu], mu0);
        out[1] = fmaf(st, c_lloyd4[b01 >> 4],    mu1);
        out[2] = fmaf(st, c_lloyd4[b23 & 0x0Fu], mu2);
        out[3] = fmaf(st, c_lloyd4[b23 >> 4],    mu3);
    } else {
        const uint8_t b = blk->codes[sub * 32 + lane];
        out[0] = fmaf(st, c_lloyd2[(b >> 0) & 3u], mu0);
        out[1] = fmaf(st, c_lloyd2[(b >> 2) & 3u], mu1);
        out[2] = fmaf(st, c_lloyd2[(b >> 4) & 3u], mu2);
        out[3] = fmaf(st, c_lloyd2[(b >> 6) & 3u], mu3);
    }
}

// Fused SealKV QSA Attention Kernel for hd == 256 (2 x 128-dim halves).
// Grid: (nh * n_splits, N). Block: 128 threads (4 warps cooperatively split the selected tokens).
// If n_splits == 1: writes final out[t * nh * 256 + h * 256 + d] directly!
// If n_splits > 1: writes (m, l, acc[256]) into scratch[((t * nh + h) * n_splits + s) * 258] for k_seal_attn_merge!
template <int BITS, bool SPLIT>
__global__ void __launch_bounds__(128)
k_seal_attn_256(const uint8_t* __restrict__ k_seal, const uint8_t* __restrict__ v_seal,
                const uint8_t* __restrict__ host_k_seal, const uint8_t* __restrict__ host_v_seal,
                const int32_t* __restrict__ page_table,
                const uint16_t* __restrict__ k_sink, const uint16_t* __restrict__ v_sink,
                const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                const int32_t* __restrict__ sealed_until,
                const float* __restrict__ q_all, const int32_t* __restrict__ sel_ids,
                const int32_t* __restrict__ steps, int step_stride, int cap,
                int nh, int nkv, int n_splits, float* __restrict__ scratch, float* __restrict__ out) {
    constexpr int HD = 256;
    const int t = static_cast<int>(blockIdx.y);
    const int hs = static_cast<int>(blockIdx.x);
    const int h = SPLIT ? (hs / n_splits) : hs;
    const int sp = SPLIT ? (hs - h * n_splits) : 0;
    const int kvh = h / (nh / nkv);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_kv  = steps[t * step_stride + kStepNKv];
    const int width = steps[t * step_stride + kStepWidth];
    const int su    = *sealed_until;
    const int32_t* ids = sel_ids + static_cast<size_t>(t) * cap;

    // Load unrotated q[2][4] and compute rotated qr[2][4] = H * D * q ONCE per warp
    const float* q_ptr = q_all + (static_cast<size_t>(t) * nh + h) * HD;
    float q[2][4], qr[2][4];
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        const float4 f4 = *reinterpret_cast<const float4*>(q_ptr + hf * 128 + lane * 4);
        q[hf][0] = f4.x; q[hf][1] = f4.y; q[hf][2] = f4.z; q[hf][3] = f4.w;
#pragma unroll
        for (int k = 0; k < 4; ++k) qr[hf][k] = q[hf][k] * seal_sign(lane * 4 + k);
        warp_fwht128(qr[hf], lane);
    }

    float acc_u[2][4] = {};
    float acc_s[2][4] = {};
    float m = -1e30f;
    float l = 0.0f;

    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const size_t kv_stride = static_cast<size_t>(nkv) * HD;
    constexpr size_t kBlkBytes = (BITS == 2) ? sizeof(SealBlock2) : sizeof(SealBlock4);

    // Divide [0, width) across (n_splits * 4) warps
    const int total_warps = n_splits * 4;
    const int global_warp = sp * 4 + warp;

    for (int idx = global_warp; idx < width; idx += total_warps) {
        const int c = ids[idx];
        if (c < 0 || c >= n_kv) continue;

        float dot = 0.0f;
        const bool is_sink = (c < kSealSinkToks);
        const bool is_sealed = (!is_sink && c < su);

        if (is_sealed) {
            // Residency indirection: the 16-token block's VRAM slot from the page table (identity when
            // there is none); a block the resolve did not bring in (slot < 0) is read from the host
            // mirror instead (device-mapped, slower but correct), and with neither it decodes as zero.
            const int blk16 = c >> 4;
            const int slot = page_table ? page_table[blk16] : blk16;
            const uint8_t* kpool = (slot >= 0) ? k_seal : host_k_seal;
            const size_t blk_base = (static_cast<size_t>(slot >= 0 ? slot : blk16) * nkv + kvh) * 2;
            const int sub = c & 15;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float kr[4] = {};
                if (kpool) decode_seal_lane4<BITS>(kpool + (blk_base + hf) * kBlkBytes, sub, lane, kr);
                dot += qr[hf][0] * kr[0] + qr[hf][1] * kr[1] + qr[hf][2] * kr[2] + qr[hf][3] * kr[3];
            }
        } else {
            const uint16_t* ksrc = (is_sink ? k_sink : k_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* p = ksrc + hf * 128 + lane * 4;
                dot += q[hf][0] * f16_bits_to_f32(p[0]) + q[hf][1] * f16_bits_to_f32(p[1]) +
                       q[hf][2] * f16_bits_to_f32(p[2]) + q[hf][3] * f16_bits_to_f32(p[3]);
            }
        }
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
        dot *= kScale;

        const float m_new = fmaxf(m, dot);
        const float alpha = (l > 0.0f) ? __expf(m - m_new) : 0.0f;
        const float p = __expf(dot - m_new);
        l = l * alpha + p;
        m = m_new;

        // alpha is warp-uniform (dot is warp-reduced); when this token does not raise the max the
        // rescale is exactly 1.0f and the 16 multiplies are dead (the common case once m settles).
        if (alpha != 1.0f) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    acc_u[hf][k] *= alpha;
                    acc_s[hf][k] *= alpha;
                }
            }
        }

        if (is_sealed) {
            const int blk16 = c >> 4;
            const int slot = page_table ? page_table[blk16] : blk16;
            const uint8_t* vpool = (slot >= 0) ? v_seal : host_v_seal;
            const size_t blk_base = (static_cast<size_t>(slot >= 0 ? slot : blk16) * nkv + kvh) * 2;
            const int sub = c & 15;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                float vr[4] = {};
                if (vpool) decode_seal_lane4<BITS>(vpool + (blk_base + hf) * kBlkBytes, sub, lane, vr);
#pragma unroll
                for (int k = 0; k < 4; ++k) acc_s[hf][k] = fmaf(p, vr[k], acc_s[hf][k]);
            }
        } else {
            const uint16_t* vsrc = (is_sink ? v_sink : v_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* vp = vsrc + hf * 128 + lane * 4;
#pragma unroll
                for (int k = 0; k < 4; ++k) acc_u[hf][k] = fmaf(p, f16_bits_to_f32(vp[k]), acc_u[hf][k]);
            }
        }
    }

    // Unrotate accumulated sealed value sum ONCE per warp and combine with unsealed sum
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
        warp_fwht128(acc_s[hf], lane);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc_u[hf][k] += acc_s[hf][k] * seal_sign(lane * 4 + k);
        }
    }

    // Reduce across the 4 warps in this CTA via shared memory
    __shared__ float sm_m[4];
    __shared__ float sm_l[4];
    __shared__ float sm_acc[4][HD];

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
#pragma unroll
    for (int hf = 0; hf < 2; ++hf) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sm_acc[warp][hf * 128 + lane * 4 + k] = acc_u[hf][k];
        }
    }
    __syncthreads();

    // 128 threads merge 256 dims (2 dims per thread)
    const float m0 = sm_m[0], m1 = sm_m[1], m2 = sm_m[2], m3 = sm_m[3];
    const float l0 = sm_l[0], l1 = sm_l[1], l2 = sm_l[2], l3 = sm_l[3];
    const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
    const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
    const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
    const float w2 = (l2 > 0.0f) ? __expf(m2 - gm) : 0.0f;
    const float w3 = (l3 > 0.0f) ? __expf(m3 - gm) : 0.0f;
    const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;

    if constexpr (!SPLIT) {
        const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        float* o = out + (static_cast<size_t>(t) * nh + h) * HD;
        for (int d = tid; d < HD; d += 128) {
            const float val = sm_acc[0][d] * w0 + sm_acc[1][d] * w1 + sm_acc[2][d] * w2 + sm_acc[3][d] * w3;
            o[d] = val * inv_l;
        }
    } else {
        float* dst = scratch + ((static_cast<size_t>(t) * nh + h) * n_splits + sp) * (HD + 2);
        if (tid == 0) {
            dst[0] = gm;
            dst[1] = gl;
        }
        for (int d = tid; d < HD; d += 128) {
            dst[2 + d] = sm_acc[0][d] * w0 + sm_acc[1][d] * w1 + sm_acc[2][d] * w2 + sm_acc[3][d] * w3;
        }
    }
}

// GQA-grouped twin of k_seal_attn_256: one CTA serves G query heads that share one kv head, so each
// sealed K/V block is decoded ONCE per warp and dotted/accumulated against all G heads (the per-head
// kernel re-decodes the same block group times - at NH=16/NKV=2 that is 8x redundant dequant+loads).
// Accumulation is single-space: unsealed (sink/ring) V is sign+FWHT-rotated into the sealed space on
// the fly (linearity; FWHT is an involution, sign^2=1), so out = sign * FWHT(acc) at the end, exactly
// the per-head kernel's acc_u + sign*FWHT(acc_s). Same grid/scratchmerge contract otherwise.
// Grid: (nkv * (group/G) * (SPLIT ? n_splits : 1), N). hs decodes as ((kvh, sg), sp).
template <int BITS, bool SPLIT, int G>
__global__ void __launch_bounds__(128)
k_seal_attn_256_gqa(const Seal4RunTab tab,
                    const float* __restrict__ q_all, const int32_t* __restrict__ sel_ids,
                    const int32_t* __restrict__ steps, int step_stride, int cap,
                    int nh, int nkv, int n_splits, size_t scratch_row, float* __restrict__ scratch, float* __restrict__ out) {
    constexpr int HD = 256;
    const int t = static_cast<int>(blockIdx.y);
    // Multi-slot fusion (orchestrator, 2026-12-09): every batch row reads its own slot's seal state from the
    // run table, so all slots' rows attend in ONE launch (was one launch + merge per slot per layer).
    const int run = (tab.n_runs == 1) ? 0 : static_cast<int>(tab.run_of_row[t]);
    const uint8_t* __restrict__ k_seal = tab.k_seal[run];
    const uint8_t* __restrict__ v_seal = tab.v_seal[run];
    const uint8_t* __restrict__ host_k_seal = tab.host_k_seal[run];
    const uint8_t* __restrict__ host_v_seal = tab.host_v_seal[run];
    const int32_t* __restrict__ page_table = tab.page_table[run];
    const uint16_t* __restrict__ k_sink = tab.k_sink[run];
    const uint16_t* __restrict__ v_sink = tab.v_sink[run];
    const uint16_t* __restrict__ k_ring = tab.k_ring[run];
    const uint16_t* __restrict__ v_ring = tab.v_ring[run];
    const int32_t* __restrict__ sealed_until = tab.sealed_until[run];
    const int hs = static_cast<int>(blockIdx.x);
    const int group = nh / nkv;
    const int subg = group / G;
    int tmp = hs;
    const int sp = SPLIT ? (tmp % n_splits) : 0;
    if (SPLIT) tmp /= n_splits;
    const int sg = tmp % subg;
    const int kvh = tmp / subg;
    const int h0 = kvh * group + sg * G;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int n_kv  = steps[t * step_stride + kStepNKv];
    const int width = steps[t * step_stride + kStepWidth];
    const int su    = *sealed_until;
    const int32_t* ids = sel_ids + static_cast<size_t>(t) * cap;

    // Rotated q per head in the group, once per warp (unrotated q is reloaded on the rare unsealed tokens).
    float qr[G][2][4];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const float* q_ptr = q_all + (static_cast<size_t>(t) * nh + (h0 + gi)) * HD;
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            const float4 f4 = *reinterpret_cast<const float4*>(q_ptr + hf * 128 + lane * 4);
            float qq[4] = {f4.x, f4.y, f4.z, f4.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) qr[gi][hf][k] = qq[k] * seal_sign(lane * 4 + k);
            warp_fwht128(qr[gi][hf], lane);
        }
    }

    float acc[G][2][4] = {};
    float m[G];
    float l[G];
#pragma unroll
    for (int gi = 0; gi < G; ++gi) { m[gi] = -1e30f; l[gi] = 0.0f; }

    constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    const size_t kv_stride = static_cast<size_t>(nkv) * HD;
    constexpr size_t kBlkBytes = (BITS == 2) ? sizeof(SealBlock2) : sizeof(SealBlock4);

    const int total_warps = (SPLIT ? n_splits : 1) * 4;
    const int global_warp = sp * 4 + warp;

    for (int idx = global_warp; idx < width; idx += total_warps) {
        const int c = ids[idx];
        if (c < 0 || c >= n_kv) continue;

        const bool is_sink = (c < kSealSinkToks);
        const bool is_sealed = (!is_sink && c < su);

        // Residency indirection once per token (shared by the K and V decodes below).
        const int blk16 = c >> 4;
        const int slot = is_sealed ? (page_table ? page_table[blk16] : blk16) : -1;
        const size_t blk_base = (static_cast<size_t>(slot >= 0 ? slot : blk16) * nkv + kvh) * 2;
        const int sub = c & 15;

        // K: decode (sealed) or gather (unsealed) once for the whole group.
        float kr[2][4] = {};
        if (is_sealed) {
            const uint8_t* kpool = (slot >= 0) ? k_seal : host_k_seal;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
                if (kpool) decode_seal_lane4<BITS>(kpool + (blk_base + hf) * kBlkBytes, sub, lane, kr[hf]);
        } else {
            const uint16_t* ksrc = (is_sink ? k_sink : k_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* p = ksrc + hf * 128 + lane * 4;
                kr[hf][0] = f16_bits_to_f32(p[0]); kr[hf][1] = f16_bits_to_f32(p[1]);
                kr[hf][2] = f16_bits_to_f32(p[2]); kr[hf][3] = f16_bits_to_f32(p[3]);
            }
        }

        float pv[G];
#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
            float dot = 0.0f;
            if (is_sealed) {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
                    dot += qr[gi][hf][0] * kr[hf][0] + qr[gi][hf][1] * kr[hf][1] +
                           qr[gi][hf][2] * kr[hf][2] + qr[gi][hf][3] * kr[hf][3];
            } else {
                const float* q_ptr = q_all + (static_cast<size_t>(t) * nh + (h0 + gi)) * HD;
#pragma unroll
                for (int hf = 0; hf < 2; ++hf) {
                    const float4 f4 = *reinterpret_cast<const float4*>(q_ptr + hf * 128 + lane * 4);
                    dot += f4.x * kr[hf][0] + f4.y * kr[hf][1] + f4.z * kr[hf][2] + f4.w * kr[hf][3];
                }
            }
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, off);
            dot *= kScale;

            const float m_new = fmaxf(m[gi], dot);
            const float alpha = (l[gi] > 0.0f) ? __expf(m[gi] - m_new) : 0.0f;
            pv[gi] = __expf(dot - m_new);
            l[gi] = l[gi] * alpha + pv[gi];
            m[gi] = m_new;
            if (alpha != 1.0f) {
#pragma unroll
                for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc[gi][hf][k] *= alpha;
            }
        }

        // V: decode/gather once; unsealed values are rotated into sealed space (see header comment).
        float vr[2][4] = {};
        if (is_sealed) {
            const uint8_t* vpool = (slot >= 0) ? v_seal : host_v_seal;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
                if (vpool) decode_seal_lane4<BITS>(vpool + (blk_base + hf) * kBlkBytes, sub, lane, vr[hf]);
        } else {
            const uint16_t* vsrc = (is_sink ? v_sink : v_ring) +
                                   static_cast<size_t>(is_sink ? c : (c & (kSealRingToks - 1))) * kv_stride + kvh * HD;
#pragma unroll
            for (int hf = 0; hf < 2; ++hf) {
                const uint16_t* p = vsrc + hf * 128 + lane * 4;
                vr[hf][0] = f16_bits_to_f32(p[0]); vr[hf][1] = f16_bits_to_f32(p[1]);
                vr[hf][2] = f16_bits_to_f32(p[2]); vr[hf][3] = f16_bits_to_f32(p[3]);
#pragma unroll
                for (int k = 0; k < 4; ++k) vr[hf][k] *= seal_sign(lane * 4 + k);
                warp_fwht128(vr[hf], lane);
            }
        }

#pragma unroll
        for (int gi = 0; gi < G; ++gi) {
#pragma unroll
            for (int hf = 0; hf < 2; ++hf)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[gi][hf][k] = fmaf(pv[gi], vr[hf][k], acc[gi][hf][k]);
        }
    }

    // Unrotate + sign once per head; then merge the 4 warps per head via shared memory.
    __shared__ float sm_m[G][4];
    __shared__ float sm_l[G][4];
    __shared__ float sm_acc[G][4][HD];

#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
#pragma unroll
        for (int hf = 0; hf < 2; ++hf) {
            warp_fwht128(acc[gi][hf], lane);
#pragma unroll
            for (int k = 0; k < 4; ++k) acc[gi][hf][k] *= seal_sign(lane * 4 + k);
        }
        if (lane == 0) { sm_m[gi][warp] = m[gi]; sm_l[gi][warp] = l[gi]; }
#pragma unroll
        for (int hf = 0; hf < 2; ++hf)
#pragma unroll
            for (int k = 0; k < 4; ++k) sm_acc[gi][warp][hf * 128 + lane * 4 + k] = acc[gi][hf][k];
    }
    __syncthreads();

#pragma unroll
    for (int gi = 0; gi < G; ++gi) {
        const float m0 = sm_m[gi][0], m1 = sm_m[gi][1], m2 = sm_m[gi][2], m3 = sm_m[gi][3];
        const float l0 = sm_l[gi][0], l1 = sm_l[gi][1], l2 = sm_l[gi][2], l3 = sm_l[gi][3];
        const float gm = fmaxf(fmaxf(m0, m1), fmaxf(m2, m3));
        const float w0 = (l0 > 0.0f) ? __expf(m0 - gm) : 0.0f;
        const float w1 = (l1 > 0.0f) ? __expf(m1 - gm) : 0.0f;
        const float w2 = (l2 > 0.0f) ? __expf(m2 - gm) : 0.0f;
        const float w3 = (l3 > 0.0f) ? __expf(m3 - gm) : 0.0f;
        const float gl = l0 * w0 + l1 * w1 + l2 * w2 + l3 * w3;
        const int h = h0 + gi;
        if constexpr (!SPLIT) {
            const float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
            float* o = out + (static_cast<size_t>(t) * nh + h) * HD;
            for (int d = tid; d < HD; d += 128) {
                const float val = sm_acc[gi][0][d] * w0 + sm_acc[gi][1][d] * w1 + sm_acc[gi][2][d] * w2 + sm_acc[gi][3][d] * w3;
                o[d] = val * inv_l;
            }
        } else {
            float* dst = scratch + static_cast<size_t>(t) * scratch_row + (static_cast<size_t>(h) * n_splits + sp) * (HD + 2);
            if (tid == 0) {
                dst[0] = gm;
                dst[1] = gl;
            }
            for (int d = tid; d < HD; d += 128) {
                dst[2 + d] = sm_acc[gi][0][d] * w0 + sm_acc[gi][1][d] * w1 + sm_acc[gi][2][d] * w2 + sm_acc[gi][3][d] * w3;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
k_seal_attn_merge_256(const float* __restrict__ scratch, int nh, int n_splits, size_t scratch_row, float* __restrict__ out) {
    constexpr int HD = 256;
    const int t = static_cast<int>(blockIdx.y);
    const int h = static_cast<int>(blockIdx.x);
    const int d = threadIdx.x;

    const float* base = scratch + static_cast<size_t>(t) * scratch_row + static_cast<size_t>(h) * n_splits * (HD + 2);
    float gm = -1e30f;
    for (int s = 0; s < n_splits; ++s) {
        const float ls = base[s * (HD + 2) + 1];
        if (ls > 0.0f) gm = fmaxf(gm, base[s * (HD + 2) + 0]);
    }
    float gl = 0.0f;
    float sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = base[s * (HD + 2) + 0];
        const float ls = base[s * (HD + 2) + 1];
        if (ls > 0.0f) {
            const float ws = __expf(ms - gm);
            gl += ls * ws;
            sum = fmaf(base[s * (HD + 2) + 2 + d], ws, sum);
        }
    }
    out[(static_cast<size_t>(t) * nh + h) * HD + d] = (gl > 0.0f) ? (sum / gl) : 0.0f;
}

}  // namespace

void kv_seal4_assign_aux(KvSeal4State& out, uint8_t* k_pool, uint8_t* v_pool, void* aux_base, int nkv, int hd, int bits) {
    out.k_seal = k_pool;
    out.v_seal = v_pool;
    out.bits = (bits == 2) ? 2 : 4;
    auto al16 = [](size_t x) { return (x + 15) & ~size_t(15); };
    const size_t sink_one = al16(static_cast<size_t>(kSealSinkToks) * nkv * hd * 2);
    const size_t ring_one = al16(static_cast<size_t>(kSealRingToks) * nkv * hd * 2);
    uint8_t* p = reinterpret_cast<uint8_t*>(aux_base);
    out.k_sink = reinterpret_cast<uint16_t*>(p); p += sink_one;
    out.v_sink = reinterpret_cast<uint16_t*>(p); p += sink_one;
    out.k_ring = reinterpret_cast<uint16_t*>(p); p += ring_one;
    out.v_ring = reinterpret_cast<uint16_t*>(p); p += ring_one;
    out.sealed_until = reinterpret_cast<int32_t*>(p);
}

void kv_seal4_reset(const KvSeal4State& st, void* stream) {
    if (st.sealed_until) k_seal_reset<<<1, 1, 0, (cudaStream_t) stream>>>(st.sealed_until);
}

void kv_seal4_rewind_host(const KvSeal4State& st, int pos, void* stream) {
    if (st.sealed_until) k_seal_rewind_host<<<1, 1, 0, (cudaStream_t) stream>>>(st.sealed_until, pos);
}

void kv_seal4_rewind_dev(const KvSeal4State& st, const int32_t* steps, int step_stride, void* stream) {
    if (st.sealed_until && steps) k_seal_rewind_dev<<<1, 1, 0, (cudaStream_t) stream>>>(st.sealed_until, steps, step_stride);
}

int32_t kv_seal4_sealed_until_sync(const KvSeal4State& st) {
    int32_t v = kSealSinkToks;
    if (st.sealed_until) {
#if !defined(STRATA_USE_HIP)
        (void) cudaMemcpy(&v, st.sealed_until, sizeof(v), cudaMemcpyDeviceToHost);
#else
        (void) hipMemcpy(&v, st.sealed_until, sizeof(v), hipMemcpyDeviceToHost);
#endif
    }
    return v;
}

void kv_seal4_set_sealed_until(const KvSeal4State& st, int32_t value, void* stream) {
    if (st.sealed_until) k_seal_set_until<<<1, 1, 0, (cudaStream_t) stream>>>(st.sealed_until, value);
}

void kv_seal4_append_host(const KvSeal4State& st, const float* k, const float* v, int N, int pos0, int nkv, int hd, void* stream) {
    if (N <= 0 || !st.k_seal || !st.v_seal) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    // 0. A rewind to pos0 re-opens sealing at pos0 & ~15 first; the encoder below then skips every block
    // already sealed, so a divergent continuation never rewrites a committed block's bytes.
    kv_seal4_rewind_host(st, pos0, stream);
    const size_t w = static_cast<size_t>(nkv) * hd;
    // 1. Sink [0..127]
    if (pos0 < kSealSinkToks) {
        const int n_sink = std::min(N, kSealSinkToks - pos0);
        const size_t total = static_cast<size_t>(n_sink) * w;
        k_seal_write_sink_host<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cs>>>(st.k_sink, st.v_sink, st.host_k_sink, st.host_v_sink, k, v, N, pos0, nkv, hd);
    }
    // 2. Seal complete 16-token blocks up to (end - 32) & ~15 BEFORE overwriting ring with the new tail!
    const int end = pos0 + N;
    const int target = std::max(kSealSinkToks, (end - kSealLagToks) & ~(kSealBlockToks - 1));
    const int prev_safe = std::max(kSealSinkToks, (pos0 - kSealLagToks - kSealBlockToks) & ~(kSealBlockToks - 1));
    const int blk_begin = prev_safe >> 4;
    const int blk_end   = target >> 4;
    if (blk_end > blk_begin) {
        const dim3 grid(static_cast<unsigned>(blk_end - blk_begin), static_cast<unsigned>(nkv * (hd / 128) * 2));
        if (st.bits == 2) {
            k_seal_encode_host<2><<<grid, 512, 0, cs>>>(st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.page_table, st.k_ring, st.v_ring, k, v, st.sealed_until, blk_begin, pos0, N, nkv, hd);
        } else {
            k_seal_encode_host<4><<<grid, 512, 0, cs>>>(st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.page_table, st.k_ring, st.v_ring, k, v, st.sealed_until, blk_begin, pos0, N, nkv, hd);
        }
        k_seal_advance_until<<<1, 1, 0, cs>>>(st.sealed_until, target);
    }
    // 3. Populate recent ring with the tail [max(0, N - 256)..N)
    const int start_t = std::max(0, N - kSealRingToks);
    const size_t ring_total = static_cast<size_t>(N - start_t) * w;
    k_seal_write_ring_host<<<static_cast<unsigned>((ring_total + 255) / 256), 256, 0, cs>>>(
        st.k_ring, st.v_ring, st.host_k_ring, st.host_v_ring, k, v, N, pos0, start_t, nkv, hd);
}

void kv_seal4_append_dev(const KvSeal4State& st, const float* k, const float* v, int n, const int32_t* steps, int step_stride,
                       int nkv, int hd, void* stream) {
    if (n <= 0 || !st.k_seal || !st.v_seal) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    // A rewrite behind the sealed boundary (checkpoint rewind / far rollback) re-opens sealing there
    // before the ring is overwritten; ordinary appends and <=16-token draft rollbacks are no-ops here
    // because sealing lags 32 tokens behind anything still speculative. The rewind itself is fused into
    // the write kernel's thread 0 (S9; the encoder below reads sealed_until in a later kernel).
    const size_t total = static_cast<size_t>(n) * nkv * hd;
    k_seal_append_dev_write<<<static_cast<unsigned>((total + 255) / 256), 256, 0, cs>>>(
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.host_k_sink, st.host_v_sink, st.host_k_ring, st.host_v_ring,
        k, v, n, steps, step_stride, nkv, hd, st.sealed_until);
    const dim3 grid(2u, static_cast<unsigned>(nkv * (hd / 128) * 2));
    if (st.bits == 2) {
        k_seal_encode_dev_step<2><<<grid, 512, 0, cs>>>(st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.page_table, st.k_ring, st.v_ring, st.sealed_until, steps, step_stride, n, nkv, hd);
    } else {
        k_seal_encode_dev_step<4><<<grid, 512, 0, cs>>>(st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.page_table, st.k_ring, st.v_ring, st.sealed_until, steps, step_stride, n, nkv, hd);
    }
    k_seal_advance_dev<<<1, 1, 0, cs>>>(st.sealed_until, steps, step_stride, n);
}

bool kv_seal4_append_runs(const KvSeal4State* const* run_states, const int* run_rows, int n_runs, const float* k,
                          const float* v, const int32_t* steps, int step_stride, int nkv, int hd, void* stream) {
    if (n_runs <= 0 || n_runs > kSeal4MaxRuns) return false;
    Seal4AppendTab tab{};
    tab.n_runs = n_runs;
    const int bits = run_states[0]->bits;
    int row = 0, max_n = 0;
    for (int r = 0; r < n_runs; ++r) {
        const KvSeal4State& st = *run_states[r];
        if (run_rows[r] <= 0 || run_rows[r] > 16 || !st.k_seal || !st.v_seal || st.bits != bits) return false;
        tab.row0[r] = row; tab.n[r] = run_rows[r];
        row += run_rows[r]; max_n = std::max(max_n, run_rows[r]);
        tab.k_seal[r] = st.k_seal; tab.v_seal[r] = st.v_seal;
        tab.host_k_seal[r] = st.host_k_seal; tab.host_v_seal[r] = st.host_v_seal;
        tab.page_table[r] = st.page_table;
        tab.k_sink[r] = st.k_sink; tab.v_sink[r] = st.v_sink; tab.k_ring[r] = st.k_ring; tab.v_ring[r] = st.v_ring;
        tab.hk_sink[r] = st.host_k_sink; tab.hv_sink[r] = st.host_v_sink;
        tab.hk_ring[r] = st.host_k_ring; tab.hv_ring[r] = st.host_v_ring;
        tab.sealed_until[r] = st.sealed_until;
    }
    const cudaStream_t cs = (cudaStream_t) stream;
    const size_t per = static_cast<size_t>(max_n) * nkv * hd;
    k_seal_append_runs_write<<<dim3(static_cast<unsigned>((per + 255) / 256), static_cast<unsigned>(n_runs)), 256, 0, cs>>>(
        tab, k, v, steps, step_stride, nkv, hd);
    const dim3 grid(2u, static_cast<unsigned>(nkv * (hd / 128) * 2), static_cast<unsigned>(n_runs));
    if (bits == 2) k_seal_encode_runs<2><<<grid, 512, 0, cs>>>(tab, steps, step_stride, nkv, hd);
    else           k_seal_encode_runs<4><<<grid, 512, 0, cs>>>(tab, steps, step_stride, nkv, hd);
    k_seal_advance_runs<<<1, 32, 0, cs>>>(tab, steps, step_stride);
    return true;
}

namespace {

// One attention launch (grouped or per-head) + the split merge. G==1 selects k_seal_attn_256 (single state only).
// `scratch_row` is the float stride between rows' [nh][n_splits][hd+2] scratch blocks.
template <int BITS, bool SPLIT, int G>
void seal_attn_launch(const KvSeal4State* st, const Seal4RunTab& tab, const float* q, const int32_t* sel_ids,
                      const int32_t* steps, int step_stride, int cap, int N, int nh, int nkv, float* attn_scratch,
                      size_t scratch_row, float* out, cudaStream_t cs, int n_splits) {
    const int units = (G == 1) ? nh : nkv * (nh / nkv / G);
    const dim3 grid(static_cast<unsigned>(units * (SPLIT ? n_splits : 1)), static_cast<unsigned>(N));
    if constexpr (G == 1) {
        // per-head kernel keeps the contiguous [N][nh][splits] scratch layout (single state)
        if constexpr (SPLIT) {
            k_seal_attn_256<BITS, true><<<grid, 128, 0, cs>>>(
                st->k_seal, st->v_seal, st->host_k_seal, st->host_v_seal, st->page_table, st->k_sink, st->v_sink, st->k_ring, st->v_ring, st->sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, n_splits, attn_scratch, out);
        } else {
            k_seal_attn_256<BITS, false><<<grid, 128, 0, cs>>>(
                st->k_seal, st->v_seal, st->host_k_seal, st->host_v_seal, st->page_table, st->k_sink, st->v_sink, st->k_ring, st->v_ring, st->sealed_until,
                q, sel_ids, steps, step_stride, cap, nh, nkv, 1, nullptr, out);
        }
        scratch_row = static_cast<size_t>(nh) * n_splits * 258;
    } else if constexpr (SPLIT) {
        k_seal_attn_256_gqa<BITS, true, G><<<grid, 128, 0, cs>>>(
            tab, q, sel_ids, steps, step_stride, cap, nh, nkv, n_splits, scratch_row, attn_scratch, out);
    } else {
        k_seal_attn_256_gqa<BITS, false, G><<<grid, 128, 0, cs>>>(
            tab, q, sel_ids, steps, step_stride, cap, nh, nkv, 1, scratch_row, nullptr, out);
    }
    if constexpr (SPLIT) {
        k_seal_attn_merge_256<<<dim3(static_cast<unsigned>(nh), static_cast<unsigned>(N)), 256, 0, cs>>>(
            attn_scratch, nh, n_splits, scratch_row, out);
    }
}

template <int BITS>
void seal_attn_dispatch(const KvSeal4State* st, const Seal4RunTab& tab, int G, bool split, const float* q, const int32_t* sel_ids,
                        const int32_t* steps, int step_stride, int cap, int N, int nh, int nkv, float* scratch, size_t scratch_row,
                        float* out, cudaStream_t cs, int n_splits) {
#define SEAL_L(GG) do { if (split) seal_attn_launch<BITS, true, GG>(st, tab, q, sel_ids, steps, step_stride, cap, N, nh, nkv, scratch, scratch_row, out, cs, n_splits); \
                        else seal_attn_launch<BITS, false, GG>(st, tab, q, sel_ids, steps, step_stride, cap, N, nh, nkv, scratch, scratch_row, out, cs, 1); } while (0)
    if (G == 8) SEAL_L(8); else if (G == 4) SEAL_L(4); else if (G == 2) SEAL_L(2); else SEAL_L(1);
#undef SEAL_L
}

struct SealTunables { int gqa, splits1, blocks; };
const SealTunables& seal_tunables() {
    // STRATA_SEAL4_GQA = query heads per CTA in the grouped kernel (0 = per-head kernel, unset = full GQA group
    // up to 8); STRATA_SEAL4_SPLITS1 = splits at N=1 (per-head kernel); STRATA_SEAL4_BLOCKS = total-block target
    // the grouped splits aim at (default 160, ~2 blocks per V100 SM).
    static const SealTunables t = [] {
        auto env = [](const char* n, int d) { const char* e = std::getenv(n); return e ? std::atoi(e) : d; };
        return SealTunables{env("STRATA_SEAL4_GQA", -1), env("STRATA_SEAL4_SPLITS1", -1), env("STRATA_SEAL4_BLOCKS", 160)};
    }();
    return t;
}

int seal_pick_g(int nh, int nkv) {
    const SealTunables& tu = seal_tunables();
    int G = 1;
    if (nkv > 0 && nh % nkv == 0) {
        const int group = nh / nkv;
        const int want = (tu.gqa < 0) ? std::min(group, 8) : tu.gqa;
        for (int cand = 8; cand >= 2; cand /= 2)
            if (cand <= want && group % cand == 0) { G = cand; break; }
    }
    return G;
}

}  // namespace

void kv_seal4_attention(const KvSeal4State& st, const float* q, const int32_t* sel_ids, const int32_t* steps, int step_stride,
                      int cap, int N, int nh, int nkv, int hd, float* attn_scratch, float* out, void* stream) {
    if (N <= 0 || hd != 256) return;
    const cudaStream_t cs = (cudaStream_t) stream;
    const SealTunables& tu = seal_tunables();
    const int G = seal_pick_g(nh, nkv);

    // Use split-K for small N (decode / small speculative windows) to saturate the SMs: Volta's 80 SMs
    // per card want more than upstream's 8 splits x 16 heads blocks at N=1 (measured S8a: 16 > 8).
    // The grouped kernel has only nkv*(group/G) head-units, so its splits also aim at a total block
    // target (~2 blocks/SM) instead of the per-head defaults.
    int n_splits = (N == 1) ? std::min(32, std::max(1, tu.splits1 > 0 ? tu.splits1 : 16))
                            : (N <= 4 ? 4 : (N <= 8 ? 2 : 1));
    if (G > 1 && N <= 8) {
        const int units = std::max(1, nkv * (nh / nkv / G));
        const int want_blocks = tu.blocks > 0 ? tu.blocks : 160;
        const int by_blocks = std::min(32, (want_blocks + units * N - 1) / (units * N));
        if (by_blocks > n_splits) n_splits = by_blocks;
    }
    // Scratch budget: callers size the per-row scratch as ceil(cap/64) chunks of nh*(hd+2) floats
    // (qsa_decode_attn_scratch_floats), so splits can never exceed the chunk count.
    const int max_splits = std::max(1, (cap + 63) / 64);
    if (n_splits > max_splits) n_splits = max_splits;
    bool split = (n_splits > 1);
    if (split && !attn_scratch) { n_splits = 1; split = false; }
    const Seal4RunTab tab = seal_tab_one(st);
    const size_t row = static_cast<size_t>(nh) * n_splits * (hd + 2);   // contiguous [N][nh][splits][hd+2]
    if (st.bits == 2) seal_attn_dispatch<2>(&st, tab, G, split, q, sel_ids, steps, step_stride, cap, N, nh, nkv, attn_scratch, row, out, cs, n_splits);
    else              seal_attn_dispatch<4>(&st, tab, G, split, q, sel_ids, steps, step_stride, cap, N, nh, nkv, attn_scratch, row, out, cs, n_splits);
}

bool kv_seal4_attention_runs(const KvSeal4State* const* run_states, const int* run_rows, int n_runs, const float* q,
                             const int32_t* sel_ids, const int32_t* steps, int step_stride, int cap, int nh, int nkv, int hd,
                             float* attn_scratch, size_t scratch_row_floats, float* out, void* stream) {
    if (n_runs <= 0 || n_runs > kSeal4MaxRuns || hd != 256) return false;
    int N = 0;
    for (int r = 0; r < n_runs; ++r) {
        if (run_rows[r] <= 0) return false;
        N += run_rows[r];
    }
    if (N > kSeal4MaxRows) return false;
    const int G = seal_pick_g(nh, nkv);
    if (G < 2) return false;   // the per-head kernel has no run table: callers fall back to per-run calls
    const int bits = run_states[0]->bits;
    Seal4RunTab tab{};
    tab.n_runs = n_runs;
    for (int r = 0, t = 0; r < n_runs; ++r) {
        const KvSeal4State& st = *run_states[r];
        if (st.bits != bits) return false;
        tab.k_seal[r] = st.k_seal; tab.v_seal[r] = st.v_seal;
        tab.host_k_seal[r] = st.host_k_seal; tab.host_v_seal[r] = st.host_v_seal;
        tab.page_table[r] = st.page_table;
        tab.k_sink[r] = st.k_sink; tab.v_sink[r] = st.v_sink;
        tab.k_ring[r] = st.k_ring; tab.v_ring[r] = st.v_ring;
        tab.sealed_until[r] = st.sealed_until;
        for (int i = 0; i < run_rows[r]; ++i) tab.run_of_row[t++] = static_cast<uint8_t>(r);
    }
    // Splits from the total-block target over ALL rows (one wide launch), within each row's scratch budget.
    const SealTunables& tu = seal_tunables();
    const int units = std::max(1, nkv * (nh / nkv / G));
    const int want_blocks = tu.blocks > 0 ? tu.blocks : 160;
    int n_splits = std::max(1, (want_blocks + units * N - 1) / (units * N));
    n_splits = std::min(n_splits, std::min(32, std::max(1, (cap + 63) / 64)));
    if (attn_scratch) {
        const size_t per_split = static_cast<size_t>(nh) * (hd + 2);
        const int fit = static_cast<int>(scratch_row_floats / per_split);
        n_splits = std::min(n_splits, std::max(1, fit));
    } else {
        n_splits = 1;
    }
    const bool split = n_splits > 1;
    const cudaStream_t cs = (cudaStream_t) stream;
    if (bits == 2) seal_attn_dispatch<2>(nullptr, tab, G, split, q, sel_ids, steps, step_stride, cap, N, nh, nkv, attn_scratch, scratch_row_floats, out, cs, n_splits);
    else           seal_attn_dispatch<4>(nullptr, tab, G, split, q, sel_ids, steps, step_stride, cap, N, nh, nkv, attn_scratch, scratch_row_floats, out, cs, n_splits);
    return true;
}

// Dequantize cells [0, n_cells) into the FP16 pool layout the Volta prompt kernel's mode 0 reads
// ([page4][kvh][cell%4][hd]): sealed blocks decode + un-rotate once here (warp per (cell, kvh, half, pool),
// the same warp-shuffle FWHT as attention), sink/ring cells copy exact FP16. Sources: the host mirror in
// identity layout when bound (the prefill streamed case - the append wrote it this chunk), else the VRAM
// pools through the page table (identity when null). The prompt path stages a whole prefix with this once
// per chunk instead of dequantizing per query inside the attention tile (S8a speed fix, 2026-12-09).
__global__ void __launch_bounds__(128)
k_seal_dequant_pool(const uint8_t* __restrict__ k_seal, const uint8_t* __restrict__ v_seal,
                    const uint8_t* __restrict__ host_k_seal, const uint8_t* __restrict__ host_v_seal,
                    const int32_t* __restrict__ page_table,
                    const uint16_t* __restrict__ k_sink, const uint16_t* __restrict__ v_sink,
                    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring,
                    const int32_t* __restrict__ sealed_until,
                    uint16_t* __restrict__ k_out, uint16_t* __restrict__ v_out,
                    int n_cells, int nkv, int hd) {
    const int su = *sealed_until;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int nhalf = hd / 128;
    // task = ((cell * nkv + kvh) * nhalf + hf) * 2 + is_v, grid-stride over warps
    const int n_tasks = n_cells * nkv * nhalf * 2;
    for (int task = (blockIdx.x * 4 + warp); task < n_tasks; task += gridDim.x * 4) {
        const int is_v = task & 1;
        const int t = task >> 1;
        const int hf = t % nhalf;
        const int kvh = (t / nhalf) % nkv;
        const int cell = t / (nhalf * nkv);
        float v[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (cell >= kSealSinkToks && cell < su) {
            const uint8_t* pool;
            int blk = cell >> 4;
            if (host_k_seal != nullptr) {
                pool = is_v ? host_v_seal : host_k_seal;
            } else {
                const int slot = page_table ? page_table[blk] : blk;
                if (slot < 0) { pool = nullptr; }
                else { blk = slot; pool = is_v ? v_seal : k_seal; }
            }
            if (pool != nullptr) {
                const size_t base = ((size_t) blk * nkv + kvh) * nhalf + hf;
                decode_seal_lane4<4>(pool + base * sizeof(SealBlock4), cell & 15, lane, v);
                warp_fwht128(v, lane);   // un-rotate (the codec's H*D, inverted as in the attn epilogue)
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) v[kk] *= seal_sign(lane * 4 + kk);
            }
        } else {
            const bool sink = cell < kSealSinkToks;
            const uint16_t* aux = is_v ? (sink ? v_sink : v_ring) : (sink ? k_sink : k_ring);
            const uint16_t* src = aux + ((size_t) (sink ? cell : (cell & (kSealRingToks - 1))) * nkv + kvh) * hd + hf * 128 + lane * 4;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) v[kk] = f16_bits_to_f32(src[kk]);
        }
        uint16_t* dst = (is_v ? v_out : k_out) + (((size_t) (cell >> 2) * nkv + kvh) * 4 + (cell & 3)) * hd + hf * 128 + lane * 4;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) dst[kk] = f32_to_f16_bits(v[kk]);
    }
}

void kv_seal4_dequant_pool(const KvSeal4State& st, uint16_t* k_out, uint16_t* v_out, int n_cells, int nkv, int hd, void* stream) {
    if (n_cells <= 0 || hd != 256 || !k_out || !v_out) return;
    const int nhalf = hd / 128;
    const int tasks = n_cells * nkv * nhalf * 2;
    const int warps = (tasks + 3) / 4;
    const int blocks = std::min(4096, (warps + 3) / 4);
    k_seal_dequant_pool<<<blocks, 128, 0, (cudaStream_t) stream>>>(
        st.k_seal, st.v_seal, st.host_k_seal, st.host_v_seal, st.page_table,
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
        k_out, v_out, n_cells, nkv, hd);
}


// The same dequantization with the streamed state's host mirror brought up by ONE DMA first: the sealed blocks
// [0, ceil(n_cells/16)) of K and V go host -> `scratch` (cudaMemcpyAsync on `stream`, after the append that wrote
// them), and the kernel reads them there instead of over PCIe in 64-byte zero-copy loads (~2.4 GB/s measured on
// 3x V100 under load, 4.7-5.2 ms a QSA layer a chunk).  Returns false (nothing queued) when the state has no host
// mirror or `scratch` is too small; the caller then runs kv_seal4_dequant_pool as before.
bool kv_seal4_dequant_pool_dma(const KvSeal4State& st, uint16_t* k_out, uint16_t* v_out, int n_cells, int nkv, int hd,
                               void* scratch, size_t scratch_bytes, void* stream) {
    if (n_cells <= 0 || hd != 256 || !k_out || !v_out || st.host_k_seal == nullptr || st.host_v_seal == nullptr ||
        scratch == nullptr)
        return false;
    const int nhalf = hd / 128;
    const size_t nblk = (size_t) ((n_cells + kSealBlockToks - 1) / kSealBlockToks);
    const size_t bytes = nblk * (size_t) nkv * (size_t) nhalf * sizeof(SealBlock4);
    const size_t off = (bytes + 255) & ~(size_t) 255;
    if (2 * off > scratch_bytes) return false;
    uint8_t* dk = (uint8_t*) scratch;
    uint8_t* dv = dk + off;
    cudaStream_t cs = (cudaStream_t) stream;
    if (cudaMemcpyAsync(dk, st.host_k_seal, bytes, cudaMemcpyDefault, cs) != cudaSuccess ||
        cudaMemcpyAsync(dv, st.host_v_seal, bytes, cudaMemcpyDefault, cs) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int tasks = n_cells * nkv * nhalf * 2;
    const int warps = (tasks + 3) / 4;
    const int blocks = std::min(4096, (warps + 3) / 4);
    k_seal_dequant_pool<<<blocks, 128, 0, cs>>>(
        st.k_seal, st.v_seal, dk, dv, st.page_table,
        st.k_sink, st.v_sink, st.k_ring, st.v_ring, st.sealed_until,
        k_out, v_out, n_cells, nkv, hd);
    return true;
}

}  // namespace strata::kernels
