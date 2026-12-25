#pragma once
// Attention on Volta (sm_70) on the card's FP16 tensor cores: the positions being written (1..16 per round) and prompt chunks.
//
// The FP32 kernels this replaces spend ~20 scalar instructions per (position, head, earlier position); at 100,000 earlier positions
// that is 11 ms per global layer and round on a V100, three times the time of all the weights. Here both products of attention go
// through HMMA: scores S = Q * K^T (16 heads x 16 earlier positions x 128 dims) and outputs O = P * V.
//
// One thread block = one key/value head x one part of the earlier positions x 16 positions (all of a round; a prompt chunk is cut
// into groups of 16), so the keys and values of a tile are read from memory and unpacked once for the 16 positions. 8 warps, each two positions: a key or value operand read
// from shared memory then serves two multiplies (shared-memory reads are what bounds this kernel), and the four score sums a warp
// keeps (2 positions x 2 key blocks) do not wait on each other. 256 threads with up to 255 registers: one thread block per SM.
// Operands are kept in shared memory in the order HMMA reads them, 32 bytes per lane and operand:
//   scores   A = Q   (16 heads x 16 dims)       B = K^T (16 dims x 16 keys, a lane = one key, as the cache stores it)
//   outputs  A = V^T (16 dims x 16 keys)        B = P^T (16 keys x 16 heads, a lane = one head)
// and placed so that a 16-byte read of a warp has no bank conflict (eight neighbouring lanes read eight different 16-byte
// columns of the 128-byte bank row, or the same address): with the plain layouts the reads took 2 to 4 times as long and were
// most of the kernel's time. The first and second 8 values of the A operands are stored apart, indexed by lane % 4 + 4*L2 + 8*L4;
// the keys of position j are rotated by 32 * (j % 4) values.
// Register layout of a 16x16 operand on sm_70 (column-major matrix_a / matrix_b, measured; see glimmer_volta_tc.cu):
//   matrix_a    lane L, element e:  row 8*L2 + 4*L4 + e % 4,  column L % 4 + 4 * (e / 4)        (lanes L and L ^ 8 hold the same)
//   matrix_b    lane L holds column L0 + 2*L1 + 4*L4 + 8*L3, element e = row e                  (lanes L and L ^ 4 hold the same)
//   accumulator lane L, slot e:     row L0 + 8*L2 + 4*L4 + 2*e1,  column 2*L1 + 8*L3 + e0 + 4*e2
// Outputs are the partial sums of the split kernels (part_o, part_m, part_l), which kernels::launch_gqa_split_reduce joins; a prompt
// chunk long enough to fill the card with one thread block per 16 positions is not split and its results are written directly.

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <cstdint>
#include "glimmer_kernels.cuh"

namespace strata::glimmer::volta_attn {

inline constexpr int kFmtFp16 = 0;   // the values of kernels::KvCacheFmt
inline constexpr int kFmtQ4_1 = 4;
inline constexpr int kRows = 16;     // positions per thread block
inline constexpr int kWarps = 8;     // each takes two of them
inline constexpr int kTile = 32;     // earlier positions staged at a time
inline constexpr int kHeads = 16;    // query heads per key/value head
inline constexpr int kDim = 128;
inline constexpr int kSplits = 40;   // parts per key/value head: 2 heads x 40 = one thread block on each of the 80 SMs

inline bool available(int sm_major, int sm_minor) noexcept { return sm_major == 7 && sm_minor == 0; }
inline bool supports_kv_fmt(int fmt) noexcept { return fmt == kFmtFp16 || fmt == kFmtQ4_1; }

#ifndef VA_ABL
#define VA_ABL 0   // timing experiments: 1 = stage only the first tile, 2 = no exp, 4 = no score multiply, 8 = no output multiply,
                   // 16 = stop after the queries, 32 = no tiles, 64 = no output copy, 128 = no queries
#endif

namespace detail {

using FragA = nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, half, nvcuda::wmma::col_major>;
using FragB = nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, half, nvcuda::wmma::col_major>;
using FragC = nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float>;

struct alignas(16) Smem {
    __half q[kRows][8][2][16][8];  // [position][16-dim block][e / 8][index][e % 8]: head 4*dq + e % 4, dim c0 + 4 * (e / 4)
    __half k[kTile][kDim];         // position j of the tile, its 128 values rotated by 32 * (j % 4)
    __half v[8][2][2][16][8];      // [16-dim block][16-key block][e / 8][index][e % 8]: dim 4*dq + e % 4, key c0 + 4 * (e / 4)
                                   // index = c0 + 4 * (dq / 2) + 8 * (dq % 2) = lane % 4 + 4*L2 + 8*L4
    __half p[kRows][kHeads][16];   // weights of one 16-key block, scaled by 2^15
    float cor[kRows][kHeads];      // factor for the running sums of a head whose largest score grew
};
static_assert(sizeof(Smem) <= 96 * 1024, "one thread block per SM");
static_assert(2 * sizeof(Smem::q[0]) == kHeads * kDim * sizeof(float), "a warp's two query slots hold one position's outputs at the end");

__device__ __forceinline__ int a_idx(int lane) { return (lane & 3) | (lane & 4) | (((lane >> 4) & 1) << 3); }
__device__ __forceinline__ int a_idx(int c0, int dq) { return c0 | ((dq >> 1) << 2) | ((dq & 1) << 3); }
__device__ __forceinline__ int b_col(int lane) { return (lane & 3) | ((lane >> 2) & 4) | (lane & 8); }

template <class F>
__device__ __forceinline__ void ld_frag(F& f, const __half* plo, const __half* phi) {
    const uint4 lo = *reinterpret_cast<const uint4*>(plo), hi = *reinterpret_cast<const uint4*>(phi);
    uint32_t* w = reinterpret_cast<uint32_t*>(&f);
    w[0] = lo.x; w[1] = lo.y; w[2] = lo.z; w[3] = lo.w;
    w[4] = hi.x; w[5] = hi.y; w[6] = hi.z; w[7] = hi.w;
}

template <class A, class B>
__device__ __forceinline__ void mma(FragC& c, const A& a, const B& b, int tag, int abl) {
    if (!(VA_ABL & abl)) nvcuda::wmma::mma_sync(c, a, b, c);
    else c.x[tag & 7] += static_cast<float>(reinterpret_cast<const uint32_t*>(&a)[tag & 7] ^ reinterpret_cast<const uint32_t*>(&b)[7 - (tag & 7)]) * 1e-12f;
}

__device__ __forceinline__ uint32_t h2(float a, float b) {
    const __half2 h = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ int ring_slot(int abs_pos, int cap, int mask) {
    if (cap <= 0) return abs_pos;
    if (mask > 0) return abs_pos & mask;
    return static_cast<int>(static_cast<uint32_t>(abs_pos) % static_cast<uint32_t>(cap));
}

// 4-bit cache: the two units of a thread (8 of the 32 values of a block: its scale/offset word and one word of codes) for one tile.
// Issued before a tile's multiplies and used after them, so that the wait for memory is spent multiplying.
__device__ __forceinline__ void fetch_q4(uint32_t (&pre)[8], const void* cache_k, const void* cache_v, int tid, int tile, int sp_end, int min_p0,
                                         int kv_cap, int kv_mask, int n_kv, int kvh) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int u = tid + 256 * i, j = u >> 4, b = (u >> 2) & 3, wq = u & 3;
        if (tile + j < sp_end) {
            const size_t slot = static_cast<size_t>(ring_slot(min_p0 + tile + j, kv_cap, kv_mask));
            const size_t off = slot * static_cast<size_t>(n_kv * 80) + static_cast<size_t>(kvh * 4 + b) * 20;
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(cache_k) + off);
            const uint32_t* vb = reinterpret_cast<const uint32_t*>(static_cast<const uint8_t*>(cache_v) + off);
            pre[4 * i] = __ldg(kb);
            pre[4 * i + 1] = __ldg(kb + 1 + wq);
            pre[4 * i + 2] = __ldg(vb);
            pre[4 * i + 3] = __ldg(vb + 1 + wq);
        }
    }
}

template <int FMT>
__global__ void __launch_bounds__(kWarps * 32, 1) k_attn(
    const float* __restrict__ q, const void* __restrict__ cache_k, const void* __restrict__ cache_v,
    float* __restrict__ part_o, float* __restrict__ part_m, float* __restrict__ part_l, float* __restrict__ out,
    const int* __restrict__ d_pos, int T, int n_head, int n_kv, int sw_win, int kv_cap, bool causal, float scale,
    int num_splits, int sp_stride) {
    // out != nullptr: one part (num_splits == 1), the finished outputs go to out and the part_* arrays are not used
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem& sm = *reinterpret_cast<Smem*>(smem_raw);

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int rbase = kRows * static_cast<int>(blockIdx.y), lr = 2 * warp, r0 = rbase + lr;   // this warp: positions r0 and r0 + 1
    const int kvh = static_cast<int>(blockIdx.x), sp = static_cast<int>(blockIdx.z);
    const int pos0 = *d_pos;
    const int min_end_p = causal ? pos0 + rbase + 1 : pos0;
    const int max_end_p = causal ? pos0 + min(rbase + kRows, T) : pos0;
    const int min_p0 = (sw_win > 0 && min_end_p > sw_win) ? min_end_p - sw_win : 0;
    const int n_pos = max(0, max_end_p - min_p0);
    const int chunk = max(kTile, (n_pos + num_splits - 1) / num_splits);   // a short conversation uses the first parts only
    const int sp_start = sp * chunk, sp_end = min(sp_start + chunk, n_pos);
    const int kv_mask = (kv_cap > 0 && (kv_cap & (kv_cap - 1)) == 0) ? kv_cap - 1 : 0;

    const bool act[2] = {r0 < T, r0 + 1 < T};
    const int hA = (lane & 1) | (((lane >> 2) & 1) << 3) | (((lane >> 4) & 1) << 2);   // accumulator rows hA and hA + 2
    const int nb = (((lane >> 1) & 1) << 1) | (((lane >> 3) & 1) << 3);                // accumulator columns nb + {0, 1, 4, 5}
    const bool owner = (lane & 10) == 0;                                               // one lane of the four that share a row
    const int aidx = a_idx(lane), bcol = b_col(lane), krot = 32 * (lane & 3);
    const size_t idx0 = (static_cast<size_t>(r0) * n_head + kvh * kHeads) * sp_stride + sp;   // + (r * n_head + head) * sp_stride
    const size_t row_step = static_cast<size_t>(n_head) * sp_stride;

    if (sp_start >= sp_end) {
        if (owner && out == nullptr) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                if (!act[r]) continue;
                const size_t ia = idx0 + r * row_step + static_cast<size_t>(hA) * sp_stride, ib = ia + 2 * static_cast<size_t>(sp_stride);
                part_m[ia] = -INFINITY; part_l[ia] = 0.0f;
                part_m[ib] = -INFINITY; part_l[ib] = 0.0f;
            }
        }
        return;
    }

    // The queries of the two positions, scaled, as FP16 in HMMA order: a lane fills (16-dim block d, head quad dq).
    if (act[0] && !(VA_ABL & 128)) {
        const int d = lane >> 2, dq = lane & 3;
        const float sl = scale * 1.4426950408889634f;
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            float qv[4][16];
#pragma unroll
            for (int hh = 0; hh < 4; ++hh) {
                const float4* qp =
                    reinterpret_cast<const float4*>(q + (static_cast<size_t>(r0 + r) * n_head + kvh * kHeads + 4 * dq + hh) * kDim + 16 * d);
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float4 f = act[r] ? __ldg(qp + i) : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                    qv[hh][4 * i] = f.x * sl; qv[hh][4 * i + 1] = f.y * sl; qv[hh][4 * i + 2] = f.z * sl; qv[hh][4 * i + 3] = f.w * sl;
                }
            }
#pragma unroll
            for (int c0 = 0; c0 < 4; ++c0) {
                *reinterpret_cast<uint4*>(&sm.q[lr + r][d][0][a_idx(c0, dq)][0]) =
                    make_uint4(h2(qv[0][c0], qv[1][c0]), h2(qv[2][c0], qv[3][c0]), h2(qv[0][c0 + 4], qv[1][c0 + 4]), h2(qv[2][c0 + 4], qv[3][c0 + 4]));
                *reinterpret_cast<uint4*>(&sm.q[lr + r][d][1][a_idx(c0, dq)][0]) =
                    make_uint4(h2(qv[0][c0 + 8], qv[1][c0 + 8]), h2(qv[2][c0 + 8], qv[3][c0 + 8]), h2(qv[0][c0 + 12], qv[1][c0 + 12]),
                               h2(qv[2][c0 + 12], qv[3][c0 + 12]));
            }
        }
    }

    if (VA_ABL & 16) return;
    int end_p[2], p0[2];
    float mrA[2], mrB[2], lA[2], lB[2];
    FragC o[2][8];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        end_p[r] = causal ? pos0 + r0 + r + 1 : pos0;
        p0[r] = (sw_win > 0 && end_p[r] > sw_win) ? end_p[r] - sw_win : 0;
        mrA[r] = mrB[r] = -1e30f;
        lA[r] = lB[r] = 0.0f;
#pragma unroll
        for (int np = 0; np < 8; ++np) nvcuda::wmma::fill_fragment(o[r][np], 0.0f);
    }

    uint32_t pre[8];
    if constexpr (FMT == kFmtQ4_1) fetch_q4(pre, cache_k, cache_v, tid, sp_start, sp_end, min_p0, kv_cap, kv_mask, n_kv, kvh);

    for (int tile = sp_start; tile < ((VA_ABL & 32) ? sp_start : sp_end); tile += kTile) {
        // ---- keys and values of 32 earlier positions into shared memory, once for the 16 positions of the round
        if ((VA_ABL & 1) && tile != sp_start) {
        } else if constexpr (FMT == kFmtQ4_1) {
            // a unit: 8 of the 32 values of one block (20 bytes: scale, offset, 16 bytes of 4-bit codes); 512 units per tile and cache
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u = tid + 256 * i, j = u >> 4, b = (u >> 2) & 3, wq = u & 3;
                uint2 klo = make_uint2(0u, 0u), khi = klo, vlo = klo, vhi = klo;
                if (tile + j < sp_end) {
                    const uint32_t kdm = pre[4 * i], kn = pre[4 * i + 1], vdm = pre[4 * i + 2], vn = pre[4 * i + 3];
                    const float2 kf = __half22float2(*reinterpret_cast<const __half2*>(&kdm));
                    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vdm));
#define VA_DEQ(n, sh, f) fmaf(static_cast<float>(((n) >> (sh)) & 15u), (f).x, (f).y)
                    klo = make_uint2(h2(VA_DEQ(kn, 0, kf), VA_DEQ(kn, 8, kf)), h2(VA_DEQ(kn, 16, kf), VA_DEQ(kn, 24, kf)));
                    khi = make_uint2(h2(VA_DEQ(kn, 4, kf), VA_DEQ(kn, 12, kf)), h2(VA_DEQ(kn, 20, kf), VA_DEQ(kn, 28, kf)));
                    vlo = make_uint2(h2(VA_DEQ(vn, 0, vf), VA_DEQ(vn, 8, vf)), h2(VA_DEQ(vn, 16, vf), VA_DEQ(vn, 24, vf)));
                    vhi = make_uint2(h2(VA_DEQ(vn, 4, vf), VA_DEQ(vn, 12, vf)), h2(VA_DEQ(vn, 20, vf), VA_DEQ(vn, 28, vf)));
#undef VA_DEQ
                }
                const int rot = 32 * (j & 3);
                *reinterpret_cast<uint2*>(&sm.k[j][(32 * b + 4 * wq + rot) & 127]) = klo;
                *reinterpret_cast<uint2*>(&sm.k[j][(32 * b + 16 + 4 * wq + rot) & 127]) = khi;
                const int idx = a_idx(j & 3, wq), eg = (j & 15) >> 2;
                *reinterpret_cast<uint2*>(&sm.v[2 * b][j >> 4][eg >> 1][idx][4 * (eg & 1)]) = vlo;
                *reinterpret_cast<uint2*>(&sm.v[2 * b + 1][j >> 4][eg >> 1][idx][4 * (eg & 1)]) = vhi;
            }
        } else {
            // a unit: 8 values of one position; 512 units per tile and cache
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const int u = tid + 256 * i, j = u >> 4, i8 = u & 15;
                uint4 kx = make_uint4(0u, 0u, 0u, 0u), vx = kx;
                if (tile + j < sp_end) {
                    const size_t slot = static_cast<size_t>(ring_slot(min_p0 + tile + j, kv_cap, kv_mask));
                    const size_t off = (slot * n_kv + kvh) * kDim + 8 * i8;
                    kx = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(cache_k) + off));
                    vx = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(cache_v) + off));
                }
                *reinterpret_cast<uint4*>(&sm.k[j][(8 * i8 + 32 * (j & 3)) & 127]) = kx;
                const int c0 = j & 3, eg = (j & 15) >> 2, dq = 2 * (i8 & 1);
                *reinterpret_cast<uint2*>(&sm.v[i8 >> 1][j >> 4][eg >> 1][a_idx(c0, dq)][4 * (eg & 1)]) = make_uint2(vx.x, vx.y);
                *reinterpret_cast<uint2*>(&sm.v[i8 >> 1][j >> 4][eg >> 1][a_idx(c0, dq + 1)][4 * (eg & 1)]) = make_uint2(vx.z, vx.w);
            }
        }
        __syncthreads();
        if constexpr (FMT == kFmtQ4_1) {
            if (!(VA_ABL & 1) && tile + kTile < sp_end) fetch_q4(pre, cache_k, cache_v, tid, tile + kTile, sp_end, min_p0, kv_cap, kv_mask, n_kv, kvh);
        }

        if (act[0]) {
            // ---- scores of 2 positions x 16 heads against 2 x 16 keys
            FragC s[2][2];
#pragma unroll
            for (int i = 0; i < 4; ++i) nvcuda::wmma::fill_fragment(s[i >> 1][i & 1], 0.0f);
#pragma unroll
            for (int d = 0; d < 8; ++d) {
                FragA a0, a1;
                FragB b0, b1;
                ld_frag(a0, &sm.q[lr][d][0][aidx][0], &sm.q[lr][d][1][aidx][0]);
                ld_frag(a1, &sm.q[lr + 1][d][0][aidx][0], &sm.q[lr + 1][d][1][aidx][0]);
                const int kx = (16 * d + krot) & 127;
                ld_frag(b0, &sm.k[bcol][kx], &sm.k[bcol][kx + 8]);
                ld_frag(b1, &sm.k[16 + bcol][kx], &sm.k[16 + bcol][kx + 8]);
                mma(s[0][0], a0, b0, d, 4);
                mma(s[0][1], a0, b1, d, 4);
                mma(s[1][0], a1, b0, d, 4);
                mma(s[1][1], a1, b1, d, 4);
            }
            // slot e of s[r][kk]: head hA + 2 * e1, key tile + 16 * kk + nb + e0 + 4 * e2 (counted from min_p0)
            bool up = false;
            float corA[2], corB[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int t0 = tile + 16 * kk;
                    const bool all_ok = (t0 + 16 <= sp_end) && (min_p0 + t0 >= p0[r]) && (min_p0 + t0 + 16 <= end_p[r]);
                    if (!all_ok) {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int rel = t0 + nb + (e & 1) + 4 * (e >> 2), abs_k = min_p0 + rel;
                            if (!(rel < sp_end && abs_k >= p0[r] && abs_k < end_p[r])) s[r][kk].x[e] = -1e30f;
                        }
                    }
                }
                float mxA = fmaxf(fmaxf(fmaxf(s[r][0].x[0], s[r][0].x[1]), fmaxf(s[r][0].x[4], s[r][0].x[5])),
                                  fmaxf(fmaxf(s[r][1].x[0], s[r][1].x[1]), fmaxf(s[r][1].x[4], s[r][1].x[5])));
                float mxB = fmaxf(fmaxf(fmaxf(s[r][0].x[2], s[r][0].x[3]), fmaxf(s[r][0].x[6], s[r][0].x[7])),
                                  fmaxf(fmaxf(s[r][1].x[2], s[r][1].x[3]), fmaxf(s[r][1].x[6], s[r][1].x[7])));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 2));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 2));
                mxA = fmaxf(mxA, __shfl_xor_sync(0xffffffffu, mxA, 8));
                mxB = fmaxf(mxB, __shfl_xor_sync(0xffffffffu, mxB, 8));
                const bool upA = mxA > mrA[r], upB = mxB > mrB[r];
                up = up || upA || upB;
                const float mnA = upA ? mxA : mrA[r], mnB = upB ? mxB : mrB[r];
                corA[r] = upA ? (mrA[r] > -1e29f ? exp2f(mrA[r] - mnA) : 0.0f) : 1.0f;
                corB[r] = upB ? (mrB[r] > -1e29f ? exp2f(mrB[r] - mnB) : 0.0f) : 1.0f;
                mrA[r] = mnA;
                mrB[r] = mnB;
                // weights in place of the scores, scaled by 2^15
                float sumA = 0.0f, sumB = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float mn = (e & 2) ? mnB : mnA, sv = s[r][kk].x[e];
                        const float pv = sv > -1e29f ? ((VA_ABL & 2) ? (sv - mn) * 4.0f + 32768.0f : exp2f(sv - mn + 15.0f)) : 0.0f;
                        s[r][kk].x[e] = pv;
                        if (e & 2) sumB += pv; else sumA += pv;
                    }
                }
                lA[r] = lA[r] * corA[r] + sumA;
                lB[r] = lB[r] * corB[r] + sumB;
            }
            const bool changed = __any_sync(0xffffffffu, up) != 0;
            if (changed && owner) {
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    sm.cor[lr + r][hA] = corA[r];
                    sm.cor[lr + r][hA + 2] = corB[r];
                }
            }
            // ---- outputs: 128 dims x 16 heads += V^T (dims x 16 keys) * P^T (16 keys x heads), one key block at a time
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                if (kk == 1 && tile + 16 >= sp_end) break;
#pragma unroll
                for (int r = 0; r < 2; ++r) {
                    *reinterpret_cast<uint32_t*>(&sm.p[lr + r][hA][nb]) = h2(s[r][kk].x[0], s[r][kk].x[1]);
                    *reinterpret_cast<uint32_t*>(&sm.p[lr + r][hA][nb + 4]) = h2(s[r][kk].x[4], s[r][kk].x[5]);
                    *reinterpret_cast<uint32_t*>(&sm.p[lr + r][hA + 2][nb]) = h2(s[r][kk].x[2], s[r][kk].x[3]);
                    *reinterpret_cast<uint32_t*>(&sm.p[lr + r][hA + 2][nb + 4]) = h2(s[r][kk].x[6], s[r][kk].x[7]);
                }
                __syncwarp();
                if (kk == 0 && changed) {   // rare after the first tiles: a head's largest score grew, its sums so far shrink
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const float2 c01 = *reinterpret_cast<const float2*>(&sm.cor[lr + r][nb]);
                        const float2 c45 = *reinterpret_cast<const float2*>(&sm.cor[lr + r][nb + 4]);
#pragma unroll
                        for (int np = 0; np < 8; ++np) {
                            o[r][np].x[0] *= c01.x; o[r][np].x[1] *= c01.y; o[r][np].x[2] *= c01.x; o[r][np].x[3] *= c01.y;
                            o[r][np].x[4] *= c45.x; o[r][np].x[5] *= c45.y; o[r][np].x[6] *= c45.x; o[r][np].x[7] *= c45.y;
                        }
                    }
                }
                FragB pb0, pb1;
                ld_frag(pb0, &sm.p[lr][bcol][0], &sm.p[lr][bcol][8]);
                ld_frag(pb1, &sm.p[lr + 1][bcol][0], &sm.p[lr + 1][bcol][8]);
#pragma unroll
                for (int np = 0; np < 8; ++np) {
                    FragA va;
                    ld_frag(va, &sm.v[np][kk][0][aidx][0], &sm.v[np][kk][1][aidx][0]);
                    mma(o[0][np], va, pb0, np, 8);
                    mma(o[1][np], va, pb1, np, 8);
                }
                __syncwarp();   // the weights of this key block are read before the next block's are stored
            }
        }
        __syncthreads();
    }

    if (act[0]) {
        constexpr float kLn2 = 0.6931471805599453f, kInv = 1.0f / 32768.0f;
        float* so = reinterpret_cast<float*>(&sm.q[lr][0][0][0][0]);   // this warp's two query slots: [16 heads][128 dims] of one position
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            if (!act[r] || (VA_ABL & 64)) continue;
            float la = lA[r], lb = lB[r];
            la += __shfl_xor_sync(0xffffffffu, la, 2);
            lb += __shfl_xor_sync(0xffffffffu, lb, 2);
            la += __shfl_xor_sync(0xffffffffu, la, 8);
            lb += __shfl_xor_sync(0xffffffffu, lb, 8);
            const size_t ir = idx0 + r * row_step;
            float f[4] = {kInv, kInv, kInv, kInv};   // for the heads nb + {0, 1, 4, 5} of this lane's output slots
            if (out != nullptr) {   // the only part: divide by the sum of the weights here
                if (owner) {
                    sm.cor[lr + r][hA] = la > 0.0f ? 1.0f / la : 0.0f;
                    sm.cor[lr + r][hA + 2] = lb > 0.0f ? 1.0f / lb : 0.0f;
                }
                __syncwarp();
                const float2 c01 = *reinterpret_cast<const float2*>(&sm.cor[lr + r][nb]);
                const float2 c45 = *reinterpret_cast<const float2*>(&sm.cor[lr + r][nb + 4]);
                f[0] = c01.x; f[1] = c01.y; f[2] = c45.x; f[3] = c45.y;
            } else if (owner) {
                const size_t ia = ir + static_cast<size_t>(hA) * sp_stride, ib = ia + 2 * static_cast<size_t>(sp_stride);
                part_m[ia] = mrA[r] > -1e29f ? mrA[r] * kLn2 : -INFINITY;
                part_l[ia] = mrA[r] > -1e29f ? la * kInv : 0.0f;
                part_m[ib] = mrB[r] > -1e29f ? mrB[r] * kLn2 : -INFINITY;
                part_l[ib] = mrB[r] > -1e29f ? lb * kInv : 0.0f;
            }
            // slot e of block np: dim 16 * np + hA + 2 * e1, head nb + e0 + 4 * e2; through shared memory so that the card sees whole lines
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                float* sp_o = so + (nb + (e & 1) + 4 * (e >> 2)) * kDim + hA + 2 * ((e >> 1) & 1);
#pragma unroll
                for (int np = 0; np < 8; ++np) sp_o[16 * np] = o[r][np].x[e] * f[(e & 1) + 2 * (e >> 2)];
            }
            __syncwarp();
            float* dst = out != nullptr ? out + (static_cast<size_t>(r0 + r) * n_head + kvh * kHeads) * kDim : part_o + ir * kDim;
            const size_t hstep = out != nullptr ? static_cast<size_t>(kDim) : static_cast<size_t>(sp_stride) * kDim;
#pragma unroll
            for (int h = 0; h < kHeads; ++h) reinterpret_cast<float4*>(dst + h * hstep)[lane] = reinterpret_cast<const float4*>(so + h * kDim)[lane];
            __syncwarp();
        }
    }
}

}   // namespace detail

template <int FMT>
inline bool launch_fmt(const float* q, const void* cache_k, const void* cache_v, float* part_o, float* part_m, float* part_l, float* out,
                       const int* d_pos, int T, int n_head, int n_kv, int sw_win, int kv_cap, bool causal, float scale, int splits,
                       cudaStream_t stream) {
    static bool ready[16] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const size_t smem = sizeof(detail::Smem);
    if (!ready[dev & 15]) {
        if (cudaFuncSetAttribute(detail::k_attn<FMT>, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem)) != cudaSuccess) return false;
        ready[dev & 15] = true;
    }
    const dim3 grid(static_cast<unsigned>(n_kv), static_cast<unsigned>((T + kRows - 1) / kRows), static_cast<unsigned>(splits));
    detail::k_attn<FMT><<<grid, kWarps * 32, smem, stream>>>(q, cache_k, cache_v, part_o, part_m, part_l, out, d_pos, T, n_head, n_kv, sw_win, kv_cap,
                                                         causal, scale, splits, splits);
    return true;
}

// Parts of the earlier positions for T positions: as many as fill the card (160 thread blocks) and fit the partial-sum arrays.
inline int splits_for(int T, int n_kv, int part_rows) {
    const int blocks = n_kv * ((T + kRows - 1) / kRows);
    if (blocks >= 128 || T > part_rows) return 1;
    return std::max(1, std::min({kSplits, part_rows / T, (160 + blocks - 1) / blocks}));
}

// Attention of T positions (those of a round, or a prompt chunk): out[T][n_head][128]. The key and value vectors of the T positions are
// in the cache already. part_o/m/l: the partial-sum arrays of the split kernels with room for part_rows (position, part) pairs.
// false = not handled here.
inline bool launch(int fmt, const float* q, const void* cache_k, const void* cache_v, float* out, float* part_o, float* part_m, float* part_l,
                   int part_rows, const int* d_pos, int T, int n_head, int n_kv, int head_dim, int sw_win, int kv_cap, bool causal, float scale,
                   cudaStream_t stream, int force_splits = 0) {
    if (T < 1 || n_head != n_kv * kHeads || head_dim != kDim || !supports_kv_fmt(fmt)) return false;
    const int splits = force_splits > 0 ? force_splits : splits_for(T, n_kv, part_rows);
    if (splits > 1 && (part_o == nullptr || T * splits > part_rows || splits > 64)) return false;
    float* direct = splits == 1 ? out : nullptr;
    const bool ok = fmt == kFmtQ4_1
        ? launch_fmt<kFmtQ4_1>(q, cache_k, cache_v, part_o, part_m, part_l, direct, d_pos, T, n_head, n_kv, sw_win, kv_cap, causal, scale, splits, stream)
        : launch_fmt<kFmtFp16>(q, cache_k, cache_v, part_o, part_m, part_l, direct, d_pos, T, n_head, n_kv, sw_win, kv_cap, causal, scale, splits, stream);
    if (ok && splits > 1) kernels::launch_gqa_split_reduce(part_o, part_m, part_l, out, T, n_head, head_dim, splits, splits, stream);
    return ok;
}

}   // namespace strata::glimmer::volta_attn
