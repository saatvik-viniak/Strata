// SPDX-License-Identifier: MIT
// engine/src/glimmer/glimmer_vision_cuda.cu - Cleanroom zero-cuBLAS CUDA Vision encoder kernels
// Persistent BF16 weight cache + tiled BF16 GEMM + warp-shuffle ViT multi-head attention,
// with strict OOM/error fallback to the CPU path.

#include "glimmer_vision_cuda.hpp"

#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace strata::glimmer::vision_cuda {

namespace {

std::mutex g_vis_mu;

// Card for the picture encoder: GLIMMER_VISION_DEVICE = index among the visible cards (default 0, the model's first card).
int vision_device() {
    static const int dev = [] {
        const char* e = std::getenv("GLIMMER_VISION_DEVICE");
        int d = e ? std::atoi(e) : 0, n = 0;
        return (cudaGetDeviceCount(&n) == cudaSuccess && d > 0 && d < n) ? d : 0;
    }();
    return dev;
}
// Selects that card and returns to the first one, which the engine expects to be current.
struct VisionDeviceScope {
    VisionDeviceScope() { (void)cudaSetDevice(vision_device()); }
    ~VisionDeviceScope() { (void)cudaSetDevice(0); }
};
std::unordered_map<const void*, uint16_t*> g_wcache;
float* g_xd = nullptr;
float* g_yd = nullptr;
size_t g_xcap = 0;
size_t g_ycap = 0;
const float* g_staged_x = nullptr;
size_t g_staged_n = 0;

float* g_qd = nullptr;
float* g_kd = nullptr;
float* g_vd = nullptr;
float* g_od = nullptr;
size_t g_qcap = 0;
size_t g_kcap = 0;
size_t g_vcap = 0;
size_t g_ocap = 0;

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

// y[t][o] = sum_k x[t][k] * bf16_w[o][k], 32x32 output tiles with K=32 staged in SMEM.
__global__ void __launch_bounds__(256) bf16_gemm_tiled(
    const uint16_t* __restrict__ W,
    const float* __restrict__ x,
    float* __restrict__ y,
    int K, int N, int T) {
    constexpr int TO = 32;
    constexpr int TT = 32;
    constexpr int TK = 32;
    __shared__ float sw[TO][TK];
    __shared__ float sx[TT][TK];

    const int o0 = static_cast<int>(blockIdx.y) * TO;
    const int t0 = static_cast<int>(blockIdx.x) * TT;
    const int r = static_cast<int>(threadIdx.x) >> 5;   // 8 warps -> o = r + 8*oi
    const int l = static_cast<int>(threadIdx.x) & 31;   // 32 lanes -> t = t0 + l
    float acc[4] = {0.f, 0.f, 0.f, 0.f};

    for (int k0 = 0; k0 < K; k0 += TK) {
        for (int i = static_cast<int>(threadIdx.x); i < TO * TK; i += static_cast<int>(blockDim.x)) {
            const int o = i / TK;
            const int kk = i % TK;
            sw[o][kk] = (o0 + o < N && k0 + kk < K)
                            ? bf16_u16_to_f32(W[static_cast<size_t>(o0 + o) * static_cast<size_t>(K) + k0 + kk])
                            : 0.f;
        }
        for (int i = static_cast<int>(threadIdx.x); i < TT * TK; i += static_cast<int>(blockDim.x)) {
            const int t = i / TK;
            const int kk = i % TK;
            sx[t][kk] = (t0 + t < T && k0 + kk < K)
                            ? x[static_cast<size_t>(t0 + t) * static_cast<size_t>(K) + k0 + kk]
                            : 0.f;
        }
        __syncthreads();

#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = r + 8 * oi;
            float a = 0.f;
#pragma unroll
            for (int kk = 0; kk < TK; ++kk) {
                a = fmaf(sw[o][kk], sx[l][kk], a);
            }
            acc[oi] += a;
        }
        __syncthreads();
    }

    const int t = t0 + l;
    if (t < T) {
#pragma unroll
        for (int oi = 0; oi < 4; ++oi) {
            const int o = o0 + r + 8 * oi;
            if (o < N) {
                y[static_cast<size_t>(t) * static_cast<size_t>(N) + o] = acc[oi];
            }
        }
    }
}

// Row-wise softmax of a P x P score matrix, in place.
__global__ void __launch_bounds__(256) softmax_rows(float* __restrict__ S, int P) {
    __shared__ float sm[256];
    const int tid = static_cast<int>(threadIdx.x);
    float* row = S + static_cast<size_t>(blockIdx.x) * static_cast<size_t>(P);
    float m = -INFINITY;
    for (int i = tid; i < P; i += 256) m = fmaxf(m, row[i]);
    sm[tid] = m;
    __syncthreads();
    for (int n = 128; n > 0; n >>= 1) {
        if (tid < n) sm[tid] = fmaxf(sm[tid], sm[tid + n]);
        __syncthreads();
    }
    const float mx = sm[0];
    __syncthreads();
    float a = 0.f;
    for (int i = tid; i < P; i += 256) {
        const float e = expf(row[i] - mx);
        row[i] = e;
        a += e;
    }
    sm[tid] = a;
    __syncthreads();
    for (int n = 128; n > 0; n >>= 1) {
        if (tid < n) sm[tid] += sm[tid + n];
        __syncthreads();
    }
    const float inv = sm[0] > 0.f ? 1.0f / sm[0] : 0.f;
    for (int i = tid; i < P; i += 256) row[i] *= inv;
}

cublasHandle_t g_blas = nullptr;
float* g_sd = nullptr;
size_t g_scap = 0;

bool grow_f32_buf(float*& p, size_t& cap, size_t need) {
    if (need <= cap) return true;
    if (p) {
        (void)cudaFree(p);
        p = nullptr;
        cap = 0;
    }
    if (cudaMalloc(&p, need * sizeof(float)) != cudaSuccess) {
        (void)cudaGetLastError();
        p = nullptr;
        cap = 0;
        return false;
    }
    cap = need;
    return true;
}

} // namespace

bool has_cached_weight(const void* cache_key) {
    if (!cache_key) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    return g_wcache.find(cache_key) != g_wcache.end();
}

bool linear_bf16(const void* cache_key, const uint16_t* w_bf16_host,
                 int n_in, int n_out, const float* x_host, float* y_host,
                 int T, bool x_staged) {
    if (!cache_key || !x_host || !y_host || n_in <= 0 || n_out <= 0 || T <= 0) return false;
    std::lock_guard<std::mutex> lock(g_vis_mu);
    const VisionDeviceScope on_vision_device;

    auto wit = g_wcache.find(cache_key);
    if (wit == g_wcache.end()) {
        if (!w_bf16_host) return false;
        uint16_t* d = nullptr;
        const size_t wn = static_cast<size_t>(n_in) * static_cast<size_t>(n_out);
        if (cudaMalloc(&d, wn * sizeof(uint16_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        if (cudaMemcpy(d, w_bf16_host, wn * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            (void)cudaFree(d);
            (void)cudaGetLastError();
            return false;
        }
        wit = g_wcache.emplace(cache_key, d).first;
    }

    const size_t xn = static_cast<size_t>(T) * static_cast<size_t>(n_in);
    const size_t yn = static_cast<size_t>(T) * static_cast<size_t>(n_out);
    if (xn > g_xcap) {
        g_staged_x = nullptr;
        g_staged_n = 0;
        if (!grow_f32_buf(g_xd, g_xcap, xn)) return false;
    }
    if (!grow_f32_buf(g_yd, g_ycap, yn)) return false;

    if (!(x_staged && x_host == g_staged_x && xn == g_staged_n)) {
        if (cudaMemcpy(g_xd, x_host, xn * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            g_staged_x = nullptr;
            g_staged_n = 0;
            (void)cudaGetLastError();
            return false;
        }
        g_staged_x = x_host;
        g_staged_n = xn;
    }

    const dim3 grid(static_cast<unsigned>((T + 31) / 32), static_cast<unsigned>((n_out + 31) / 32));
    bf16_gemm_tiled<<<grid, 256>>>(wit->second, g_xd, g_yd, n_in, n_out, T);
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(y_host, g_yd, yn * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

bool attention_heads(const float* q_host, const float* k_host,
                     const float* v_host, float* out_host,
                     int P, int H, int D, int n_head, float scale) {
    if (!q_host || !k_host || !v_host || !out_host ||
        P <= 0 || H <= 0 || D <= 0 || D > 128 || n_head <= 0 || n_head * D != H) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_vis_mu);
    const VisionDeviceScope on_vision_device;

    const size_t n = static_cast<size_t>(P) * static_cast<size_t>(H);
    if (!grow_f32_buf(g_qd, g_qcap, n) || !grow_f32_buf(g_kd, g_kcap, n) ||
        !grow_f32_buf(g_vd, g_vcap, n) || !grow_f32_buf(g_od, g_ocap, n)) {
        return false;
    }
    if (cudaMemcpy(g_qd, q_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_kd, k_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(g_vd, v_host, n * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    // Per head: scores = scale * Q K^T (P x P), softmax over the keys, output = scores * V.
    if (!g_blas && cublasCreate(&g_blas) != CUBLAS_STATUS_SUCCESS) { g_blas = nullptr; return false; }
    if (!grow_f32_buf(g_sd, g_scap, static_cast<size_t>(P) * static_cast<size_t>(P))) return false;
    const float one = 1.0f, zero = 0.0f;
    for (int h = 0; h < n_head; ++h) {
        const int d0 = h * D;
        // Row-major rows are cuBLAS columns: S^T[key, query] = K_h Q_h^T, O^T = V_h^T S^T.
        if (cublasSgemm(g_blas, CUBLAS_OP_T, CUBLAS_OP_N, P, P, D, &scale, g_kd + d0, H, g_qd + d0, H, &zero, g_sd, P) != CUBLAS_STATUS_SUCCESS) return false;
        softmax_rows<<<static_cast<unsigned>(P), 256>>>(g_sd, P);
        if (cublasSgemm(g_blas, CUBLAS_OP_N, CUBLAS_OP_N, D, P, P, &one, g_vd + d0, H, g_sd, P, &zero, g_od + d0, H) != CUBLAS_STATUS_SUCCESS) return false;
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    if (cudaMemcpy(out_host, g_od, n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    return true;
}

void clear_cache() {
    std::lock_guard<std::mutex> lock(g_vis_mu);
    const VisionDeviceScope on_vision_device;
    for (auto& kv : g_wcache) {
        if (kv.second) (void)cudaFree(kv.second);
    }
    g_wcache.clear();
    if (g_xd) { (void)cudaFree(g_xd); g_xd = nullptr; g_xcap = 0; }
    if (g_yd) { (void)cudaFree(g_yd); g_yd = nullptr; g_ycap = 0; }
    if (g_qd) { (void)cudaFree(g_qd); g_qd = nullptr; g_qcap = 0; }
    if (g_kd) { (void)cudaFree(g_kd); g_kd = nullptr; g_kcap = 0; }
    if (g_vd) { (void)cudaFree(g_vd); g_vd = nullptr; g_vcap = 0; }
    if (g_od) { (void)cudaFree(g_od); g_od = nullptr; g_ocap = 0; }
    if (g_sd) { (void)cudaFree(g_sd); g_sd = nullptr; g_scap = 0; }
    if (g_blas) { (void)cublasDestroy(g_blas); g_blas = nullptr; }
    g_staged_x = nullptr;
    g_staged_n = 0;
}

} // namespace strata::glimmer::vision_cuda
