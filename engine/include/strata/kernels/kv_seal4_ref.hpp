// include/strata/kernels/kv_seal4_ref.hpp - CPU reference of the Seal4 codec (host-only, no CUDA).
//
// Mirrors, stage for stage, the device math in src/kernels/cuda/kv_seal4.cu (upstream
// q4_sealkv_bw.cu): sign rotation D (seal_sign), normalized FWHT-128 H, per-channel block
// mean quantized to 4 bits with scale maxAbs/7.5, per-token RMS of the residual, and
// Lloyd-Max centroid quantization via the 15 midpoints (quant_lloyd4). The FWHT below
// applies the same butterfly stages in the same order as warp_fwht128 (bit 0,1 local to a
// lane's 4 elements, then lane bits 2..6), each stage (a+b, a-b), scaled by 1/sqrt(128),
// so results track the device kernel to float rounding, not merely semantically.
// FP16 conversions use f16_bits.hpp (round-to-nearest-even, written out) in place of the
// device __float2half_rn; for the value ranges the codec stores (scales/stds) they agree.
#pragma once

#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_seal4.hpp"

#include <cmath>
#include <cstdint>

namespace strata::kernels {

inline float kv_seal4_ref_sign(int d) {
    return (((static_cast<uint32_t>(d) * 0x9E3779B1u) >> 7) & 1u) ? -1.0f : 1.0f;
}

// Normalized FWHT-128 on a plain array: exact involution (H = H^T = H^-1).
inline void kv_seal4_ref_fwht128(float v[128]) {
    for (int bit = 0; bit < 7; ++bit) {
        for (int i = 0; i < 128; ++i) {
            if (i & (1 << bit)) continue;
            const float a = v[i], b = v[i | (1 << bit)];
            v[i] = a + b;
            v[i | (1 << bit)] = a - b;
        }
    }
    constexpr float kNorm = 0.08838834764831845f;  // 1 / sqrt(128), as the device kernel
    for (int k = 0; k < 128; ++k) v[k] *= kNorm;
}

inline constexpr float kSealLloyd4Ref[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f};
inline constexpr float kSealMid4Ref[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.09925f, -0.79955f, -0.5224f, -0.2582f,
    0.0f,
    0.2582f,  0.5224f,  0.79955f,  1.09925f,  1.4371f,  1.8435f,  2.4008f};

// quant_lloyd4: count of midpoints <= z (the device binary search is exact for sorted mids).
inline uint32_t kv_seal4_ref_quant(float z) {
    uint32_t c = 0;
    for (int i = 0; i < 15; ++i) c += (z >= kSealMid4Ref[i]) ? 1u : 0u;
    return c;
}

// Encode one 16x128 half-block (in[t][d], original domain) into a SealBlock4, exactly as
// k_seal_encode_host/k_seal_encode_dev_step do: rotate (D then H), block mean -> ms + mean_q4,
// per-token residual RMS (stored via fp16), Lloyd-Max codes of residual/std.
inline void kv_seal4_ref_encode(const float in[16][128], SealBlock4& blk) {
    float rot[16][128];
    for (int t = 0; t < 16; ++t) {
        for (int d = 0; d < 128; ++d) rot[t][d] = in[t][d] * kv_seal4_ref_sign(d);
        kv_seal4_ref_fwht128(rot[t]);
    }
    float mu[128] = {};
    for (int d = 0; d < 128; ++d) {
        float s = 0.0f;
        for (int t = 0; t < 16; ++t) s += rot[t][d];
        mu[d] = s * (1.0f / 16.0f);
    }
    float max_abs = 0.0f;
    for (int d = 0; d < 128; ++d) max_abs = std::fmax(max_abs, std::fabs(mu[d]));
    const float ms = (max_abs > 0.0f) ? (max_abs / 7.5f) : 0.0f;
    const uint16_t ms_h = f16_from_f32(ms);
    blk.mean_scale_f16 = ms_h;
    blk.pad0 = 0;
    const float ms_q = f32_from_f16(ms_h);  // device decodes with the exact stored fp16 scale
    const float inv_ms = (ms_q > 0.0f) ? (1.0f / ms_q) : 0.0f;
    float mu_hat[128];
    for (int d = 0; d < 128; ++d) {
        int q = static_cast<int>(std::rint(mu[d] * inv_ms + 7.5f));
        q = q < 0 ? 0 : (q > 15 ? 15 : q);
        mu_hat[d] = (static_cast<float>(q) - 7.5f) * ms_q;
        if ((d & 1) == 0) blk.mean_q4[d / 2] = static_cast<uint8_t>(q);
        else blk.mean_q4[d / 2] |= static_cast<uint8_t>(q << 4);
    }
    for (int t = 0; t < 16; ++t) {
        float var = 0.0f;
        float res[128];
        for (int d = 0; d < 128; ++d) {
            res[d] = rot[t][d] - mu_hat[d];
            var += res[d] * res[d];
        }
        const float std_v = std::sqrt(var * (1.0f / 128.0f));
        const uint16_t std_h = f16_from_f32(std_v);
        blk.tok_std_f16[t] = std_h;
        const float std_q = f32_from_f16(std_h);
        const float inv_std = (std_q > 1e-12f) ? (1.0f / std_q) : 0.0f;
        for (int d = 0; d < 128; ++d) {
            const uint32_t q = kv_seal4_ref_quant(res[d] * inv_std);
            if ((d & 1) == 0) blk.codes[t * 64 + d / 2] = static_cast<uint8_t>(q);
            else blk.codes[t * 64 + d / 2] |= static_cast<uint8_t>(q << 4);
        }
    }
}

// Decode one 16x128 half-block back to the ORIGINAL domain (inverse of encode's rotation:
// FWHT (self-inverse) then D, matching the attention kernel's acc_s epilogue).
inline void kv_seal4_ref_decode(const SealBlock4& blk, float out[16][128]) {
    const float ms = f32_from_f16(blk.mean_scale_f16);
    float mu_hat[128];
    for (int d = 0; d < 128; ++d) {
        const uint8_t b = blk.mean_q4[d / 2];
        const int q = (d & 1) == 0 ? (b & 0x0Fu) : (b >> 4);
        mu_hat[d] = (static_cast<float>(q) - 7.5f) * ms;
    }
    for (int t = 0; t < 16; ++t) {
        const float st = f32_from_f16(blk.tok_std_f16[t]);
        float rot[128];
        for (int d = 0; d < 128; ++d) {
            const uint8_t b = blk.codes[t * 64 + d / 2];
            const int q = (d & 1) == 0 ? (b & 0x0Fu) : (b >> 4);
            rot[d] = std::fma(st, kSealLloyd4Ref[q], mu_hat[d]);
        }
        kv_seal4_ref_fwht128(rot);
        for (int d = 0; d < 128; ++d) out[t][d] = rot[d] * kv_seal4_ref_sign(d);
    }
}

}  // namespace strata::kernels
