// src/kernels/kv_seal4_ref_test.cpp - CPU-only test of the Seal4 codec reference (no CUDA).
// Checks: block sizes (1136 B, 568 B/cell K+V at 2x256), FWHT-128 involution + orthogonality
// (<DHq, DHk> == <q,k>), Lloyd quantizer boundaries, zero/constant blocks, and encode->decode
// round-trip error on random + real-shaped (2 heads x 2 halves x 16 tok x 128) data.
#include "strata/kernels/kv_seal4_ref.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
using strata::kernels::SealBlock4;
}  // namespace

int main() {
    using namespace strata::kernels;

    // Layout / sizes (the campaign's headline numbers).
    check(sizeof(SealBlock4) == 1136, "SealBlock4 == 1136 B");
    check(kv_seal_block_bytes(4) == 1136, "block bytes (4-bit)");
    check(kv_seal_per_cell_bytes(2, 256, 4) == 284, "per-pool per-cell == 284 B");
    check(kv_seal4_bytes_per_cell(2, 256) == 568, "K+V per cell == 568 B (2 heads x 256 dim)");
    check(kv_seal_block_pool_bytes(2, 256, 4) == 4544, "one pool block (16 tok) == 4544 B");
    check(kv_seal_aux_bytes(2, 256) == 786448, "aux (sink128+ring256, both pools) == 786448 B");

    // FWHT involution + orthogonality of D*H.
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    float a[128], b[128];
    for (int i = 0; i < 128; ++i) { a[i] = nd(rng); b[i] = nd(rng); }
    float abit[128] = {}, bbit[128] = {};
    for (int i = 0; i < 128; ++i) { abit[i] = a[i] * kv_seal4_ref_sign(i); bbit[i] = b[i] * kv_seal4_ref_sign(i); }
    kv_seal4_ref_fwht128(abit);
    kv_seal4_ref_fwht128(bbit);
    double dot_a = 0, dot_b = 0;
    for (int i = 0; i < 128; ++i) { dot_a += (double) a[i] * b[i]; dot_b += (double) abit[i] * bbit[i]; }
    check(std::fabs(dot_a - dot_b) < 1e-3 * (1.0 + std::fabs(dot_a)), "D*H preserves dot products");
    // Involution: applying D*H twice returns the input (H*D*H*D = I is false in general, so
    // check the correct inverse: v -> H(D v) inverted by D(H w)).
    float w[128];
    for (int i = 0; i < 128; ++i) w[i] = abit[i];
    kv_seal4_ref_fwht128(w);
    double max_err = 0;
    for (int i = 0; i < 128; ++i) max_err = std::fmax(max_err, (double) std::fabs(w[i] * kv_seal4_ref_sign(i) - a[i]));
    check(max_err < 1e-5, "FWHT+sign inverse returns the input");

    // Lloyd quantizer: centroids' own midpoints, extremes clamp.
    check(kv_seal4_ref_quant(-100.0f) == 0 && kv_seal4_ref_quant(100.0f) == 15, "quant clamps at extremes");
    check(kv_seal4_ref_quant(0.0f) == 8, "quant(0) == first positive centroid");
    for (int q = 0; q < 16; ++q) check(kv_seal4_ref_quant(kSealLloyd4Ref[q]) == (uint32_t) q, "quant(centroid) == its code");

    // Zero block: mean scale 0, decode exactly zero.
    {
        float in[16][128] = {};
        SealBlock4 blk{};
        kv_seal4_ref_encode(in, blk);
        float out[16][128];
        kv_seal4_ref_decode(blk, out);
        double e = 0;
        for (auto& row : out) for (float x : row) e = std::fmax(e, std::fabs((double) x));
        check(blk.mean_scale_f16 == 0, "zero block: mean_scale == 0");
        check(e == 0.0, "zero block decodes to exactly zero");
    }
    // Constant block: residual ~0, decode == constant (mean path exact to fp16 scale rounding).
    {
        float in[16][128];
        for (auto& row : in) for (int d = 0; d < 128; ++d) row[d] = 0.5f + 0.01f * (d % 7);
        SealBlock4 blk{};
        kv_seal4_ref_encode(in, blk);
        float out[16][128];
        kv_seal4_ref_decode(blk, out);
        double e = 0;
        for (int t = 0; t < 16; ++t) for (int d = 0; d < 128; ++d) e = std::fmax(e, std::fabs((double) out[t][d] - in[t][d]));
        check(e < 0.05, "constant block decodes to the constant");
    }
    // Random round-trip (real-shaped: 2 kv heads x 2 halves). Bound: residual RMS * max
    // centroid step (~0.65 of std per element worst case after inverse rotation spread).
    {
        double sq_in = 0, sq_err = 0;
        long n = 0;
        for (int head = 0; head < 2; ++head) for (int half = 0; half < 2; ++half) {
            float in[16][128];
            for (auto& row : in) for (float& x : row) x = nd(rng) * 2.0f;
            SealBlock4 blk{};
            kv_seal4_ref_encode(in, blk);
            float out[16][128];
            kv_seal4_ref_decode(blk, out);
            for (int t = 0; t < 16; ++t) for (int d = 0; d < 128; ++d) {
                const double v = in[t][d];
                sq_in += v * v;
                const double er = out[t][d] - v;
                sq_err += er * er;
                ++n;
            }
        }
        const double rel = std::sqrt(sq_err / sq_in);
        std::printf("seal4 round-trip: rel-RMS err = %.4f over %ld values (2 heads x 2 halves x 16 x 128, N(0,2))\n", rel, n);
        check(rel < 0.20, "round-trip rel-RMS < 0.20 (4-bit Lloyd-Max after rotation)");
    }

    if (g_fail == 0) std::printf("kv_seal4_ref_test: ALL PASSED\n");
    return g_fail == 0 ? 0 : 1;
}
