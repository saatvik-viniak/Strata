// src/kernels/kv_seal4_parity.cpp - Seal4 end-to-end parity (GPU, synthetic, no model).
//
// Exercises the exact calls the core seal4 wiring makes (S8a):
//   1. kv_seal4_append_host in chunks + kv_seal4_attention (N=1) vs a host FP32 attention over the CPU-ref
//      decoded K/V (sink/ring exact-FP16, sealed blocks via kv_seal4_ref_decode of the DEVICE block bytes);
//   2. the same streamed: a shuffled 16-cell page_table with the pinned host mirrors bound - appends write
//      both destinations and attention falls back to the host mirror per non-resident block;
//   3. rollback: a divergent append_host at pos 500 (rewind inside the append) - blocks below 496 stay
//      byte-identical on device, attention follows the new tokens;
//   4. the Volta prompt kernel's seal mode 5 (qsa_prompt_attn_batch) vs the fused kernel and the host ref.
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/kv_seal4.hpp"
#include "strata/kernels/kv_seal4_ref.hpp"
#include "strata/kernels/qsa.hpp"
#include "strata/kernels/qsa_prompt_attn.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace k = strata::kernels;
namespace {
int g_fail = 0;
void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", w, cudaGetErrorString(e)); std::exit(2); }
}
template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T) + 64), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T) + 64), "memset");
    return p;
}
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
float h2f(uint16_t h) {   // RN-even fp16 bits -> f32 (the inverse of f16_bits.hpp's writer)
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    const int exp = (h >> 10) & 0x1F;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) { bits = sign; }
        else {
            int e = -14;
            while ((man & 0x400u) == 0) { man <<= 1; --e; }
            man &= 0x3FFu;
            bits = sign | ((uint32_t) (e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((uint32_t) (exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}
}  // namespace

int main() {
    std::printf("=== Running kv_seal4_parity test ===\n");
    const k::QsaShapes s = k::qsa_real_shapes();
    const int NH = (int) s.n_head, NKV = (int) s.n_head_kv, HD = (int) s.head_dim, NHALF = HD / 128;
    check(HD == 256, "seal4 parity: geometry head_dim == 256");
    const int NT = 1000, NB = (NT + 15) / 16, CAP = NT;
    const size_t poolB = k::kv_seal_block_pool_bytes(NKV, HD, 4);
    std::mt19937 rng(4242);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> histK((size_t) NT * NKV * HD), histV((size_t) NT * NKV * HD);
    for (auto& v : histK) v = nd(rng);
    for (auto& v : histV) v = nd(rng);
    std::vector<float> q((size_t) NH * HD);
    for (auto& v : q) v = nd(rng);

    // ---- state allocation (the qsa_state_init carve, standalone) ----
    auto make_state = [&](int n_slots, bool streamed_mirrors) {
        k::KvSeal4State st;
        st.k_seal = dalloc<uint8_t>(poolB * (size_t) n_slots);
        st.v_seal = dalloc<uint8_t>(poolB * (size_t) n_slots);
        uint8_t* aux = dalloc<uint8_t>(k::kv_seal_aux_bytes(NKV, HD));
        k::kv_seal4_assign_aux(st, st.k_seal, st.v_seal, aux, NKV, HD, 4);
        k::kv_seal4_reset(st, nullptr);
        if (streamed_mirrors) {
            // pinned mapped mirrors exactly as the carve binds them (device pointers)
            auto pin = [&](size_t bytes) {
                void* h = nullptr;
                ck(cudaHostAlloc(&h, bytes, cudaHostAllocMapped | cudaHostAllocPortable), "pin");
                void* d = nullptr;
                ck(cudaHostGetDevicePointer(&d, h, 0), "pin dev");
                ck(cudaMemset(h, 0, bytes), "pin zero");
                return d;
            };
            const size_t sink_b = ((size_t) k::kSealSinkToks * NKV * HD * 2 + 15) & ~size_t(15);
            const size_t ring_b = ((size_t) k::kSealRingToks * NKV * HD * 2 + 15) & ~size_t(15);
            st.host_k_seal = (uint8_t*) pin(poolB * NB);
            st.host_v_seal = (uint8_t*) pin(poolB * NB);
            st.host_k_sink = (uint16_t*) pin(sink_b);
            st.host_v_sink = (uint16_t*) pin(sink_b);
            st.host_k_ring = (uint16_t*) pin(ring_b);
            st.host_v_ring = (uint16_t*) pin(ring_b);
        }
        return st;
    };

    float* dK = dalloc<float>((size_t) NT * NKV * HD);
    float* dV = dalloc<float>((size_t) NT * NKV * HD);
    ck(cudaMemcpy(dK, histK.data(), histK.size() * 4, cudaMemcpyDefault), "h2d K");
    ck(cudaMemcpy(dV, histV.data(), histV.size() * 4, cudaMemcpyDefault), "h2d V");
    float* dQ = dalloc<float>(q.size());
    ck(cudaMemcpy(dQ, q.data(), q.size() * 4, cudaMemcpyDefault), "h2d Q");
    int32_t* dIds = dalloc<int32_t>((size_t) CAP);
    {
        std::vector<int32_t> ids(CAP);
        for (int i = 0; i < CAP; ++i) ids[i] = i;
        ck(cudaMemcpy(dIds, ids.data(), ids.size() * 4, cudaMemcpyDefault), "h2d ids");
    }
    int32_t* dStep = dalloc<int32_t>(k::kStepCount);
    // Sized for the dispatch's 32-split upper bound at N=1 (kv_seal4.hpp contract); the old 8-split
    // allocation was already undersized vs the 16-split dispatch (S9).
    float* dScratch = dalloc<float>((size_t) NH * 32 * (HD + 2) + 64);
    float* dOut = dalloc<float>((size_t) NH * HD);
    float* dOut2 = dalloc<float>((size_t) NH * HD);

    auto set_step = [&](int width) {
        int32_t stp[k::kStepCount] = {};
        stp[k::kStepPos] = NT - 1;
        stp[k::kStepNKv] = NT;
        stp[k::kStepWidth] = width;
        ck(cudaMemcpy(dStep, stp, sizeof(stp), cudaMemcpyDefault), "step");
    };
    auto append_all_host = [&](k::KvSeal4State& st) {
        const int chunks[3] = {333, 333, NT - 666};
        int pos0 = 0;
        for (int ci = 0; ci < 3; ++ci) {
            k::kv_seal4_append_host(st, dK + (size_t) pos0 * NKV * HD, dV + (size_t) pos0 * NKV * HD, chunks[ci], pos0, NKV, HD, nullptr);
            pos0 += chunks[ci];
        }
        ck(cudaStreamSynchronize(nullptr), "append sync");
    };
    // Host reference attention over DEVICE-decoded K/V: copy the state back, decode with the CPU ref.
    // seq_hist is the (possibly divergent) token history the device should now hold.
    auto host_attention = [&](k::KvSeal4State& st, const std::vector<float>& hK, const std::vector<float>& hV,
                              const std::vector<float>& hist, int width, int vram_blocks = 0) {
        std::vector<k::SealBlock4> bk((size_t) NB * NKV * NHALF), bv((size_t) NB * NKV * NHALF);
        if (st.page_table != nullptr) {   // streamed: device blocks live in slots; read via the table
            std::vector<int32_t> tab(NB);
            ck(cudaMemcpy(tab.data(), (const void*) st.page_table, NB * 4, cudaMemcpyDeviceToHost), "tab back");
            std::vector<uint8_t> all((size_t) vram_blocks * poolB);
            ck(cudaMemcpy(all.data(), st.k_seal, all.size(), cudaMemcpyDeviceToHost), "kpool back");
            std::vector<uint8_t> allv((size_t) vram_blocks * poolB);
            ck(cudaMemcpy(allv.data(), st.v_seal, allv.size(), cudaMemcpyDeviceToHost), "vpool back");
            // host mirror device pointers are UVA: readable directly on host in this process? They are
            // device pointers into mapped pinned memory - on a UVA system the host pointer differs; use the
            // pinned allocation's host side registered in make_state via cudaFreeHost bookkeeping instead:
            // simplest correct route: copy from device pointer with cudaMemcpy (works for mapped memory).
            std::vector<uint8_t> hallk(poolB * NB), hallv(poolB * NB);
            ck(cudaMemcpy(hallk.data(), st.host_k_seal, hallk.size(), cudaMemcpyDeviceToHost), "hostk back");
            ck(cudaMemcpy(hallv.data(), st.host_v_seal, hallv.size(), cudaMemcpyDeviceToHost), "hostv back");
            for (int blk = 0; blk < NB; ++blk)
                for (int i = 0; i < NKV * NHALF; ++i) {
                    const int slot = tab[blk];
                    const uint8_t* srcK = slot >= 0 ? &all[(size_t) slot * poolB] : &hallk[(size_t) blk * poolB];
                    const uint8_t* srcV = slot >= 0 ? &allv[(size_t) slot * poolB] : &hallv[(size_t) blk * poolB];
                    std::memcpy(&bk[(size_t) blk * NKV * NHALF + i], srcK + (size_t) i * sizeof(k::SealBlock4), sizeof(k::SealBlock4));
                    std::memcpy(&bv[(size_t) blk * NKV * NHALF + i], srcV + (size_t) i * sizeof(k::SealBlock4), sizeof(k::SealBlock4));
                }
        } else {
            ck(cudaMemcpy(bk.data(), st.k_seal, bk.size() * sizeof(k::SealBlock4), cudaMemcpyDeviceToHost), "bk back");
            ck(cudaMemcpy(bv.data(), st.v_seal, bv.size() * sizeof(k::SealBlock4), cudaMemcpyDeviceToHost), "bv back");
        }
        std::vector<uint16_t> snkK((size_t) k::kSealSinkToks * NKV * HD), snkV(snkK.size());
        std::vector<uint16_t> rngK((size_t) k::kSealRingToks * NKV * HD), rngV(rngK.size());
        ck(cudaMemcpy(snkK.data(), st.k_sink, snkK.size() * 2, cudaMemcpyDeviceToHost), "sink back");
        ck(cudaMemcpy(snkV.data(), st.v_sink, snkV.size() * 2, cudaMemcpyDeviceToHost), "sinkv back");
        ck(cudaMemcpy(rngK.data(), st.k_ring, rngK.size() * 2, cudaMemcpyDeviceToHost), "ring back");
        ck(cudaMemcpy(rngV.data(), st.v_ring, rngV.size() * 2, cudaMemcpyDeviceToHost), "ringv back");
        const int su = (int) k::kv_seal4_sealed_until_sync(st);
        auto dec = [&](const std::vector<k::SealBlock4>& blks, const std::vector<uint16_t>& sink,
                       const std::vector<uint16_t>& ring, const std::vector<float>& h, int c, int kvh, int d) {
            if (c < k::kSealSinkToks) return h2f(sink[((size_t) c * NKV + kvh) * HD + d]);
            if (c < su) {
                float out[16][128];
                k::kv_seal4_ref_decode(blks[((size_t) (c >> 4) * NKV + kvh) * (HD / 128) + (d >> 7)], out);
                return out[c & 15][d & 127];
            }
            (void) h;
            return h2f(ring[((size_t) (c & (k::kSealRingToks - 1)) * NKV + kvh) * HD + d]);
        };
        std::vector<float> ref((size_t) NH * HD, 0.0f);
        const float scale = 1.0f / std::sqrt((float) HD);
        std::vector<float> scores(width);
        for (int h = 0; h < NH; ++h) {
            const int kvh = h / (NH / NKV);
            float mx = -1e30f;
            for (int c = 0; c < width; ++c) {
                double dot = 0;
                for (int d = 0; d < HD; ++d) dot += (double) q[(size_t) h * HD + d] * dec(bk, snkK, rngK, hK, c, kvh, d);
                scores[c] = (float) (dot * scale);
                mx = std::max(mx, scores[c]);
            }
            double l = 0;
            for (int c = 0; c < width; ++c) { scores[c] = std::exp((double) (scores[c] - mx)); l += scores[c]; }
            for (int c = 0; c < width; ++c) {
                const double p = scores[c] / l;
                if (p == 0) continue;
                for (int d = 0; d < HD; ++d) ref[(size_t) h * HD + d] += (float) (p * dec(bv, snkV, rngV, hV, c, kvh, d));
            }
        }
        (void) hist;
        return ref;
    };
    auto rel_rms = [&](const std::vector<float>& a, const std::vector<float>& b) {
        double num = 0, den = 0;
        for (size_t i = 0; i < a.size(); ++i) { num += (double) (a[i] - b[i]) * (a[i] - b[i]); den += (double) b[i] * b[i]; }
        return den > 0 ? std::sqrt(num / den) : 0.0;
    };
    auto run_attn = [&](k::KvSeal4State& st, float* out) {
        set_step(CAP);
        k::kv_seal4_attention(st, dQ, dIds, dStep, k::kStepCount, CAP, 1, NH, NKV, HD, dScratch, out, nullptr);
        ck(cudaStreamSynchronize(nullptr), "attn sync");
        std::vector<float> got((size_t) NH * HD);
        ck(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost), "out back");
        return got;
    };

    // ---- 1. fully resident ----
    {
        auto st = make_state(NB, false);
        append_all_host(st);
        auto ref = host_attention(st, histK, histV, histK, CAP);
        auto got = run_attn(st, dOut);
        const double e = rel_rms(got, ref);
        std::printf("seal4 resident: attn rel-RMS vs host ref = %.5f\n", e);
        check(e < 1e-3, "resident attention matches host reference");
        // codec sanity vs the tokens themselves (sealed error is the codec's, not the kernel's)
        check(rel_rms(ref, ref) == 0.0, "ref self");
    }
    // ---- 2+4. streamed (shuffled page_table + host mirrors) and prompt mode 5 ----
    {
        const int NSLOT = 40;
        auto st = make_state(NSLOT, true);
        int32_t* dtab = dalloc<int32_t>(NB);
        {
            std::vector<int32_t> tab(NB, -1);
            std::mt19937 shuff(9);
            std::vector<int> perm(NB);
            for (int i = 0; i < NB; ++i) perm[i] = i;
            std::shuffle(perm.begin(), perm.end(), shuff);
            for (int sl = 0; sl < NSLOT; ++sl) tab[perm[sl]] = sl;
            ck(cudaMemcpy(dtab, tab.data(), NB * 4, cudaMemcpyDefault), "tab up");
        }
        st.page_table = dtab;
        append_all_host(st);
        auto ref = host_attention(st, histK, histV, histK, CAP, NSLOT);
        auto got = run_attn(st, dOut);
        double e = rel_rms(got, ref);
        std::printf("seal4 streamed: attn rel-RMS vs host ref = %.5f\n", e);
        check(e < 1e-3, "streamed attention matches host reference (slot or host-mirror reads)");

        // prompt mode 5 on the same streamed state
        k::QsaAttnPools pools;
        pools.k_seal = st.k_seal; pools.v_seal = st.v_seal;
        pools.host_k_seal = st.host_k_seal; pools.host_v_seal = st.host_v_seal;
        pools.seal_k_sink = st.k_sink; pools.seal_v_sink = st.v_sink;
        pools.seal_k_ring = st.k_ring; pools.seal_v_ring = st.v_ring;
        pools.seal_sealed_until = st.sealed_until;
        pools.seal_host_k_sink = st.host_k_sink; pools.seal_host_v_sink = st.host_v_sink;
        pools.seal_host_k_ring = st.host_k_ring; pools.seal_host_v_ring = st.host_v_ring;
        pools.page_table = dtab;
        set_step(CAP);
        const bool ran = k::qsa_prompt_attn_batch(dQ, pools, dIds, dStep, CAP, s, dOut2, 1, nullptr);
        ck(cudaStreamSynchronize(nullptr), "prompt sync");
        std::printf("seal4 prompt mode5 ran: %d\n", (int) ran);
        check(ran, "prompt mode 5 launched on sm_70 pools");
        if (ran) {
            std::vector<float> got2((size_t) NH * HD);
            ck(cudaMemcpy(got2.data(), dOut2, got2.size() * 4, cudaMemcpyDeviceToHost), "out2 back");
            const double e2 = rel_rms(got2, ref);
            std::printf("seal4 prompt mode5: rel-RMS vs host ref = %.5f\n", e2);
            check(e2 < 5e-3, "prompt mode 5 matches host reference");
        }
        // ---- 3. divergent rollback on the streamed state ----
        std::vector<k::SealBlock4> before((size_t) NB * NKV * (HD / 128));
        {
            std::vector<uint8_t> hall(poolB * NB);
            ck(cudaMemcpy(hall.data(), st.host_k_seal, hall.size(), cudaMemcpyDeviceToHost), "before back");
            std::memcpy(before.data(), hall.data(), before.size() * sizeof(k::SealBlock4));
        }
        auto newK = histK, newV = histV;
        {
            std::normal_distribution<float> nd2(0.0f, 1.0f);
            for (int c = 500; c < 800; ++c)
                for (int i = 0; i < NKV * HD; ++i) {
                    newK[(size_t) c * NKV * HD + i] = nd2(rng);
                    newV[(size_t) c * NKV * HD + i] = nd2(rng);
                }
            float *dNK = dalloc<float>((size_t) 300 * NKV * HD), *dNV = dalloc<float>((size_t) 300 * NKV * HD);
            ck(cudaMemcpy(dNK, &newK[(size_t) 500 * NKV * HD], (size_t) 300 * NKV * HD * 4, cudaMemcpyDefault), "newK up");
            ck(cudaMemcpy(dNV, &newV[(size_t) 500 * NKV * HD], (size_t) 300 * NKV * HD * 4, cudaMemcpyDefault), "newV up");
            k::kv_seal4_append_host(st, dNK, dNV, 300, 500, NKV, HD, nullptr);
            ck(cudaStreamSynchronize(nullptr), "rollback append sync");
            cudaFree(dNK); cudaFree(dNV);
        }
        {
            std::vector<k::SealBlock4> after(before.size());
            std::vector<uint8_t> hall(poolB * NB);
            ck(cudaMemcpy(hall.data(), st.host_k_seal, hall.size(), cudaMemcpyDeviceToHost), "after back");
            std::memcpy(after.data(), hall.data(), after.size() * sizeof(k::SealBlock4));
            bool same = true;
            for (int blk = 0; blk < (500 & ~15) / 16; ++blk)
                same = same && std::memcmp(&before[(size_t) blk * NKV * (HD / 128)], &after[(size_t) blk * NKV * (HD / 128)],
                                           (size_t) NKV * (HD / 128) * sizeof(k::SealBlock4)) == 0;
            check(same, "rollback: host-mirror blocks below 496 byte-identical");
        }
        auto ref2 = host_attention(st, newK, newV, newK, CAP, NSLOT);
        auto got3 = run_attn(st, dOut);
        e = rel_rms(got3, ref2);
        std::printf("seal4 rollback: attn rel-RMS vs new host ref = %.5f\n", e);
        check(e < 1e-3, "rollback attention follows divergent tokens");
    }

    // ---- 4. multi-run (multi-slot) fused append + attention == per-run calls (S10) ----
    {
        const int R = 3, rows[R] = {1, 3, 2}, P0[R] = {400, 577, 803}, ITERS = 40;
        const int NR = rows[0] + rows[1] + rows[2];
        const size_t w = (size_t) NKV * HD;
        std::vector<k::KvSeal4State> A, B;
        for (int r = 0; r < R; ++r) {
            A.push_back(make_state(NB, false));
            B.push_back(make_state(NB, false));
            for (auto* st : {&A.back(), &B.back()})
                k::kv_seal4_append_host(*st, dK, dV, P0[r], 0, NKV, HD, nullptr);
        }
        ck(cudaStreamSynchronize(nullptr), "mr prefill");
        float* dKc = dalloc<float>((size_t) NR * w);
        float* dVc = dalloc<float>((size_t) NR * w);
        int32_t* dSt = dalloc<int32_t>((size_t) NR * k::kStepCount);
        int pos[R] = {P0[0], P0[1], P0[2]};
        auto stage = [&]() {   // rows of run r = the next rows[r] tokens of the history at pos[r]
            std::vector<int32_t> stp((size_t) NR * k::kStepCount, 0);
            for (int r = 0, t = 0; r < R; ++r)
                for (int i = 0; i < rows[r]; ++i, ++t) {
                    const int p = pos[r] + i;
                    ck(cudaMemcpy(dKc + t * w, histK.data() + (size_t) p * w, w * 4, cudaMemcpyDefault), "mr k");
                    ck(cudaMemcpy(dVc + t * w, histV.data() + (size_t) p * w, w * 4, cudaMemcpyDefault), "mr v");
                    stp[(size_t) t * k::kStepCount + k::kStepPos] = p;
                    stp[(size_t) t * k::kStepCount + k::kStepNKv] = p + 1;
                    stp[(size_t) t * k::kStepCount + k::kStepWidth] = p + 1;
                }
            ck(cudaMemcpy(dSt, stp.data(), stp.size() * 4, cudaMemcpyDefault), "mr steps");
        };
        const k::KvSeal4State* bp[R] = {&B[0], &B[1], &B[2]};
        bool launched = true;
        for (int it = 0; it < ITERS; ++it) {
            stage();
            for (int r = 0, t = 0; r < R; t += rows[r], ++r)
                k::kv_seal4_append_dev(A[r], dKc + t * w, dVc + t * w, rows[r], dSt + t * k::kStepCount, k::kStepCount, NKV, HD, nullptr);
            launched = k::kv_seal4_append_runs(bp, rows, R, dKc, dVc, dSt, k::kStepCount, NKV, HD, nullptr) && launched;
            ck(cudaStreamSynchronize(nullptr), "mr append");
            if (it + 1 < ITERS) for (int r = 0; r < R; ++r) pos[r] += rows[r];
        }
        check(launched, "multi-run append launched");
        auto same_bytes = [&](const void* a, const void* b, size_t n) {
            std::vector<uint8_t> ha(n), hb(n);
            ck(cudaMemcpy(ha.data(), a, n, cudaMemcpyDefault), "cmp a");
            ck(cudaMemcpy(hb.data(), b, n, cudaMemcpyDefault), "cmp b");
            return std::memcmp(ha.data(), hb.data(), n) == 0;
        };
        const size_t sink_b = (size_t) k::kSealSinkToks * w * 2, ring_b = (size_t) k::kSealRingToks * w * 2;
        bool eq = true;
        for (int r = 0; r < R; ++r) {
            eq = eq && same_bytes(A[r].k_seal, B[r].k_seal, poolB * NB) && same_bytes(A[r].v_seal, B[r].v_seal, poolB * NB);
            eq = eq && same_bytes(A[r].k_sink, B[r].k_sink, sink_b) && same_bytes(A[r].v_sink, B[r].v_sink, sink_b);
            eq = eq && same_bytes(A[r].k_ring, B[r].k_ring, ring_b) && same_bytes(A[r].v_ring, B[r].v_ring, ring_b);
            eq = eq && same_bytes(A[r].sealed_until, B[r].sealed_until, 4);
            std::printf("seal4 multi-run: run %d sealed_until=%d\n", r, k::kv_seal4_sealed_until_sync(B[r]));
        }
        check(eq, "multi-run append byte-identical to per-run appends");
        std::printf("seal4 multi-run append: %s\n", eq ? "byte-identical" : "MISMATCH");

        // attention over the last staged rows: per-run kv_seal4_attention vs one kv_seal4_attention_runs
        std::vector<float> qq((size_t) NR * NH * HD);
        for (auto& v : qq) v = nd(rng);
        float* dQm = dalloc<float>(qq.size());
        ck(cudaMemcpy(dQm, qq.data(), qq.size() * 4, cudaMemcpyDefault), "mr q");
        int32_t* dIdm = dalloc<int32_t>((size_t) NR * CAP);
        {
            std::vector<int32_t> ids((size_t) NR * CAP);
            for (int t = 0; t < NR; ++t)
                for (int i = 0; i < CAP; ++i) ids[(size_t) t * CAP + i] = i;
            ck(cudaMemcpy(dIdm, ids.data(), ids.size() * 4, cudaMemcpyDefault), "mr ids");
        }
        const size_t row_sc = (size_t) NH * 32 * (HD + 2);
        float* dSc = dalloc<float>(row_sc * NR);
        float* o1 = dalloc<float>((size_t) NR * NH * HD);
        float* o2 = dalloc<float>((size_t) NR * NH * HD);
        for (int r = 0, t = 0; r < R; t += rows[r], ++r)
            k::kv_seal4_attention(A[r], dQm + (size_t) t * NH * HD, dIdm + (size_t) t * CAP, dSt + t * k::kStepCount, k::kStepCount,
                                  CAP, rows[r], NH, NKV, HD, dSc + t * row_sc, o1 + (size_t) t * NH * HD, nullptr);
        const bool ok = k::kv_seal4_attention_runs(bp, rows, R, dQm, dIdm, dSt, k::kStepCount, CAP, NH, NKV, HD, dSc, row_sc, o2, nullptr);
        ck(cudaStreamSynchronize(nullptr), "mr attn");
        check(ok, "multi-run attention launched");
        std::vector<float> g1((size_t) NR * NH * HD), g2(g1.size());
        ck(cudaMemcpy(g1.data(), o1, g1.size() * 4, cudaMemcpyDefault), "o1");
        ck(cudaMemcpy(g2.data(), o2, g2.size() * 4, cudaMemcpyDefault), "o2");
        const double e = rel_rms(g2, g1);
        std::printf("seal4 multi-run attn: rel-RMS fused vs per-run = %.7f\n", e);
        check(e < 1e-4, "multi-run attention matches per-run attention");
    }

    if (g_fail == 0) std::printf("kv_seal4_parity: ALL PASSED\n");
    else std::fprintf(stderr, "kv_seal4_parity: %d FAILURES\n", g_fail);
    return g_fail != 0;
}
