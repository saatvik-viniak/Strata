// src/kernels/kv_seal4_state_test.cpp - CPU-only test of the Seal4 APPEND STATE MACHINE (no CUDA).
//
// Models kv_seal4.cu's appends at host level (sink [0,128) exact, ring [256] exact, sealed 16-token blocks
// lagging 32 tokens, sealed_until rewound by a behind-boundary append) and checks the invariants the GPU
// readers rely on:
//   1. forward appends (host chunks and per-token device steps): sink/ring cells read back exact, sealed
//      cells within the codec's round-trip error, sealed_until == (end-32) & ~15;
//   2. rollback: a divergent re-append at pos < sealed_until re-opens sealing at pos & ~15 and never rewrites
//      a block below that boundary (byte-identical), while cells at/after it follow the NEW tokens;
//   3. speculative rollback: drafts appended and rejected inside the lag window never seal (blocks below the
//      draft start byte-identical), and the re-appended tokens read back from the ring;
//   4. residency indirection math: block (blk, kvh, half) byte offsets into a slotted VRAM pool vs the
//      identity host mirror (the formulas seal_destinations / k_seal_attn_256 use) round-trip the ref codec.
#include "strata/kernels/kv_seal4_ref.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <vector>

namespace {
int g_fail = 0;
void check(bool ok, const char* what) {
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", what); ++g_fail; }
}
using namespace strata::kernels;

constexpr int NKV = 2, HD = 256, NHALF = HD / 128;

// Host model of kv_seal4_append_host / _dev. Token history stands in for the ring's contents at seal time
// (the device encoder reads ring + current input; the lag invariant - every sealed token is < end-32 and a
// ring holds the last 256 - is asserted separately below via the boundary arithmetic).
struct Model {
    std::vector<float> histK, histV;                 // [pos][kvh][hd], grows with appends (overwritten on rewind)
    std::vector<float> sinkK, sinkV, ringK, ringV;   // exact aux arrays
    std::map<int, SealBlock4> blkK, blkV;            // blk -> [kvh*NHALF+hf] packed: key = (blk*NKV+kvh)*NHALF+hf
    int sealed_until = kSealSinkToks;
    Model() : sinkK(kSealSinkToks * NKV * HD), sinkV(kSealSinkToks * NKV * HD), ringK(kSealRingToks * NKV * HD), ringV(kSealRingToks * NKV * HD) {}
    void ensure(int pos) {
        const size_t need = (size_t) (pos + 1) * NKV * HD;
        if (histK.size() < need) { histK.resize(need); histV.resize(need); }
    }
    void rewind(int pos0) { sealed_until = std::min(sealed_until, std::max(kSealSinkToks, pos0 & ~(kSealBlockToks - 1))); }
    void write_token(int pos, const float* k, const float* v) {
        ensure(pos);
        std::memcpy(&histK[(size_t) pos * NKV * HD], k, (size_t) NKV * HD * sizeof(float));
        std::memcpy(&histV[(size_t) pos * NKV * HD], v, (size_t) NKV * HD * sizeof(float));
        if (pos < kSealSinkToks) {
            std::memcpy(&sinkK[(size_t) pos * NKV * HD], k, (size_t) NKV * HD * sizeof(float));
            std::memcpy(&sinkV[(size_t) pos * NKV * HD], v, (size_t) NKV * HD * sizeof(float));
        }
        std::memcpy(&ringK[(size_t) (pos & (kSealRingToks - 1)) * NKV * HD], k, (size_t) NKV * HD * sizeof(float));
        std::memcpy(&ringV[(size_t) (pos & (kSealRingToks - 1)) * NKV * HD], v, (size_t) NKV * HD * sizeof(float));
    }
    void seal_block(int blk) {
        for (int kvh = 0; kvh < NKV; ++kvh)
            for (int hf = 0; hf < NHALF; ++hf) {
                float in[16][128];
                for (int t = 0; t < 16; ++t) {
                    const float* srcK = &histK[((size_t) (blk * 16 + t) * NKV + kvh) * HD + hf * 128];
                    const float* srcV = &histV[((size_t) (blk * 16 + t) * NKV + kvh) * HD + hf * 128];
                    std::memcpy(in[t], srcK, sizeof(in[t]));
                    SealBlock4 b{};
                    (void) srcV;
                    // encode K half here; V half below with the same loop body via a lambda-free second pass
                    kv_seal4_ref_encode(in, b);
                    blkK[(blk * NKV + kvh) * NHALF + hf] = b;
                    for (int t2 = 0; t2 < 16; ++t2)
                        std::memcpy(in[t2], &histV[((size_t) (blk * 16 + t2) * NKV + kvh) * HD + hf * 128], sizeof(in[t2]));
                    SealBlock4 bv{};
                    kv_seal4_ref_encode(in, bv);
                    blkV[(blk * NKV + kvh) * NHALF + hf] = bv;
                }
            }
    }
    // One host append, device order: rewind, sink, seal [blk_begin, target) skipping sealed, ring tail.
    // (Ring writes are folded into write_token per token here; sealing reads history, which the device
    // reads from ring+input - equivalent under the lag invariant asserted in main.)
    void append_host(const float* K, const float* V, int N, int pos0) {
        rewind(pos0);
        const int end = pos0 + N;
        const int target = std::max(kSealSinkToks, (end - kSealLagToks) & ~(kSealBlockToks - 1));
        const int prev_safe = std::max(kSealSinkToks, (pos0 - kSealLagToks - kSealBlockToks) & ~(kSealBlockToks - 1));
        // tokens land first in the model write of ring/sink/history for the WHOLE chunk is wrong order for
        // the device (its encoder reads the pre-chunk ring), so: seal from history BEFORE writing tokens,
        // exactly like k_seal_encode_host reading k_ring/k_in. History currently holds the pre-chunk tokens;
        // blocks overlapping the chunk read the chunk input on device - our history write happens after,
        // so seal_block must run on a merged view: write history (not ring) first, then seal, then aux.
        for (int t = 0; t < N; ++t) {
            ensure(pos0 + t);
            std::memcpy(&histK[(size_t) (pos0 + t) * NKV * HD], &K[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
            std::memcpy(&histV[(size_t) (pos0 + t) * NKV * HD], &V[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
        }
        for (int blk = prev_safe >> 4; blk < (target >> 4); ++blk)
            if ((blk << 4) >= sealed_until) seal_block(blk);
        sealed_until = std::max(sealed_until, target);
        for (int t = 0; t < N; ++t) {
            const int pos = pos0 + t;
            if (pos < kSealSinkToks) {
                std::memcpy(&sinkK[(size_t) pos * NKV * HD], &K[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
                std::memcpy(&sinkV[(size_t) pos * NKV * HD], &V[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
            }
            std::memcpy(&ringK[(size_t) (pos & (kSealRingToks - 1)) * NKV * HD], &K[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
            std::memcpy(&ringV[(size_t) (pos & (kSealRingToks - 1)) * NKV * HD], &V[(size_t) t * NKV * HD], (size_t) NKV * HD * sizeof(float));
        }
    }
    // One device append of n consecutive tokens at device positions pos0.. (steps contiguous, same slot).
    void append_dev(const float* K, const float* V, int n, int pos0) {
        rewind(pos0);
        for (int t = 0; t < n; ++t) write_token(pos0 + t, &K[(size_t) t * NKV * HD], &V[(size_t) t * NKV * HD]);
        const int end = pos0 + n;
        const int target = std::max(kSealSinkToks, (end - kSealLagToks) & ~(kSealBlockToks - 1));
        const int up = std::min(target, sealed_until + 2 * kSealBlockToks);
        for (int blk = sealed_until >> 4; blk < (up >> 4); ++blk) seal_block(blk);
        sealed_until = std::max(sealed_until, up);
    }
    // Reader view (k_seal_attn_256's source choice), one pool.
    float read(const std::vector<float>& hist, const std::vector<float>& sink, const std::vector<float>& ring,
               const std::map<int, SealBlock4>& blks, int c, int kvh, int d) const {
        (void) hist;
        if (c < kSealSinkToks) return sink[((size_t) c * NKV + kvh) * HD + d];
        if (c < sealed_until) {
            float out[16][128];
            kv_seal4_ref_decode(blks.at(((c >> 4) * NKV + kvh) * NHALF + (d >> 7)), out);
            return out[c & 15][d & 127];
        }
        return ring[((size_t) (c & (kSealRingToks - 1)) * NKV + kvh) * HD + d];
    }
};

std::vector<float> rand_tokens(std::mt19937& rng, int n) {
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> x((size_t) n * NKV * HD);
    for (auto& v : x) v = nd(rng);
    return x;
}
double rel_rms(const Model& m, int c0, int c1, bool is_v) {
    double num = 0, den = 0;
    const std::vector<float>& hist = is_v ? m.histV : m.histK;
    const std::vector<float>& sink = is_v ? m.sinkV : m.sinkK;
    const std::vector<float>& ring = is_v ? m.ringV : m.ringK;
    const std::map<int, SealBlock4>& blks = is_v ? m.blkV : m.blkK;
    for (int c = c0; c < c1; ++c)
        for (int i = 0; i < NKV * HD; ++i) {
            const float got = m.read(hist, sink, ring, blks, c, i / HD, i % HD);
            const float want = hist[(size_t) c * NKV * HD + i];
            num += (double) (got - want) * (got - want);
            den += (double) want * want;
        }
    return den > 0 ? std::sqrt(num / den) : 0.0;
}
}  // namespace

int main() {
    std::mt19937 rng(777);
    // 1. Forward host appends in odd chunks (seal lag + boundaries).
    Model m;
    const int NT = 1000;
    auto allK = rand_tokens(rng, NT), allV = rand_tokens(rng, NT);
    m.append_host(allK.data(), allV.data(), 333, 0);
    m.append_host(allK.data() + (size_t) 333 * NKV * HD, allV.data() + (size_t) 333 * NKV * HD, 333, 333);
    m.append_host(allK.data() + (size_t) 666 * NKV * HD, allV.data() + (size_t) 666 * NKV * HD, NT - 666, 666);
    check(m.sealed_until == ((NT - kSealLagToks) & ~(kSealBlockToks - 1)), "forward: sealed_until == (end-32)&~15");
    check(rel_rms(m, 0, 128, false) == 0.0 && rel_rms(m, 0, 128, true) == 0.0, "forward: sink exact");
    check(rel_rms(m, m.sealed_until, NT, false) == 0.0, "forward: ring tail exact (K)");
    check(rel_rms(m, 128, m.sealed_until, false) < 0.20 && rel_rms(m, 128, m.sealed_until, true) < 0.20,
          "forward: sealed cells within codec error");
    // Lag invariant: every sealed token was < end-32 at seal time, hence inside the 256 ring at seal time.
    check(m.sealed_until <= NT - kSealLagToks, "forward: sealed_until <= end-32 (ring containment)");

    // 2. Divergent rollback: re-append DIFFERENT tokens at 500 (mid-sealed). Blocks below 496 keep bytes.
    std::map<int, SealBlock4> beforeK = m.blkK, beforeV = m.blkV;
    const int RB = 500, RN = 300;
    auto newK = rand_tokens(rng, RN), newV = rand_tokens(rng, RN);
    m.append_host(newK.data(), newV.data(), RN, RB);
    bool below_same = true;
    for (int blk = 8; blk < (RB & ~15) / 16; ++blk)
        for (int i = 0; i < NKV * NHALF; ++i) {
            const int key = blk * NKV * NHALF + i;
            if (std::memcmp(&beforeK[key], &m.blkK[key], sizeof(SealBlock4)) != 0 ||
                std::memcmp(&beforeV[key], &m.blkV[key], sizeof(SealBlock4)) != 0)
                below_same = false;
        }
    check(below_same, "rollback: blocks below pos&~15 byte-identical");
    check(m.sealed_until == ((RB + RN - kSealLagToks) & ~(kSealBlockToks - 1)), "rollback: sealed_until follows the new end");
    check(rel_rms(m, 128, (RB & ~15), false) < 0.20, "rollback: prefix still reads within codec error");
    const int div0 = (RB & ~15) + 16;   // first fully-divergent sealed block
    check(rel_rms(m, div0, m.sealed_until, false) < 0.20, "rollback: divergent sealed blocks follow new tokens (K)");
    check(rel_rms(m, div0, m.sealed_until, true) < 0.20, "rollback: divergent sealed blocks follow new tokens (V)");

    // 3. Speculative device appends + rejection inside the lag window.
    {
        Model d;
        auto K = rand_tokens(rng, 512), V = rand_tokens(rng, 512);
        d.append_host(K.data(), V.data(), 512, 0);
        const int su0 = d.sealed_until;
        std::map<int, SealBlock4> bK = d.blkK;
        auto draftK = rand_tokens(rng, 8), draftV = rand_tokens(rng, 8);   // draft rows at 512..519 (uncommitted)
        for (int t = 0; t < 8; ++t)
            d.append_dev(&draftK[(size_t) t * NKV * HD], &draftV[(size_t) t * NKV * HD], 1, 512 + t);
        auto realK = rand_tokens(rng, 8), realV = rand_tokens(rng, 8);
        for (int t = 0; t < 8; ++t)
            d.append_dev(&realK[(size_t) t * NKV * HD], &realV[(size_t) t * NKV * HD], 1, 512 + t);
        bool same = d.blkK.size() == bK.size();
        for (auto& kv : bK) same = same && std::memcmp(&kv.second, &d.blkK[kv.first], sizeof(SealBlock4)) == 0;
        check(same, "speculative: rejected drafts never seal");
        check(d.sealed_until == su0, "speculative: sealed_until unmoved by draft+re-append");
        check(rel_rms(d, 512, 520, false) == 0.0, "speculative: re-appended tokens read exact from ring");
    }

    // 4. Residency indirection: slotted VRAM pool + identity host mirror, attn offset formulas.
    {
        constexpr int NB = 32, NSLOT = 8;
        std::vector<int32_t> table(NB, -1);
        std::vector<uint8_t> vram((size_t) NSLOT * kv_seal_block_pool_bytes(NKV, HD, 4), 0xEE);
        std::vector<uint8_t> host((size_t) NB * kv_seal_block_pool_bytes(NKV, HD, 4), 0xEE);
        auto ref = rand_tokens(rng, NB * 16);
        std::vector<SealBlock4> refblk((size_t) NB * NKV * NHALF);
        for (int blk = 0; blk < NB; ++blk)
            for (int kvh = 0; kvh < NKV; ++kvh)
                for (int hf = 0; hf < NHALF; ++hf) {
                    float in[16][128];
                    for (int t = 0; t < 16; ++t)
                        std::memcpy(in[t], &ref[(((size_t) (blk * 16 + t) * NKV + kvh) * HD + hf * 128)], sizeof(in[t]));
                    auto& b = refblk[((size_t) blk * NKV + kvh) * NHALF + hf];
                    kv_seal4_ref_encode(in, b);
                }
        // random residency: slot s holds block perm[s], others host-only
        int perm[NSLOT] = {3, 17, 0, 29, 8, 8 + 16, 31, 5};
        for (int s = 0; s < NSLOT; ++s) table[perm[s]] = s;
        const size_t poolB = kv_seal_block_pool_bytes(NKV, HD, 4);
        for (int blk = 0; blk < NB; ++blk)
            for (int kvh = 0; kvh < NKV; ++kvh)
                for (int hf = 0; hf < NHALF; ++hf) {
                    const SealBlock4& b = refblk[((size_t) blk * NKV + kvh) * NHALF + hf];
                    const size_t off_host = (((size_t) blk * NKV + kvh) * NHALF + hf) * sizeof(SealBlock4);
                    std::memcpy(&host[off_host], &b, sizeof(b));
                    if (table[blk] >= 0) {
                        const size_t off_vram = (((size_t) table[blk] * NKV + kvh) * NHALF + hf) * sizeof(SealBlock4);
                        check(off_vram + sizeof(SealBlock4) <= vram.size(), "indirection: VRAM offset in pool");
                        std::memcpy(&vram[off_vram], &b, sizeof(b));
                    }
                }
        bool ok = true;
        for (int blk = 0; blk < NB && ok; ++blk)
            for (int kvh = 0; kvh < NKV && ok; ++kvh)
                for (int hf = 0; hf < NHALF && ok; ++hf) {
                    const int slot = table[blk];
                    const uint8_t* pool = slot >= 0 ? vram.data() : host.data();
                    const size_t base_idx = ((size_t) (slot >= 0 ? slot : blk) * NKV + kvh) * NHALF + hf;
                    const SealBlock4 got = *reinterpret_cast<const SealBlock4*>(pool + base_idx * sizeof(SealBlock4));
                    ok = std::memcmp(&got, &refblk[((size_t) blk * NKV + kvh) * NHALF + hf], sizeof(SealBlock4)) == 0;
                }
        check(ok, "indirection: attn offset reads the ref-encoded block (VRAM slot or host mirror)");
        check(poolB == 4544, "indirection: pool block == 4544 B");
    }

    if (g_fail == 0) std::printf("kv_seal4_state_test: ALL PASSED\n");
    return g_fail != 0;
}
