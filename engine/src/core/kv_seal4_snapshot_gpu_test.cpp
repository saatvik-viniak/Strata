// kv_seal4_snapshot_gpu_test: device wiring of seal4 snapshot format 68 (gap #6, step 7).
//
// Built, not run, in the CPU-only S8b session (production owns GPUs 1-3). Run it in a GPU session:
//   CUDA_VISIBLE_DEVICES=0 ./kv_seal4_snapshot_gpu_test     (or: ctest -R kv_seal4_snapshot_gpu_test)
// Exits 77 (ctest SKIP) when no CUDA device is visible.
//
// Coverage (hand-built minimal QsaStates, pattern-filled pools - no model):
//   mode 0 (fully resident): save -> scramble -> restore is byte-identical (sealed K/V, aux, pooled),
//     conversation_kv_verify agrees, conversation_kv_copy state->state agrees, prefix restore
//     rewrites sealed_until to the rewind boundary;
//   mode 1 (streamed, --kv-resident): save captures the pinned host mirror in logical order (the VRAM
//     window holds stale slot garbage), restore repopulates host mirror + VRAM aux;
//   continuation: append 512 tokens (kv_seal4_append_host), park (snapshot save), scramble, restore,
//     append the next 64 tokens to the restored state and to a never-parked twin - the sealed pools
//     and aux must be byte-identical after both continuations.
// The host layout/aux/prefix math itself is covered CPU-only by kv_seal4_snapshot_test.
#include "strata/core/conversation_snapshot.hpp"
#include "strata/core/kv_seal4_snapshot.hpp"
#include "strata/kernels/kv_seal4.hpp"
#include "strata/kernels/kv_stream.hpp"
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "CUDA: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

constexpr int64_t kBlocks = 64;                    // max_cells = 1024
constexpr int64_t kWindowBlocks = 8;               // streamed VRAM slots (blocks)
constexpr int64_t kMaxCells = kBlocks * 16;
constexpr size_t kBlockPool = 4544;                // kv_seal_block_pool_bytes(2, 256, 4)
constexpr int64_t kUpto = 1000;
constexpr int32_t kSuAt1000 = 960;                 // (1000 - 32) & ~15

int32_t su_for(int64_t upto) {
    const int64_t t = upto >= 32 ? (upto - 32) & ~int64_t(15) : -32;
    return (int32_t) std::max<int64_t>(kSealSinkToks, t);
}

struct Fixture {
    ModelGeometry g;
    QsaState st;
    std::vector<void*> device, host_cpu;
    uint8_t* host_k_cpu = nullptr;   // mode 1: pinned host mirror (CPU pointers for fill/verify)
    uint8_t* host_v_cpu = nullptr;
    Seal4SnapLayout full{};
    std::vector<uint8_t> gold_k, gold_v, gold_aux, gold_pooled;   // logical contents at kMaxCells

    void* dev_alloc(size_t n) {
        void* p = nullptr;
        cuda_check(cudaMalloc(&p, n));
        device.push_back(p);
        return p;
    }
    explicit Fixture(int mode) {
        std::string err;
        check(seal4_snapshot_layout(kMaxCells, 2, 256, full, err), "full layout");
        auto& s = st;
        s.kv_seal = true;
        s.page_cells = 16;
        s.kv_mode = mode;
        s.n_pages = kBlocks;
        s.n_slots = mode ? kWindowBlocks : kBlocks;
        s.max_cells = kMaxCells;
        s.idx_pooled_rows = kMaxCells / 4 + 2;
        s.idx_pooled = static_cast<float*>(dev_alloc((size_t) s.idx_pooled_rows * (size_t) g.idx_key_dim * 4));
        uint8_t* aux = static_cast<uint8_t*>(dev_alloc(full.aux_bytes));
        if (mode == 0) {
            uint8_t* k = static_cast<uint8_t*>(dev_alloc((size_t) kBlocks * kBlockPool));
            uint8_t* v = static_cast<uint8_t*>(dev_alloc((size_t) kBlocks * kBlockPool));
            kv_seal4_assign_aux(s.seal, k, v, aux, 2, 256, 4);
        } else {
            uint8_t* k = static_cast<uint8_t*>(dev_alloc((size_t) kWindowBlocks * kBlockPool));
            uint8_t* v = static_cast<uint8_t*>(dev_alloc((size_t) kWindowBlocks * kBlockPool));
            kv_seal4_assign_aux(s.seal, k, v, aux, 2, 256, 4);
            void* cpu = nullptr;
            cuda_check(cudaHostAlloc(&cpu, (size_t) kBlocks * kBlockPool * 2, cudaHostAllocMapped));
            host_cpu.push_back(cpu);
            void* alias = nullptr;
            cuda_check(cudaHostGetDevicePointer(&alias, cpu, 0));
            s.host.k_seal = static_cast<uint8_t*>(alias);
            s.host.v_seal = static_cast<uint8_t*>(alias) + (size_t) kBlocks * kBlockPool;
            host_k_cpu = static_cast<uint8_t*>(cpu);
            host_v_cpu = host_k_cpu + (size_t) kBlocks * kBlockPool;
            auto ints = [&](int64_t n) { return static_cast<int32_t*>(dev_alloc((size_t) n * 4)); };
            s.page_table = ints(kBlocks);
            s.map.page_table = s.page_table;
            s.map.slot_block = ints(kWindowBlocks);
            s.map.slot_stamp = ints(kWindowBlocks);
            s.map.slot_ref = ints(kWindowBlocks);
            s.map.miss_block = ints(kWindowBlocks);
            s.map.miss_slot = ints(kWindowBlocks);
            s.map.ctl = ints(kKvCtlInts);
            s.map.n_blocks = kBlocks;
            s.map.n_slots = kWindowBlocks;
        }
        // Gold logical contents (full extent) + sealed_until for `upto` written by fill().
        gold_k.resize((size_t) kBlocks * kBlockPool);
        gold_v.resize((size_t) kBlocks * kBlockPool);
        gold_aux.assign(full.aux_bytes, 0);
        gold_pooled.resize((size_t) s.idx_pooled_rows * (size_t) g.idx_key_dim * 4);
        for (size_t i = 0; i < gold_k.size(); ++i) gold_k[i] = (uint8_t)(0x21 + i * 7 + i / 251);
        for (size_t i = 0; i < gold_v.size(); ++i) gold_v[i] = (uint8_t)(0x93 + i * 11 + i / 241);
        for (size_t i = 0; i < gold_aux.size(); ++i) gold_aux[i] = (uint8_t)(0x40 + i * 5 + i / 257);
        for (size_t i = 0; i < gold_pooled.size(); ++i) gold_pooled[i] = (uint8_t)(0x07 + i * 3 + i / 263);
    }
    ~Fixture() {
        for (void* p : device) (void) cudaFree(p);
        for (void* p : host_cpu) (void) cudaFreeHost(p);
    }
    // Write the gold contents into the authoritative pools (device pools mode 0, host mirror mode 1)
    // with sealed_until = su_for(upto). Mode 1's VRAM window gets distinct stale bytes.
    void fill(int64_t upto) {
        std::vector<uint8_t> aux = gold_aux;
        const int32_t su = su_for(upto);
        std::memcpy(aux.data() + full.sealed_until_offset, &su, 4);
        gold_aux = aux;
        if (st.kv_mode == 0) {
            cuda_check(cudaMemcpy(st.seal.k_seal, gold_k.data(), gold_k.size(), cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(st.seal.v_seal, gold_v.data(), gold_v.size(), cudaMemcpyHostToDevice));
        } else {
            std::memcpy(host_k_cpu, gold_k.data(), gold_k.size());
            std::memcpy(host_v_cpu, gold_v.data(), gold_v.size());
            std::vector<uint8_t> stale((size_t) kWindowBlocks * kBlockPool, 0x77);
            cuda_check(cudaMemcpy(st.seal.k_seal, stale.data(), stale.size(), cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(st.seal.v_seal, stale.data(), stale.size(), cudaMemcpyHostToDevice));
        }
        cuda_check(cudaMemcpy(seal4_aux_base(st.seal), gold_aux.data(), gold_aux.size(), cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(st.idx_pooled, gold_pooled.data(), gold_pooled.size(), cudaMemcpyHostToDevice));
    }
    void scramble() {
        std::vector<uint8_t> bad_k = gold_k, bad_aux = gold_aux;
        for (auto& b : bad_k) b = 0xEE;
        for (auto& b : bad_aux) b = 0xEE;
        if (st.kv_mode == 0) {
            cuda_check(cudaMemcpy(st.seal.k_seal, bad_k.data(), bad_k.size(), cudaMemcpyHostToDevice));
            cuda_check(cudaMemcpy(st.seal.v_seal, bad_k.data(), bad_k.size(), cudaMemcpyHostToDevice));
        } else {
            std::memset(host_k_cpu, 0xEE, gold_k.size());
            std::memset(host_v_cpu, 0xEE, gold_v.size());
        }
        cuda_check(cudaMemcpy(seal4_aux_base(st.seal), bad_aux.data(), bad_aux.size(), cudaMemcpyHostToDevice));
    }
    std::vector<uint8_t> read_k() const {
        std::vector<uint8_t> out(gold_k.size());
        if (st.kv_mode == 0) cuda_check(cudaMemcpy(out.data(), st.seal.k_seal, out.size(), cudaMemcpyDeviceToHost));
        else std::memcpy(out.data(), host_k_cpu, out.size());
        return out;
    }
    std::vector<uint8_t> read_v() const {
        std::vector<uint8_t> out(gold_v.size());
        if (st.kv_mode == 0) cuda_check(cudaMemcpy(out.data(), st.seal.v_seal, out.size(), cudaMemcpyDeviceToHost));
        else std::memcpy(out.data(), host_v_cpu, out.size());
        return out;
    }
    std::vector<uint8_t> read_aux() {
        std::vector<uint8_t> out(full.aux_bytes);
        cuda_check(cudaMemcpy(out.data(), seal4_aux_base(st.seal), out.size(), cudaMemcpyDeviceToHost));
        return out;
    }
    int32_t sealed_until() {
        int32_t su = 0;
        cuda_check(cudaMemcpy(&su, seal4_aux_base(st.seal) + full.sealed_until_offset, 4, cudaMemcpyDeviceToHost));
        return su;
    }
};

std::vector<uint8_t> collect(const ConversationBuffer& b) {
    std::vector<uint8_t> out(b.size());
    check(b.visit(0, b.size(), [&](const uint8_t* p, size_t n, size_t at) {
              std::memcpy(out.data() + at, p, n);
              return true;
          }),
          "collect buffer");
    return out;
}

void expect_prefix(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, size_t n, const char* label) {
    check(got.size() >= n && std::memcmp(got.data(), want.data(), n) == 0, label);
}

// Pool-prefix compare ignoring SealBlock4 pad bytes (pad0 at unit+2, pad1 at unit+1124..1136): the
// encoder never writes pad1, so a block sealed after a restore keeps whatever bytes the pool held
// there (scramble garbage in this test, zeros in a qsa_state_zero-ed engine state). Decode never
// reads the pads; snapshot save/restore carries them verbatim either way (mode0 pattern test).
bool prefix_eq_mask_pads(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t n) {
    constexpr size_t kUnit = 1136, kPad1 = 1124;
    for (size_t i = 0; i < n; ++i) {
        const size_t in_unit = i % kUnit;
        if (in_unit >= 2 && in_unit < 4) continue;
        if (in_unit >= kPad1) continue;
        if (a[i] != b[i]) {
            std::fprintf(stderr, "masked-compare diff at %zu (block %zu, unit off %zu): a=%02x b=%02x\n",
                         i, i / kBlockPool, in_unit, a[i], b[i]);
            return false;
        }
    }
    return true;
}
void expect_prefix_masked(const std::vector<uint8_t>& got, const std::vector<uint8_t>& want, size_t n, const char* label) {
    check(got.size() >= n && prefix_eq_mask_pads(got, want, n), label);
}

void mode0_round_trip() {
    Fixture f(0);
    f.fill(kUpto);
    std::string err;
    ConversationKv img;
    check(conversation_kv_save(img, f.st, f.g, kUpto, true, err), "mode0 save");
    check(img.format == kSeal4SnapshotFormat && img.page_size == 16, "mode0 image format 68/page 16");
    Seal4SnapLayout l;
    check(seal4_snapshot_layout(kUpto, 2, 256, l, err), "mode0 layout");
    check(img.k.size() == l.sealed_bytes && img.k_scale.size() == l.aux_bytes && img.v_scale.size() == 0,
          "mode0 part sizes (aux in part 2)");
    expect_prefix(collect(img.k), f.gold_k, l.sealed_bytes, "mode0 saved K == pool");
    check(collect(img.k_scale) == [&] { auto a = f.read_aux(); return a; }(), "mode0 saved aux == carve");
    // Foreign format is rejected, never misread.
    img.format = 3;
    check(!conversation_kv_validate(img, f.st, f.g, kUpto, true, err), "k8v4 image rejected by seal state");
    img.format = kSeal4SnapshotFormat;
    // Park mid-session: scramble everything, restore from the image.
    f.scramble();
    check(conversation_kv_restore(img, f.st, f.g, kUpto, true, err), "mode0 restore");
    expect_prefix(f.read_k(), f.gold_k, l.sealed_bytes, "mode0 restored K identical");
    expect_prefix(f.read_v(), f.gold_v, l.sealed_bytes, "mode0 restored V identical");
    check(f.read_aux() == f.gold_aux && f.sealed_until() == kSuAt1000, "mode0 restored aux + sealed_until");
    uint64_t fp = 0;
    check(conversation_kv_verify(img, f.st, f.g, kUpto, true, fp, err), "mode0 verify");
    // Slot copy state -> state.
    Fixture dst(0);
    dst.fill(100);
    check(conversation_kv_copy(f.st, dst.st, f.g, kUpto, true, err), "mode0 slot copy");
    expect_prefix(dst.read_k(), f.gold_k, l.sealed_bytes, "mode0 slot-copied K identical");
    check(dst.read_aux() == f.gold_aux, "mode0 slot-copied aux identical");
    // Rewind: prefix restore to 500 tokens sets sealed_until = 500 & ~15 = 496.
    f.scramble();
    check(conversation_kv_restore_prefix(img, f.st, f.g, kUpto, 500, true, err), "mode0 prefix restore");
    Seal4SnapLayout pl;
    check(seal4_snapshot_layout(500, 2, 256, pl, err), "mode0 prefix layout");
    expect_prefix(f.read_k(), f.gold_k, pl.sealed_bytes, "mode0 prefix K = leading blocks");
    check(f.sealed_until() == 496, "mode0 prefix sealed_until = 500 & ~15");
}

void mode1_streamed_round_trip() {
    Fixture f(1);
    f.fill(kUpto);
    std::string err;
    ConversationKv img;
    check(conversation_kv_save(img, f.st, f.g, kUpto, true, err), "mode1 save");
    Seal4SnapLayout l;
    check(seal4_snapshot_layout(kUpto, 2, 256, l, err), "mode1 layout");
    expect_prefix(collect(img.k), f.gold_k, l.sealed_bytes,
                  "mode1 save captures host mirror (logical), not the VRAM window");
    check(collect(img.k_scale) == f.read_aux(), "mode1 saved aux is the VRAM carve blob");
    f.scramble();
    check(conversation_kv_restore(img, f.st, f.g, kUpto, true, err), "mode1 restore");
    expect_prefix(f.read_k(), f.gold_k, l.sealed_bytes, "mode1 restored host mirror K identical");
    expect_prefix(f.read_v(), f.gold_v, l.sealed_bytes, "mode1 restored host mirror V identical");
    check(f.read_aux() == f.gold_aux && f.sealed_until() == kSuAt1000, "mode1 restored aux + sealed_until");
    uint64_t fp = 0;
    check(conversation_kv_verify(img, f.st, f.g, kUpto, true, fp, err), "mode1 verify");
}

// Park mid-session, restore, continue: identical continuation appends must leave identical state.
void continuation_identical() {
    Fixture a(0), b(0);
    auto tokens = [](int64_t n, int64_t at) {
        std::vector<float> kv((size_t) n * 2 * 2 * 256);   // K half then V half, each [n][nkv][hd]
        for (size_t i = 0; i < kv.size(); ++i)
            kv[i] = 0.25f * (float)(((i + (size_t) at * 131) * 37) % 13) - 1.5f + (float)(i % 7) * 0.01f;
        return kv;
    };
    auto upload = [&](const std::vector<float>& kv) {
        const size_t n = kv.size() / 2;
        float *kd = nullptr, *vd = nullptr;
        cuda_check(cudaMalloc(&kd, n * 4));
        cuda_check(cudaMalloc(&vd, n * 4));
        cuda_check(cudaMemcpy(kd, kv.data(), n * 4, cudaMemcpyHostToDevice));
        cuda_check(cudaMemcpy(vd, kv.data() + n, n * 4, cudaMemcpyHostToDevice));
        return std::pair<float*, float*>(kd, vd);
    };
    constexpr int64_t kFirst = 512, kNext = 64;
    // Zero the pools + aux first (as qsa_state_zero does): bytes past the sealed extent are otherwise
    // uninitialized_malloc garbage that differs between the two states and is never part of a snapshot.
    for (Fixture* f : {&a, &b}) {
        cuda_check(cudaMemset(f->st.seal.k_seal, 0, f->gold_k.size()));
        cuda_check(cudaMemset(f->st.seal.v_seal, 0, f->gold_v.size()));
        cuda_check(cudaMemset(seal4_aux_base(f->st.seal), 0, f->full.aux_bytes));
        kv_seal4_reset(f->st.seal, nullptr);   // sealed_until = 128, as qsa_state_zero leaves it
    }
    auto first = tokens(kFirst, 0);
    auto [ak, av] = upload(first);
    auto [bk, bv] = upload(first);
    kv_seal4_append_host(a.st.seal, ak, av, (int) kFirst, 0, 2, 256, nullptr);
    kv_seal4_append_host(b.st.seal, bk, bv, (int) kFirst, 0, 2, 256, nullptr);
    cuda_check(cudaDeviceSynchronize());
    {   // The twins must already be identical before the park, else the test proves nothing.
        Seal4SnapLayout pre_l;
        std::string derr;
        check(seal4_snapshot_layout(kFirst, 2, 256, pre_l, derr), "continuation pre-park layout");
        expect_prefix(a.read_k(), b.read_k(), pre_l.sealed_bytes, "twins identical K before park");
        expect_prefix(a.read_v(), b.read_v(), pre_l.sealed_bytes, "twins identical V before park");
        check(a.read_aux() == b.read_aux(), "twins identical aux before park");
    }
    std::string err;
    ConversationKv img;
    check(conversation_kv_save(img, a.st, a.g, kFirst, true, err), "continuation park (save)");
    check(a.sealed_until() == su_for(kFirst), "continuation sealed_until at park");
    Seal4SnapLayout park_l;
    check(seal4_snapshot_layout(kFirst, 2, 256, park_l, err), "continuation park layout");
    // The parked state is destroyed and restored; the twin was never parked. Compare the captured
    // extent (not the pools' slack past it) plus the whole aux blob.
    a.scramble();
    check(conversation_kv_restore(img, a.st, a.g, kFirst, true, err), "continuation restore");
    expect_prefix(a.read_k(), b.read_k(), park_l.sealed_bytes, "restored K == never-parked (captured extent)");
    expect_prefix(a.read_v(), b.read_v(), park_l.sealed_bytes, "restored V == never-parked (captured extent)");
    check(a.read_aux() == b.read_aux(), "restored aux == never-parked at park point");
    auto next = tokens(kNext, kFirst);
    auto [ak2, av2] = upload(next);
    auto [bk2, bv2] = upload(next);
    kv_seal4_append_host(a.st.seal, ak2, av2, (int) kNext, (int) kFirst, 2, 256, nullptr);
    kv_seal4_append_host(b.st.seal, bk2, bv2, (int) kNext, (int) kFirst, 2, 256, nullptr);
    cuda_check(cudaDeviceSynchronize());
    // Compare the SEALED extent only (blocks < sealed_until=544): blocks past it are unsealed slack -
    // the restored state's holds scramble garbage there, the twin's holds zeros, and neither is read
    // until those blocks seal (from the ring both continuations wrote identically, aux compared whole).
    Seal4SnapLayout cont_l;
    check(seal4_snapshot_layout(su_for(kFirst + kNext), 2, 256, cont_l, err), "continuation layout");
    expect_prefix_masked(a.read_k(), b.read_k(), cont_l.sealed_bytes, "identical continuation K after park/restore");
    expect_prefix_masked(a.read_v(), b.read_v(), cont_l.sealed_bytes, "identical continuation V after park/restore");
    check(a.read_aux() == b.read_aux(), "identical continuation aux after park/restore");
    check(a.sealed_until() == su_for(kFirst + kNext), "continuation sealed_until advanced identically");
    for (void* p : {ak, av, bk, bv, ak2, av2, bk2, bv2}) (void) cudaFree(p);
}
}  // namespace

int main() {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices) return 77;   // ctest SKIP
    cuda_check(cudaSetDevice(0));
    check(su_for(kUpto) == kSuAt1000, "su table");
    mode0_round_trip();
    mode1_streamed_round_trip();
    continuation_identical();
    std::printf("kv_seal4_snapshot_gpu_test: %d checks passed\n", checks);
    return 0;
}
