// kv_seal4_snapshot_test: host-only round-trip for the seal4 snapshot mapping (gap #6).
// No CUDA anywhere: a fake seal4 state lives in host vectors (sealed blocks + sink/ring aux blob +
// indexer rows), and the save/restore/slot-copy/prefix drivers below mirror, part for part, what
// conversation_snapshot.cpp does through transfer() - same layout (kv_seal4_snapshot.cpp), same
// validation predicate (format equality + part sizes + sealed_until range), same prefix rule
// (leading ceil16 blocks + whole aux + sealed_until rewrite). The GPU-backed
// conversation_snapshot_test must still exercise the transfer() wiring itself.
#include "strata/core/kv_seal4_snapshot.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace strata::core;
using namespace strata::kernels;

namespace {
int checks = 0;
void check(bool ok, const char* label) {
    ++checks;
    if (!ok) { std::fprintf(stderr, "FAIL: %s\n", label); std::exit(1); }
}

constexpr int kNkv = 2, kHd = 256, kIdxDim = 64, kIdxBlock = 4;
constexpr int64_t kMaxCells = 8192;

// The append invariant (kv_seal4.cu): sealed_until = max(128, (end - 32) & ~15).
int32_t su_for(int64_t upto) {
    const int64_t t = upto >= 32 ? (upto - 32) & ~int64_t(15) : -32;
    return (int32_t) std::max<int64_t>(kSealSinkToks, t);
}

struct FakeState {
    Seal4SnapLayout full;                 // layout at kMaxCells
    std::vector<uint8_t> k_seal, v_seal, aux, pooled;
    void resize() {
        std::string err;
        check(seal4_snapshot_layout(kMaxCells, kNkv, kHd, full, err), "full layout");
        k_seal.assign(full.sealed_bytes, 0xA5);
        v_seal.assign(full.sealed_bytes, 0x5A);
        aux.assign(full.aux_bytes, 0);
        pooled.assign((size_t)(kMaxCells / kIdxBlock + 1) * kIdxDim * 4, 0);
    }
    void fill(uint8_t salt, int64_t upto) {
        for (size_t i = 0; i < k_seal.size(); ++i) k_seal[i] = (uint8_t)(salt + i * 7 + i / 251);
        for (size_t i = 0; i < v_seal.size(); ++i) v_seal[i] = (uint8_t)(salt + 90 + i * 11 + i / 241);
        for (size_t i = 0; i < aux.size(); ++i) aux[i] = (uint8_t)(salt + 40 + i * 5 + i / 257);
        for (size_t i = 0; i < pooled.size(); ++i) pooled[i] = (uint8_t)(salt + 7 + i * 3 + i / 263);
        const int32_t su = su_for(upto);
        std::memcpy(aux.data() + full.sealed_until_offset, &su, 4);
    }
    int32_t su() const {
        int32_t v = 0;
        std::memcpy(&v, aux.data() + full.sealed_until_offset, 4);
        return v;
    }
};

struct Image {   // the five generic parts: k, v, aux-in-k_scale-slot (part 2), v_scale (empty), pooled
    int format = 0;
    int64_t cells = 0, page = 16, pooled_rows = 0;
    std::vector<uint8_t> k, v, aux, pooled;
};

// Save, mirroring conversation_kv_save: leading sealed blocks for ceil16(upto), whole aux always, and a
// kept prefix of whole 16-token blocks (never the aux part) when unchanged_tokens says the image already
// holds those blocks.
bool save(const FakeState& st, int64_t upto, int64_t unchanged, Image& img, std::string& err) {
    Seal4SnapLayout l;
    if (!seal4_snapshot_layout(upto, kNkv, kHd, l, err)) return false;
    const int64_t whole_cells = (unchanged / 16) * 16;
    const size_t keep = (l.cells ? l.sealed_bytes / (size_t) l.cells : 0) * (size_t) whole_cells;
    if (keep > img.k.size()) { err = "missing reusable prefix"; return false; }
    img.format = kSeal4SnapshotFormat;
    img.cells = l.cells;
    img.page = kSeal4PageCells;
    img.pooled_rows = upto > 0 ? upto / kIdxBlock + 1 : 0;
    img.k.resize(l.sealed_bytes);      // resize (not assign): the kept prefix below stays put
    img.v.resize(l.sealed_bytes);
    img.aux.resize(l.aux_bytes);
    img.pooled.resize((size_t) img.pooled_rows * kIdxDim * 4);
    if (keep < l.sealed_bytes) {
        std::memcpy(img.k.data() + keep, st.k_seal.data() + keep, l.sealed_bytes - keep);
        std::memcpy(img.v.data() + keep, st.v_seal.data() + keep, l.sealed_bytes - keep);
    }
    std::memcpy(img.aux.data(), st.aux.data(), l.aux_bytes);   // aux is recopied whole, always
    std::memcpy(img.pooled.data(), st.pooled.data(), img.pooled.size());
    return true;
}

// The validate predicate of conversation_kv_validate for a seal image (format 68).
bool validate(const Image& img, int64_t upto, std::string& err) {
    Seal4SnapLayout l;
    if (!seal4_snapshot_layout(upto, kNkv, kHd, l, err)) return false;
    if (img.format != kSeal4SnapshotFormat || img.cells != l.cells || img.page != kSeal4PageCells ||
        img.pooled_rows != (upto > 0 ? upto / kIdxBlock + 1 : 0) || img.k.size() != l.sealed_bytes ||
        img.v.size() != l.sealed_bytes || img.aux.size() != l.aux_bytes) {
        err = "incompatible K/V geometry";
        return false;
    }
    int32_t su = 0;
    return seal4_aux_sealed_until(img.aux.data(), img.aux.size(), l, l.cells, su, err);
}

bool restore(const Image& img, int64_t upto, FakeState& st, std::string& err) {
    if (!validate(img, upto, err)) return false;
    Seal4SnapLayout l;
    if (!seal4_snapshot_layout(upto, kNkv, kHd, l, err)) return false;
    if (!seal4_snapshot_copy_whole(img.k.data(), img.v.data(), img.aux.data(), l, st.k_seal.data(),
                                   st.v_seal.data(), st.aux.data(), err)) return false;
    std::memcpy(st.pooled.data(), img.pooled.data(), img.pooled.size());
    return true;
}

bool restore_prefix(const Image& img, int64_t captured, int64_t upto, FakeState& st, std::string& err) {
    if (upto < 0 || upto > captured) { err = "prefix beyond captured K/V"; return false; }
    if (!validate(img, captured, err)) return false;
    Seal4SnapLayout src_l, dst_l;
    if (!seal4_snapshot_layout(captured, kNkv, kHd, src_l, err) ||
        !seal4_snapshot_layout(upto, kNkv, kHd, dst_l, err)) return false;
    if (!seal4_snapshot_copy_prefix(img.k.data(), img.v.data(), img.aux.data(), src_l, st.k_seal.data(),
                                    st.v_seal.data(), st.aux.data(), dst_l, upto, err)) return false;
    const size_t prow = (size_t)(upto > 0 ? upto / kIdxBlock + 1 : 0) * kIdxDim * 4;
    std::memcpy(st.pooled.data(), img.pooled.data(), prow);
    return true;
}

bool slot_copy(const FakeState& from, int64_t upto, FakeState& to, std::string& err) {
    Seal4SnapLayout l;
    if (!seal4_snapshot_layout(upto, kNkv, kHd, l, err)) return false;
    return seal4_snapshot_copy_whole(from.k_seal.data(), from.v_seal.data(), from.aux.data(), l,
                                     to.k_seal.data(), to.v_seal.data(), to.aux.data(), err);
}

void expect_bytes(const std::vector<uint8_t>& got, const uint8_t* want, size_t n, const char* label) {
    check(std::memcmp(got.data(), want, n) == 0, label);
}

void layout_checks() {
    std::string err;
    Seal4SnapLayout l;
    check(seal4_snapshot_layout(4103, kNkv, kHd, l, err), "layout 4103");
    check(l.cells == 4112 && l.blocks == 257, "4103 rounds up to 257 blocks");
    check(l.sealed_bytes == (size_t) 257 * 4544, "sealed bytes per pool");
    check(l.sealed_bytes * 2 / (size_t) l.cells == 568, "568 B/cell K+V at 2x256");
    check(l.aux_bytes == kv_seal_aux_bytes(kNkv, kHd) && l.aux_bytes == 786448, "aux blob == carve size");
    check(l.sealed_until_offset == l.aux_bytes - 16, "sealed_until is the last 16 B slot");
    check(l.sink_one == (size_t) kSealSinkToks * kNkv * kHd * 2 && l.ring_one == 2 * l.sink_one,
          "sink/ring pool sizes");
    check(!seal4_snapshot_layout(-1, kNkv, kHd, l, err), "negative extent rejected");
    check(!seal4_snapshot_layout(16, kNkv, 192, l, err), "hd not multiple of 128 rejected");
    check(!seal4_snapshot_layout(16, 0, kHd, l, err), "zero heads rejected");
    // Prefix sealed_until table (src captured at 4103 -> su 4064).
    check(seal4_prefix_sealed_until(4064, 4103) == 4064, "prefix at capture keeps su");
    check(seal4_prefix_sealed_until(4064, 4096) == 4064, "prefix 4096 keeps su");
    check(seal4_prefix_sealed_until(4064, 4095) == 4064, "prefix 4095 keeps su (lag tail in ring)");
    check(seal4_prefix_sealed_until(4064, 17) == 128, "prefix inside sink resets to 128");
    check(seal4_prefix_sealed_until(4064, 0) == 128, "empty prefix resets to 128");
    check(seal4_prefix_sealed_until(128, 4103) == 128, "young image keeps reset su");
    // The rewind rule (pos & ~15, floored at the sink, never past the source boundary):
    check(seal4_prefix_sealed_until(4064, 4000) == 4000, "rewind to 4000 sets su=4000 (pos & ~15)");
    check(seal4_prefix_sealed_until(4064, 4001) == 4000, "rewind to 4001 sets su=4000");
    check(seal4_prefix_sealed_until(4064, 4063) == 4048, "rewind to 4063 sets su=4048");
    check(seal4_prefix_sealed_until(960, 500) == 496, "rewind to 500 sets su=496");
    check(seal4_prefix_sealed_until(496, 4103) == 496, "prefix beyond source su keeps source su");
}

void round_trips() {
    const int64_t levels[] = {0, 15, 16, 17, 128, 129, 4095, 4103};
    for (int64_t upto : levels) {
        std::string err;
        FakeState st;
        st.resize();
        st.fill(13, upto);
        Image img;
        check(save(st, upto, 0, img, err), "save");
        Seal4SnapLayout l;
        check(seal4_snapshot_layout(upto, kNkv, kHd, l, err), "layout");
        check(img.format == 68 && img.cells == l.cells && img.k.size() == l.sealed_bytes &&
                  img.aux.size() == l.aux_bytes,
              "image metadata and part sizes");
        int32_t img_su = 0;
        check(seal4_aux_sealed_until(img.aux.data(), img.aux.size(), l, l.cells, img_su, err) &&
                  img_su == su_for(upto),
              "image sealed_until");
        // Snapshot -> scramble -> restore: byte-identical over the captured extent + whole aux.
        const std::vector<uint8_t> want_k(st.k_seal.begin(), st.k_seal.begin() + (std::ptrdiff_t) l.sealed_bytes);
        const std::vector<uint8_t> want_v(st.v_seal.begin(), st.v_seal.begin() + (std::ptrdiff_t) l.sealed_bytes);
        const std::vector<uint8_t> want_aux = st.aux;
        st.fill(177, 999);
        check(restore(img, upto, st, err), "restore");
        expect_bytes(st.k_seal, want_k.data(), want_k.size(), "restored sealed K identical");
        expect_bytes(st.v_seal, want_v.data(), want_v.size(), "restored sealed V identical");
        check(st.aux == want_aux && st.su() == su_for(upto), "restored aux + sealed_until identical");
        // Slot copy (host path): same spans, state to state.
        FakeState other;
        other.resize();
        other.fill(55, 7);
        check(slot_copy(st, upto, other, err), "slot copy");
        expect_bytes(other.k_seal, want_k.data(), want_k.size(), "slot-copied sealed K identical");
        check(other.aux == want_aux, "slot-copied aux identical");
    }
    // Prefix restores from a 4103-token capture (su 4064).
    {
        std::string err;
        FakeState st;
        st.resize();
        st.fill(13, 4103);
        Image img;
        check(save(st, 4103, 0, img, err), "capture for prefix");
        for (int64_t upto : {0, 15, 16, 17, 128, 129, 4095, 4096, 4103}) {
            FakeState dst;
            dst.resize();
            dst.fill(99, 3);
            check(restore_prefix(img, 4103, upto, dst, err), "prefix restore");
            Seal4SnapLayout l;
            check(seal4_snapshot_layout(upto, kNkv, kHd, l, err), "prefix layout");
            expect_bytes(dst.k_seal, img.k.data(), l.sealed_bytes, "prefix sealed K is the leading blocks");
            expect_bytes(dst.v_seal, img.v.data(), l.sealed_bytes, "prefix sealed V is the leading blocks");
            check(dst.su() == seal4_prefix_sealed_until(su_for(4103), upto), "prefix sealed_until rewritten");
            Seal4SnapLayout cap;
            check(seal4_snapshot_layout(4103, kNkv, kHd, cap, err), "capture layout");
            check(std::memcmp(dst.aux.data(), img.aux.data(), cap.sealed_until_offset) == 0,
                  "prefix aux sink/ring identical apart from the su slot");
        }
    }
    // Reuse: unchanged_tokens keeps whole blocks only, and never the aux part.
    {
        std::string err;
        FakeState st;
        st.resize();
        st.fill(13, 4103);
        Image img;
        check(save(st, 4103, 0, img, err), "reuse base capture");
        // State evolves past token 4100: sealed blocks < 4100 unchanged, ring tail + pooled change.
        std::vector<uint8_t> aux2 = st.aux;
        for (size_t i = 0; i < aux2.size(); ++i) aux2[i] = (uint8_t)(aux2[i] ^ 0x3C);
        const int32_t su2 = su_for(4103);
        std::memcpy(aux2.data() + st.full.sealed_until_offset, &su2, 4);
        st.aux = aux2;
        Image img2 = img;   // retained image; save with unchanged = 4103 (whole tokens, block floor 4096)
        check(save(st, 4103, 4103, img2, err), "reuse save");
        check(img2.aux == st.aux, "aux recopied whole despite full reuse claim");
        expect_bytes(img2.k, img.k.data(), img.k.size(), "reused sealed prefix kept");
        // Unchanged ending mid-block (17): only block 0 (16 tokens) is kept; block 1 is recopied.
        FakeState st3;
        st3.resize();
        st3.fill(77, 4103);
        Image img3 = img2;
        check(save(st3, 4103, 17, img3, err), "mid-block reuse save");
        check(std::memcmp(img3.k.data(), img2.k.data(), 4544) == 0, "block 0 kept for unchanged=17");
        check(std::memcmp(img3.k.data() + 4544, st3.k_seal.data() + 4544, 4544) == 0,
              "block 1 recopied for unchanged=17");
    }
}

void rejections() {
    std::string err;
    FakeState st;
    st.resize();
    st.fill(13, 4103);
    Image img;
    check(save(st, 4103, 0, img, err), "capture for rejections");
    // Old-format images are rejected, never misread as seal (formats 0..3, rotated +16, fp8 +32).
    for (int old : {0, 1, 2, 3, 16, 17, 19, 32, 33, 35}) {
        Image bad = img;
        bad.format = old;
        check(!validate(bad, 4103, err), "old-format image rejected");
        FakeState dst;
        dst.resize();
        dst.fill(31, 4103);
        const std::vector<uint8_t> before = dst.aux;
        check(!restore(bad, 4103, dst, err) && dst.aux == before, "rejected restore writes nothing");
    }
    // Corrupt sealed_until values in the blob are rejected.
    Seal4SnapLayout l;
    check(seal4_snapshot_layout(4103, kNkv, kHd, l, err), "layout for corrupt su");
    for (int32_t bad_su : {64, 130, 8192, -16}) {
        Image bad = img;
        std::memcpy(bad.aux.data() + l.sealed_until_offset, &bad_su, 4);
        check(!validate(bad, 4103, err), "corrupt sealed_until rejected");
    }
    // A seal image into a non-seal runtime (expected format 1): the same equality, mirrored.
    check(img.format != 1 && img.format != 0, "seal image is not an old-format image");
    // Extent mismatches.
    check(!restore(img, 4096, st, err), "restore at wrong extent rejected");
    check(!restore_prefix(img, 4103, 4104, st, err), "prefix beyond capture rejected");
    // A prefix restore from a corrupt-su image is rejected whole (nothing written).
    for (int32_t bad_su : {8192, 4065}) {
        Image bad = img;
        std::memcpy(bad.aux.data() + l.sealed_until_offset, &bad_su, 4);
        FakeState dst;
        dst.resize();
        dst.fill(41, 100);
        const std::vector<uint8_t> before = dst.aux;
        check(!restore_prefix(bad, 4103, 500, dst, err) && dst.aux == before,
              "corrupt-su prefix restore rejected, writes nothing");
    }
}

// Streamed (--kv-resident) host model. In conversation_snapshot.cpp, pools() reads the pinned host mirror
// (logical block order, all blocks) for parts 0/1 of a streamed state and the VRAM aux carve for part 2;
// a restore rewrites the host mirror (parts 0/1) + aux, and refresh_residency then resets the VRAM window
// (kv_stream_reset: every slot evicted), so the window is refilled from the host mirror on the next resolve.
// Here FakeState::k_seal/v_seal ARE the host mirror; `window` is the VRAM slot-ordered slice the save must
// ignore and the restore must leave to the reset+refill, with only a partial window resident (last blocks).
void streamed_round_trip() {
    const int64_t upto = 4103;
    const size_t block_bytes = 4544;   // kv_seal_block_pool_bytes(2, 256, 4)
    std::string err;
    FakeState src;
    src.resize();
    src.fill(13, upto);
    Seal4SnapLayout l;
    check(seal4_snapshot_layout(upto, kNkv, kHd, l, err), "streamed layout");
    const int64_t blocks = l.blocks, win_blocks = 8;
    std::vector<uint8_t> window_k((size_t) win_blocks * block_bytes), window_v((size_t) win_blocks * block_bytes);
    // The window holds the last 8 logical blocks (slot s = block blocks-8+s), plus stale frontier bytes.
    std::memcpy(window_k.data(), src.k_seal.data() + (size_t)(blocks - win_blocks) * block_bytes,
                (size_t) win_blocks * block_bytes);
    std::memcpy(window_v.data(), src.v_seal.data() + (size_t)(blocks - win_blocks) * block_bytes,
                (size_t) win_blocks * block_bytes);
    Image img;
    check(save(src, upto, 0, img, err), "streamed save");
    expect_bytes(img.k, src.k_seal.data(), l.sealed_bytes, "streamed save captures the host mirror, logical order");
    check(std::memcmp(img.k.data(), window_k.data(), (size_t) win_blocks * block_bytes) != 0 ||
              blocks == win_blocks,
          "streamed save is not the VRAM window slice");
    // Restore into a streamed destination: host mirror scrambled, window sentinel (stale slots).
    FakeState dst;
    dst.resize();
    dst.fill(177, 999);
    std::vector<uint8_t> win_dst_k((size_t) win_blocks * block_bytes, 0xEE), win_dst_v((size_t) win_blocks * block_bytes, 0xEE);
    check(restore(img, upto, dst, err), "streamed restore");
    expect_bytes(dst.k_seal, src.k_seal.data(), l.sealed_bytes, "streamed restore repopulates the host mirror");
    check(dst.aux == src.aux, "streamed restore repopulates the VRAM aux carve (sink/ring/sealed_until)");
    // refresh_residency model: the window was reset; a resolve for the last blocks refills slots from the host.
    for (int64_t s = 0; s < win_blocks; ++s) {
        std::memcpy(win_dst_k.data() + (size_t) s * block_bytes,
                    dst.k_seal.data() + (size_t)(blocks - win_blocks + s) * block_bytes, block_bytes);
        std::memcpy(win_dst_v.data() + (size_t) s * block_bytes,
                    dst.v_seal.data() + (size_t)(blocks - win_blocks + s) * block_bytes, block_bytes);
    }
    check(win_dst_k == window_k && win_dst_v == window_v, "window refilled from host mirror == original window");
    // Streamed prefix restore: host mirror gets the leading blocks only, su rewritten for the rewind,
    // and the (reset) window then refills the prefix's tail blocks from the host.
    FakeState pdst;
    pdst.resize();
    pdst.fill(99, 3);
    check(restore_prefix(img, upto, 4000, pdst, err), "streamed prefix restore");
    Seal4SnapLayout pl;
    check(seal4_snapshot_layout(4000, kNkv, kHd, pl, err), "streamed prefix layout");
    expect_bytes(pdst.k_seal, src.k_seal.data(), pl.sealed_bytes, "streamed prefix host mirror = leading blocks");
    check(pdst.su() == 4000, "streamed prefix sealed_until rewritten (rewind to 4000)");
    // Small extent, window larger than the conversation: the host mirror still supplies every block.
    FakeState small;
    small.resize();
    small.fill(27, 100);
    Image simg;
    check(save(small, 100, 0, simg, err), "streamed small save");
    FakeState small_dst;
    small_dst.resize();
    small_dst.fill(177, 999);
    check(restore(simg, 100, small_dst, err), "streamed small restore");
    Seal4SnapLayout sl2;
    check(seal4_snapshot_layout(100, kNkv, kHd, sl2, err), "streamed small layout");
    expect_bytes(small_dst.k_seal, small.k_seal.data(), sl2.sealed_bytes, "streamed small extent round-trips");
    check(small_dst.su() == su_for(100), "streamed small sealed_until");
}

}  // namespace

int main() {
    layout_checks();
    round_trips();
    streamed_round_trip();
    rejections();
    std::printf("kv_seal4_snapshot_test: %d checks passed\n", checks);
    return 0;
}
