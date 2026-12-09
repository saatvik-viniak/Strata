// src/core/kv_seal4_snapshot.cpp - see kv_seal4_snapshot.hpp for the snapshot mapping and rules.
#include "strata/core/kv_seal4_snapshot.hpp"

#include <algorithm>
#include <cstring>
#include <limits>

namespace strata::core {
namespace {
size_t al16(size_t x) { return (x + 15) & ~size_t(15); }
bool mul_ok(size_t a, size_t b, size_t& out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}
}  // namespace

bool seal4_snapshot_layout(int64_t upto, int nkv, int hd, Seal4SnapLayout& out, std::string& error) {
    if (upto < 0 || upto > std::numeric_limits<int64_t>::max() - (kSeal4PageCells - 1)) {
        error = "seal4 snapshot: invalid K/V extent";
        return false;
    }
    if (nkv <= 0 || hd <= 0 || hd % 128 != 0) {
        error = "seal4 snapshot: invalid K/V geometry (head_dim must be a multiple of 128)";
        return false;
    }
    Seal4SnapLayout l;
    l.cells = ((upto + kSeal4PageCells - 1) / kSeal4PageCells) * kSeal4PageCells;
    l.blocks = l.cells / kSeal4PageCells;
    const size_t block_pool = strata::kernels::kv_seal_block_pool_bytes(nkv, hd, 4);
    if (!mul_ok((size_t) l.blocks, block_pool, l.sealed_bytes)) {
        error = "seal4 snapshot: K/V byte count overflow";
        return false;
    }
    l.sink_one = al16((size_t) strata::kernels::kSealSinkToks * (size_t) nkv * (size_t) hd * 2);
    l.ring_one = al16((size_t) strata::kernels::kSealRingToks * (size_t) nkv * (size_t) hd * 2);
    l.sealed_until_offset = 2 * l.sink_one + 2 * l.ring_one;
    l.aux_bytes = l.sealed_until_offset + 16;   // the 16 B slot kv_seal_aux_bytes reserves for the scalar
    out = l;
    return true;
}

bool seal4_aux_sealed_until(const uint8_t* aux, size_t n, const Seal4SnapLayout& l, int64_t cells,
                            int32_t& out, std::string& error) {
    if (aux == nullptr || n != l.aux_bytes) {
        error = "seal4 snapshot: invalid aux size";
        return false;
    }
    int32_t su = 0;
    std::memcpy(&su, aux + l.sealed_until_offset, sizeof(su));
    if (su < strata::kernels::kSealSinkToks || su % strata::kernels::kSealBlockToks != 0 ||
        (su != strata::kernels::kSealSinkToks && su > cells)) {
        error = "seal4 snapshot: sealed_until out of range";
        return false;
    }
    out = su;
    return true;
}

int32_t seal4_prefix_sealed_until(int32_t src_su, int64_t upto) {
    const int64_t whole = (upto / kSeal4PageCells) * kSeal4PageCells;   // last whole block inside the prefix
    const int64_t cand = std::min<int64_t>(src_su, upto < 0 ? 0 : whole);
    return (int32_t) std::max<int64_t>(strata::kernels::kSealSinkToks, cand);
}

bool seal4_snapshot_copy_whole(const uint8_t* src_k, const uint8_t* src_v, const uint8_t* src_aux,
                               const Seal4SnapLayout& l, uint8_t* dst_k, uint8_t* dst_v, uint8_t* dst_aux,
                               std::string& error) {
    if ((l.sealed_bytes && (!src_k || !src_v || !dst_k || !dst_v)) || !src_aux || !dst_aux) {
        error = "seal4 snapshot: missing state buffer";
        return false;
    }
    int32_t su = 0;
    if (!seal4_aux_sealed_until(src_aux, l.aux_bytes, l, l.cells, su, error)) return false;
    if (l.sealed_bytes) {
        std::memcpy(dst_k, src_k, l.sealed_bytes);
        std::memcpy(dst_v, src_v, l.sealed_bytes);
    }
    std::memcpy(dst_aux, src_aux, l.aux_bytes);
    return true;
}

bool seal4_snapshot_copy_prefix(const uint8_t* src_k, const uint8_t* src_v, const uint8_t* src_aux,
                                const Seal4SnapLayout& src_l, uint8_t* dst_k, uint8_t* dst_v, uint8_t* dst_aux,
                                const Seal4SnapLayout& dst_l, int64_t upto, std::string& error) {
    if (upto < 0 || dst_l.cells > src_l.cells || dst_l.aux_bytes != src_l.aux_bytes ||
        (dst_l.sealed_bytes && (!src_k || !src_v || !dst_k || !dst_v)) || !src_aux || !dst_aux) {
        error = "seal4 snapshot: invalid prefix copy";
        return false;
    }
    int32_t su = 0;
    if (!seal4_aux_sealed_until(src_aux, src_l.aux_bytes, src_l, src_l.cells, su, error)) return false;
    if (dst_l.sealed_bytes) {
        std::memcpy(dst_k, src_k, dst_l.sealed_bytes);
        std::memcpy(dst_v, src_v, dst_l.sealed_bytes);
    }
    std::memcpy(dst_aux, src_aux, dst_l.aux_bytes);
    const int32_t want = seal4_prefix_sealed_until(su, upto);
    if (want != su) std::memcpy(dst_aux + dst_l.sealed_until_offset, &want, sizeof(want));
    return true;
}

}  // namespace strata::core
