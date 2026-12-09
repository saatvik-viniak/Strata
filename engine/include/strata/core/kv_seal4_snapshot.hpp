// include/strata/core/kv_seal4_snapshot.hpp - seal4 conversation-snapshot layout + aux rules (CPU only, no CUDA).
//
// Gap #6 of the core seal4 port (campaign qwen4-35b-16x256k-seal4): make conversation park/restore,
// conversation snapshots, slot copy (conversation_kv_copy / STRATA_SLOT_COPY_DIRECT /
// STRATA_SLOT_CKPT_MOVE / STRATA_SLOT_CKPT_KV_DIRECT / STRATA_CKPT_POOL) and prefix restores carry a
// seal4 layer's state correctly. conversation_snapshot.cpp keeps its generic 5-part machinery
// (parts k, v, k_scale, v_scale, pooled; disk file v1; park VRAM slots; the whole-session swap) and
// maps a seal layer onto it as follows -- the mapping is the whole design, so it lives here, next to
// the math, instead of being rediscovered at every call site:
//
//   format       68 (= kKvSeal4 4 + 64; clear of the rotated +16 and fp8 +32 offsets in
//                conversation_snapshot.cpp, so a pre-seal snapshot - formats 0..3, +16/+32 - is
//                rejected by the format comparison in conversation_kv_validate, never misread)
//   page_size    16 (one sealed block; QsaState::page_cells, never qsa_real_shapes()'s 4)
//   cells        ceil16(upto)
//   part 0 (k)   sealed K blocks: blocks * kv_seal_block_pool_bytes(nkv, hd, 4)   [4544 B/block at 2x256]
//   part 1 (v)   sealed V blocks, same size
//   part 2 (k_scale slot) the seal aux blob, kv_seal_aux_bytes(nkv, hd) bytes in the exact carve order
//                kv_seal4_assign_aux uses: k_sink || v_sink || k_ring || v_ring || sealed_until(16 B slot).
//                The aux is never in the streamed host mirror (layer.cpp carves only the sealed pools
//                there), so this part always comes from / goes to the VRAM aux carve via transfer().
//   part 3 (v_scale) empty
//   part 4 (pooled) the indexer rows, as for every other format
//
// Reuse/prefix rules (the block-boundary discipline):
//   - `unchanged_tokens` reuse keeps whole 16-token blocks only (the generic save loop already rounds
//     the kept prefix down to l.page_size, which is 16 here); the aux part is never partially kept -
//     sink/ring/sealed_until describe the newest token, so it is recopied whole on every save.
//   - A prefix restore to `upto` copies the leading ceil16(upto) sealed blocks and the whole aux blob,
//     then rewrites the destination sealed_until to seal4_prefix_sealed_until(src, upto): blocks at or
//     after that boundary are re-sealed from the ring by later appends (their ring slots hold the
//     restored tokens, and anything past `upto` is overwritten before it is read - see the .cpp test).
//   - A whole restore takes sealed_until from the blob, after range validation (a multiple of 16,
//     >= 128, and <= cells or exactly 128 for a sub-sink-length conversation).
#pragma once

#include "strata/kernels/kv_seal4.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::core {

inline constexpr int kSeal4SnapshotFormat = 68;   // kKvSeal4 (4) + 64
inline constexpr size_t kSeal4AuxPart = 2;        // the ConversationKv part carrying the aux blob ("k_scale" slot)
inline constexpr int64_t kSeal4PageCells = strata::kernels::kSealBlockToks;  // 16

struct Seal4SnapLayout {
    int64_t cells = 0;                 // ceil16(upto)
    int64_t blocks = 0;                // cells / 16
    size_t sealed_bytes = 0;           // per pool (K or V): blocks * kv_seal_block_pool_bytes(nkv, hd, 4)
    size_t aux_bytes = 0;              // kv_seal_aux_bytes(nkv, hd)
    size_t sink_one = 0;               // bytes of one sink pool (128 tok fp16), 16-aligned
    size_t ring_one = 0;               // bytes of one ring pool (256 tok fp16), 16-aligned
    size_t sealed_until_offset = 0;    // byte offset of the int32 sealed_until inside the aux blob
};

// The snapshot extents for `upto` tokens at this geometry. False (with `error`): invalid geometry/extent.
bool seal4_snapshot_layout(int64_t upto, int nkv, int hd, Seal4SnapLayout& out, std::string& error);

// The aux blob's base inside a seal state's carve (k_sink is carved first: kv_seal4_assign_aux).
inline uint8_t* seal4_aux_base(strata::kernels::KvSeal4State& s) {
    return reinterpret_cast<uint8_t*>(s.k_sink);
}
inline uint8_t* seal4_aux_base(const strata::kernels::KvSeal4State& s) {
    return const_cast<uint8_t*>(reinterpret_cast<const uint8_t*>(s.k_sink));   // (pools() hands out mutable parts)
}

// The sealed_until range rule on its own (for readers holding only the scalar, e.g. a segmented snapshot
// part): a multiple of 16, at least the sink length, and within `cells` (or exactly the reset 128).
inline bool seal4_sealed_until_valid(int32_t su, int64_t cells) {
    return su >= strata::kernels::kSealSinkToks && su % strata::kernels::kSealBlockToks == 0 &&
           (su == strata::kernels::kSealSinkToks || su <= cells);
}

// Reads sealed_until from an aux blob of layout `l` (n must be l.aux_bytes) and validates it against an
// extent of `cells` cells: a multiple of 16, at least the sink length, and within the extent (or exactly
// the freshly-reset 128 when the extent is shorter than the sink). False (with `error`): corrupt blob.
bool seal4_aux_sealed_until(const uint8_t* aux, size_t n, const Seal4SnapLayout& l, int64_t cells,
                            int32_t& out, std::string& error);

// The destination sealed_until after restoring the first `upto` tokens of an image captured with
// sealed_until = src_su: never past the last whole block inside the prefix, never below the sink.
int32_t seal4_prefix_sealed_until(int32_t src_su, int64_t upto);

// Host-span copies (plain memcpy semantics). Production reaches the same spans through transfer() in
// conversation_snapshot.cpp (device pools, parked VRAM slots, pinned host mirrors); these exist so the
// layout/aux/prefix rules are testable with no CUDA at all (kv_seal4_snapshot_test).
// Whole extent: sealed_bytes + aux_bytes, sealed_until carried by the blob.
bool seal4_snapshot_copy_whole(const uint8_t* src_k, const uint8_t* src_v, const uint8_t* src_aux,
                               const Seal4SnapLayout& l, uint8_t* dst_k, uint8_t* dst_v, uint8_t* dst_aux,
                               std::string& error);
// Prefix: the leading sealed blocks of `dst_l` (dst cells <= src cells) + the whole aux blob, with the
// destination sealed_until rewritten by seal4_prefix_sealed_until. `upto` is the token count restored.
bool seal4_snapshot_copy_prefix(const uint8_t* src_k, const uint8_t* src_v, const uint8_t* src_aux,
                                const Seal4SnapLayout& src_l, uint8_t* dst_k, uint8_t* dst_v, uint8_t* dst_aux,
                                const Seal4SnapLayout& dst_l, int64_t upto, std::string& error);

}  // namespace strata::core
