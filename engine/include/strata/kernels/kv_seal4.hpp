// include/strata/kernels/kv_seal4.hpp - Seal4 Block-16 KV codec & attention for the CORE engine.
//
// Ported 2026-12-09 (campaign qwen4-35b-16x256k-seal4) from upstream's q4lite-only
// `engine/src/q4lite/q4_sealkv_bw.hpp/.cu` (read via `git show origin/main:...`), namespace
// moved from strata::q4lite to strata::kernels, math unchanged:
//   - per 16-token x 128-dim half-block: 4-bit Lloyd-Max codes of the sign-rotated,
//     FWHT-128-rotated residuals from the per-channel block mean, plus a per-token RMS scale;
//   - 1136 B per block (SealBlock4), 568 B/cell for K+V at Qwen4 geometry (2 KV heads x 256 dim);
//   - positions [0,128) exact FP16 sink, the last 256 positions exact FP16 ring, sealed blocks
//     lag the newest token by >= 32 so a <=16-token speculative rollback never touches a sealed
//     block (the load-bearing invariant for --batch-mtp; see the .cu).
// sm_70-safe: warp shuffles + FP16 converts + float4 loads only (no mma/ldmatrix/cp.async/bf16).
// This header is the core-side twin of upstream's; the two must stay bit-identical in layout.
#pragma once

#include <cstddef>
#include <cstdint>


namespace strata::kernels {

inline constexpr int kSealBlockToks = 16;
inline constexpr int kSealSinkToks = 128;
inline constexpr int kSealRingToks = 256;
inline constexpr int kSealLagToks = 32;  // > max verify window (16) so speculative tokens are never sealed

// Packed 16-token x 128-dim block layouts (16-byte aligned):
//   Seal4: 2B mean_scale + 2B pad + 64B mean_q4 + 32B tok_std[16] + 1024B codes[16][64] + 12B pad = 1136 B
//   Seal2: 2B mean_scale + 2B pad + 64B mean_q4 + 32B tok_std[16] +  512B codes[16][32] + 12B pad =  624 B
struct alignas(16) SealBlock4 {
    uint16_t mean_scale_f16;
    uint16_t pad0;
    uint8_t mean_q4[64];
    uint16_t tok_std_f16[16];
    uint8_t codes[16 * 64];
    uint8_t pad1[12];
};
static_assert(sizeof(SealBlock4) == 1136, "SealBlock4 size");

struct alignas(16) SealBlock2 {
    uint16_t mean_scale_f16;
    uint16_t pad0;
    uint8_t mean_q4[64];
    uint16_t tok_std_f16[16];
    uint8_t codes[16 * 32];
    uint8_t pad1[12];
};
static_assert(sizeof(SealBlock2) == 624, "SealBlock2 size");

inline constexpr size_t kv_seal_block_bytes(int bits) {
    return bits == 2 ? sizeof(SealBlock2) : sizeof(SealBlock4);
}
// Bytes per token per pool (K or V) across all `nkv` heads of `hd` dims (hd multiple of 128).
inline constexpr size_t kv_seal_per_cell_bytes(int nkv, int hd, int bits) {
    return (size_t) nkv * (size_t) (hd / 128) * (kv_seal_block_bytes(bits) / kSealBlockToks);
}
// K+V bytes per cell (both pools): 568 at nkv=2, hd=256, bits=4.
inline constexpr size_t kv_seal4_bytes_per_cell(int nkv, int hd) {
    return 2 * kv_seal_per_cell_bytes(nkv, hd, 4);
}
// Fixed per-layer auxiliary FP16 sink (128 tok) + ring (256 tok) + sealed_until scalar (16 B aligned).
inline constexpr size_t kv_seal_aux_bytes(int nkv, int hd) {
    const size_t sink_one = ((size_t) kSealSinkToks * nkv * hd * 2 + 15) & ~size_t(15);
    const size_t ring_one = ((size_t) kSealRingToks * nkv * hd * 2 + 15) & ~size_t(15);
    return 2 * sink_one + 2 * ring_one + 16;
}
// One 16-token block for all heads/halves of ONE pool (K or V): 4544 B at nkv=2, hd=256.
inline constexpr size_t kv_seal_block_pool_bytes(int nkv, int hd, int bits) {
    return (size_t) nkv * (size_t) (hd / 128) * kv_seal_block_bytes(bits);
}

struct KvSeal4State {
    uint8_t* k_seal = nullptr;        // VRAM slots: streamed -> n_slots blocks, resident -> max_ctx/16 blocks
    uint8_t* v_seal = nullptr;
    uint16_t* k_sink = nullptr;       // [128][nkv][hd] fp16 (always resident, in the aux carve)
    uint16_t* v_sink = nullptr;
    uint16_t* k_ring = nullptr;       // [256][nkv][hd] fp16 (always resident)
    uint16_t* v_ring = nullptr;
    int32_t* sealed_until = nullptr;  // [1] device scalar: sealed boundary (multiple of 16, >= 128)
    int bits = 4;                     // core exposes only 4; 2 kept for upstream layout parity
    // Core streaming residency (S4b): logical 16-token block -> VRAM slot, or -1 when the block lives only
    // in the host mirror. nullptr means the identity mapping (fully resident, upstream layout). The pointer
    // is the state's own page_table (layer.cpp binds it); the seal kernels read it on device, so a streamed
    // block is addressed by slot and a non-resident block by its host-mirror offset (device-mapped pinned).
    const int32_t* page_table = nullptr;
    // Host mirror, device pointers into pinned mapped memory (null when fully resident): every sealed block
    // is written here as well as to its VRAM slot, and the sink/ring tail is mirrored token by token, so the
    // host copy is authoritative for streamed states exactly as in the other KV formats.
    uint8_t* host_k_seal = nullptr;   // [n_blocks][nkv][hd/128] SealBlock4, identity (logical) layout
    uint8_t* host_v_seal = nullptr;
    uint16_t* host_k_sink = nullptr;  // [128][nkv][hd] fp16 mirrors of the aux arrays above
    uint16_t* host_v_sink = nullptr;
    uint16_t* host_k_ring = nullptr;  // [256][nkv][hd] fp16
    uint16_t* host_v_ring = nullptr;
};

// Carve the fixed aux buffers (sink + ring + sealed_until) from `aux_base`; bind pools.
void kv_seal4_assign_aux(KvSeal4State& out, uint8_t* k_pool, uint8_t* v_pool, void* aux_base, int nkv, int hd, int bits);

// Reset sealed_until = 128 (async on stream).
void kv_seal4_reset(const KvSeal4State& st, void* stream);

// Rewind (async on stream): sealed_until = min(sealed_until, max(128, pos & ~15)). Launched at the head of
// every append, so an append at pos < sealed_until (a rejected draft re-appended further back, a prompt
// checkpoint rewind, a snapshot prefix restore) re-seals only from the rewound boundary; blocks below it
// keep their bytes. A no-op for ordinary forward appends (sealing lags 32 behind the newest token).
// Requires the ring to still hold the boundary block's prefix tokens - true for speculative rollback (the
// lag keeps uncommitted rows unsealed) and for snapshot restores, which restore the ring with the prefix.
// `pos` is host-known (prefill) or read from steps[0] on device (decode/verify).
void kv_seal4_rewind_host(const KvSeal4State& st, int pos, void* stream);
void kv_seal4_rewind_dev(const KvSeal4State& st, const int32_t* steps, int step_stride, void* stream);

// The sealed boundary, read back synchronously. For snapshot save / host-side state machines only: never
// call inside a captured graph or on a hot decode path (it synchronizes the device).
int32_t kv_seal4_sealed_until_sync(const KvSeal4State& st);
// Set the sealed boundary (async on stream), clamped to >= 128 and rounded down to 16. Snapshot restore.
void kv_seal4_set_sealed_until(const KvSeal4State& st, int32_t value, void* stream);

// Append N tokens at known host pos0..pos0+N-1 (prefill). Seals blocks up to (pos0 + N - 32) & ~15.
void kv_seal4_append_host(const KvSeal4State& st, const float* k, const float* v, int N, int pos0, int nkv, int hd, void* stream);

// Graph-capturable append of n (1..16) tokens at device positions in `steps` (pos at offset 0).
void kv_seal4_append_dev(const KvSeal4State& st, const float* k, const float* v, int n, const int32_t* steps, int step_stride,
                         int nkv, int hd, void* stream);

// Scratch floats kv_seal4_attention needs for `N` query rows (0 when it runs unsplit, N > 4): the merge
// layout is [N][nh][n_splits][hd+2]. Callers size (or assert against) their existing attention scratch with
// this - the core scratch (qsa_decode_attn_scratch_floats per row) covers every N at hd=256, nh=16.
// N=1 returns the 32-split upper bound: dispatch clamps splits to the cap-derived chunk budget, so
// this is a safe sizing bound at any cap (callers may still size with the qsa formula directly).
inline constexpr size_t kv_seal4_attn_scratch_floats(int N, int nh, int hd) {
    const int splits = (N == 1) ? 32 : (N <= 4 ? 4 : 1);
    return splits > 1 ? (size_t) N * (size_t) nh * (size_t) splits * (size_t) (hd + 2) : (size_t) 0;
}

// Dequantize cells [0, n_cells) into an FP16 pool ([page4][kvh][cell%4][hd]) so the existing Volta prompt
// kernel (mode 0) can attend over a whole staged prefix without per-query dequantization (prefill path).
void kv_seal4_dequant_pool(const KvSeal4State& st, uint16_t* k_out, uint16_t* v_out, int n_cells, int nkv, int hd, void* stream);
// kv_seal4_dequant_pool with the host mirror DMA-copied into `scratch` (device) first; false = not taken (see kv_seal4.cu).
bool kv_seal4_dequant_pool_dma(const KvSeal4State& st, uint16_t* k_out, uint16_t* v_out, int n_cells, int nkv, int hd,
                               void* scratch, size_t scratch_bytes, void* stream);

// Fused QSA attention over sealed KV (N=1 decode split-K, N=1..16 verify, N<=max_n prefill).
// `sel_ids` is [N][cap], `steps` is [N][step_stride] (kStepPos=0, kStepNKv=1, kStepWidth=3).
// `attn_scratch` at least 32 * nh * 16 * (hd + 2) floats.
void kv_seal4_attention(const KvSeal4State& st, const float* q, const int32_t* sel_ids, const int32_t* steps, int step_stride,
                        int cap, int N, int nh, int nkv, int hd, float* attn_scratch, float* out, void* stream);

// Multi-slot fused attention: one grouped launch + one merge over rows from up to kSeal4MaxRuns
// different seal4 states (slots). Rows are contiguous per run: run r owns run_rows[r] rows in order.
// Row t's scratch block starts at attn_scratch + t*scratch_row_floats (the caller's per-row stride).
// Returns false (nothing launched) when the shape is unsupported; callers then fall back to per-run calls.
inline constexpr int kSeal4MaxRows = 64;
inline constexpr int kSeal4MaxRuns = 16;
bool kv_seal4_attention_runs(const KvSeal4State* const* run_states, const int* run_rows, int n_runs, const float* q,
                             const int32_t* sel_ids, const int32_t* steps, int step_stride, int cap, int nh, int nkv, int hd,
                             float* attn_scratch, size_t scratch_row_floats, float* out, void* stream);
// Multi-run append (each run 1..16 rows, rows contiguous per run): 3 launches total for all runs.
bool kv_seal4_append_runs(const KvSeal4State* const* run_states, const int* run_rows, int n_runs, const float* k,
                          const float* v, const int32_t* steps, int step_stride, int nkv, int hd, void* stream);

}  // namespace strata::kernels
