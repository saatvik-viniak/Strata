# Qwen4-35B-A3B Uncensored AD-Q4_K_M at C=16 on 3x V100

Measured 2026-12-04 during a maintenance window, engine 0.1.74.2 built from v0.2.27 with
`STRATA_GEOMETRY=q4_lite`, `STRATA_EXPERIMENTAL_SM60=ON`, CUDA 12.6, sm_70.

Model: AtomicChat/Qwen4-35B-A3B-Uncensored-GGUF `AD-Q4_K_M.gguf` (38,576,714,016 bytes),
trunk view + pack, PLE from the original file, AD's own `blk.40` MTP runtime.

Serving shape: 16 slots, 131,072 context, int8 KV, max_output_tokens 16384, split 12,28.
Benchmark: C=16, random prompts 512-4096 tokens, random outputs 1024-2048, reasoning off,
one 16-stream burst per arm, same prompt set across arms.

| Arm | Aggregate tok/s | Per-stream tok/s | TTFT mean | Wall |
|---|---:|---:|---:|---:|
| AD baseline, auto 2x8 groups | 378.9 | 35.3 | 6.95 s | 62.2 s |
| MTP 4-group (`--batch-groups 4 --batch-mtp`, `STRATA_PIPED_MTP=1`, `STRATA_BATCH_SELF_COMMIT=0`) | 441.8 | 37.3 | 6.95 s | 53.4 s |
| MTP 4-group + `STRATA_FUSE_DECODE=1` | 449.1 | 37.4 | 6.64 s | 52.5 s |
| MTP 4-group + FUSE + `STRATA_HC_UPMIX=1` | 447.2 | 37.8 | 6.63 s | 52.7 s |
| MTP 4-group + FUSE + `STRATA_EXPERT_V2K=1` | 428.7 | 36.5 | 6.96 s | 55.0 s |

Notes:
- The 4-group arm is config-only. `STRATA_PIPED_MTP=1` with `STRATA_BATCH_SELF_COMMIT=0`
  prints `4 pipelined groups of 4 slots draft up to 1 MTP proposal per slot each window`.
- The AD expert mix (gate/up Q4_K/Q5_K, down Q5_K/Q6_K) is already covered by the live i8/fused
  decode paths; no repack was needed.
- HC_UPMIX was a wash (447.2 vs 449.1) and is not selected.
- EXPERT_V2K was worse (428.7) and is not selected.
- **Selected: MTP 4-group + FUSE_DECODE, 449.1 tok/s, +18.5% over the AD baseline.**
- The looped adapter was explicitly out of scope.
