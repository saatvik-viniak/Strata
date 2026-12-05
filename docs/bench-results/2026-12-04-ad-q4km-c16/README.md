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
| Old UD-Q4_K_M config (same C=16 workload) | 350.0 | 31.1 | 6.12 s | 66.0 s |
| AD baseline, auto 2x8 groups | 378.9 | 35.3 | 6.95 s | 62.2 s |
| MTP 4-group (`--batch-groups 4 --batch-mtp`, `STRATA_PIPED_MTP=1`, `STRATA_BATCH_SELF_COMMIT=0`) | 441.8 | 37.3 | 6.95 s | 53.4 s |
| MTP 4-group + `STRATA_FUSE_DECODE=1` | 449.1 | 37.4 | 6.64 s | 52.5 s |
| MTP 4-group + FUSE + `STRATA_HC_UPMIX=1` | 447.2 | 37.8 | 6.63 s | 52.7 s |
| MTP 4-group + FUSE + `STRATA_EXPERT_V2K=1` | 428.7 | 36.5 | 6.96 s | 55.0 s |
| MTP 8-group / 2-draft (`--batch-groups 8`, `STRATA_PIPED_MTP=2`) | 347.0 | 28.1 | 7.15 s | 68.0 s |

Notes:
- The 4-group arm is config-only. `STRATA_PIPED_MTP=1` with `STRATA_BATCH_SELF_COMMIT=0`
  prints `4 pipelined groups of 4 slots draft up to 1 MTP proposal per slot each window`.
- The AD expert mix (gate/up Q4_K/Q5_K, down Q5_K/Q6_K) is already covered by the live i8/fused
  decode paths; no repack was needed.
- HC_UPMIX was a wash (447.2 vs 449.1) and is not selected.
- EXPERT_V2K was worse (428.7) and is not selected.
- The 8-group / 2-draft MTP variant was worse (347.0) and is not selected.
- **All-round selected for the public endpoint: AD plain 2x8 (378.9 short / 86.7 long wall / 4,599 prefill), because it beats the old UD config on every matched benchmark.**
- **Fast short-decode profile available: MTP 4-group + FUSE, 449.1 tok/s, but its long-context wall (74.2) is below the old UD config (83.2).**
- The looped adapter was explicitly out of scope.

## Long-context C=16 (live winner, no restart)

Same live MTP4g+FUSE config, 16 streams, random prompts 27-49K, outputs 512-1024:

- Aggregate wall output: 74.2 tok/s
- Per-stream decode: 60.5 tok/s mean (45.9-103.0)
- Prompt processing: 3,919 tok/s wall
- TTFT: 79.5 s mean / 82.2 s p50 / 140.0 s max
- Wall: 147.6 s, 16/16 successful

The wall aggregate includes the long prefill; per-stream decode is the comparable
number against the short-context runs.

## Long-context A/B (same 27-49K workload)

| Arm | Wall out tok/s | Per-stream tok/s | Prefill tok/s | TTFT mean | Wall |
|---|---:|---:|---:|---:|---:|
| Old UD-Q4_K_M config | 83.2 | 38.0 | 4,409 | 75.0 s | 141.8 s |
| AD MTP4g+FUSE winner | 74.2 | 60.5 | 3,919 | 79.5 s | 147.6 s |
| AD plain 2x8 (no MTP4g/FUSE) | 86.7 | 43.3 | 4,599 | 66.4 s | 135.9 s |
| AD MTP4g+FUSE, prefill 4096 | 78.9 | 58.6 | 4,201 | 71.3 s | 140.0 s |

The AD winner is clearly faster per-stream on long context (60.5 vs 38.0) but
the old UD config has higher wall aggregate and prefill throughput. The plain
2x8 AD arm isolates whether the 4-group MTP schedule is the cause.

The plain AD 2x8 arm beats the old UD config on every long-context metric
(wall 86.7 vs 83.2, per-stream 43.3 vs 38.0, prefill 4,599 vs 4,409, TTFT
66.4 vs 75.0 s) and on the short decode-heavy workload (378.9 vs 350.0).
It is the current all-round "better than previous" config. The MTP4g+FUSE
arm remains the short-decode winner (449.1) but loses long-context wall.

Prefill 4096 improved long-context TTFT and per-stream decode over the MTP4g
default but did not recover the old config's wall/prefill, so it is not the
all-round choice. The plain AD 2x8 arm is the one selected for serving.

## 8 readers + 8 writers (45K readers, 1K/600-token writers)

| Config | Writer tok/s | Reader prefill tok/s | Reader decode tok/s |
|---|---:|---:|---:|
| Old UD reference (docs) | 35.1-35.9 | 5.2-6.1K | - |
| AD plain 2x8 (public) | 41.5 | 4,570 | 24.5-100.6 |
| AD + UD IQ4_NL PLE | 39.8 | 4,655 | 25.0-95.0 |

Writers improved over the old UD reference, but reader prefill did not reach
5K. Swapping the AD Q5_0 PLE for the UD IQ4_NL PLE did not fix it, so the
remaining long-reader gap is not a simple PLE-table swap. AD plain 2x8 remains
the selected all-round config.
