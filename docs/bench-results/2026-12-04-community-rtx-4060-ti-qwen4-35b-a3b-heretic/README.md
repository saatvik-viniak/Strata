# Community benchmark on NVIDIA GeForce RTX 4060 Ti

Measured on 2026-12-04 with `tools/strata_bench.py` (suite 1, 3 runs per test, medians with ranges). Speeds are the engine's own timings; first-token times are measured by the client over HTTP. Speed only: no correctness check was run.

## Hardware and software

- GPU and VRAM: NVIDIA GeForce RTX 4060 Ti, 16 GiB VRAM
- CPU: Intel(R) Core(TM) i5-9600K CPU @ 3.70GHz (6 cores, 6 threads); installed RAM: 63.9 GiB; storage: ST4000DM004-2CV104 HDD/SATA; INTEL SSDPEKKW512G8 SSD/NVMe; ST3000DM008-2DM166 HDD/SATA; ST4000DM004-2CV104 HDD/SATA
- OS: Windows 11 (10.0.26300); GPU driver: 621.01; CUDA (driver supports up to): 13.5
- Strata: project 0.1.73, commit not a git checkout; engine 0.1.73
- GPU detail (after the run, near idle): power_limit_w=165.00, power_draw_w=88.71, pcie=gen3 x8, pstate=P2, temp_c=53.68
- Background workloads: not recorded (GPU power limit/draw read above)

## Model and configuration

- Model and quantization: Qwen4-35B-A3B-Heretic
- Context: 32768 tokens; parallel slots: 1
- Settings: the install's own configuration, unchanged; thinking off for the suite; temperature 0

## Method

Run by `python tools/strata_bench.py` against the HTTP API of a Strata server (already running); model loading is not timed. One warm-up chat and a 1K prompt are discarded first. Every prompt starts with a unique tag, so the conversation cache cannot help the fresh-prompt tests.

- short chat: the three questions of `tools/ab_engine.py`, up to 100 new tokens, 3 runs
- 4K / 16K prompts: generated word lists sized by a calibration request, 24 new tokens, 3 fresh prompts each
- agent session: system prompt and four tools, then 5 turns that each add about 1500 words of a project file and continue from the model's own earlier answers (the way agent clients resend a conversation), 64 new tokens per turn, 3 sessions; the cache numbers come from the answer's usage (`cached_tokens`) and timings (`prompt_n`)
- concurrency (when run): N requests sent at the same moment, total tokens over the wall time of the burst, latency over all requests

## Results

| Configuration | Actual prompt tokens | Reused tokens | Generated tokens | Runs | Prompt tok/s median and range | Decode tok/s median and range | TTFT seconds median and range |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| short chat | 57 (54-62) | 0 | 100 (100-100) | 9 | not measured | 53.6 (45.0-77.2) | 0.54 (0.40-0.64) |
| 4K prompt, fresh | 4020 (4020-4020) | 0 (0-0) | 24 cap | 3 | 1816.8 (1626.7-1960.9) | not measured | 2.25 (2.11-2.52) |
| 16K prompt, fresh | 16058 (16058-16058) | 0 (0-0) | 24 cap | 3 | 2222.6 (2219.4-2227.6) | not measured | 7.26 (7.25-7.28) |
| agent session, follow-up turns | 14897 (14887-14908) at the last turn | see below | up to 64 | 3 | see below | 71.5 (60.2-91.7) | 2.38 (1.91-3.94) |

Ranges are the lowest and highest of the runs; `Runs` counts requests that returned a token.

### Agent session (conversation cache)

Cache hit over the follow-up turns: 70.6 % (70.6-70.6); earlier-turn tokens read again per session: 5 (5-5) (earlier turns that the cache did not hold; the 14130 (14130-14130) new tokens of the files are read once); first turn (nothing cached) first token: 1.70 s (1.62-1.71). Corpus: `repo_docs` (7b2fb029303d) [README.md, docs/HOW_IT_WORKS.md, docs/DETAILS.md, docs/INSTALL.md, docs/MODELS.md].

| Turn (run 1) | Prompt tokens | Reused | Read | Prompt tok/s | First token (s) | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 546 | 0 | 546 | 345.0 | 1.616 | 37.5 |
| 1 | 4994 | 554 | 4440 | 1163.3 | 3.853 | 66.7 |
| 2 | 6518 | 5048 | 1470 | 790.3 | 1.913 | 76.7 |
| 3 | 9805 | 6574 | 3231 | 1205.8 | 2.718 | 60.2 |
| 4 | 11928 | 9860 | 2068 | 1048.8 | 2.01 | 72.6 |
| 5 | 14908 | 11982 | 2926 | 1241.5 | 2.381 | 91.7 |

Per-request data: `results.json`. Engine log lines from the start: `engine-log-excerpt.txt` (when this run started the server).

## Correctness and limitations

Not measured: this is a speed suite. The conversation uses the model's own replies, so token counts differ a little between runs. Machine details come from the server, `nvidia-smi`/`rocm-smi` and the OS; background load is not recorded. Total time of the suite: 119 s.

## Notes from this install (not part of the standard suite)

This run is a community finetune, not the official Unsloth build: **Qwen4-35B-A3B-Heretic**
(abliterated), published as a single 31.27 GB IQ4_XS GGUF plus its own MTP sidecar. Two things may
be useful for the PR:

**1. A community finetune is a drop-in for the q4_lite path.** The Heretic GGUF is structurally
identical to the official file: 40 trunk blocks, 256 experts per layer (the finetune's edits exist
only at the weight-value level — no tensor pruning), 16:2 heads, the same merged tensor layout,
`tokenizer.ggml.pre = qwen4`, and its own `per_layer_token_embd.weight` PLE table at
`[128, 160003584]` (Q5_0, 14.1 GB). The standard conversion flow worked unchanged
(`qwen4_split_gguf.py` → `iq_pack.py --compat-bf16`; 901 tensors, 253 native, max |err| 4.9e-4), and
the PLE table is read from the Heretic file itself with `--ple-gguf` — no shard 2 needed.

**2. `mtp_qwen4_rt.py` rejects every non-Q8_0 sidecar; the engine itself does not.** The Heretic
sidecar ships gate/up experts as Q4_K and down as Q6_K (dense Q4_K/Q6_K). The tool hard-codes Q8_0
and exits; the engine's `native_expert_supported()` already accepts Q4_K/Q5_K/Q6_K blobs declared in
`experts.txt`. A 20-line patch makes the tool type-driven: expert bytes copied as-is with the real
`gu_type`/`d_type` written into `experts.txt`, and non-Q8_0 dense tensors requantized to Q8_0 on the
way out (the same treatment `eh_proj` already got). The official all-Q8_0 sidecar path stays
byte-identical. The patch ships in this PR (`terminal/tools/mtp_qwen4_rt.py`).

Conversion in this run: `--pack pack-trunk40 --native trunk40.gguf --native-dense-gguf trunk40.gguf
--ple-gguf <heretic.gguf> --ple-io ram --expert-profile <neutral 40x256> --expert-cache auto
--prefill 4096 --max-context 32768 --kv int8 --mtp rt-mtp-heretic --spec 4 --vram-reserve-mib 512`.
The engine logs `Drafting: MTP`; expert cache 95.6-97.7 % hit with +0.1-0.4 % of routed experts
over PCIe at steady state. VRAM at decode: 14,952 of 16,000 MiB; free RAM ~12 GiB.

Informal spot checks with thinking on (the model's normal chat mode; engine `done:` lines, one
request at a time): a 515-token mixed think+answer at **71.6 tok/s** (97.2 % hit), 320-token
thinking-only requests at 48.6-58.3 tok/s, and a first cold request at 38.7 tok/s while the cache
warmed. The adaptive expert profile was not exercised; a trace-learned ranking may improve on the
neutral 97 %.

For scale, the same Heretic IQ4_XS + the same MTP sidecar on llama.cpp (`b12973`, CUDA 12.4
binaries, `-ot per_layer_token_embd=CPU`, MTP on) sustains **25.9 tok/s** on this machine (fresh
restart, median of late rounds, 320-token requests) — the q4_lite path is a **~2-2.7x** decode
improvement on this card. Long context beyond 32K, vision, and `--check-logits` runs are not
covered here; sm_89 compiled and ran with no source changes.
