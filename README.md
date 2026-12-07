# Local LLM stack on Intel Arc Pro B70

Single-port OpenAI-compatible chat-completions endpoint at `http://127.0.0.1:8080/v1`, backed by `llama.cpp` (SYCL/Level-Zero → XMX) and fronted by `llama-swap` for transparent model switching. Used by `opencode` and `pi`.

As of November 27, the active registry runs the experimental Inkling-enabled SYCL fork and keeps one profile per model. The Qwen3.8, Swift 1.5, and Nemotron duplicate variants were compared on that build; the plain profiles were fastest in a matched 128-token run. See the [fork switch and variant comparison](docs/benchmarks/2026-11-27-llama-swap-fork/README.md). Older variant measurements below are retained as history and those aliases are no longer registered.

## llama.cpp consolidation plan

The unified Intel SYCL server builds from the Inkling fork at `06186cea7` (November 28) and upstream llama.cpp at `d27064223` (December 6). The resolved merge is in the local `llama-intel-unified/` checkout on `codex/upstream-intel-consolidation` and awaits a commit. It combines upstream Qwen4 tokenizer and chat handling with the fork's Inkling and B70 kernels. The build includes oneMKL, oneDNN, Level Zero and XMX. The embedded web UI assets were unavailable during the build. OpenVINO support requires a separate model and device evaluation.

The on-disk [llama-swap registry](llama-swap.yaml) points all nine previous aliases and the new `qwen4-35b-a3b` alias at `llama-intel-unified/build/bin/llama-server`. The nine existing profiles keep their previous model flags. Eight use automatic context and layer fitting. Qwen4 and Caveling both loaded at 128K with their vision projectors and full offload requested; image input passed for both. The installed llama-swap service reads this file at startup and has not been reloaded; the other migrated aliases still need individual runtime checks.

Qwen4 is configured for 131,072 tokens (128K) with Q8_0 KV, one slot, automatic flash attention, 8192/2048 batching and the local BF16 vision projector. The Q4_K_M GGUF has a 13.11 GiB `per_layer_token_embd.weight` table and 20.48 GiB of other tensors. `--load-mode mmap --lazy-mode on` lets llama.cpp read the needed table rows on demand. A direct `-ngl 999` startup at 128K reported 24.5 GiB resident on the 31.77 GiB B70. The service can place the layers using its memory-fitting policy. `--mlock` controls host page locking and the service has an 8 MiB memlock limit; it is not required for lazy n-gram row loading. The profile requests 1,024 minimum image tokens for grounding and follows the embedded template's default high reasoning effort and the publisher's [thinking-mode sampler](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices).

The Qwen4 and Caveling measurements and image checks are recorded in the [December 6 benchmark report](docs/benchmarks/2026-12-06-qwen4-baseline/README.md). Compare Inkling text, long-context behavior and quality with the previous server. Check the other migrated aliases with their saved settings. For comparison or rollback, the previous builds are `llama-inkling-b70-next/build/bin/llama-server` for Inkling and Caveling and `llama-inkling-b70/build/bin/llama-server` for the other seven existing aliases.

**Keep checking upstream at each llama.cpp update.** When the required fork changes have landed, repeat the Qwen4 and Inkling checks on an upstream-only SYCL build. Retire the local merge once that build passes on the B70.

The December 6 LM Studio evaluation provides a Qwen4 reference for the optimization sweep. Across 28 completed OpenCode turns it averaged 32.05 tok/s during decode and 27.99 generated tok/s over elapsed time. The Qwen3.8-27B control has separate historical SYCL prefill and decode measurements for build regression checks. [Baseline settings, per-turn data and comparison method](docs/benchmarks/2026-12-06-qwen4-baseline/README.md)

See the [B70 agentic LLM tuning report](docs/b70-agentic-tuning-report.pdf) for the earlier profiling history, before/after client comparison, charts, subjective scores, and recommended operating procedure. The self-contained [HTML source](docs/b70-agentic-tuning-report.html) is included alongside the PDF.

The November 25 Inkling comparison uses the official IQ4_NL checkpoint and llama.cpp `244640b7f` (build 3822). On the B70 it measured 93.59 tok/s for 512-token prefill, 45.83 tok/s for 8K prefill, and 15.75 tok/s for decode from empty context. At 8K depth, the B70 reached 4.50 tok/s and the M2 Max reached 25.57 tok/s on the same GGUF and revision. The B70's live Inkling profile uses 128K context, `q8_0` KV, and 512/128 batching. [November 25 measurements and settings](docs/benchmarks/2026-11-25/studio-comparison.md)

LM Studio's installed Vulkan server also ran the same 8K prompt on the B70. With f16 KV it averaged 335.20 tok/s prefill and 20.93 tok/s decode, compared with 45.10 and 4.51 for the SYCL server. This Vulkan result uses 9,216 context and a different llama.cpp revision. Larger context memory use and agent behavior remain to be measured. [Vulkan comparison](docs/benchmarks/2026-11-25/studio-comparison.md#lm-studio-vulkan-on-the-b70)

The [November 22 llama.cpp/SYCL report](docs/benchmarks/2026-11-22/README.md) covers build 3704 / `8d60873df`, the Qwen control gains, the original Inkling profile, and the unresolved B70 firmware and USB4 measurements. The [November 8 report](docs/benchmarks/2026-11-08/README.md), [October 27 Flint report](docs/benchmarks/2026-10-27/README.md), and [October 7 Swift report](docs/benchmarks/2026-10-07/README.md) retain the earlier build and tuning history.

The previous [October 1–2 Qwen/Agents tuning pass](docs/benchmarks/2026-10-01/README.md) retains paired old/new measurements and the earlier 18–34% batch gains. Those historical results remain separately labeled below.

## Hardware & OS

| | |
|---|---|
| Box | Minisforum Venus mini-PC, AMD Ryzen 9 7940HS, 32 GB RAM; 8 GiB active swap observed October 7 |
| GPU | Intel Arc Pro B70 (Battlemage, 32 GB VRAM, device id `0xe223`) |
| Connection | USB4 → eGPU enclosure |
| OS | Ubuntu 26.04 LTS "resolute", kernel 7.0.0-x, `xe` driver |
| Compute runtime | IntelLLVM 2026.2.0, oneMKL 2026.2, oneDNN 2026.1; Level Zero 1.14.37020 |

## Architecture

```
opencode / pi
      ↓  POST /v1/chat/completions  { "model": "<alias from Models below>" }
http://127.0.0.1:8080
  llama-swap                          ← model registry: ~/Code/intel/llama-swap.yaml
      ↓  spawns/kills based on requested model
http://127.0.0.1:9000
  llama-server (SYCL build) ─────→ Intel Arc Pro B70 (XMX matmul)
                                    GGUFs: ~/.lmstudio/models/...
```

Only one llama-server runs at a time. First request to a different model triggers a swap (~20–30 s cold load over USB4); subsequent requests stay warm. Models go idle and unload after `ttl: 600` s of no traffic.

## Models

| Model | Path | Quant | Context | Recorded VRAM |
|---|---|---|---|---|
| `qwen4-35b-a3b` | `~/.lmstudio/models/lmstudio-community/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q4_K_M.gguf` + BF16 projector | Q4_K_M | 128 K (q8_0 KV, vision checked) | 24.6 GiB (128K image request) |
| `qwen3.8-27b` | `~/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_S.gguf` + `mmproj-F16.gguf` | Q4_K_S | 256 K (q8_0 KV) | ~24.2 GiB (78%) |
| `swift-1.5-27b` | `~/.lmstudio/models/ukisai/Swift-1.5-Qwen3.8-27B-GGUF/Swift-1.5-Qwen3.8-27B-Q4_K_S.gguf` + `mmproj-Swift-1.5-Qwen3.8-27B-F16.gguf` | Q4_K_S | 256 K (q8_0 KV) | ~27.2 GiB (October 7 shallow vision/tool check) |
| `flint` | `~/.lmstudio/models/lmstudio-community/flint-GGUF/flint-Q4_K_M.gguf` | Q4_K_M | 96 K (q8_0 KV; current evaluation profile) | 40B GGUF; prior 32K f16 and 64K q8 runs in October 27 report |
| `agents-a1` | `~/.lmstudio/models/InternScience/Agents-A1-Q4_K_M-GGUF/Agents-A1-Q4_K_M.gguf` | Q4_K_M | 256 K (f16 KV) | ~25.7 GiB (October text stress) |
| `inkling-2-mini-iq4-nl` | `~/.lmstudio/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf` + BF16 projector | IQ4_NL | 128 K (q8_0 KV) | ~15 GiB observed at 8K with the earlier quant; 128K peak not measured |
| `caveling-2-mini-nvfp4` | `~/.lmstudio/models/caveman-so/caveling-2-mini-GGUF/Caveling-2-Mini-NVFP4.gguf` + BF16 projector | NVFP4 | 128 K (q8_0 KV, fixed) | 21.2 GiB (128K image request, 4096/1024) |
| `nemotron-3.5-lightning` | `~/.lmstudio/models/bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-Q4_K_S.gguf` | Q4_K_S | 256 K (f16 KV) | ~24.3 GB |
| `muse-glimmer-30b` | `~/.lmstudio/models/lmstudio-community/Muse-Glimmer-30B-GGUF/muse-glimmer-30B-kquant-17gb.gguf` + `mmproj-kquant.gguf` | K-Quant-17GB | 128 K (q8_0 KV) | ~18.6 GB |
| `gemma-4-31b-qat` | `~/.lmstudio/models/lmstudio-community/gemma-4-31B-it-QAT-GGUF/gemma-4-31B-it-QAT-Q4_0.gguf` | Q4_0 QAT | 128 K (q8_0 KV) | ~20 GB |

October text-stress VRAM entries report whole-device usage before cleanup, including driver/background allocations; the plain Swift row is only a shallow vision/tool check. Flint's 96K q8 profile is the current evaluation setting; the October 27 comparative results cover 32K f16 and 64K q8, not this profile. The other entries are earlier observations under different workloads. None is a peak guarantee. October 1 end-of-run free memory was about 5.7 GiB for Qwen f16/MTP, 3.4 GiB for Qwen q8/MTP, and 6.2 GiB for Agents-A1. October 7 Swift had about 4.4 GiB free on f16/MTP and only 1.6 GiB on q8/MTP. Projectors were loaded and Swift recognized a logo at shallow context, but image-at-full-context/video stress was not tested. Prefer f16 when 128K is enough; keep competing GPU workloads out of the 256K MTP profile, and use the plain profile or reduce microbatching if more headroom is needed.

GGUFs live under `~/.lmstudio/models/` so LM Studio sees them too — both stacks coexist.

### Measured performance

#### Intel SYCL refresh and Inkling 2 Mini: 2026-11-22

Updated the clean llama.cpp checkout to `8d60873df` (build 3704) and rebuilt with IntelLLVM 2026.2.0, SYCL, FP16 kernels, XMX, oneDNN, and Level Zero. This build includes upstream Inkling 2 Mini support and the loop-scale-sharing correctness fix. Matched Qwen3.8-27B Q4_K_S controls use full SYCL offload, flash attention, q8 KV, oneDNN, runtime graphs disabled, and two repetitions. Against the November 8 run, results rose 11.4% at pp512, 12.1% at pp8192, and 3.8% at tg128. Those are build-to-build observations on the current system; the firmware update remained pending in fwupd after the reported power-off, so no firmware contribution is claimed.

| Workload | November 8 | November 22 | Change |
|---|---:|---:|---:|
| Qwen3.8-27B pp512, batch/microbatch 2048/512 | 1014.15 t/s | 1130.30 t/s | +11.4% |
| Qwen3.8-27B pp8192, batch/microbatch 4096/1024 | 1182.20 t/s | 1324.61 t/s | +12.1% |
| Qwen3.8-27B tg128, batch/microbatch 2048/512 | 27.319 t/s | 28.35 t/s | +3.8% |

Inkling 2 Mini is a looped model: its middle 12 layers run three times per token, so the additional decode work is part of the fixed checkpoint design. The vendor describes 3.4B active parameters and 5.4B weight activations per token; the fixed three-pass count is not an inference-time knob in this GGUF. At the configured 512/128, q8 KV and full GPU offload, text-only `llama-bench` measured 91.55 pp512, 43.96 pp8192, and 14.62 tg128 t/s. A single exploratory pp8192 sample at 1024/256 reached 45.53 t/s (+3.6%); this was not repeated, and the 2048/512 trial was stopped before producing a result. Keep the current 512/128 setting until a larger gain is repeatable. A user-observed system monitor during the long prefill showed roughly 60–64% GPU utilization and 14.9–15.0 GiB of 31.9 GiB VRAM; this is a point-in-time observation, not an instrumented average. The monitor reported PCIe Gen1 x1 through the USB GPU dock. llama.cpp's verbose log showed all 49 layers plus recurrent state on SYCL; 16 CPU threads and runtime graph capture did not improve measured rates, and forcing the CPU-mapped token embedding onto SYCL was effectively flat. The dock negotiated USB4 at 20 Gb/s each direction, but no live link-byte counter was accessible, so saturation remains unproven. The first Pi evaluation hit the original 8K server context ceiling; the next reached a 16K client output cap. The November 22 profile later moved to 32K to give Pi more headroom. The 8K memory observation cannot establish peak VRAM for the current profile in the model table. See the [full report](docs/benchmarks/2026-11-22/README.md) for limitations and measurement details.

The [full report and reproduction commands](docs/benchmarks/2026-11-22/README.md) include JSON measurements, caveats, and the still-unresolved fwupd state. These are direct text-only throughput measurements; they do not measure projector performance, image input, server latency, or task quality.

#### Swift 1.5 integration and tuning: 2026-10-07

Candidate build `18b5f8b18` / 2546; same IntelLLVM 2026.1.1/oneAPI stack. Swift Q4_K_S direct non-MTP benchmarks use normal oneDNN dispatch, full GPU offload, flash attention, and `-b 4096 -ub 2048` for prompt columns. The separate decode control generates 128 tokens at 64,000-token KV depth with 4096/1024. Rates are tokens/second.

| Swift KV | Prompt, 8,192 tokens | Prompt, 64,000 tokens | Gain over 4096/1024, 8K / 64K | Decode at 64K depth |
|---|---:|---:|---:|---:|
| q8_0 | 1176.30 | 927.14 | +10.3% / +8.0% | 12.48 |
| f16 | 1176.17 | 924.49 | +10.3% / +7.3% | 15.01 |

4096/2048 matched 8192/2048 at both prompt lengths, so the larger logical batch was unnecessary. At 8K, the selected setting improves over 2048/512 by 35–37%. These are batching gains, not source-only SYCL gains: with settings held unchanged, Swift prompt rates changed by about -1% and decoding by less than +1% versus the saved October 1 build. Qwen controls were flat; an initial Agents prefill outlier did not reproduce in matched old/new/new/old repeats.

Real-text server tests include Swift's projector and full production cache allocation, three workloads with 5522–5542 input tokens, two measured 512-token outputs per workload after discarded warmups, no prompt reuse, and the published sampler. All rows below use two drafts and 4096/2048; they isolate draft sampling. These are six-sample means on warm servers, not complete tasks or cold swaps.

| Swift profile | Draft sampling | Generation t/s | Warm request seconds |
|---|---|---:|---:|
| 128K f16 | greedy | 32.39 | 21.44 |
| 128K f16 | probabilistic | 35.46 | 20.06 |
| 256K q8_0 | greedy | 31.85 | 21.75 |
| 256K q8_0 | probabilistic | 33.35 | 21.03 |

The new mode adds 9.5% generation / 6.4% lower warm request time on f16, and 4.7% / 3.3% on q8. Q8 reasoning is nearly flat; gains depend on workload. Independent one/two/three-draft sweeps selected two for both cache types; f16 with one/three probabilistic drafts averaged 32.42/33.58 t/s, q8 31.63/33.01. At 64K depth, f16's separate non-MTP control is about 20% faster than q8, supporting a 128K speed profile alongside 256K capacity profiles. Existing Qwen/Agents tuning and client default selections remain unchanged.

At 67,158 real-text input tokens and a 256-token output cap, f16 MTP raised generation from 14.59 to 26.72 t/s (+83.1%), but draft-model prefill increased prompt time from 74.11 to 86.33 seconds. Total uncached request time rose from 91.65 to 95.96 seconds (+4.7%). Prefer a non-MTP control when evaluating long fresh prompts with short answers; faster decoding alone does not prove faster requests. This is not a cached-request or complete-task result.

Both Swift and base Qwen passed 6/6 clarified low-effort JSON-answer checks, averaging 7.31/7.21 seconds respectively: no complete-answer latency gain was established. Swift's 128K/256K near-limit text fills, three projector logo checks, live tool round trips, and Pi request mappings passed. The 256K MTP profile had only ~1.6 GiB free before cleanup. A known wider sparse-mask test still fails; sparse attention remains disabled. See the [detailed report](docs/benchmarks/2026-10-07/README.md) and [188 recorded measurements/checks](docs/benchmarks/2026-10-07/results.jsonl) for scope, variability, and rollback.

#### Qwen/Agents paired and tuned measurements: 2026-10-01–02

Candidate build `5fc4f3c8c` / 2415, normal oneDNN attention dispatch, full GPU offload, flash attention, and one slot. Prompt columns use the tuned `-b 4096 -ub 1024`; gains compare against the same candidate at 2048/512. The decode column is a separate, non-MTP control generating 128 tokens at 64,000-token KV depth with 2048/512 batching. All rates are tokens/second.

| Model / KV | Prompt, 8,192 tokens | Prompt, 64,000 tokens | Batch gain, 8K / 64K | Decode at 64K depth |
|---|---:|---:|---:|---:|
| Qwen3.8-27B Q4_K_S / q8_0 | 1068.64 | 862.32 | +23.6% / +18.4% | 12.42 |
| Qwen3.8-27B Q4_K_S / f16 | 1071.18 | 863.52 | +23.2% / +17.8% | 14.98 |
| Agents-A1 Q4_K_M / f16 | 1423.96 | 1188.52 | +34.2% / +27.8% | 61.62 |

The old build also benefits from larger batches. With settings held unchanged, source-only prompt gains were generally 0–1.4%, and decoding was mostly unchanged; do not attribute the larger batching gains to the new source alone. At 64K depth, Qwen f16 decoded about 20% faster than q8_0.

The real-text MTP sweep used the production Qwen profiles, three workloads with 5,522–5,542 input tokens, and two measured 512-token outputs per workload after discarded warmups. Prompt reuse was disabled. These are six-sample means on warm, already-loaded servers, not model-swap latency or full agent-task results.

| Profile | Batch / microbatch | Maximum MTP drafts | Generation t/s | Warm request seconds |
|---|---:|---:|---:|---:|
| Old f16 thinking, build 1999 | 2048 / 512 | 3 | 27.59 | 26.02 |
| October 2 f16 thinking, build 2415 | 4096 / 1024 | 2 | 30.96 | 22.60 |
| October 2 q8 MTP, build 2415 | 4096 / 1024 | 1 | 29.05 | 23.65 |

The selected f16 combination improves mean generation by about 12% and lowers warm request time by about 13% versus the old configuration. This combines build, batch, and draft-horizon changes. On the candidate, f16 with three drafts averaged 27.84 t/s; q8 with two averaged 28.78 t/s, nearly tied with one. Horizons remain workload-dependent; four drafts were slower than non-speculative decoding on both cache types.

Current tuning uses `-b 4096 -ub 1024` for `qwen3.8-27b` and `agents-a1`. The active Qwen3.8, Swift 1.5, and Nemotron aliases use their plain, non-MTP profiles; MTP variants remain documented only in the historical benchmark notes. Larger batches chiefly help long uncached prompt ingestion and increase working-buffer demand. Keep normal oneDNN dispatch, runtime graphs disabled, polling unchanged, and `--parallel 1`.

Near-limit 128K/256K text memory checks and seven profiles' proxy tool round trips passed. They do not establish image/video headroom, complete-answer quality, full-agent performance, or the best MTP horizon at deeply occupied context. One wider two-sequence sparse-mask attention test failed; production-relevant dense cases passed. Sparse attention remains disabled. See the [full report](docs/benchmarks/2026-10-01/README.md) and [152 recorded measurements/checks](docs/benchmarks/2026-10-01/results.jsonl) for methods, historical controls, variability, and rollback.

#### Earlier smoke tests and depth study

These historical measurements used different prompt lengths, builds, and server/benchmark paths. They are retained as records, not a matched ranking or the current throughput summary. The newer tables above supersede their Qwen/Agents figures for the stated workloads; models not newly profiled retain their earlier observations.

| Model | Prompt processing | Generation |
|---|---|---|
| Qwen3.6-35B-A3B UD-Q4_K_S | 220.0 t/s in tool-call smoke test | 55.0 t/s |
| Qwen3.8-27B Q4_K_S | 836.5 t/s at 512 tokens; 864.7 t/s at 2,048 | 25.9 t/s baseline; 31.1 t/s MTP in the earlier 256K-profile tests |
| Qwen3.8-27B depth study | ~844 t/s at 512 tokens; ~67 t/s for tiny uncached prompts | q8_0: 26.6 t/s empty, 15.5 at 16K; f16: 22.2 at 16K; f16 + MTP: 33.8 with 86% acceptance |
| Nemotron 3.5 Lightning Q4_K_S | 342.4 t/s baseline; 336.7 t/s MTP | 56.5 t/s baseline; 30.8 t/s MTP |
| Muse Glimmer 30B K-Quant-17GB | 22.5 t/s in tool-call smoke test | 24.2 t/s |
| Agents-A1 Q4_K_M | 277.8 t/s at 32 tokens | 86.6 t/s bench; 81.6 t/s sustained server decode |
| Gemma-4 E4B Q4_K_M | 1710 t/s | 76.5 t/s |
| Gemma-4 31B QAT Q4_0 | 283.8 t/s | 10.9 t/s |
| GLM-4.7-Flash Q4_K_M | 496.2 t/s | 20.4 t/s |

### LocalAI comparison (2026-08-29)

[LocalAI](https://localai.io/) was tested as an alternative OpenAI-compatible
server using the same Qwen3.8-27B Q4_K_S GGUF and a matched long-context
profile. The LocalAI container used the Intel SYCL llama.cpp backend with
131,072-token context, f16 KV, flash attention, one slot, full GPU offload,
and one-token MTP speculation. This corrected an earlier non-equivalent test
that used 8,192 context, four-way parallelism, automatic flash attention, and
q8 KV.

| Test | Tuned llama.cpp baseline | Matched LocalAI | Difference |
|---|---:|---:|---:|
| Prompt processing, ~512–700 tokens | 836.5 t/s | 457.2 t/s | ~45% slower |
| Prompt processing, ~2K tokens | 864.7 t/s | 643.3 t/s | ~26% slower |
| Warm generation | 33.8 t/s | 32.1 t/s | ~5% slower |
| ~14K-token depth generation | 33.8 t/s | 31.7 t/s | ~6% slower |

The matched LocalAI requests completed successfully with the full 131,072-token
context configured. MTP acceptance was 95.7% (89/93) on a short coding
explanation and 100% (7/7) on the deliberately repetitive long-prompt
control; acceptance is prompt-dependent. Measured LocalAI wall times were
7.84 s for 58 prompt + 234 output tokens, 3.32 s for the ~1.9K-token prompt
case, and 19.84 s for the ~13.8K-token depth case (including API overhead).

The custom server remains the performance reference, particularly for prompt
ingestion. LocalAI is a practical compatibility/UI alternative: its matched
generation rate is within a few percent, while prompt processing is slower,
especially for shorter requests. These are not identical binaries—the LocalAI
container supplies its own llama.cpp backend and adds a gRPC/API layer—so the
figures should be treated as an operational comparison rather than a kernel
microbenchmark. The temporary reproducible profile was exposed as
`qwen3.8-27b-tuned` on LocalAI port 8081; it was not added to this repository's
llama-swap registry.

To repeat the LocalAI test, run [`localai.sh`](localai.sh) from this
repository. It starts the Intel GPU container on port 8081 so the normal
llama-swap service can continue using port 8080. The script bind-mounts the
Qwen model directory from LM Studio to `/models` inside the container; set
`LOCALAI_MODEL_DIR` and/or `LOCALAI_PORT` to override those defaults.

The repository's `models` symlink (intentionally gitignored) is only a local
convenience pointer to `~/.lmstudio/models`; model weights are not copied into
this repository. LocalAI discovers GGUFs and adjacent YAML model definitions
under the mounted `/models` directory at startup. For the matched run, the
`qwen3.8-27b-tuned.yaml` profile was placed beside the GGUF, with
`parameters.model` set to the GGUF filename, and the container was restarted
so the alias appeared in `/v1/models`. The UI import field expects a URL or a
path visible inside the container; a host path or an unresolved `/models/...`
reference can therefore report “file does not exist.”

### Agentic evaluation: Qwen3.8 before and after tuning

On 2026-08-19, the same office/elevator tasks were rerun through the real
`llama-server`/llama-swap path after switching agent work to
`qwen3.8-27b-think` (128K f16 KV, one-token MTP, an 8192-token reasoning
ceiling, and zero presence penalty). The archived baseline used the older
`qwen3.8-27b` profile, so this is an end-to-end profile comparison rather
than a single-variable benchmark.

| Run | Result | Tokens (input + output) | Turns | Wall time | Quality checks |
|---|---|---:|---:|---:|---|
| Pi standard, baseline `qwen3.8-27b` | success | 214,639 + 155,999 | 102 | not recorded by the harness | static/runtime clean |
| Pi standard, tuned `qwen3.8-27b-think` | success | 143,422 + 99,289 | 63 | approximately 1h40m service window | static/runtime clean |
| Pi-Wiggum, baseline `qwen3.8-27b` | pass | 95,341 + 40,455 | 42 | 2h12m04s | 7/7 logic tests; no browser errors |
| Pi-Wiggum, tuned `qwen3.8-27b-think` | pass | 161,872 + 109,356 | 60 | 1h45m17s | 7/7 logic tests; no browser errors |
| OpenCode, tuned `qwen3.8-27b-think` | success | 715,325 + 253,739 | 121 | approximately 3h38m42s | static/runtime clean; 7/7 logic test |

The tuned Wiggum run finished 20.3% faster (26m47s saved) while producing
roughly twice as many tokens. Both runs produced the same 1,794 scene objects;
the tuned run observed 160 animation frames and 1,326 dynamic changes versus
149 and 1,194 before tuning. The standard run also passed its static and
runtime probes, although its generated scene was smaller than the baseline,
so those lightweight probes do not establish semantic parity by themselves.

The harness did not retain separate prompt-processing and generation rates for
these long runs. That study's historical short controls measured f16 KV
recovering the deep-context slowdown and one-token MTP reaching about 33.8 t/s
with 86% draft acceptance; they are separate from October's real-text benchmarks.
At the time, that study recommended `qwen3.8-27b-think` for 128K agent work
and `qwen3.8-27b-mtp` for 256K contexts. The November 27 fork comparison
later selected the plain `qwen3.8-27b` alias for the active registry; the
older aliases are no longer registered.

The corrected OpenCode run used the same 131072-token client context as the
Pi runs and produced a complete, working simulation. It passed static and
browser-runtime checks with no errors, and its generated elevator logic passed
an independent 7/7 test run. It was nevertheless much less efficient than Pi:
121 turns and 969,064 total tokens over roughly 3h39m. The first OpenCode
attempt advertised only a 32768-token context and was stopped; it is archived
separately and is not part of this comparison.

### Choosing a model

- Prefer `agents-a1` for substantial coding, research, and tool-driven work. It combines 35B-class capacity, verified native tool use, and a 256K context. An earlier server run recorded about 81.6 t/s sustained generation; October's separate short direct benchmark measured 100.15 t/s at empty KV and 61.62 t/s at 64K depth. It can spend many tokens reasoning, so simple tasks may take longer than its raw token rate suggests.
- Use `gemma-4-e4b` for quick questions, summaries, transformations, and routine edits. Its small VRAM footprint and earlier measurements of 1710 t/s prompt processing and 76.5 t/s generation make it the fast path when the task does not need a larger model; it was not newly throughput-profiled in October.
- Use `qwen3.6-35b-a3b` as the balanced general-purpose option. Its Unsloth UD-Q4_K_S quant is the fastest large Qwen configuration measured here so far, and its projector, developer-role handling, reasoning extraction, and tool calls are validated.
- Use `qwen3.8-27b` for Qwen3.8. It retains 256K context with q8 KV and was the fastest Qwen profile in the November 27 fork comparison. The 128K f16/MTP alias and the 256K MTP alias are unregistered; earlier paired October results remain in the history sections.
- Use `swift-1.5-27b` for Swift 1.5. It retains 256K context with q8 KV and was fastest among the three Swift profiles in the same short comparison. Use low effort for brief answers; the run measured throughput, not task quality.
- Use `nemotron-3.5-lightning` for NVIDIA's text-only reasoning and agent model. Its plain profile was slightly faster than MTP in the November 27 run, consistent with earlier local tests where MTP was slower and sometimes stopped progressing.
- Try `muse-glimmer-30b` for agentic and multimodal work. Its profile includes the perception projector, native ATEM tool-call parsing, reasoning extraction, and the model authors' sampling defaults. Generation is usable at about 24.2 t/s, though prompt ingestion was relatively slow in the first local test.
- Keep `glm-4.7-flash` as an independent second opinion.

Plain single-token generation remains largely bandwidth/attention-bound and slows as the context fills. Larger batching mainly improves prompt processing; MTP can improve output throughput when enough drafts are accepted. A prompt-processing gain should not be read as an equal generation-rate improvement.

Qwen3.6-35B-A3B tuning notes:

- The previous LM Studio Q4_K_M quant validated at 262K q8 KV and left about 8.7 GiB free on the B70. It measured `37.2 t/s` with q8 KV and `40.1 t/s` with f16 KV; flash attention was required.
- The active alias now targets Unsloth's UD-Q4_K_S quant and attaches its F32 multimodal projector. It keeps q8 KV to preserve the 256K agent context. The profile validated at about 24.3 GB VRAM, leaving roughly 7.7 GB free, and produced 55.0 t/s in the first short tool-call test.

Qwen3.8-27B tuning and usage notes:

- [Qwen3.8-27B](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) is a dense native vision-language model with 27B parameters, 64 layers, and a repeating hybrid layout of three Gated DeltaNet blocks followed by one full-attention block. It has a native 262,144-token context and can be extended toward 1M with YaRN; the standard profiles stay at the native limit, while `-think` deliberately trades half the context for f16 KV.
- The selected Q4_K_S GGUF is 16,121,359,328 bytes and attaches the 927,607,488-byte F16 vision projector. Across the 16 full-attention layers, f16 KV consumes exactly 64 KiB per token (`16 layers × 4 KV heads × 256 dimensions × K/V × 2 bytes`): 8 GiB at 128K or 16 GiB at 256K. The 256K profiles therefore use q8_0 KV, whose scale metadata brings the actual target cache to 8.5 GiB. The MTP drafter has a separate default-f16 cache: 0.5 GiB at 128K or 1 GiB at 256K. The two MTP profiles have similar, not identical, cache footprints.
- Thinking is enabled by default. Temperature and truncation sampling follow the published thinking recipe: `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=0`, and `repetition_penalty=1`. The 256K profiles use `--reasoning-budget 2048`, while `-think` raises the hard sampler cap to 8192; all three use `--reasoning-preserve`. Request-level `reasoning_effort` is independently passed into the embedded template and supports `low`, `medium`, and `xhigh` (`high` maps to `xhigh`), but it does not replace the server's hard reasoning-token cap. The 8192 value is a ceiling, not a latency-free default: consuming it can take several minutes, especially at depth. The earlier 47 t/s figure was a short numeric control, not a real-task guarantee. Use `low` for time-sensitive work. Request sampling parameters can still override the server defaults.
- Both downloads match their published SHA-256 values (`22200efc…a3eb3f9` for the model and `cbb841a9…0b4e43e` for the projector). The 866-tensor model retains a Q8_0 MTP projection and the required normalization tensors at `blk.64.nextn.*`. October allocation logs confirm the target/draft cache sizes above; account separately for recurrent state, projectors, compute buffers, and temporary attention allocations when estimating headroom.
- Historical build `b10502` matched warm 256-token runs favored one draft token: MTP with one, two, and three draft tokens averaged 31.13, 30.62, and 29.25 t/s. On build `b10931`, the controlled warm 128-token completion favored three: q8 KV measured 50.48 t/s with 93/102 accepted drafts versus 38.02 t/s with one; f16 KV measured 47.13 t/s with 90/109 accepted versus 37.91 t/s with one. Four drafts regressed to 47.58 t/s (q8) and 45.85 t/s (f16), so that September pass set both aliases to three. These fixed numeric controls are not comparable to October's 5.5K-input/512-output real-text tests, which selected two for f16 and one for q8.
- Sustained 1,024-token runs completed at 25.47 t/s baseline and 30.81 t/s MTP, with the latter accepting 464/620 drafts (74.8%). Both paths averaged 230.2 W package power and settled near 2.5 GHz under the card's power limit; unlike stalled Nemotron MTP, Qwen3.8 converts the same full power draw into higher useful throughput.
- In the earlier depth study, q8_0 flash attention fell from 26.6 t/s at empty context to 15.5 t/s at approximately 16K; f16 restored 22.2 t/s (+43%), and f16 plus MTP reached 33.8 t/s with 86% acceptance. That 43% is historical: the matched October 16K rates were about 20.5 q8 and 22.2 f16, while 64K rates were 12.4 and 15.0. Combining `ngram-mod` with MTP was worse in the earlier study, so it remains omitted.
- Qwen3.8 has one trained MTP block, but llama.cpp can reuse it autoregressively to draft multiple tokens. Higher `--spec-draft-n-max` values are not ignored. The current bounded real-text sweep favors two on f16 and one/two nearly equally on q8; four is slower than non-speculative decoding on these workloads. This does not establish a universal horizon for complete code outputs or very deep agent contexts.
- With `--parallel 1`, llama-server can reuse a matching prompt prefix within the warm slot. This helps normal growing agent conversations, but a model swap discards that cache and changes to the serialized prefix can prevent a hit; it should not be treated as guaranteed caching across every turn.
- A seeded code-review quality comparison used the same prompt, `reasoning_effort=low`, and a 3,200-token allowance for each presence penalty. Penalty 0 completed correctly in 2,733 tokens with all requested tests; 0.5 also completed but used 3,050 tokens and omitted one explicit edge-case test; 1.5 exhausted all 3,200 tokens, never reached the requested tests, and returned an implementation that failed to deduplicate tags within the first record. All Qwen3.8 profiles therefore use `--presence-penalty 0`.
- Do not use `reasoning_effort=none` with this GGUF/template as a latency shortcut. In a direct control at presence penalty 0, it spent the full 2,200-token allowance in `reasoning_content` and returned no final answer. `low` is the verified short-reasoning setting; the hard `--reasoning-budget` remains the reliable upper bound.
- Required-tool and complete tool-result round trips returned parsed `tool_calls`, separate `reasoning_content`, and a correct final answer with `reasoning_effort=low`. The F16 projector correctly identified the local llama.cpp logo, Pi returned the exact requested sentinel, and a real OpenCode run completed its `read` call and final response through the MTP alias.

Swift 1.5 tuning and usage notes:

- [Swift 1.5](https://huggingface.co/ukisai/Swift-1.5-Qwen3.8-27B-GGUF) is a reasoning-compression fine-tune of Qwen3.8-27B. The local Q4_K_S model and F16 vision projector match the publisher's SHA-256 values; see [file provenance](docs/benchmarks/2026-10-07/model-provenance.json). Both files retain a stale `Miroslav 1.0` metadata label. The verified filenames/checksums identify this release; the label is not a reason to edit the weights.
- This GGUF retains one NextN/MTP block, with a Q4_0 projection rather than the base Qwen GGUF's Q8_0. Its mixed tensor quantization and embedded template also differ. Swift therefore gets separate profiles and its own draft-horizon sweep, not a replacement of existing Qwen aliases.
- The native context is 262144 tokens. The plain and `-mtp` profiles use 256K q8_0 KV; `-think` uses 128K f16 KV. All attach Swift's own projector, retain one slot/full GPU offload/flash attention, and use the published temperature 1, top-p 0.95, top-k 20, min-p 0, presence penalty 0, repeat penalty 1 recipe. Reasoning ceilings remain 2048 for 256K profiles and 8192 for `-think`.
- Swift's template accepts `low`, `medium`, and `xhigh` (default), not literal `high`. Generated Pi metadata maps high/xhigh/max to xhigh and minimal to low; OpenCode gets explicit low/medium/xhigh variants with high mapped to xhigh. Use low for latency-sensitive requests. Pi conservatively uses system messages because the embedded template lacks a developer branch; native llama.cpp's developer-to-system mapping preserved instructions in the old/new controls. Pi off sends `none`, but the actual v1 probe still emitted reasoning; it is not a reliable no-thinking switch. A client effort setting does not replace the hard server reasoning ceiling.
- Publisher-reported token savings are not a local Q4_K_S quality or whole-agent speed guarantee. Bounded throughput, complete-answer checks, and vision/tool compatibility are recorded separately in the [October 7 report](docs/benchmarks/2026-10-07/README.md). The weights use Swift Open License v1 and remain outside Git.

Agents-A1 tuning and usage notes:

- [Agents-A1](https://internscience.github.io/Agents-A1/) is a Qwen3.5-architecture 35B-A3B hybrid MoE trained for long-horizon tool use. Its full 35B weight set must still reside in memory even though roughly 3B parameters are active per token. The 262K f16 profile's October near-limit text check used about 25.7 GiB of device memory before cleanup, leaving about 6.2 GiB free, including background/driver usage; this is not a measured peak.
- The default profile keeps thinking enabled and separates it into the OpenAI-compatible `reasoning_content` field. Do not give this model tiny output limits: a trivial arithmetic smoke test consumed 278 completion tokens before producing its three-character final answer. The reported 45K-token training trajectories span reasoning, tool calls, observations, and multiple turns; they do not imply that each response should be a 45K-token monologue.
- The model authors recommend `temperature=0.85`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=1.1`, and `repetition_penalty=1.0`. These are the server defaults for this profile, but request parameters from clients can override them.
- Keep the embedded Jinja template. It supplies the Qwen3-Coder XML tool format, supports parallel calls, and preserves tool observations across turns. Local smoke tests verified parsed `tool_calls`, `reasoning_content`, and a complete call → tool response → final answer round trip.
- The official Q4_K_M GGUF has no MTP/NextN tensors, so this profile deliberately does not enable speculative MTP. The optional 899 MB `Agents-A1-mmproj.gguf` was not downloaded and is not attached; the alias is text-only. Add a separate multimodal alias with `--mmproj` if vision is needed later.
- Use the native 262K context without RoPE scaling. Keep `--parallel 1` and flash attention. Controlled generation measured `80.51 t/s` with q8 KV and `86.56 t/s` with f16 KV; a matching 1,024-token server decode improved from `75.46` to `81.58 t/s` (+8.1%). The f16 profile also held the compute engine near 100% busy at 2.8 GHz, so higher polling and experimental SYCL graphs are not enabled.

Nemotron 3.5 Lightning tuning and usage notes:

- [NVIDIA Nemotron 3.5 Lightning 30B-A3B](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16) is a text-only hybrid MoE model with 30B total and 3B active parameters, configurable reasoning, native tool use, and a 1M maximum context. Both B70 aliases use 256K to leave practical memory headroom on its 32 GB card.
- The profile follows NVIDIA's recommended `temperature=1.0` and `top_p=0.95`. It explicitly disables llama.cpp's otherwise-active top-k and min-p filters so those extra samplers do not change the published recipe.
- Keep the GGUF's embedded Jinja template. It enables thinking by default, emits Qwen3-Coder-style XML tool calls, folds tool results back into user messages as expected by the model, and truncates earlier reasoning traces in multi-turn history. `--reasoning-format deepseek` exposes the current trace as OpenAI-compatible `reasoning_content`.
- [Bartowski's Q4_K_S quant](https://huggingface.co/bartowski/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) includes the native MTP draft layer as `blk.52.nextn.*`, with the draft projection quantized at Q4_0. The stable alias ignores that optional head; the experimental `-mtp` alias uses one draft token with a 0.75 probability floor. The suggested additional `ngram-mod` drafter remains omitted because it was pathological on this SYCL backend.
- The downloaded Q4_K_S matches Bartowski's published SHA-256 (`82d6eb30…869c752`). Both aliases loaded at 256K and used about 76% of the B70's VRAM. Required-tool smoke tests returned parsed `reasoning_content` and correct OpenAI `tool_calls` through both paths.
- In those matched short tests, normal decoding delivered 56.5 t/s while MTP delivered 30.8 t/s despite accepting all 30 draft tokens. The previous gbuzhf quant showed the same direction: 66.24 t/s without speculation and 38.97 t/s with MTP. Keep the non-MTP alias for agent work; MTP remains experimental on this SYCL backend due to the regression and earlier longer-run stalls. This is consistent with upstream reports of [MTP overhead on an Arc Pro B70](https://github.com/ggml-org/llama.cpp/issues/23533) and [intermittent speculative-decoding hangs](https://github.com/ggml-org/llama.cpp/issues/23268).

Muse Glimmer tuning and usage notes:

- [Muse Glimmer 30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) is a dense agentic model with a separate perception encoder, native 128K context, reasoning output, and ATEM-format tool calls. The current llama.cpp checkout includes dedicated model, multimodal, and chat-parser support.
- The profile loads the 17 GB dynamic K-Quant GGUF and its 1.4 GB k-quant projector, advertises text-and-image input to Pi and OpenCode, and uses q8 KV. Server defaults follow the authors' `temperature=1.0`, `top_p=0.95`, and `top_k=64` recommendation.
- Reasoning strength defaults to `high` in the embedded template. It can be changed through a system prompt such as `Reasoning strength: medium.`
- The validated 128K profile used about 18.6 GB VRAM. A required-tool smoke test returned parsed `reasoning_content` and a correct OpenAI `tool_calls` object at 24.2 t/s generation; a real OpenCode `build` request also completed successfully.

Retired profiles:

- `qwen3.6-27b`, `qwen3.6-27b-mtp`, and `nemotron-3-nano-omni` were removed from llama-swap and both harnesses on 2026-08-10. Their model files were already absent from `~/.lmstudio/models/`.
- Historical B70 generation measurements were 21.6 t/s for Qwen3.6-27B Q4_K_M, 21.9 t/s for its MTP Q4_K_S profile, and 23.1 t/s for Nemotron. These records explain the retirement decision without leaving dead runnable profiles.

LM Studio's bundled Vulkan llama.cpp measured ~9 t/s in the historical Qwen3.6-27B test. The November 25 Inkling comparison found a substantial Vulkan advantage at 8K, so backend selection depends on the model and workload.

## llama.cpp update notes

Current local build: `7d7f02875` (build 3279, `0.9.0-dev`), built with IntelLLVM 2026.2.0, oneMKL 2026.2, oneDNN 2026.1, SYCL, XMX ESIMD, oneDNN, FP16 kernels, and Level Zero. `llama.cpp/build` points to `build-sycl-20261108-make`; the prior build is preserved at `build-link-before-20261108`. The embedded llama.cpp web UI assets were unavailable during the restricted build, while the inference API and llama-swap dashboard work. See the [November 8 build and Ripple report](docs/benchmarks/2026-11-08/README.md).

### Maintenance, paired SYCL check, and Ripple integration: 2026-11-08

- Fast-forwarded clean upstream from `8ca4060b7` to `7d7f02875` (b12211). New SYCL work includes DPAS flash attention for quantized KV, vectorized dequantization stores for reordered Q4/K-quant/IQ3/MXFP4 weights, faster B70 device exchange for multi-device setups, safer refusal of device allocations larger than VRAM, and more exact quantized-copy rounding. Upstream Ripple architecture support landed in b12167.
- On the same IntelLLVM/oneAPI/runtime stack, paired Qwen3.8-27B Q4_K_S controls were effectively flat versus build 3014: 8K prompt processing changed 1179.57 to 1182.20 t/s (+0.2%); 512-token prompt processing changed 1016.66 to 1014.15 t/s (-0.2%); 128-token decode changed 26.97 to 27.32 t/s (+1.3%). These two-repeat checks do not show a material broad throughput gain. The update is useful for Ripple compatibility, upstream correctness, and the newer SYCL kernels.
- Added Ripple 65B Preview AD-IQ3_XXS with 8K q8 KV, 512/128 batching, and full GPU offload. It loaded at 8K on the B70 and passed a forced function-call check through llama-swap. A warm 46-token tool-call response averaged 11.6 t/s; no peak-memory sweep, long task, or batch tuning was done.
- The live Pi model registry is synced. Invoke it with `pi --provider local-b70 --model ripple-65b-preview`; it remains a selectable model and does not replace Pi's default.
- Detailed build flags, matched benchmark method, Ripple limitations, and rollback path are in [the full report](docs/benchmarks/2026-11-08/README.md).

### Maintenance, profiling, and Flint integration: 2026-10-27

- Fast-forwarded clean upstream from `18b5f8b18` to `8ca4060b7` and built `llama-server`, `llama-bench`, and `test-backend-ops` with SYCL, Level Zero, oneDNN, FP16 kernels, and SYCL graph support. The server UI assets were unavailable from the restricted build network; its inference API works.
- The largest directly relevant upstream change is [multi-column Q4_K_S/Q8_0 XMX ESIMD kernels](https://github.com/ggml-org/llama.cpp/pull/29864), which target verification and short prompt batches. Q8 fast dequant, graph capture support, and several reorder/attention fixes also landed. Runtime graph capture remains disabled because the local A/B was 1.6% slower overall.
- Selected matrix-multiply backend correctness passed 2,273/2,273 cases. Against the saved October 7 binary on the current machine/toolchain, long-prompt Q8 rates improved 11–15%; f16 improved 7–17%. Differences from October 7's published rates also include the changed compiler and oneAPI libraries, so the new/old comparison is the controlled source-build comparison for this pass.
- Swift Q4_K_S q8-MTP matched real-text runs averaged 25.21 t/s on the saved build, 30.80 t/s with two probabilistic drafts on the new build (+22%), and 32.44 t/s with three (+5% over two). Four drafts regressed. The two-draft h2 profile remains competitive across tasks; three drafts favor coding/agent workloads. These are short bounded throughput tests, not complete-task quality or latency claims.
- The `swift-1.5-27b-mtp` alias now uses three probabilistic drafts, based on this matched six-sample sweep. The f16 thinking alias remains at two because the horizon comparison was performed on q8 KV only.
- Added and profiled `flint` for the local RecursiveSI Flint Q4_K_M GGUF. The configured profile now uses 32K f16 KV and 2048/1024 batching: f16 was 23% faster than q8 at 32K decode depth, and the larger microbatch improved 8K prompt rate by 14%. A 262K context load caused OS memory pressure; full-context and sustained-load checks remain undone. See the [Flint sweep](docs/benchmarks/2026-10-27/README.md#flint-throughput-and-parameter-sweep).

### Maintenance and Swift profiling record: 2026-10-07

- Fast-forwarded clean upstream source by 131 commits from `5fc4f3c8c` to `18b5f8b18`; separately rebuilt `llama-server`, `llama-bench`, and `test-backend-ops` with the unchanged oneAPI/driver stack. Old binaries and an old-build-compatible Swift config are retained for rollback.
- Relevant upstream work includes avoiding slow oneDNN reference kernels, Q8_0 weight-operator ESIMD/wide-load improvements, and opt-in probabilistic draft sampling with rejection verification. Direct Swift and repeated Qwen/Agents controls were essentially flat; the measured useful new-build gain is probabilistic MTP, not a large blanket SYCL speedup. See the [upstream references and full methods](docs/benchmarks/2026-10-07/README.md).
- Swift alone gets 4096/2048 batching and two probabilistic drafts on both MTP aliases. The 128K f16 profile measured 35.46 t/s; 256K q8 measured 33.35 t/s on bounded warm requests. All eleven existing profiles and client default selections remain unchanged.
- Selected native core correctness passed 3177/3177 and dense attention 119/119; the known wider sparse-mask case still fails (0/1 targeted retest), and sparse attention remains disabled. Swift's full 128K/256K allocations passed near-limit text checks; the q8/MTP profile has only ~1.6 GiB end-of-run headroom.
- Both Swift and base Qwen scored 6/6 on clarified bounded low-effort JSON-answer checks, averaging 7.31/7.21 seconds: no complete-answer latency gain was established. Tool/vision integration, template effort mapping, and Pi request serialization were checked separately; long agent runs and image/video-at-full-context stress were not performed.

### Maintenance and profiling record: 2026-10-01–02

- Fast-forwarded the clean source checkout by 416 commits from `3057bb66c` to `5fc4f3c8c`, then built `llama-server`, `llama-bench`, and `test-backend-ops` in a separate directory with the existing SYCL/oneAPI settings. The compiler/runtime stack did not change.
- Relevant upstream work includes MKL attention softmax coalescing, tiled/fused SSM convolution, RMS-norm/scale and mixed-quant GLU fusion, GPU radix top-k, a B70 single-allocation workaround, and oneDNN scratchpad ordering fixes. See the [full report](docs/benchmarks/2026-10-01/README.md) for primary references and applicability limits.
- Paired default-setting throughput is mostly within about 1% of the saved build. Larger 4096/1024 batches improve 8K/64K prompt processing by 18–24% for Qwen and 28–34% for Agents-A1. MKL-only attention was slower than ordinary oneDNN dispatch at both depths, so no backend override was added.
- The real-text sweep selected two drafts for the 128K f16 thinking profile and one for the 256K q8 MTP profile. The f16 combination averaged 30.96 t/s and 22.60 seconds per bounded warm request versus 27.59 t/s and 26.02 seconds on the old three-draft/2048–512 profile. Sampling, reasoning budgets, cache types, context limits, and all aliases remain unchanged.
- Selected core correctness passed 2037/2037; dense head-width-256 attention passed 117/117 with normal dispatch and 117/117 with MKL-only attention. One wider two-sequence sparse-mask edge case failed (122/123), unlike the current single-slot dense configurations; it is documented and is not claimed to be pre-existing or fixed.
- Tuned production-profile tool round trips and near-limit text cache fills passed at 126,976 tokens for Qwen f16 and 253,952 for Qwen q8 and Agents-A1, without shrinking context. Old builds/configs remain available for rollback; the detailed report includes reproduction and validation commands.

### Maintenance record: 2026-09-12

- Fast-forwarded the clean llama.cpp checkout from `c841aeeb8` (`b10687`) to `3057bb66c` (`b10931`) and rebuilt `llama-server`, `llama-bench`, and `test-backend-ops` with the existing IntelLLVM/SYCL configuration.
- The directly relevant B70 changes are reduced redundant work in Q4_K multi-column MMVQ, fused RMS norm plus multiply plus add and add plus add residual chains, long-row TOP_K workgroup splitting, a batched L2 norm kernel, and restored Kronecker FWHT support for the tested sizes. SYCL also gained more accurate Intel GPU free-memory queries, peer-to-peer copy support, a 2 GiB host-pinned allocation limit, IQ/MoE handling, and graceful rejection of unsupported TQ1_0 operations.
- CMake still enables direct Level Zero allocation, oneDNN, FP16 kernels, SYCL graphs, host-memory fallback, and native CPU tuning; `GGML_SYCL_DEVICE_ARCH` remains unset. The native runtime reports build 1999 with IntelLLVM 2026.1.1.
- Focused post-build validation passed all 1,257/1,257 selected `ADD`, `L2_NORM`, and `MUL_MAT` correctness cases on `SYCL0` (Arc Pro B70, Level Zero driver `1.14.37020`). llama-swap was restarted and its `/health` endpoint returned `OK`.
- The upstream web UI download was unavailable during the sandboxed build, so CMake embedded the existing cached UI assets; the rebuilt native llama.cpp binaries are current.

### Profiling record: 2026-09-12, build b10931

- Qwen3.8 Q4_K_S direct `llama-bench` at `pp512/tg128` improved slightly over the recorded baseline: q8 KV measured `838.8 / 26.80 t/s` versus `836.5 / 25.9 t/s`. At depth `d16384`, q8 KV measured `20.66 t/s` and f16 KV `22.32 t/s`, confirming the existing f16-KV choice for the 128K thinking profile.
- Agents-A1 Q4_K_M measured `1140.2 pp512` and `100.97 tg128 t/s`; Qwen3.6 UD-Q4_K_S measured `1157.0 / 78.85 t/s`; Nemotron Q4_K_S measured `1061.9 / 58.64 t/s`. These prompt figures use direct `llama-bench` and are not directly comparable to the older server smoke tests, but generation is at or above the recorded values.
- Experimental SYCL graph capture and polling A/B tests were flat within run noise: f16 Qwen3.8 depth generation was `22.32 t/s` with graphs on, `22.32` at poll 100, and `22.31` at poll 0. No service-wide graph or polling override was added.
- Nemotron MTP remained slightly slower in a matched warm server control (`57.04 t/s` versus `57.31 t/s` without MTP), so its MTP alias remains explicitly experimental. The Qwen MTP horizon change is the only production parameter change from this pass.

### Maintenance record: 2026-08-29

- Fast-forwarded the clean llama.cpp checkout from `2e92ecd02` (`b10502-9-g2e92ecd02`) to `c841aeeb8` (`b10687`) and rebuilt `llama-server`, `llama-bench`, and `test-backend-ops` with the existing IntelLLVM/SYCL configuration.
- The directly relevant B70 changes are the Xe2/Battlemage TILE kernel selection for quantized-KV decode (`d077b4c21`), in-place f16 KV binding for oneDNN SDPA (`be876204a`), and more accurate peak-memory accounting for `--fit`/`--fit-target` (`cc83d7b48`). These should improve the 256K q8 KV profiles and reduce temporary f16-KV traffic; the 128K f16 `qwen3.8-27b-think` profile remains valid.
- Upstream now disables automatic selection of unfused GDN/LID paths (`866322481`), so Qwen3.8's fused hybrid-attention kernels are preferred without a launcher change. Q2_K reordered SYCL kernels were restored, and unsupported TQ2_0 operations are explicitly rejected rather than risking an invalid device path.
- No model aliases or sampler settings needed changing in that update. At that time, keep `--spec-draft-n-max 1`, `--ctk/--ctv f16` for the 128K thinking profile, and `GGML_SYCL_DEVICE_ARCH` unset for the large-model JIT path. The new `--fit on --fit-target <MiB>` behavior is useful for exploratory memory fitting, but fixed contexts remain preferable for reproducible agent runs until re-profiled.
- CMake was reconfigured after sourcing `/opt/intel/oneapi/setvars.sh`; the cache still enables direct Level Zero allocation, oneDNN, FP16 kernels, SYCL graphs, host-memory fallback, and native CPU tuning. Focused post-build tests (Qwen3.5 tokenizer, reasoning budget, and C++/Python Jinja) passed 4/4 on this host.

### Maintenance record: 2026-08-19

- Fast-forwarded the clean llama.cpp checkout by 77 commits from `7e4c0a968` to `2e92ecd02`, then rebuilt `llama-server` and `llama-bench` with the existing IntelLLVM/SYCL configuration.
- The directly relevant upstream fixes are corrected thread/block counts for quantized SYCL copy kernels (`f275595dd`) and support for the Hadamard source hint in SYCL (`0882c7bc8`). The resulting binaries report build 1579.
- Rechecked the current CMake cache: direct Level Zero allocation, oneDNN, FP16 kernels, SYCL graphs, host-memory fallback, and native CPU tuning remain enabled; `GGML_SYCL_DEVICE_ARCH` remains intentionally unset.
- Added the `qwen3.8-27b-think` daily-driver profile with 128K f16 KV, one-token MTP, an 8192-token reasoning cap, and the same vision, tool-use, and sampling metadata exposed to Pi and OpenCode.

### Maintenance record: 2026-08-14

- Fast-forwarded the clean llama.cpp checkout by 76 commits from `030ebb558` (`b10356-2-g030ebb558`) to `7e4c0a968` (`b10434`) before profiling Qwen3.8-27B.
- Incrementally rebuilt `llama-server`, `llama-bench`, and `test-backend-ops` with the existing Level Zero, oneDNN, FP16-kernel, SYCL-graph, and host-memory-fallback configuration. The matching embedded web UI is build 1502.
- The update adds directly relevant SYCL optimizations for fused Q4_K dense-FFN gate/up projections and Gated DeltaNet state writeback, enables host-pinned memory, improves recurrent-state rollback, auto-detects MTP draft types, and passes OpenAI `reasoning_effort` into chat templates.
- Focused post-build validation passed all 40 Gated DeltaNet and gated-linear-attention correctness cases on `SYCL0` (Arc Pro B70, Level Zero driver `1.14.37020`).

### Maintenance record: 2026-08-10

- Fast-forwarded the local llama.cpp checkout by 233 commits from `720d7fa40` (`b10121-4-g720d7fa40`) to `030ebb558` (`b10356-2-g030ebb558`).
- Reconfigured from a fresh CMake cache and rebuilt `llama-server`, `llama-bench`, and `test-backend-ops` with direct Level Zero allocation, oneDNN, FP16 kernels, SYCL graph support, and host-memory fallback.
- Rebuilt and embedded the matching llama.cpp web UI (build 1426) instead of retaining the previous cached assets.
- Verified the post-upgrade runtime on kernel `7.0.0-29-generic`: the `xe` driver owns the B70, Level Zero reports driver `1.14.37020`, and SYCL exposes 31023 MiB of device memory.
- Ran the focused SYCL matrix-multiplication suite on the B70: 1015/1015 tests passed. An end-to-end `gemma-4-e4b` chat completion through llama-swap also loaded and generated successfully.

The intervening SYCL work includes oneMKL/XMX flash attention for prompt processing, oneDNN flash-attention support for quantized and FP32 KV caches, fused RMS norm plus multiply, faster SSM/convolution and non-contiguous concat paths, and several quantization, copy, and device-memory correctness fixes.

### Maintenance record: 2026-07-25

- Fast-forwarded the local llama.cpp checkout from `4fc4ec554` (`b9859`) to `720d7fa40` (`b10121-4-g720d7fa40`) and rebuilt `llama-server` and `llama-bench` against the refreshed Intel oneAPI stack.
- Installed the Level Zero development package and rebuilt with direct Level Zero allocation, oneDNN, FP16 kernels, SYCL graph support, and host-memory fallback compiled in. Runtime graph capture remains disabled by its upstream default.
- Rebuilt and embedded the llama.cpp web UI, then verified the llama-swap dashboard on port 8080 and the transient llama.cpp UI/API on port 9000.
- Changed the standard Qwen3.6-27B profile to f16 KV at its existing 131K context, enabling the Battlemage oneDNN/XMX flash-attention path without changing or redownloading its Q4_K_M GGUF.
- Benchmarked the optional DMMV preference and left it disabled: it reduced Qwen3.6-27B generation from `23.62 t/s` to `18.04 t/s`.
- Updated `llm-swap configure` so Pi and opencode receive model context and output limits derived from each profile's `-c` value.

This update matters for Intel Arc because upstream llama.cpp now includes oneDNN/XMX flash attention, Battlemage flash-attention tuning, fused top-k MoE dispatch, `Q2_K` reorder support, and several SYCL quantization and copy correctness fixes. It also retains the earlier reorder optimizations for `Q4_K`, `Q5_K`, `Q6_K`, and `Q8_0`.

Rebuild command used here (choose a new dated directory for future updates):

```bash
cd ~/Code/intel/llama.cpp
git fetch --tags origin master
git checkout master
git pull --ff-only origin master
source /opt/intel/oneapi/setvars.sh > /dev/null
task_build_dir=build-sycl-20261007
cmake -S . -B "$task_build_dir" \
  -DCMAKE_C_COMPILER=icx \
  -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL=ON \
  -DGGML_SYCL_TARGET=INTEL \
  -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_F16=ON \
  -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_HOST_MEM_FALLBACK=ON \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$task_build_dir" --config Release --target llama-server llama-bench test-backend-ops -j 4
```

The directory above is now active; do not reuse it for the next update while a model is running. Stage a fresh build, pause llama-swap for isolated comparisons, and switch the stable `build` link only after validation. Avoid `cmake --fresh -B build` against the active symlink. The preceding build is `build-sycl-20261001`, with its saved link at `build-link-before-20261007`; older `build-original-20261001` and `build-b10931-20260912` snapshots also remain. Follow the [current rollback procedure](docs/benchmarks/2026-10-07/README.md#deployment-and-rollback) instead of deleting snapshots. Rolling back the binary also requires removing the unsupported new sampling flag via the saved compatible config.

Notes from the rebuild:

- Ubuntu package `libze-dev` is installed, so CMake enables `GGML_SYCL_SUPPORT_LEVEL_ZERO_API` and links the direct Level Zero allocation path.
- `GGML_SYCL_F16=ON` remains enabled. Upstream recommends testing both modes because FP16 can improve prompt processing depending on the model.
- Keep `GGML_SYCL_DEVICE_ARCH` unset for this build. The current upstream CMake logic skips `-ze-intel-greater-than-4GB-buffer-required` for `spir64_gen` AOT builds, which made the local large-model configuration unsuitable for the attempted `bmg-g21` AOT build. The normal JIT path is cached after its initial device compilation.
- October 7 embeds downloaded upstream prebuilt llama-ui assets: the requested `b2546` archive resolved to the `latest` fallback and its checksum was verified. Earlier rebuilds used npm or cached assets. The stamp alone is not proof of the exact downloaded UI revision. Native binary provenance is verified independently.
- Current validation reports `SYCL0: Intel(R) Graphics [0xe223]` with 32656 MiB, and `llama-server --version` reports IntelLLVM 2026.1.1, build 2546, commit `18b5f8b18`.

### Historical MTP speculative decoding (retired)

The current `llama-server` supports MTP speculative decoding via `--spec-type draft-mtp`. The retired `qwen3.6-27b-mtp` profile used:

```bash
--spec-type draft-mtp
--spec-draft-n-max 1
```

Unsloth documents MTP as roughly 1.5-2x faster inference on supported models. The retired profile used `--parallel 1` without a projector.

Local B70 SYCL testing did not show a speedup. On a controlled 512-token, temperature-0 request:

| Alias | Config | Generation | Draft acceptance |
|---|---|---:|---:|
| `qwen3.6-27b` | no speculation | 23.10 t/s | n/a |
| `qwen3.6-27b-mtp` | `--spec-draft-n-max 2` | 20.27 t/s | 298 / 424 |
| `qwen3.6-27b-mtp` | `--spec-draft-n-max 1` | 21.85 t/s | 226 / 285 |

The MTP path worked, but on this Intel SYCL backend the extra draft-context work cost more than the accepted draft tokens saved, so both 27B aliases were retired.

## Service control

```bash
# Status / start / stop / restart
systemctl --user status  llama-swap.service
systemctl --user start   llama-swap.service
systemctl --user stop    llama-swap.service
systemctl --user restart llama-swap.service        # do this after editing llama-swap.yaml

# Live logs
journalctl --user -u llama-swap.service -f

# Survive logout / boot without login (one-time, requires sudo)
sudo loginctl enable-linger jeff
```

The service runs as a user unit (no system root needed). Without `enable-linger`, it stops when you log out.

## Web interfaces and status

| Interface | URL | Availability | Purpose |
|---|---|---|---|
| llama-swap dashboard | `http://127.0.0.1:8080/ui/` | While `llama-swap.service` is active | Always-available Models, Activity, and Logs views |
| Embedded llama.cpp UI | `http://127.0.0.1:9000/` | Unavailable in the current build (UI assets could not be fetched) | Inference remains available through the OpenAI-compatible API; the llama-swap dashboard is unaffected |

Opening `http://127.0.0.1:8080/` redirects to the llama-swap dashboard. Port 9000 exposes the transient `llama-server` API and disappears when the model is swapped or unloaded after its 600-second idle TTL.

Status endpoints:

| Endpoint | Availability | Contents |
|---|---|---|
| `http://127.0.0.1:8080/health` | While `llama-swap.service` is active | Proxy health |
| `http://127.0.0.1:9000/health` | While a model is loaded | llama-server health |
| `http://127.0.0.1:9000/slots` | While a model is loaded | Per-slot state, processed tokens, and timings |
| `http://127.0.0.1:9000/metrics` | While a model is loaded | Prometheus-format request, token, prompt, and cache metrics (`--metrics` is enabled in each model profile) |

These interfaces do not provide Intel GPU utilization, temperature, power, or complete VRAM telemetry. Use `nvtop` interactively for the B70 telemetry it exposes; package-energy counters are available under `/sys/class/drm/card0/device/hwmon/hwmon*/energy*_input`. The installed `intel_gpu_top` does not support the `xe` driver, and `xpu-smi` is not installed.

## Terminal monitor

`scripts/llama_monitor.py` is a dependency-free terminal dashboard for the active llama-swap/llama-server pair. It shows model and service health, idle/prompt/generation state, prompt and generation throughput, cumulative token totals, the current inference request, recent completed requests, and recent monitor errors.

Run it from the repository root:

```bash
scripts/llama_monitor.py
```

Useful options:

```bash
scripts/llama_monitor.py --interval 0.5  # refresh twice per second
scripts/llama_monitor.py --once           # print one snapshot and exit
scripts/llama_monitor.py --no-color       # plain terminal output
```

The server totals cover the current `llama-server` process and reset when the model is restarted or swapped. A “turn” is one llama-server inference request; an agent harness may create several requests for one user message. Throughput is calculated from live slot/counter changes when available and otherwise retains the last positive rate observed.

## Using opencode

Config: `~/.config/opencode/opencode.json` — provider `local-b70`; the existing default model selection is preserved when the provider list is regenerated.

```bash
opencode                                     # interactive TUI, default model
opencode -m local-b70/qwen3.6-35b-a3b        # interactive TUI, balanced Qwen MoE
opencode -m local-b70/qwen3.8-27b             # interactive TUI, stable Qwen3.8 profile
opencode -m local-b70/swift-1.5-27b           # interactive TUI, Swift non-MTP fallback
opencode -m local-b70/agents-a1               # interactive TUI, long-horizon agent model
opencode -m local-b70/nemotron-3.5-lightning  # interactive TUI, stable Nemotron profile
opencode -m local-b70/muse-glimmer-30b        # interactive TUI, agentic + vision model
opencode -m local-b70/gemma-4-e4b            # interactive TUI, gemma
opencode -m local-b70/glm-4.7-flash          # interactive TUI, GLM
opencode run "summarize this file" @file.py  # one-shot, default model
opencode run -m local-b70/qwen3.6-35b-a3b "..." # one-shot, balanced Qwen MoE
opencode run -m local-b70/qwen3.8-27b "..."  # one-shot, stable Qwen3.8
opencode run -m local-b70/agents-a1 "..."    # one-shot, long-horizon agent model
opencode run -m local-b70/nemotron-3.5-lightning "..." # one-shot, Nemotron
opencode run -m local-b70/muse-glimmer-30b "..." # one-shot, Muse Glimmer
opencode run -m local-b70/gemma-4-e4b "..."  # one-shot, gemma
opencode run -m local-b70/glm-4.7-flash "..." # one-shot, GLM
```

Inside the TUI, `/model` switches between the configured `local-b70` models transparently.

## Using pi

Config: `~/.pi/agent/models.json` — provider `local-b70`, all active llama-swap models listed.

```bash
pi --provider local-b70 --model qwen3.6-35b-a3b
pi --provider local-b70 --model qwen3.8-27b
pi --provider local-b70 --model swift-1.5-27b
pi --provider local-b70 --model agents-a1
pi --provider local-b70 --model nemotron-3.5-lightning
pi --provider local-b70 --model muse-glimmer-30b
pi --provider local-b70 --model gemma-4-e4b -p "one-shot prompt"
pi --provider local-b70 --model glm-4.7-flash -p "one-shot prompt"
pi --provider local-b70 --model ripple-65b-preview
```

`pi config` opens a TUI for enabling/disabling extensions.

## Syncing client configs

`llm-swap configure` reads the live `llama-swap` model list from `LLAMA_SWAP_URL` and repairs the local clients:

```bash
~/Code/intel/bin/llm-swap configure
```

It updates:

| | |
|---|---|
| Pi agent models and per-model context/output limits | `~/.pi/agent/models.json` |
| Pi agent auth | `~/.pi/agent/auth.json` |
| opencode provider and per-model context/output limits | `~/.config/opencode/opencode.json` |

For both clients, context and maximum-output limits are set from each model profile's `-c` or `--ctx-size` value. Existing per-model fields are preserved; maintained metadata exposes reasoning, tool use, and the appropriate text/vision modalities for Qwen, Flint, Agents-A1, Nemotron, and Muse. The command also removes the retired Qwen 27B and Nemotron IDs from old local-provider entries. Run it after adding, renaming, removing, or changing a model.

The repository keeps sanitized snapshots in `configs/pi-models.json` and `configs/opencode.json`. Refresh them from the live registry before committing configuration changes:

```bash
PI_AGENT_CONFIG="$PWD/configs/pi-models.json" \
PI_AGENT_AUTH=/tmp/local-b70-auth.json \
OPENCODE_CONFIG="$PWD/configs/opencode.json" \
./bin/llm-swap configure
```

## Adding another model

1. Drop the GGUF under `~/.lmstudio/models/<owner>/<repo>/`.
2. Add a stanza to `~/Code/intel/llama-swap.yaml` (copy a `cmd:` block, change `-m`, `-c`, `--alias`).
3. `systemctl --user restart llama-swap`.
4. `~/Code/intel/bin/llm-swap configure`.

## Troubleshooting

**`502 Bad Gateway` on first request** — the spawned llama-server crashed. Check `journalctl --user -u llama-swap -n 50`. Common causes: bad `cmd:` quoting in YAML, missing GGUF, OOM (KV cache too big for free VRAM).

**Server won't start, "out of memory" / "free memory target"** — VRAM is fragmented from prior process churn. Reboot is the cleanest fix; the `xe` driver doesn't always release Level-Zero allocations promptly. (`rmmod xe` won't work while gnome-shell holds it.)

**Slow first response after switching models** — expected. The new model is loading from NVMe → over USB4 → into VRAM. Expect tens of seconds for the large models and roughly 10 seconds for the small Gemma. It stays warm after that.

**Wrong-looking GPU usage in nvtop** — nvtop normalizes each GPU to its own VRAM pool. The AMD 780M iGPU showing "50 %" is just gnome-shell using ~1 GB of its 2 GB UMA share for desktop compositing. The B70 is the only thing running model weights.

**Where's `icpx` / `sycl-ls`?** — `source /opt/intel/oneapi/setvars.sh` before invoking llama.cpp tools directly. Each llama-swap model command already does this.

**Things to avoid (lessons from the hard way):**
- Ollama on Intel: `OLLAMA_VULKAN=1`, `OLLAMA_NUM_GPU=999` etc. are not real env vars — pure hallucination.
- IPEX-LLM Docker (`intelanalytics/ipex-llm-serving-xpu`): XPU device count goes to zero inside the container on this combo. Skip.
- The checked-in `export_qwen.py` and `serve_ov.py` files are historical prototypes from the abandoned Qwen3.6/OpenVINO path, not part of the active stack. Revalidate current library and architecture support before reviving them.
- `kobuk-team/intel-graphics` PPA: hasn't published a Release file for `resolute`. Don't add it.

## File locations

| | |
|---|---|
| llama.cpp build | `~/Code/intel/llama.cpp/build/bin/` |
| llama-swap binary | `~/Code/intel/bin/llama-swap` |
| llama-swap config | `~/Code/intel/llama-swap.yaml` |
| Standalone Qwen3.8 thinking-profile launcher | `~/Code/intel/start_server.sh` (stop llama-swap first) |
| systemd unit | `~/.config/systemd/user/llama-swap.service` |
| opencode config | `~/.config/opencode/opencode.json` |
| opencode config snapshot | `~/Code/intel/configs/opencode.json` |
| pi config | `~/.pi/agent/models.json` |
| pi config snapshot | `~/Code/intel/configs/pi-models.json` |
| GGUFs | `~/.lmstudio/models/` |
| Intel oneAPI | `/opt/intel/oneapi/` (source `setvars.sh`) |
