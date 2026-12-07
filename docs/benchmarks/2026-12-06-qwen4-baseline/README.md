# Qwen4 and Caveling throughput on the B70, December 6, 2026

## Observed LM Studio run

OpenCode ran `simple_office_prompt` against LM Studio's Vulkan server. This snapshot covers the first 28 completed requests from 10:30:38 to 11:17:29 MST, an elapsed 46 min 51 s. The next request was in progress. The earlier 10:11 Pi evaluation used a separate session. All 28 OpenCode steps ended in tool calls (36 completed tools and two tool errors). These observations cover throughput during the task. The final task outcome is outside the snapshot.

| Measurement | Observed |
|---|---:|
| Generated tokens | 78,681 (48,731 reasoning and 29,950 other output, including tool calls) |
| Decode rate during generation | 32.05 tok/s |
| Generated tokens per elapsed second, including prefill, tools and client time | 27.99 tok/s |
| Prompt tokens actually evaluated | 96,405 at 276.59 tok/s |
| Client-reported input across requests, including repeated history | 1,846,336 tokens |
| Input length per request | 14,000–96,358 tokens, median 72,313 |
| Time spent in prompt evaluation / decode | 348.54 s / 2,454.35 s |
| Median prompt evaluation plus decode time per request | 45.42 s |

The server reused conversation prefixes. Use the newly evaluated prompt tokens for prefill throughput. Use the full input length to match context depth in a later run. Decode occupied 87.3% of elapsed time.

| Input tokens at start of request | Requests | New prompt tokens | Generated tokens | Prefill tok/s | Decode tok/s |
|---|---:|---:|---:|---:|---:|
| Below 32,768 | 4 | 31,015 | 19,448 | 425.22 | 28.16 |
| 32,768–65,535 | 6 | 19,879 | 35,206 | 274.16 | 33.97 |
| 65,536 and above | 18 | 45,511 | 24,027 | 224.09 | 33.00 |

The early window overlapped local compilation of the unified server, which finished at 10:38. The 18 requests in the deepest group began after 11:01. The groups also had different mixes of prefill and output lengths, so their differences cannot establish the effect of context length alone.

**Runtime settings.** LM Studio's worker executable identified Vulkan AVX2 runtime 2.86.0. It loaded `Qwen4-35B-A3B-Q4_K_M.gguf` with its BF16 projector. The worker and its read-only model inventory reported one 1,048,576-token slot, Q4_0 keys and values, GPU KV offload, flash attention on, 2048/512 batch and microbatch, six CPU threads, eight experts, mmap and automatic lazy reads. MTP and draft-model speculation were disabled. The worker's Intel Xe DRM client on PCI `0000:68:00.0` reported 30.66 GiB resident in local VRAM at inspection. This is a single allocation reading.

**How to compare the Qwen4 sweep.** Use 33.00 tok/s decode and 224.09 tok/s prefill as the observed deep-context references, and 27.99 generated tok/s as the full-window agent rate. The validated SYCL profile starts at 131,072 tokens (128K) with Q8_0 KV, a BF16 projector, one slot and 8192/2048 batching. That covers the baseline's longest observed 96,358-token input plus an 8K output budget. Compare using the same quant, projector, agent, task, effective context depths and cache reuse. Match KV precision, batching and attention where supported, and record any differences. Retain the reasoning/output split and result quality alongside speed when a different trajectory changes how much work the agent does.

## Intel B70 validation and Qwen4 tuning

The unified `llama-server` and `llama-bench` build is `06186cea7` (build 12918), compiled with IntelLLVM 2026.2.1, SYCL, oneDNN, Level Zero and XMX. Outside the desktop sandbox, SYCL enumerated the B70 as `Intel Graphics [0xe223]` on Level Zero, with 32,530 MiB global memory and driver 1.14.37020. The sandbox hides `/dev/dri`; the device is visible to the host process.

Qwen4 loaded on `SYCL0` with `--load-mode mmap --lazy-mode on`, Q8_0 KV and the BF16 vision projector. A 131,072-token server context initialized with `-ngl 999` (full offload requested). The final 8192/2048 profile accepted the office simulation image and returned a layout description; `/props` reported vision and video input support. It used 24.63 GiB of B70 VRAM after the image request. The image prompt was short; this did not validate visual grounding at a deep conversation context. The `llama-bench` throughput runs below were text-only, without the projector.

| Qwen4 text-only `llama-bench` workload | KV | Batch / microbatch | Result, tok/s |
|---|---|---:|---:|
| 8,192-token prefill | F16 | 4096 / 1024 | 2,716.16 (single run) |
| 65,536-token prefill | Q8_0 | 2048 / 512 | 1,596.51 (single run) |
| 65,536-token prefill | Q8_0 | 4096 / 1024 | 1,680.09 ± 0.78 (two runs) |
| 65,536-token prefill | Q8_0 | 8192 / 2048 | 1,722.10 (single run) |
| 98,304-token prefill | Q8_0 | 4096 / 1024 | 1,387.94 (single run) |
| 98,304-token prefill | Q8_0 | 8192 / 2048 | 1,408.65 (single run) |
| 128-token decode at 65,536-token depth | Q8_0 | 2048 / 512 | 61.04 ± 0.14 (three runs) |

At 65K, 8192/2048 was 2.5% faster than 4096/1024; at 96K it was 1.5% faster. The 8K prefill sweep reached 2,716 tok/s, but that short-context result is not a proxy for deep-context prefill. The 96K prompt ran at 1,409 tok/s and covers the deepest input in the LM Studio sample. At 128K, the `-ngl 999` server startup with projector resident used 24.5 GiB of B70 VRAM (the card reports 31.77 GiB total); this sums both xe DRM client `drm-resident-vram0` counters for llama-server. The server also decoded the short image request at about 80 tok/s; use the isolated 65K-depth benchmark above for a context-matched decode reference.

The exact n-gram-related setting is `--load-mode mmap --lazy-mode on`. The Qwen4 PLE embedding table is lazy-read, so rows can be faulted in as needed. `--mlock` locks host pages and can fault all of a lazy tensor into RAM; it does not keep the table out of VRAM. No `--mlock` was used. The service's host memlock limit is 8 MiB.

The server warned that Qwen-VL grounding needs at least 1,024 image tokens. The on-disk Qwen4 profile sets `--image-min-tokens 1024`; the image maximum remains the server default of 2,116 (the model supports up to 4,096).

**Source and calculation.** The evaluator run ID is `20261206_103036_opencode_qwen_qwen4-35b-a3b_simple_office_prompt_bfa67cb25e65`. Completed streams and slot timings came from `~/.lmstudio/server-logs/2026-12/2026-12-06.1.log`. OpenCode's `events.jsonl` supplied input, output, reasoning and tool counts. Each completed step's reasoning and other output sum to its server generation count. Prefill is total evaluated tokens divided by total prefill seconds. Decode follows the server's timing convention of generated tokens minus one per request divided by summed decode seconds. Wall throughput counts every generated token. [Per-turn timing and usage data](turn-timings.json)

## Caveling 2 Mini NVFP4 tuning

The Caveling GGUF is 16.97 GiB with 26.07B parameters and uses the `inkling2_loop` architecture in this build. The selected profile fixes one 128K slot, requests full SYCL0 offload, uses Q8_0 KV, flash attention, mmap and 4096/1024 batching. The 128K startup with the BF16 projector used 21.03 GiB resident B70 VRAM and 21.16 GiB after the image request. `/props` reported vision/video support. The final 4096/1024 profile described the office simulation's building, terrain, HUD panels and controls in an image request. This prompt was short and does not validate visual grounding at a deep conversation context.

| Text-only prefill | KV | Batch / microbatch | Result, tok/s |
|---|---|---:|---:|
| 512 tokens | Q8_0 | 1024 / 256 | 1,571.74 ± 3.55 |
| 512 tokens | Q8_0 | 2048 / 512 | 1,765.46 ± 26.71 |
| 512 tokens | Q8_0 | 4096 / 1024 | 1,767.72 ± 23.86 |
| 8,192 tokens | Q8_0 | 1024 / 256 | 1,530.98 ± 2.24 |
| 8,192 tokens | Q8_0 | 2048 / 512 | 1,878.02 ± 6.06 |
| 8,192 tokens | Q8_0 | 4096 / 1024 | 1,990.81 ± 4.38 |
| 8,192 tokens | Q8_0 | 8192 / 2048 | 1,887.93 ± 1.43 (two runs) |
| 98,304 tokens | Q8_0 | 4096 / 1024 | 1,371.13 (single run) |
| 128-token decode at 65,536-token depth | Q8_0 | 4096 / 1024 | 43.35 (single run) |

4096/1024 was the fastest tested batch for 8K prefill, about 6% faster than 2048/512 and 30% faster than the configured 1024/256 batch. The 8192/2048 batch was slower. The 96K prompt completed at 1,371 tok/s, and the 65K-depth decode sample measured 43.35 tok/s. The optimized server configuration used 21.16 GiB of 31.77 GiB after the 128K image request.

## Historical regression control

Use **Qwen3.8-27B Q4_K_S** on the same B70. It has repeated measurements on multiple builds, a tuned 8K prefill setting, and a retained November 22 binary at `llama.cpp/build-sycl-20261122-inkling-fixed/bin/llama-bench`. The November 22 reference is build `8d60873df`. [Recorded measurements](../2026-11-22/README.md#qwen-update-control)

| Isolated llama-bench workload | Batch / microbatch | November 22 mean ± reported spread, tok/s |
|---|---:|---:|
| 512-token prefill | 2048 / 512 | 1,130.30 ± 0.23 |
| 8,192-token prefill | 4096 / 1024 | 1,324.61 ± 5.09 |
| 128-token decode from empty context | 2048 / 512 | 28.352 ± 0.005 |

On December 6, we reran this control on the retained November binary and the unified build with matching settings (`-dev SYCL0 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -t 8`, two repetitions, oneDNN on and runtime graphs off):

| Workload | Retained November binary, tok/s | Unified `06186cea7`, tok/s | Change |
|---|---:|---:|---:|
| 512-token prefill | 1122.43 ± 17.13 | 1075.02 ± 1.81 | −4.2% |
| 8,192-token prefill | 1323.23 ± 0.79 | 1266.62 ± 4.10 | −4.3% |
| 128-token decode | 28.306 ± 0.013 | 31.346 ± 0.020 | +10.7% |

The control shows a small but repeatable prefill regression and a decode gain in this two-repeat sample. Keep investigating prefill before treating the new build as a performance win overall.

For the later regression run, use the same `unsloth/Qwen3.8-27B-GGUF/Qwen3.8-27B-Q4_K_S.gguf` on both builds. Use `-dev SYCL0 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -r 2`, oneDNN on and runtime graphs off. The three prompt/generation pairs are `-p 512 -n 0`, `-p 8192 -n 0` and `-p 0 -n 128`. Keep each build's own libraries first in the search path. Repeat old and new on the idle card, then report the percentage change for each workload. The original two repetitions provide a reference spread only. For the immediate pre-migration fork there is also a single 616-token prompt / 128-token server sample on `95032631c` at 255.68 prefill and 11.48 decode tok/s, applicable to that API workload. [Benchmark settings](../2026-11-08/README.md#reproduction) · [Fork server result](../2026-11-27-llama-swap-fork/variant-results.json)
