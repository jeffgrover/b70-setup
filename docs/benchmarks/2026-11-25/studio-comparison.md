# Inkling 2 Mini on the B70 and Mac Studio

The comparison holds the GGUF weights and llama.cpp revision fixed across the B70 and Studio. A separate completion probe holds the prompt text fixed across llama.cpp/SYCL, llama.cpp/Metal, and oMLX. Changing the Studio from llama.cpp to oMLX also changes the weight quantization, so that comparison measures the combined effect of the runtime and quant.

## Direct llama.cpp control

Use the official `Inkling-2-Mini-IQ4_NL.gguf` with SHA-256 `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4` and llama.cpp `244640b7f`. Run text only with full GPU offload, flash attention, `q8_0` key and value caches, batch 512, microbatch 128, and 8 host threads. `llama-bench` supplies synthetic token IDs and runs without speculative decoding. The synthetic IDs may differ across operating systems because `llama-bench` uses the platform's C library random number generator.

| Workload | B70 SYCL (tok/s) | M2 Max Metal (tok/s) | Studio / B70 |
|---|---:|---:|---:|
| Prefill, 512 tokens (3 samples) | 93.59 | 219.96 | 2.35× |
| Prefill, 8,192 tokens (2 samples) | 45.83 | 174.76 | 3.81× |
| Decode, 128 tokens from empty context (3 samples) | 15.75 | 28.14 | 1.79× |
| Decode, 128 tokens after an 8,192-token prefix (3 samples) | 4.50 | 25.57 | 5.68× |

The B70 build uses the IntelLLVM SYCL backend with oneDNN flash attention enabled and runtime SYCL graph capture disabled. The Studio build uses `MTL0` with AppleClang 21.0.0 on macOS 27.2.1. Metal reported a 26.8 GB recommended GPU working set. The GGUF SHA-256 matched on both machines. [B70 results, label `official-iq4nl-upstream-20261125`](inkling-profile.jsonl) · [Studio 512](raw/studio-metal-512.json) · [Studio 8K prefill](raw/studio-metal-8192-prefill.json) · [Studio 8K decode](raw/studio-metal-8192-decode.json)

The Studio keeps about 91% of its empty-context decode rate at 8K. The B70 keeps about 29%. The same checkpoint exposes this difference, which makes the backend's attention and cache handling a priority for investigating the slowdown. This test compares whole machines and does not isolate a specific kernel, memory bandwidth limit, or eGPU link cost.

## B70 build and batch sweep

The November 25 build picks up two upstream graph improvements for Inkling's looped layers, one that reduces the number of clipping operations and one that reorders the inputs to the weighted sum. It also adds DSpark support. [Clipping change](https://github.com/ggml-org/llama.cpp/pull/32940) · [Weighted sum change](https://github.com/ggml-org/llama.cpp/pull/32855) · [DSpark support](https://github.com/ggml-org/llama.cpp/pull/32218)

The updated build improved empty-context decode from 14.93 to 15.75 tok/s (+5.5%) and decode at 8K from 4.39 to 4.50 tok/s (+2.6%) on the official GGUF. Prefill was 93.93 to 93.59 tok/s at 512 and 45.22 to 45.83 tok/s at 8K. Batch 1024/256 improved both 8K measurements in a single screening sample. The live 128K profile uses 512/128 because the observed gain was small and the tests used a smaller context.

| Batch / microbatch | 8K prefill (tok/s) | 8K-context decode (tok/s) |
|---|---:|---:|
| 512 / 128 | 45.83 | 4.50 |
| 1024 / 256 | 47.33 | 4.68 |
| 1024 / 512 | 45.06 | 4.36 |
| 2048 / 512 | 47.23 | 4.30 |

In the old-build cache comparison, q8 KV retained 4.39 tok/s at 8K compared with 2.93 for f16 KV. Speculation was disabled for all comparisons. The separate DSpark draft is available for a future decode comparison. [B70 sweep and baseline measurements](inkling-profile.jsonl)

After the isolated runs, llama-swap warmed `inkling-2-mini-iq4-nl` in 21 seconds. The running executable and `/props` confirmed build `b3822-244640b7f`, the official GGUF, and 131,072 configured context tokens. The throughput measurements above cover up to 8K.

## Completion comparison

The three servers received byte-identical prompt files. For each prompt length, two warm requests used different prefixes, zero cached tokens, and exactly 128 generated tokens. Both llama.cpp servers used batch 512, microbatch 128, q8 KV, and flash attention. oMLX 0.8.3 served `Inkling-2-Mini-oQ4e-mtp` with its native unquantized KV cache, the balanced memory guard, and speculation off. The oMLX scheduler reduced its prefill chunk size at 8K to fit the Studio's memory budget.

| Raw prompt | B70 llama.cpp/SYCL | Studio llama.cpp/Metal | Studio oMLX |
|---|---:|---:|---:|
| 511–512 tokens + 128 generated | 18.73 s | 7.30 s | 4.59 s |
| 8,192 tokens + 128 generated | 209.91 s | 53.25 s | 24.13 s |

These are mean client wall times. The oMLX legacy completions endpoint sent the entire answer in one chunk and reported effectively zero generation duration. Its wall times are usable. The two llama.cpp servers also returned phase timings. At 8K they measured 45.10 versus 169.40 tok/s prefill and 4.51 versus 26.10 tok/s decode on SYCL and Metal respectively. [SYCL completions](raw/b70-sycl-completions.jsonl) · [Metal completions](raw/studio-metal-completions.jsonl) · [oMLX completions](raw/studio-omlx-completions.jsonl)

## Runtime and quantization comparison on the Studio

Both Studio servers also ran `/v1/chat/completions` on the same user texts. The chat template added 13 input tokens on both servers. These are mean rates reported by each server for two warm requests, each with zero cached tokens and 128 generated tokens. The oMLX responses included reasoning tokens in the output count.

| Chat prompt | Metal prefill | oMLX prefill | Metal decode | oMLX decode |
|---|---:|---:|---:|---:|
| 524–525 tokens | 190.21 tok/s | 371.99 tok/s | 27.04 tok/s | 39.75 tok/s |
| 8,205 tokens | 167.04 tok/s | 399.30 tok/s | 25.81 tok/s | 37.67 tok/s |

At 8K, moving from Metal/GGUF to oMLX/oQ4e on the Studio added 2.39× prefill throughput and 1.46× decode throughput. That gain combines the oMLX runtime, its KV cache implementation, and the different weight layout. The Studio's advantage over the B70 was already substantial with the GGUF held fixed. [Metal chat results](raw/studio-metal-chat.jsonl) · [oMLX chat results](raw/studio-omlx-chat.jsonl)

## LM Studio Vulkan on the B70

LM Studio's installed Vulkan 2.83.0 runtime, llama.cpp commit `33aeb17`, was run using its bundled `llama-server` and the same GGUF and raw completion prompts. The selected device was `Vulkan1`, the B70. All runs used 9,216 context, GPU layer count 999, flash attention, batch 512, microbatch 128, 8 threads and one slot. Two warm samples per length produced 128 output tokens each with zero cached prompt tokens. The SYCL server used commit `244640b7f`, so the backend comparison also includes a revision difference.

| 8,192-token request | SYCL q8 KV | Vulkan q8 KV | Vulkan f16 KV |
|---|---:|---:|---:|
| Prompt processing (tok/s) | 45.10 | 325.60 | 335.20 |
| Generation (tok/s) | 4.51 | 16.83 | 20.93 |
| Total wall time (seconds) | 209.91 | 32.88 | 30.82 |

At 512 prompt tokens, prompt processing was 85.84, 281.38 and 317.87 tok/s respectively, and generation was 9.99, 20.53 and 21.84 tok/s. Vulkan q8 short-prefill samples varied from 218.76 to 344.00 tok/s. The tests use the bundled server directly rather than the LM Studio UI. A 32K or 128K memory and throughput test and an agent-quality evaluation are needed before selecting a production backend. [Vulkan q8 samples](raw/lms-vulkan-q8_0-completions.jsonl) · [Vulkan f16 samples](raw/lms-vulkan-f16-completions.jsonl)

## Reproduction

Run `llama-bench` with `-m MODEL -dev DEVICE -ngl 999 -fa on -ctk q8_0 -ctv q8_0 -b 512 -ub 128 -t 8 --progress -o json`. Add `-p 512 -n 128 -d 0 -r 3` for the short prefill and empty-context decode, `-p 8192 -n 0 -d 0 -r 2` for the 8K prefill, and `-p 0 -n 128 -d 8192 -r 3` for 8K-context decode.

Run the [completion probe](completion_probe.py) with `--url http://127.0.0.1:19002 --make-workloads --workloads prompts.json` against llama.cpp once. Copy `prompts.json` to each host. Run the probe on each host with `--url`, `--model`, and `--workloads prompts.json`, adding `--llama-cpp` for llama.cpp and `--chat` for the two Studio chat trials. Use one warm server at a time and disable prefix caching or confirm zero cache hits. The generated prompt file had SHA-256 `56591bacdb83dfb2981b7426e8b2d234228834ceea7db2fa88a8ce81db6d1b3e`.

## Historical Pi evaluation

The saved Studio office trace provides a historical reference. `Inkling-2-Mini-oQ4e-mtp` averaged 35.07 output tok/s over 25,885 tokens in a turn starting at about 2K context, and 30.87 output tok/s over 18,887 tokens starting at about 29K. Those rates include the full turn duration and the recorded prompt accounting includes cached input. The trace provides no independent prompt processing throughput measurement. Lightning MTP was reported off for the Studio settings.
