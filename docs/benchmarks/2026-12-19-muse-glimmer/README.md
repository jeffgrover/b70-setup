# Muse Glimmer 1.5 and B70 runtime comparison

December 19, 2026. The tested device was Intel Arc Pro B70 over Level Zero 1.14.37020. The system used Intel oneAPI compiler 2026.3.0, MKL 2026.3, and oneDNN 2026.1. The previous custom build used compiler and MKL 2026.2. The installed Intel graphics driver still reported 1.14.37020.

The upstream source archive is llama.cpp `66ec94166` and the custom fork is `1ba34e8ff`, rebuilt with oneAPI 2026.3. Upstream's Muse Glimmer 1.5 image support is merged. The separate global and sliding-window KV cache types remain in [PR 35154](https://github.com/ggml-org/llama.cpp/pull/35154), so these tests use q8_0 for both caches.

## Model verification

The LM Studio community files matched their published SHA-256 checksums. The Q4_K model is 15,686,273,760 bytes (`84af091514b304c0ca3aee7ab4dbb69e1ea83cc52e805ccb82e4a1b3c66b127c`). The INT4 projector is 1,664,294,272 bytes (`a73c6f169826dcbe5b360f20ef009d6ddceddc7334d98b03660c01fe9afe0d07`).

With the projector and a 131,072-token q8_0 cache, the upstream server offloaded all 53 layers to SYCL0 and correctly answered a text question, retrieved a code from a 4,532-token prompt, identified a blue test image, and returned a parsed tool call. This is a short functional check, not a near-limit context or vision quality evaluation.

## Muse batch sweep

Each point used the Q4_K model without its projector, one B70, full offload, q8_0 KV, flash attention, 8 CPU threads and two repetitions. Rates are tokens per second. The 128-token decode starts from an empty prompt. These values include warm-up variability and are not agent-task throughput.

| Batch / microbatch | 512-token prompt | 8,192-token prompt | 128-token decode |
|---|---:|---:|---:|
| 1024 / 256 | 878 | 875 | 32.35 |
| 2048 / 512 | 1132 | 1146 | 32.34 |
| 4096 / 1024 | 1131 | 1361 | 32.36 |
| 8192 / 2048 | 1130 | 1456 | 32.34 |

The selected 8192/2048 profile was fastest on 8K prefill and passed the 128K allocation and image checks. It improved this 8K prefill measurement about 27% over 2048/512. A 128K allocation with a 4.5K prompt is not a full-context stress test.

## Existing model runtime comparison

The following results use 2048/512 batching, q8_0 KV, flash attention, full GPU offload, and two repetitions. They use model weights only without projectors. The old build was tested while the new build was finishing compilation, so CPU contention is a possible source of variation. First mainline and rebuilt Qwen 512-token runs included unusually slow first samples and are omitted from the table.

| Model | Runtime | 2,048-token prompt | 128-token decode |
|---|---|---:|---:|
| Qwen4 Q4_K_M | previous custom | 2597 | 90.07 |
| Qwen4 Q4_K_M | upstream | 2387 | 82.60 |
| Qwen4 Q4_K_M | custom, oneAPI 2026.3 | 2603 | 91.11 |
| Inkling IQ4_NL | previous custom | 1862 | 34.66 |
| Inkling IQ4_NL | upstream | 1290 | 31.54 |
| Inkling IQ4_NL | custom, oneAPI 2026.3 | 1851 | 34.69 |
| Caveling NVFP4 | previous custom | 1888 | 54.19 |
| Caveling NVFP4 | upstream | 1204 | 43.26 |
| Caveling NVFP4 | custom, oneAPI 2026.3 | 1891 | 54.06 |

The rebuilt custom server also completed a text request for each of the three models using its configured profile and projector. The custom build remains the default for existing profiles because of the measured prefill and decode regressions on upstream. Muse Glimmer 1.5 uses the upstream build for its newer projector support. The preceding custom build remains at `llama-intel-unified/build-sycl-20261212` for rollback. Raw benchmark outputs are alongside this report.
