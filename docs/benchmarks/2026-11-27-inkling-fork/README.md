# Inkling 2 Mini SYCL B70 fork - 2026-11-27

The experimental [ljedrz SYCL B70 branch](https://github.com/ljedrz/llama.cpp/tree/inkling-2-mini-sycl-b70) was checked out separately at `95032631c6293f6065943519ea5e27d9f51ce62f`, built as `b12860-95032631c`, and tested on the local Arc Pro B70 eGPU. The branch implements SYCL flash attention with Inkling's indexed relative-position bias, including q8_0 K/V support, along with other model and backend optimizations. It is an experimental fork, not upstream llama.cpp.

All direct benchmark tests used the local official `Inkling-2-Mini-IQ4_NL.gguf`, 8 CPU threads, `SYCL0`, 999 GPU layers, flash attention on, q8_0 K and V, `GGML_SYCL_ENABLE_GRAPH=0`, and `GGML_SYCL_FA_ONEDNN=1`. The GPU reports Intel Level Zero driver 1.14.37020. The compiler was IntelLLVM 2026.2.1; installed oneDNN was 2026.1.1 and oneMKL 2026.2.2. The B70 power cap was 230 W, and its PCIe endpoint reported Gen1 x1. Synthetic benchmark token sequences are not a model quality test.

## Same-day comparison

The old build is the November 25 `244640b7f` binary, rerun after the November 27 Intel package updates. Both builds use batch 512 / microbatch 128. Rates are mean tokens/s; variation is the benchmark's sample standard deviation.

| Test | Old build today | Fork today | Fork / old |
| --- | ---: | ---: | ---: |
| 512-token prefill, 3 samples | 34.91 +/- 0.17 | 404.51 +/- 12.10 | 11.6x |
| 128-token decode, empty context, 3 samples | 5.30 +/- 0.11 | 11.01 +/- 0.56 | 2.08x |

The same old binary and settings recorded 93.59 and 15.75 tokens/s, respectively, on November 25. The reason for its lower November 27 numbers is unconfirmed; software, system and hardware conditions changed between days. Do not attribute the difference specifically to the update without further testing.

## Longer workloads and batching

| Test | Fork rate (tokens/s) | Samples | Comparison |
| --- | ---: | ---: | --- |
| 8,192-token prefill, batch 512 / microbatch 128 | 328.55 +/- 5.75 | 2 | Nov 25 old SYCL: 45.83 |
| 128-token decode after 8,192 tokens, batch 512 / microbatch 128 | 10.50 +/- 0.53 | 3 | Nov 25 old SYCL: 4.50 |
| 8,192-token prefill, batch 1024 / microbatch 1024 | 555.24 +/- 26.86 | 2 | +69% over fork 512 / 128 |
| 32,768-token prefill, batch 1024 / microbatch 1024 | 540.17 | 1 | Single screening sample |

The November 25 results are historical, not same-day controls. The batching comparison is same-day but not sufficient to establish memory requirements at 128K. The earlier [Vulkan comparison](../2026-11-25/studio-comparison.md) used a different server revision and completion workload, so it is not a controlled direct comparison to these llama-bench rates.

## Correctness and long context

- `test-backend-ops` compared SYCL with CPU for 12 relative-bias cases with 512 K/V cells, 1, 7, or 64 queries, f16 and q8_0 K/V, and index- and position-based variants. All 12 passed.
- Two additional q8_0 tests with 8,200 K/V cells, 64 queries, causal masking, grouped-query heads, and K/V row layout passed against CPU.
- Both the fork and the old build answered a short greedy probability question correctly. They produced different text. This is only a smoke test; it does not establish model equivalence.
- The fork initialized a 131,072-token context at batch 1024 / microbatch 256, with q8_0 K/V, and completed a short request. The verbose log reported 49/49 logical layers offloaded to SYCL0, a 16,330.65 MiB model buffer, 2,282.25 MiB combined K/V buffers, and a 684.58 MiB GPU compute buffer. It reported about 19,304 MiB of GPU buffers and 469 MiB of host-mapped model data. These figures include the reserved 128K context; they do not prove that every possible workload fits.
- At that configured context, a 64,026-token synthetic prompt placed `MOSS-7429` near the midpoint. The model returned that exact code. One uncached request reported 436.98 tokens/s prefill and 11.10 tokens/s for 16 generated tokens, with 147.95 seconds client wall time. This single easy retrieval test does not establish 128K retrieval accuracy, agent quality, or throughput at 128K occupied tokens.

## Reproduction

The checkout is `/home/jeff/Code/intel/llama-inkling-b70`; the original checkout and swap configuration were not changed. Build used:

```bash
cd /home/jeff/Code/intel/llama-inkling-b70
source /opt/intel/oneapi/setvars.sh > /dev/null
cmake -S . -B build -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DGGML_SYCL=ON -DGGML_SYCL_TARGET=INTEL -DGGML_SYCL_DNN=ON \
  -DGGML_SYCL_F16=ON -DGGML_SYCL_GRAPH=ON \
  -DGGML_SYCL_HOST_MEM_FALLBACK=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server llama-bench llama-cli test-backend-ops -j 4
```

Example 128K server command, text-only, matching the long-context check:

```bash
cd /home/jeff/Code/intel/llama-inkling-b70
source /opt/intel/oneapi/setvars.sh > /dev/null
GGML_SYCL_ENABLE_GRAPH=0 GGML_SYCL_FA_ONEDNN=1 ./build/bin/llama-server \
  -m /home/jeff/.lmstudio/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf \
  -dev SYCL0 -ngl 999 --fit off -fa on -ctk q8_0 -ctv q8_0 \
  -c 131072 -b 1024 -ub 256 -t 8 --parallel 1 --jinja \
  --host 127.0.0.1 --port 19029
```

The `raw/` directory holds benchmark JSON, logs, and response artifacts. `compare_answers.py` runs the two short chat checks, and `check_context.py --long` repeats the 128K initialization and 64K retrieval test. Both start and stop their own temporary server on port 19029. They require the oneAPI environment to be sourced first and access to the B70 device.
