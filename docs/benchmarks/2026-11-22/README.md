# Intel SYCL refresh and Inkling 2 Mini profile — 2026-11-22

## Summary

- Built llama.cpp `8d60873df` (build 3704) with IntelLLVM 2026.2.0, SYCL, FP16 kernels, XMX, oneDNN, Level Zero, and compiled SYCL graph support. This includes Inkling 2 Mini's `inkling2_loop` architecture and upstream loop-scale-sharing support.
- A matched Qwen3.8-27B Q4_K_S control improved 11.4% at 512-token prefill, 12.1% at 8192-token prefill, and 3.8% at 128-token decode compared with November 8. The firmware update is not confirmed active, so these are build/runtime stack comparisons, not firmware claims.
- Inkling IQ4_NL at the configured 512/128 batching, q8 KV, flash attention, and full SYCL offload measured 91.55 pp512, 43.96 pp8192, and 14.62 tg128 tokens/s. A single 1024/256 8K prefill sample was 3.6% faster; that gain was not repeated, so the live batch remains 512/128.
- Increasing CPU threads from 8 to 16 reduced pp512 by 8.1% and tg128 by 29.4% in single-sample exploratory runs. Keep the backend default of 8 threads; more host threads did not improve this workload.
- Runtime SYCL graph capture did not help: on one sample, pp512 fell from 91.55 to 73.03 tokens/s and tg128 changed from 14.62 to 14.98. Leave `GGML_SYCL_ENABLE_GRAPH` unset/off for Inkling.
- The CPU-controlled-loop / USB-starvation theory is not supported by the implementation evidence. llama.cpp constructs the repeated passes in the model graph; the verbose load log reports all 49/49 layers and recurrent state on `SYCL0`. A 248 MiB token embedding stays CPU-mapped by default, but forcing it onto SYCL changed rates by less than 1% in either direction. This does not rule out individual host operations or a future synchronization bottleneck.
- The dock reports a negotiated USB4 link of 20 Gb/s in each direction (`boltctl`). GNOME System Monitor showed the B70 endpoint as PCIe Gen1 x1. Neither figure is a live traffic measurement. No usable PCIe/USB4 byte counter was available to this unprivileged session, so link saturation is unproven.
- The initial 8K llama.cpp profile used about 15 GiB of B70 memory. Peak use at larger contexts was not measured. The Inkling llama-swap, Pi, and OpenCode profiles are now configured for 128K with q8 KV; monitor GPU memory carefully on first load.
- The Mac Studio office run produced 74,009 output tokens and a useful Office Building Simulation artifact, but its final response ended with `finish_reason=length`. oMLX logged a 51,670-token prompt and only 9,772 tokens available in that final request. This points to the effective context ceiling, not the evaluator's 5M run-level token guard.
- Pi 1.6.0 automatic compaction is enabled by default. With the configured 128K context it starts when estimated free context drops below 16,384 tokens, and retains roughly 20,000 recent tokens. The local evaluation should advertise the same 128K context to Pi and use `LLM_EVAL_LOCAL_CONTEXT_LIMIT=131072` plus `LLM_EVAL_LOCAL_OUTPUT_LIMIT=131072`; the evaluator's model-specific fallback otherwise remains 32K.

## Host and software

- GPU: Intel Arc Pro B70 (`0xe223`, 32 GiB), connected through a USB4 eGPU dock.
- CPU: AMD Ryzen 9 7940HS, 32 GB system RAM.
- OS/kernel: Ubuntu 26.04, Linux 7.0.0-44-generic.
- Intel Level Zero driver: 1.14.37020.
- llama.cpp: `8d60873df`, build 3704; IntelLLVM 2026.2.0 / oneAPI 2026.2.
- Firmware: fwupd history still reported the B70 updates as “Needs reboot” after the user reported a full power-off. Activation is unconfirmed.

## Inkling measurements

All numbers are direct `llama-bench` rates (tokens/s), full `SYCL0` layer offload, flash attention, q8_0 K/V cache, oneDNN enabled, 8 threads, unless noted. The normal configuration is `-b 512 -ub 128`. Short runs use one or two repetitions as stated; the 8K prefill trials are slow, and exploratory one-sample results should not be read as statistically conclusive.

| Workload | Batch / microbatch | Repetitions | Rate (t/s) | Notes |
|---|---:|---:|---:|---|
| pp512 | 512 / 128 | 2 | 91.55 ± 0.10 | Baseline profile |
| pp8192 | 512 / 128 | 2 | 43.96 ± 0.45 | Baseline profile |
| tg128 | 512 / 128 | 2 | 14.62 ± 0.06 | Baseline profile |
| pp8192 | 1024 / 256 | 1 | 45.53 | +3.6%, not repeated |
| pp512, token embedding forced to SYCL | 512 / 128 | 1 | 92.20 | +0.7% vs baseline mean |
| tg128, token embedding forced to SYCL | 512 / 128 | 1 | 14.52 | −0.7% vs baseline mean |
| pp512, 16 CPU threads | 512 / 128 | 1 | 84.40 | −8.1% vs the 8-thread single sample |
| tg128, 16 CPU threads | 512 / 128 | 1 | 10.31 | −29.4% vs the 8-thread single sample |
| pp512, runtime SYCL graph capture | 512 / 128 | 1 | 73.03 | −20.3% vs two-run baseline mean |
| tg128, runtime SYCL graph capture | 512 / 128 | 1 | 14.98 | +2.5%; single sample |

The 2048/512 trial at pp8192 was stopped before producing a valid measurement. Do not infer a speed from the empty output file. Keep the live 512/128 setting because the larger batch has only a small, unrepeated gain and can increase temporary memory use.

## Why the CPU/USB loop hypothesis is unlikely

The upstream model implementation builds the looped layer passes into the llama.cpp graph. The GGUF's fixed repetition count is not an inference-time knob; the vendor describes the middle 12 layers as running three times per token ([architecture notes](https://thinkingmachines.ai/news/inkling-2-mini/)). In verbose backend output for this model, llama.cpp reported all 49/49 layers offloaded to the B70 and the recurrent state/KV cache on `SYCL0`. The token embedding was the notable CPU-mapped tensor. A forced `-ot token_embd.weight=SYCL0` run moved it to GPU memory but produced effectively unchanged rates, so that placement does not explain the utilization pattern.

The user's GNOME screenshot showed about 60–64% B70 utilization, 14.9–15.0 GiB memory use, and about 83–87 W during a long prefill. A separate short `llama-bench` sample of the Xe GT idle-residency counter showed the GPU leaving idle during most of the active benchmark plateau. These readings use different workloads and sampling windows, and the idle counter only distinguishes idle from non-idle; it does not report compute-unit occupancy or memory-controller bandwidth. They cannot establish that the GPU is memory-bandwidth saturated. Intel's published B70 memory bandwidth is 608 GB/s ([B70 specifications](https://www.intel.com/content/www/us/en/products/sku/245797/intel-arc-pro-b70-graphics/specifications.html)), but no local GDDR traffic counter was readable here.

The USB4 physical-link negotiation (20 Gb/s each direction) is not evidence that the link is saturated. The Gen1 x1 PCIe endpoint reading is a low reported GPU-facing link rate and could limit model uploads or CPU/GPU fallback traffic, but the model is resident in VRAM during warm inference; the CPU is not sending a full copy of weights for each loop pass. No live USB4 or PCIe byte counter was exposed. `intel_gpu_top` could not read the Xe PMU; `perf` access to the exposed Xe PMU was denied by host policy (`perf_event_paranoid=4` and no-new-privileges). Do not lower that policy based on this experiment.

Useful next measurements, if the question remains important:

1. Compare cold model-load time with warm decode, and collect the Xe idle-residency counter plus GPU frequency and process CPU usage over the same timestamps. This can separate upload/load from steady inference.
2. Repeat a fixed token-generation run while capturing privileged Xe/PCIe PMU counters through an approved host-level perf setup, if the platform exposes useful memory or PCIe byte events. The current session cannot read them.
3. For a direct link A/B, run the same model and prompt with the B70 connected through a motherboard PCIe slot or a higher-bandwidth enclosure. The current dock telemetry alone cannot answer saturation.

## Qwen update control

Matched Qwen3.8-27B Q4_K_S measurements use full SYCL offload, flash attention, q8 KV, `GGML_SYCL_ENABLE_GRAPH=0`, and two samples. November 8 values are from the previous report.

| Workload | Nov 8 (t/s) | Nov 22 (t/s) | Change |
|---|---:|---:|---:|
| pp512, 2048/512 | 1014.15 ± 17.91 | 1130.30 ± 0.23 | +11.4% |
| pp8192, 4096/1024 | 1182.20 ± 1.31 | 1324.61 ± 5.09 | +12.1% |
| tg128, 2048/512 | 27.319 ± 0.048 | 28.352 ± 0.005 | +3.8% |

## Reproduction settings and artifacts

Inkling baseline command shape:

```bash
source /opt/intel/oneapi/setvars.sh
GGML_SYCL_FA_ONEDNN=1 llama-bench \
  -m ~/.lmstudio/models/austindixson/Inkling-2-Mini-IQ4_NL-GGUF/Inkling-2-Mini-IQ4_NL.gguf \
  -dev SYCL0 -ngl 999 -fa on -ctk q8_0 -ctv q8_0 \
  -b 512 -ub 128 -t 8 -r 2 -o json
```

Prompt-length-specific options (`-p 512`, `-p 8192`, or `-n 128`) were applied in the recorded runs. Raw JSON and verbose logs were kept in `/tmp` for this session; the tables above preserve their relevant values. They are not committed as raw run files because the temporary artifacts are host-local.
