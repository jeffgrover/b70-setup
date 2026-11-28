# llama-swap on Inkling-enabled SYCL fork

Date: 2026-11-27

## Cutover

The live `llama-swap.yaml` now launches `/home/jeff/Code/intel/llama-inkling-b70/build/bin/llama-server` for all registered aliases. The Inkling profile uses the experimental fork's indexed-bias flash-attention path and retains its 128K context, q8 KV, BF16 projector, 1024/256 batching, and SYCL device selection.

Before switching the service, all 14 original aliases were smoke-tested through an isolated llama-swap instance against the fork. Each returned generated tokens; the server fingerprint was `b12860-95032631c`. Inkling and Qwen also passed a simple image-input red-square check through their projectors. After pruning, the system service restarted with nine aliases; live Qwen and Inkling requests both replied `OK`, with Inkling left warm. These checks establish basic load/inference compatibility, not full quality parity.

- Original pre-fork config: `llama-swap.before.yaml`
- Fork config with all original aliases: `llama-swap.fork-all-variants.yaml`
- Original profile smoke results: `profile-results.json`
- Vision smoke results: `vision-results.json`

## Duplicate-variant comparison

To select one entry per duplicated model, each alias received the same 616-token English prompt and a 128-token output request on the live fork build. The run used the production settings for each profile and one sample per alias. Rates below are measured server timings; the requests included model loading in `wall_seconds_with_load`, so cold-load time is excluded from the displayed decode rate. This is a short throughput check, not a quality, long-context, or repeated statistical comparison.

| Model | Variant | Prompt tok/s | Decode tok/s |
|---|---|---:|---:|
| Qwen3.8-27B | plain, 256K q8 KV | 255.68 | 11.48 |
| Qwen3.8-27B | MTP, 256K q8 KV | 91.31 | 3.21 |
| Qwen3.8-27B | thinking/MTP, 128K f16 KV | 90.66 | 4.34 |
| Swift 1.5 | plain, 256K q8 KV | 242.21 | 11.67 |
| Swift 1.5 | MTP, 256K q8 KV | 88.16 | 5.15 |
| Swift 1.5 | thinking/MTP, 128K f16 KV | 93.70 | 4.67 |
| Nemotron 3.5 Lightning | plain, 256K f16 KV | 145.40 | 24.27 |
| Nemotron 3.5 Lightning | MTP, 256K f16 KV | 231.53 | 23.15 |

The three plain aliases were retained. MTP improved Nemotron prefill in this single sample, but its decode was slower. Its previous local tests also found slower MTP decoding and intermittent stalls during longer generation.

The retained Qwen and Swift profiles keep 256K context, but they use the plain sampler profiles' 2,048-token reasoning budget. The removed `*-think` aliases had a larger reasoning budget and f16 KV at 128K; if that different reasoning budget is more useful than raw throughput, the saved fork config makes them easy to restore.

Results and harness: `variant-results.json` and `compare_variants.py`.

## Registry cleanup and model files

Removed aliases:

- `qwen3.8-27b-mtp`
- `qwen3.8-27b-think`
- `swift-1.5-27b-mtp`
- `swift-1.5-27b-think`
- `nemotron-3.5-lightning-mtp`

The corresponding aliases pointed at the exact same GGUF weights (and projectors where present) as their retained plain profile. Removing aliases therefore makes **zero model files newly unreferenced** and recovers **zero disk space**. The files remain required by the retained aliases; no GGUF or projector was deleted.

After the November 28 evaluation, Nanbeige4.3-33B was removed because it did not suit the agentic workload. The active registry now has eight models: `qwen3.8-27b`, `swift-1.5-27b`, `flint`, `agents-a1`, `nemotron-3.5-lightning`, `muse-glimmer-30b`, `gemma-4-31b-qat`, and `inkling-2-mini-iq4-nl`.

## Rollback

To restore the pre-cleanup fork registry, copy `llama-swap.fork-all-variants.yaml` back to the project root as `llama-swap.yaml` and restart `llama-swap.service`. To return to the pre-fork server commands, use `llama-swap.before.yaml` instead.
