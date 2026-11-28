#!/usr/bin/env python3
"""Measure warm, single-request text completions over a local HTTP API."""

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener


OPENER = build_opener(ProxyHandler({}))


def post(url, endpoint, payload):
    headers = {"Content-Type": "application/json"}
    if key := os.environ.get("BENCH_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    request = Request(url.rstrip("/") + endpoint, data=json.dumps(payload).encode(), headers=headers)
    return OPENER.open(request, timeout=900)


def make_workloads(url, repetitions):
    for length in (512, 8192):
        for trial in range(repetitions):
            rng = random.Random(length * 100 + trial)
            prefix = f"{rng.getrandbits(128):032x}\nObservations from an office simulation:\n"
            body = "".join(
                f"Room {rng.randint(10, 98)}: {rng.randint(1, 32)} people arrived, and "
                f"{rng.randint(1, 32)} left during the observation period.\n"
                for _ in range(length // 8 + 4)
            )
            suffix = "\nWrite a detailed engineering report on the simulation. Include assumptions, edge cases, and test scenarios.\nReport:\n"
            with post(url, "/tokenize", {"content": prefix + body, "add_special": False}) as response:
                ids = json.load(response)["tokens"]
            with post(url, "/tokenize", {"content": suffix, "add_special": False}) as response:
                suffix_ids = json.load(response)["tokens"]
            with post(url, "/detokenize", {"tokens": ids[:length - len(suffix_ids)]}) as response:
                prompt = json.load(response)["content"] + suffix
            yield {"target_prompt_tokens": length, "trial": trial + 1, "prompt": prompt}


def run_trial(args, workload):
    prompt = workload["prompt"]
    payload = {
        "model": args.model,
        "prompt": prompt,
        "max_tokens": 128,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.llama_cpp:
        payload.update(cache_prompt=False, ignore_eos=True)
    endpoint = "/v1/completions"
    if args.chat:
        endpoint = "/v1/chat/completions"
        del payload["prompt"]
        payload.update(messages=[{"role": "user", "content": prompt}], reasoning_effort="none")
    usage = timings = None
    finish = None
    first = last = None
    chunks = 0
    t0 = time.monotonic()
    with post(args.url, endpoint, payload) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            data = line[6:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError(event["error"])
            if event.get("usage"):
                usage = event["usage"]
            if event.get("timings"):
                timings = event["timings"]
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if (choice.get("text") or delta.get("content") or delta.get("reasoning_content")
                        or delta.get("reasoning")):
                    chunks += 1
                    last = time.monotonic()
                    if first is None:
                        first = last
    if usage is None or first is None:
        raise RuntimeError(f"Missing streamed text or token usage: {finish=}, {usage=}")
    prompt_tokens = usage["prompt_tokens"]
    output_tokens = usage["completion_tokens"]
    cached_tokens = usage.get("cached_tokens") or (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    ttft = first - t0 if chunks > 1 else None
    decode = last - first if chunks > 1 else None
    prefill_tps = (prompt_tokens - cached_tokens) / ttft if ttft else None
    return {
        "model": args.model,
        "target_prompt_tokens": workload["target_prompt_tokens"],
        "trial": workload["trial"],
        "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
        "usage": usage,
        "finish_reason": finish,
        "streamed_text_chunks": chunks,
        "ttft_seconds": ttft,
        "effective_prefill_tps": prefill_tps,
        "stream_decode_seconds": decode,
        "stream_decode_tps": (output_tokens - 1) / decode if decode else None,
        "wall_seconds": time.monotonic() - t0,
        "server_timings": timings,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model")
    parser.add_argument("--workloads", type=Path, required=True)
    parser.add_argument("--make-workloads", action="store_true")
    parser.add_argument("--repetitions", type=int, default=2)
    parser.add_argument("--llama-cpp", action="store_true")
    parser.add_argument("--chat", action="store_true")
    args = parser.parse_args()
    if args.make_workloads:
        data = list(make_workloads(args.url, args.repetitions))
        args.workloads.write_text(json.dumps(data, indent=2) + "\n")
        return
    if not args.model:
        parser.error("--model is required for measurements")
    warmup = {"prompt": "Describe two types of architectural floor plan.",
              "target_prompt_tokens": 0, "trial": 0}
    print(json.dumps(run_trial(args, warmup)), file=sys.stderr, flush=True)
    for workload in json.loads(args.workloads.read_text()):
        print(json.dumps(run_trial(args, workload)), flush=True)


if __name__ == "__main__":
    main()
