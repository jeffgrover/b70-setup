#!/usr/bin/env python3
"""Compare short uncached completions across existing model variants."""
import json
from pathlib import Path
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

root = Path('/home/jeff/Code/intel')
out = root / 'docs/benchmarks/2026-11-27-llama-swap-fork'
models = ['qwen3.8-27b', 'qwen3.8-27b-mtp', 'qwen3.8-27b-think', 'swift-1.5-27b', 'swift-1.5-27b-mtp', 'swift-1.5-27b-think', 'nemotron-3.5-lightning', 'nemotron-3.5-lightning-mtp']
opener = build_opener(ProxyHandler({}))
url = 'http://127.0.0.1:18080'
records = []
prompt = ('You are reviewing a small scheduling service. Consider how to safely handle retries, duplicate events, timeouts, partial writes, and concurrent clients. '
          'Give a concrete review with examples and tests. ' * 16)
with (out / 'variant-server.log').open('w') as log:
    process = subprocess.Popen([str(root / 'bin/llama-swap'), '--config', str(out / 'llama-swap.test.yaml'), '--listen', '127.0.0.1:18080'], stdout=log, stderr=subprocess.STDOUT)
    try:
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError('temporary llama-swap exited')
            try:
                with opener.open(url + '/health', timeout=2):
                    break
            except (URLError, TimeoutError):
                time.sleep(0.5)
        else:
            raise TimeoutError('temporary llama-swap was not ready')
        for model in models:
            body = {'model': model, 'messages': [{'role': 'user', 'content': prompt}], 'temperature': 0, 'max_tokens': 128, 'stream': False, 'reasoning_effort': 'low', 'cache_prompt': False}
            request = Request(url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            start = time.monotonic()
            record = {'model': model}
            try:
                with opener.open(request, timeout=210) as response:
                    result = json.load(response)
                record.update(ok=True, usage=result.get('usage'), timings=result.get('timings'), finish_reason=result['choices'][0].get('finish_reason'), fingerprint=result.get('system_fingerprint'))
            except Exception as exc:
                record.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            record['wall_seconds_with_load'] = round(time.monotonic() - start, 2)
            records.append(record)
            (out / 'variant-results.json').write_text(json.dumps(records, indent=2) + '\n')
            print(json.dumps(record), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
