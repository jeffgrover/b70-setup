#!/usr/bin/env python3
"""Check 128K context allocation and a short completion on the fork."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

root = Path('/home/jeff/Code/intel')
out = root / 'docs/benchmarks/2026-11-27-inkling-fork/raw'
binary = root / 'llama-inkling-b70/build/bin/llama-server'
model = '/home/jeff/.lmstudio/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf'
url = 'http://127.0.0.1:19029'
cmd = [str(binary), '-m', model, '-dev', 'SYCL0', '-ngl', '999', '--fit', 'off', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-c', '131072', '-b', '1024', '-ub', '256', '-t', '8', '--parallel', '1', '--host', '127.0.0.1', '--port', '19029', '--jinja', '-lv', '4']
env = os.environ.copy()
env.update(GGML_SYCL_ENABLE_GRAPH='0', GGML_SYCL_FA_ONEDNN='1', GGML_SYCL_MEMTRACE='1')
opener = build_opener(ProxyHandler({}))
with (out / 'fork-128k-server.log').open('w') as log:
    process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        deadline = time.monotonic() + 300
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'server exited: {process.returncode}')
            try:
                with opener.open(url + '/health', timeout=2) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                pass
            time.sleep(1)
        else:
            raise TimeoutError('server did not become ready')
        payload = {'prompt': 'The capital of France is', 'max_tokens': 16, 'temperature': 0, 'stream': False}
        request = Request(url + '/v1/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=180) as response:
            result = json.load(response)
        (out / 'fork-128k-smoke.json').write_text(json.dumps(result, indent=2) + '\n')
        print(json.dumps(result['choices'][0]), flush=True)
        if '--long' in sys.argv:
            body = 'Routine sensor record: temperature and pressure remained normal.\n' * 14000
            request = Request(url + '/tokenize', data=json.dumps({'content': body, 'add_special': False}).encode(), headers={'Content-Type': 'application/json'})
            with opener.open(request, timeout=60) as response:
                tokens = json.load(response)['tokens'][:64000]
            if len(tokens) < 64000:
                raise RuntimeError(f'only {len(tokens)} filler tokens generated')
            def detokenize(part):
                req = Request(url + '/detokenize', data=json.dumps({'tokens': part}).encode(), headers={'Content-Type': 'application/json'})
                with opener.open(req, timeout=60) as response:
                    return json.load(response)['content']
            prompt = (detokenize(tokens[:32000]) + '\nSecurity audit: the secret code is MOSS-7429.\n'
                      + detokenize(tokens[32000:]) + '\nAccording to the security audit, the secret code is')
            payload = {'prompt': prompt, 'max_tokens': 16, 'temperature': 0, 'stream': False, 'cache_prompt': False}
            request = Request(url + '/v1/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            started = time.monotonic()
            with opener.open(request, timeout=1200) as response:
                result = json.load(response)
            result['client_wall_seconds'] = time.monotonic() - started
            (out / 'fork-128k-64k-needle.json').write_text(json.dumps(result, indent=2) + '\n')
            print('long context:', json.dumps(result), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
