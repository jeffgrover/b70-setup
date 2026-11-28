#!/usr/bin/env python3
"""Run the same short greedy chat request against two local llama servers."""
import json
import os
from pathlib import Path
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

root = Path('/home/jeff/Code/intel')
out = root / 'docs/benchmarks/2026-11-27-inkling-fork/raw'
model = '/home/jeff/.lmstudio/models/ggml-org/Inkling-2-Mini-GGUF/Inkling-2-Mini-IQ4_NL.gguf'
servers = {
    'fork': root / 'llama-inkling-b70/build/bin/llama-server',
    'old': root / 'llama.cpp/build-inkling-20261125/bin/llama-server',
}
opener = build_opener(ProxyHandler({}))
port = 19029
url = f'http://127.0.0.1:{port}'
payload = {
    'messages': [{'role': 'user', 'content': 'A box contains 5 red balls and 3 blue balls. Two balls are drawn without replacement. What is the probability both are red? Show the calculation.'}],
    'temperature': 0,
    'max_tokens': 256,
    'reasoning_effort': 'none',
    'stream': False,
}

for name, binary in servers.items():
    cmd = [str(binary), '-m', model, '-dev', 'SYCL0', '-ngl', '999', '-fa', 'on', '-ctk', 'q8_0', '-ctv', 'q8_0', '-c', '2048', '-b', '512', '-ub', '128', '-t', '8', '--parallel', '1', '--host', '127.0.0.1', '--port', str(port), '--jinja']
    env = os.environ.copy()
    env.update(GGML_SYCL_ENABLE_GRAPH='0', GGML_SYCL_FA_ONEDNN='1')
    with (out / f'{name}-chat-server.log').open('w') as log:
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{name} server exited: {process.returncode}')
                try:
                    with opener.open(url + '/health', timeout=2) as response:
                        if response.status == 200:
                            break
                except (URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(f'{name} server did not become ready')
            request = Request(url + '/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
            with opener.open(request, timeout=300) as response:
                result = json.load(response)
            (out / f'{name}-chat.json').write_text(json.dumps(result, indent=2) + '\n')
            print(name, json.dumps(result['choices'][0]), flush=True)
        finally:
            process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
