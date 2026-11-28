#!/usr/bin/env python3
"""Load each proposed profile through a temporary, isolated llama-swap."""
import json
from pathlib import Path
import subprocess
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener
import yaml

root = Path('/home/jeff/Code/intel')
results = root / 'docs/benchmarks/2026-11-27-llama-swap-fork'
source = (results / 'llama-swap.proposed.yaml').read_text()
models = list(yaml.safe_load(source)['models'])
candidate = source.replace('127.0.0.1:9000', '127.0.0.1:19029').replace('--port 9000', '--port 19029')
candidate_file = results / 'llama-swap.test.yaml'
candidate_file.write_text(candidate)
opener = build_opener(ProxyHandler({}))
url = 'http://127.0.0.1:18080'
records = []
with (results / 'validation-server.log').open('w') as log:
    process = subprocess.Popen([str(root / 'bin/llama-swap'), '--config', str(candidate_file), '--listen', '127.0.0.1:18080'], stdout=log, stderr=subprocess.STDOUT)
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
        for name in models:
            start = time.monotonic()
            body = {'model': name, 'messages': [{'role': 'user', 'content': 'Reply with one short greeting.'}], 'temperature': 0, 'max_tokens': 16, 'stream': False}
            request = Request(url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            record = {'model': name}
            try:
                with opener.open(request, timeout=300) as response:
                    result = json.load(response)
                choice = result['choices'][0]
                record.update(ok=True, finish_reason=choice.get('finish_reason'), usage=result.get('usage'), message=choice.get('message'), fingerprint=result.get('system_fingerprint'))
            except HTTPError as exc:
                record.update(ok=False, error=f'HTTP {exc.code}: {exc.read().decode(errors="replace")[:1000]}')
            except Exception as exc:
                record.update(ok=False, error=f'{type(exc).__name__}: {exc}')
            record['seconds'] = round(time.monotonic() - start, 1)
            records.append(record)
            (results / 'profile-results.json').write_text(json.dumps(records, indent=2) + '\n')
            print(json.dumps(record), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
