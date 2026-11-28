#!/usr/bin/env python3
"""Check image input on the staged Inkling and Qwen profiles."""
import base64
from io import BytesIO
import json
from pathlib import Path
import subprocess
import time
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener
from PIL import Image, ImageDraw

root = Path('/home/jeff/Code/intel')
out = root / 'docs/benchmarks/2026-11-27-llama-swap-fork'
image = Image.new('RGB', (128, 128), 'white')
ImageDraw.Draw(image).rectangle((16, 16, 111, 111), fill='red')
buf = BytesIO()
image.save(buf, format='PNG')
image_url = 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode()
opener = build_opener(ProxyHandler({}))
url = 'http://127.0.0.1:18080'
records = []
with (out / 'vision-server.log').open('w') as log:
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
        for model in ['inkling-2-mini-iq4-nl', 'qwen3.8-27b']:
            body = {'model': model, 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'What color is the large square? Answer with one word.'}, {'type': 'image_url', 'image_url': {'url': image_url}}]}], 'temperature': 0, 'max_tokens': 128, 'reasoning_effort': 'none', 'stream': False}
            request = Request(url + '/v1/chat/completions', data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with opener.open(request, timeout=300) as response:
                result = json.load(response)
            records.append({'model': model, 'result': result})
            (out / 'vision-results.json').write_text(json.dumps(records, indent=2) + '\n')
            print(model, json.dumps(result['choices'][0]), flush=True)
    finally:
        process.terminate()
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
