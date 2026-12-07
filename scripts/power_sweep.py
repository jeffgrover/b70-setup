#!/usr/bin/env python3
"""Preflight by default; --run brackets stock power with 220 W and 240 W.

Run with sudo for --run. No persistent GPU or server configuration is changed.
Do not use other inference clients during the sweep. Ctrl-C restores the cap;
SIGKILL, a machine crash, or power loss cannot execute Python cleanup.
"""
import argparse
import json
import os
from pathlib import Path
import signal
import statistics
import threading
import time
from urllib.request import ProxyHandler, Request, build_opener

OPENER = build_opener(ProxyHandler({}))
BASE = "http://127.0.0.1:9000"
PROMPT = (
    "Review this inference service design. Explain correctness, cancellation, "
    "bounded queues, request isolation, retries, and monitoring in detail.\n"
    + "A request enters a bounded queue. One worker processes it on a GPU. "
    "Clients may disconnect. Model weights remain resident. The scheduler must "
    "preserve fairness and release cache allocations after completion.\n" * 4
    + "Now provide a detailed engineering review:\n"
)


def api(path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    request = Request(BASE + path, data=data,
                      headers={"Content-Type": "application/json"})
    return OPENER.open(request, timeout=600 if payload else 5)


def get(path):
    with api(path) as response:
        return json.load(response)


def discover():
    matches = []
    for device in Path('/sys/class/drm').glob('card[0-9]*/device'):
        if not device.parent.name[4:].isdigit():
            continue
        if (device / 'vendor').read_text().strip() == '0x8086' and (
                device / 'device').read_text().strip() == '0xe223':
            matches.append(device)
    if len(matches) != 1:
        raise RuntimeError(f'Expected one B70, found {len(matches)}')
    device = matches[0]
    monitors = list(device.glob('hwmon/hwmon*/power1_cap'))
    if len(monitors) != 1:
        raise RuntimeError('Cannot uniquely identify B70 power cap')
    return device, monitors[0].parent


def readnum(path):
    return int(path.read_text().strip())


def sample(device, hwmon):
    result = {'t': time.monotonic(), 'energy_uj': readnum(hwmon / 'energy1_input')}
    for label in hwmon.glob('temp*_label'):
        name = label.read_text().strip()
        if name in ('pkg', 'vram'):
            result[name + '_c'] = readnum(label.with_name(
                label.name.replace('_label', '_input'))) / 1000
    result['actual_mhz'] = readnum(device / 'tile0/gt0/freq0/act_freq')
    return result


def assert_idle():
    if any(slot.get('is_processing') for slot in get('/slots')):
        raise RuntimeError('Server is busy. Wait for the current request to finish.')


def wait_idle(timeout):
    deadline = time.monotonic() + timeout
    announced = False
    while any(slot.get('is_processing') for slot in get('/slots')):
        if not announced:
            print(f'Server is busy; waiting up to {timeout:g} seconds. '
                  'Power is unchanged. Pause other inference clients. Ctrl-C cancels.', flush=True)
            announced = True
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise RuntimeError('Timed out waiting for an idle server; power was not changed.')
        time.sleep(min(2, remaining))
    if announced:
        print('Server is idle; starting the sweep.', flush=True)


def request_run(device, hwmon, tokens):
    assert_idle()
    stop = threading.Event()
    samples, errors = [], []

    def monitor():
        while not stop.is_set():
            try:
                samples.append(sample(device, hwmon))
            except Exception as error:
                errors.append(str(error))
                return
            stop.wait(0.25)

    thread = threading.Thread(target=monitor, daemon=True)
    thread.start()
    first_token = None
    final = None
    started = time.monotonic()
    try:
        with api('/completion', {
            'prompt': PROMPT, 'n_predict': tokens, 'temperature': 0,
            'seed': 1234, 'cache_prompt': False, 'ignore_eos': True,
            'stream': True, 'timings_per_token': True,
        }) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                event = json.loads(line[6:])
                if event.get('error'):
                    raise RuntimeError(event['error'])
                if first_token is None and (event.get('content') or
                        event.get('timings', {}).get('predicted_n', 0) > 0):
                    first_token = time.monotonic()
                if errors:
                    raise RuntimeError(errors[0])
                if samples and (samples[-1].get('pkg_c', 0) >= 85 or
                                samples[-1].get('vram_c', 0) >= 90):
                    raise RuntimeError('Conservative temperature stop: package 85C / VRAM 90C')
                if event.get('stop'):
                    final = event
    finally:
        stop.set()
        thread.join(timeout=2)
    if errors or final is None or first_token is None:
        raise RuntimeError(f'Incomplete measurement: {errors}')
    timings = final['timings']
    if timings['predicted_n'] != tokens:
        raise RuntimeError('Unexpected generated-token count')
    decode = [s for s in samples if s['t'] >= first_token]
    if len(decode) < 2:
        raise RuntimeError('Not enough decode telemetry')
    elapsed = decode[-1]['t'] - decode[0]['t']
    joules = (decode[-1]['energy_uj'] - decode[0]['energy_uj']) / 1e6
    if joules <= 0 or elapsed <= 0:
        raise RuntimeError('Invalid energy counter delta')
    watts = joules / elapsed
    rate = timings['predicted_per_second']
    return {'timings': timings, 'wall_seconds': time.monotonic() - started,
            'decode_watts': watts, 'decode_j_per_token': watts / rate,
            'decode_actual_mhz': statistics.mean(s['actual_mhz'] for s in decode),
            'peak_pkg_c': max(s.get('pkg_c', 0) for s in samples),
            'peak_vram_c': max(s.get('vram_c', 0) for s in samples),
            'samples': samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--wait-idle', type=float, default=1800,
                        help='Seconds to wait for the current request (default: 1800)')
    parser.add_argument('--output', type=Path, default=Path('docs/benchmarks/power-sweep'))
    args = parser.parse_args()
    device, hwmon = discover()
    cap_path = hwmon / 'power1_cap'
    original = readnum(cap_path)
    props, slots = get('/props'), get('/slots')
    metadata = {'model': props.get('model_path'), 'slots': slots,
                'original_cap_w': original / 1e6, 'device': str(device),
                'telemetry': sample(device, hwmon)}
    print(json.dumps(metadata, indent=2), flush=True)
    if not args.run:
        print('Preflight only. No requests submitted; no power settings changed.')
        return
    if os.geteuid() != 0:
        raise RuntimeError('--run requires sudo to write and restore the power cap')
    if 'Ripple-65B' not in (props.get('model_path') or ''):
        raise RuntimeError('Ripple must already be loaded')
    if original != 230000000:
        raise RuntimeError('Expected the agreed 230 W baseline; refusing a different starting cap')
    wait_idle(args.wait_idle)
    # A model swap or another power controller may have run while we waited.
    if get('/props').get('model_path') != metadata['model']:
        raise RuntimeError('Model changed while waiting; rerun with Ripple loaded')
    if readnum(cap_path) != original:
        raise RuntimeError('Power cap changed while waiting; refusing to overwrite it')
    args.output.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime('%Y%m%d-%H%M%S', time.gmtime())
    output = args.output / (stamp + '.jsonl')
    with output.open('x') as log:
        def record(value):
            log.write(json.dumps(value) + '\n')
            log.flush()

        record({'type': 'metadata', **metadata, 'prompt': PROMPT,
                'protocol': '230/220/230/240/230 W; 32-token warmup then 2x128 tokens per cap; uncached short fixed prompt; 120-second timeout per cap'})

        def cap_timeout(signum, frame):
            raise RuntimeError('120-second setting timeout; restoring stock power')

        signal.signal(signal.SIGALRM, cap_timeout)
        try:
            for cap in [230, 220, 230, 240, 230]:
                assert_idle()
                signal.setitimer(signal.ITIMER_REAL, 120)
                cap_path.write_text(str(cap * 1000000))
                if readnum(cap_path) != cap * 1000000:
                    raise RuntimeError('Power cap readback mismatch')
                print(f'{cap} W: warming up', flush=True)
                record({'type': 'warmup', 'cap_w': cap,
                        **request_run(device, hwmon, 32)})
                for rep in range(2):
                    result = request_run(device, hwmon, 128)
                    record({'type': 'measurement', 'cap_w': cap, 'rep': rep, **result})
                    print(f"{cap} W repeat {rep + 1}: {result['timings']['predicted_per_second']:.2f} t/s, "
                          f"{result['decode_watts']:.1f} W, {result['decode_j_per_token']:.2f} J/token", flush=True)
                signal.setitimer(signal.ITIMER_REAL, 0)
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            cap_path.write_text(str(original))
            if readnum(cap_path) != original:
                raise RuntimeError('URGENT: original power cap restoration failed')
            print(f'Restored {original / 1e6:.0f} W. Results: {output}', flush=True)


if __name__ == '__main__':
    def terminate(signum, frame):
        raise SystemExit(f'Interrupted by signal {signum}')

    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except KeyboardInterrupt:
        print('Cancelled.', flush=True)
        raise SystemExit(130)
    except RuntimeError as error:
        print(f'Stopped: {error}', flush=True)
        raise SystemExit(1)
