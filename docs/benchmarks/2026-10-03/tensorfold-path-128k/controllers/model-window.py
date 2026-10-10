#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Authorized complete upstream GPU baseline, direct Python versus C17 entry."""
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules/a8b94a2ec7105a01'
OUT = ROOT / 'evidence/tensorfold-path-long-r2'
EXE = ROOT / 'builds/tensorfold-path-r1/release/synapse-lie-bench'
EXE_SHA = '06124aa3e80c074c8932dee0b1e821dc6054672d44b0f3e05dab3b43faab01b0'
MODEL = Path('/home/paperboy/.cache/huggingface/hub/models--Vontra--Qwen3.8-Flash-Next-MLX-4bit-MTP/snapshots/dadefa8066e3be900a0d148d0f5a2f4eb1cf6534')
CONTAINER = '5917f7e59b320cd4a75ca30a31cc01f49987f3ccc1f59d811e0f65a10bb6660a'
IMAGE = 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'
CONFIG = 'a4de4624a2ab3346504c48585a7dff773839b7e9804f07f4fad990922448c2a7'

def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result

def inspect_reference():
    x = json.loads(subprocess.check_output(['docker', 'inspect', CONTAINER], timeout=15))[0]
    digest = hashlib.sha256(json.dumps(x['Config'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if x['Id'] != CONTAINER or x['Image'] != IMAGE or digest != CONFIG:
        raise RuntimeError('Pinned reference identity/configuration changed')
    return x

def health():
    with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5) as stream:
        result = json.load(stream)
    if not result.get('ok') or result.get('busy') or result.get('requests_running') != 0:
        raise RuntimeError('Reference is not healthy and idle')
    return result

def main():
    OUT.mkdir(exist_ok=False)
    observer = module('window_observer', CAP / 'tools/spark-run.py')
    runner = module('window_container', CAP / 'tools/spark-container.py')
    lock = ROOT / 'coordination/gpu.lock'
    lease = os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
    record = {'started_ns': time.time_ns(), 'supervisor': observer.identity(os.getpid()),
              'authorization': 'Owner authorizes dedicated .158 experiments and pinned TensorFold stop/restore; complete path baseline before conversion',
              'source_capsule': str(CAP), 'executable_sha256': EXE_SHA,
              'driver_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'scope': 'Complete recipe-patched upstream path; 128K C1, fresh prefix, greedy AR, draft off; each arm one load and one completed measurement, no request warmup; upstream kernels warm at startup',
              'arms': [], 'errors': [], 'restored': False}
    interrupted = []
    old = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    def interrupt(sig, frame):
        interrupted.append(sig)
    for sig in old:
        signal.signal(sig, interrupt)
    def save(name, value):
        (OUT / name).write_text(json.dumps(value, indent=2) + '\n')
    def docker(action):
        argv = ['docker', action] + (['--time', '120'] if action == 'stop' else []) + [CONTAINER]
        result = subprocess.run(argv, capture_output=True, text=True, timeout=150)
        save(action + '.json', {'argv': argv, 'exit_code': result.returncode, 'stdout': result.stdout, 'stderr': result.stderr})
        result.check_returncode()
    before = None
    attempted_stop = False
    try:
        fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        record['lease'] = observer.check_lease(lease, lock)
        if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
            raise RuntimeError('Unexpected own lease identity')
        before = inspect_reference()
        save('reference-before.json', before)
        if not before['State']['Running']:
            raise RuntimeError('Expected running reference before experiment')
        record['reference_before'] = observer.identity(before['State']['Pid'])
        module('window_fan_thermal', CAP / 'tools/spark-thermal.py').install(observer)
        record['thermal_profile'] = 'fan-controller-firmware-margin-v1'
        observer.REFERENCE = observer.reference_processes()
        thermal = observer.sensors()
        with (OUT / 'preflight.jsonl').open('x') as log:
            observer.sample(log, thermal)
        save('health-before.json', health())
        if hashlib.sha256(EXE.read_bytes()).hexdigest() != EXE_SHA:
            raise RuntimeError('Qualified C17 executable changed')
        for mode in ['debug', 'asan', 'release']:
            receipt = json.loads((ROOT / 'evidence/tensorfold-fan-build-r1' / mode / 'result.json').read_text())
            if receipt['exit_code'] or receipt['container_exit_code'] or not receipt.get('container_removed'):
                raise RuntimeError('Native qualification incomplete: ' + mode)
        ids = [int(x) for x in (ROOT / 'evidence/original-ar-r3/reference-data/prompt.tokens').read_text().split()]
        if len(ids) != 34 or hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in ids)).hexdigest() != 'f90af67de2997980d7b2aff8e319f511da9c3d6d9a16079e89868287d3badc9b':
            raise RuntimeError('Original physical prompt changed')
        filler = [16, 11, 220, 17, 11, 220, 18, 11, 220, 19, 11, 220]
        padding = 131072 - len(ids)
        prompt = ids[:3] + (filler * ((padding + len(filler) - 1) // len(filler)))[:padding] + ids[3:]
        tokens = OUT / '131072.tokens'
        tokens.write_text(' '.join(map(str, prompt)) + '\n')
        record['prompt_sha256_i32_le'] = hashlib.sha256(b''.join(i.to_bytes(4, 'little') for i in prompt)).hexdigest()
        cache = ROOT / 'cache/tensorfold-path-r1'
        cache.mkdir(parents=True, exist_ok=True)
        env = {'TENSORFOLD_PREFILL_ROWS': '2048', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
               'TOKENIZERS_PARALLELISM': 'false', 'PYTHONDONTWRITEBYTECODE': '1', 'LC_ALL': 'C',
               'MAX_JOBS': '2', 'TORCH_EXTENSIONS_DIR': str(cache / 'torch'), 'TRITON_CACHE_DIR': str(cache / 'triton')}
        mounts = [(str(CAP), str(CAP), False), (str(EXE.parent), str(EXE.parent), False),
                  (str(MODEL.parents[1]), str(MODEL.parents[1]), False), (str(OUT), str(OUT), True), (str(cache), str(cache), True)]
        record['environment'] = env
        record['mounts'] = mounts
        save('plan.json', record)
        if interrupted:
            raise RuntimeError('Interrupted before reference stop')
        attempted_stop = True
        docker('stop')
        if inspect_reference()['State']['Running']:
            raise RuntimeError('Reference did not stop')
        observed = {}
        for label in ['python-direct', 'c17-embedded']:
            if interrupted:
                raise RuntimeError('Interrupted before model arm')
            proof = OUT / label
            proof.mkdir()
            output = OUT / (label + '.jsonl')
            command = (['python3', '-B', str(CAP / 'tools/tensorfold-path-bench.py')] if label == 'python-direct' else [str(EXE)])
            command += ['--root', str(CAP), '--model', str(MODEL), '--tokens', str(tokens), '--output', str(output),
                        '--context', '262144', '--slots', '5', '--depth', '6', '--concurrency', '1', '--output-tokens', '32',
                        '--warmups', '0', '--repetitions', '1', '--temperature', '0', '--top-k', '20', '--top-p', '.95', '--seed', '1234']
            arm = {'name': label, 'command': command}
            record['arms'].append(arm)
            save('plan.json', record)
            print(json.dumps({'event': 'arm_start', 'arm': label}), flush=True)
            arm['exit_code'] = runner.run(ROOT, CAP, proof, command, mounts=mounts, env=env,
                                          gpu=True, budget_mib=112640, timeout=3600, lease_fd=lease,
                                          thermal_profile='fan-controller-firmware-margin-v1')
            save('plan.json', record)
            if arm['exit_code']:
                raise RuntimeError('Complete-path model arm failed: ' + label)
            rows = [json.loads(line) for line in output.read_text().splitlines()]
            trials = [row for row in rows if row['event'] == 'trial']
            loaded = next(row for row in rows if row['event'] == 'loaded')
            if len(trials) != 1 or rows[-1].get('event') != 'complete' or rows[-1].get('exit_code') != 0:
                raise RuntimeError('Incomplete resident measurements')
            observed[label] = trials
            print(json.dumps({'event': 'arm_complete', 'arm': label, 'load_ns': loaded['load_ns'],
                              'rates': [{k: trial['requests'][0][k] for k in ['outputs', 'prefill_to_sample_tps', 'inter_output_tps']} for trial in trials]}), flush=True)
        expected = observed['python-direct'][0]['requests'][0]['ids']
        if len(expected) != 32:
            raise RuntimeError('Incomplete long-context output count')
        if any(row['requests'][0]['ids'] != expected for trials in observed.values() for row in trials):
            raise RuntimeError('Complete upstream output differs from qualified greedy IDs')
        prior = next(json.loads(line)['ids'] for line in (ROOT / 'evidence/attention-model-r1/tiled-131072.jsonl').read_text().splitlines() if json.loads(line)['event'] == 'request')
        save('comparison-131072.json', {'output_ids_equal': True, 'expected': expected, 'previous_owned_ids': prior, 'previous_owned_ids_equal': expected == prior, 'arms': observed})
    except BaseException as exc:
        record['errors'].append({'phase': 'prepare-or-run', 'type': type(exc).__name__, 'message': str(exc)})
    finally:
        if attempted_stop:
            try:
                observer.check_lease(lease, lock)
                for arm in record['arms']:
                    result = OUT / arm['name'] / 'result.json'
                    if not result.exists():
                        raise RuntimeError('Missing terminal receipt; restoration deferred')
                    terminal = json.loads(result.read_text())
                    if terminal.get('container') and not terminal.get('container_removed'):
                        raise RuntimeError('Owned container not retired; restoration deferred')
                    for item in [terminal.get('child')] + terminal.get('owned_processes', []):
                        if item and (now := observer.identity(item['pid'])) and now['start_ticks'] == item['start_ticks'] and now['state'] != 'Z':
                            raise RuntimeError('Owned model identity live; restoration deferred')
                current = inspect_reference()
                if not current['State']['Running']:
                    if observer.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                        raise RuntimeError('GPU occupied; restoration deferred')
                    docker('start')
                deadline = time.monotonic() + 600
                while True:
                    current = inspect_reference()
                    if not current['State']['Running']:
                        raise RuntimeError('Reference exited during restoration')
                    try:
                        restored_health = health()
                        break
                    except (OSError, ValueError, RuntimeError):
                        if time.monotonic() >= deadline:
                            raise RuntimeError('Reference health restoration timed out')
                        time.sleep(2)
                save('reference-after.json', current)
                for field in ['Config', 'HostConfig', 'Image', 'Id']:
                    if current[field] != before[field]:
                        raise RuntimeError('Restored reference differs: ' + field)
                def canonical_mounts(entries):
                    if len({x['Destination'] for x in entries}) != len(entries):
                        raise RuntimeError('Duplicate mount destinations')
                    return sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in entries)
                if canonical_mounts(current['Mounts']) != canonical_mounts(before['Mounts']):
                    raise RuntimeError('Reference mount payload changed')
                save('health-after.json', restored_health)
                record['reference_after'] = observer.identity(current['State']['Pid'])
                record['restored'] = True
            except BaseException as exc:
                record['errors'].append({'phase': 'restore', 'type': type(exc).__name__, 'message': str(exc)})
        record['ended_ns'] = time.time_ns()
        record['signals'] = interrupted
        record['exit_code'] = 125 if record['errors'] else 0
        save('result.json', record)
        os.close(lease)
        for sig, handler in old.items():
            signal.signal(sig, handler)
    print(json.dumps(record), flush=True)
    return record['exit_code']

if __name__ == '__main__':
    raise SystemExit(main())
