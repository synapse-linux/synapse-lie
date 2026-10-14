# SPDX-License-Identifier: MIT
"""Inspect current original router arithmetic and replay equal actual GPU logits."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

p = argparse.ArgumentParser(description=__doc__)
for key in ('capsule', 'attempt'):
    p.add_argument('--' + key, required=True)
a = p.parse_args()
for value in (a.capsule, a.attempt):
    if not value or value in ('.', '..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        p.error('Expected a single owned directory name')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
COMPILED = ROOT / 'capsules/6c592c7d38d9b314'
QUALIFIED = ROOT / 'builds/native-qsa-layout-r1/cuda'
PRIOR = ROOT / 'evidence/native-moe-prefix-capture-r1'
CACHE = ROOT / 'cache/tensorfold-v061-baseline-r1'
OUT = ROOT / 'evidence' / a.attempt
OUT.mkdir(exist_ok=False)
BUILD = ROOT / 'builds' / a.attempt
BUILD.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('router_weights_observer', COMPILED / 'tools/spark-run.py')
r = module('router_weights_runner', COMPILED / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'exit_code': 125, 'errors': [], 'arms': [], 'production_files_changed': 0,
          'scope': 'GPU arithmetic alternatives on actual layer35 equal logits; no model load or performance acceptance'}
before = None
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for source in (CAP, BASE, COMPILED):
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(source / name) != expected:
                raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[source.name] = len(manifest)
    gate = json.loads((ROOT / 'evidence/native-qsa-layout-r1/result.json').read_text())
    if gate['exit_code'] or len(gate['arms']) != 20 or any(v['exit_code'] for v in gate['arms']):
        raise RuntimeError('Qualified native gate incomplete')
    for name, expected in gate['artifacts_sha256'].items():
        if digest(QUALIFIED / name) != expected:
            raise RuntimeError('Qualified artifact changed: ' + name)
    record['qualified_artifacts_sha256'] = gate['artifacts_sha256']
    prior = json.loads((PRIOR / 'result.json').read_text())
    if prior['exit_code'] != 125 or prior['fields_compared'] != 23 or any(v['exit_code'] for v in prior['arms']):
        raise RuntimeError('Expected failed actual MoE numerical witness')
    manifest = json.loads((PRIOR / 'activation-manifest.json').read_text())
    record['actual_inputs_sha256'] = {}
    for side in ('native', 'original'):
        for field in ('logits', 'weights', 'picks'):
            name = side + '-activations/moe-083-' + field + '.bin'
            if digest(PRIOR / name) != manifest[name]:
                raise RuntimeError('Actual GPU witness changed: ' + name)
            record['actual_inputs_sha256'][name] = manifest[name]
    if manifest['native-activations/moe-083-logits.bin'] != manifest['original-activations/moe-083-logits.bin']:
        raise RuntimeError('Actual logits must be identical')
    if o.reference_processes() or o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU/reference already active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    mounts = [(str(path), str(path), False) for path in (CAP, BASE, COMPILED, QUALIFIED, PRIOR)]
    mounts += [(str(path), str(path), True) for path in (OUT, BUILD, CACHE)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1',
           'TRITON_CACHE_DIR': str(CACHE / 'triton'), 'TORCH_EXTENSIONS_DIR': str(CACHE / 'torch')}
    executable = BUILD / 'router-weights-probe'
    cases = [('probe-build', ['nvcc', '-O3', '-std=c++17', '-arch=sm_121', '--fmad=false',
                              str(CAP / 'tests/cuda_router_weights_probe.cu'), '-o', str(executable)], False),
             ('native-alternatives', [str(executable), str(PRIOR / 'original-activations'), str(OUT)], True),
             ('original-replay', ['python3', '-B', str(CAP / 'tools/tensorfold-v061/probe-original-router.py'),
                                  '--source-root', str(BASE), '--inputs', str(PRIOR / 'original-activations'),
                                  '--output', str(OUT)], True)]
    for name, argv, gpu in cases:
        proof = OUT / name
        proof.mkdir()
        code = r.run(ROOT, COMPILED, proof, argv, mounts=mounts, env=dict(env, **({} if gpu else {'CUDA_VISIBLE_DEVICES': ''})),
                     gpu=gpu, budget_mib=4096, timeout=600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1' if gpu else 'conservative')
        record['arms'].append({'name': name, 'exit_code': code})
        save('result.json', record)
        if code:
            raise RuntimeError('Equal-input diagnostic failed: ' + name)
    record['probe_executable_sha256'] = digest(executable)
    expected = (PRIOR / 'original-activations/moe-083-weights.bin').read_bytes()
    native = (PRIOR / 'native-activations/moe-083-weights.bin').read_bytes()
    if (OUT / 'variant-0-weights.bin').read_bytes() != native:
        raise RuntimeError('Diagnostic native arithmetic does not reproduce the captured native weights')
    expected_picks = (PRIOR / 'original-activations/moe-083-picks.bin').read_bytes()
    variants = []
    for mode in range(6):
        actual = (OUT / ('variant-' + str(mode) + '-weights.bin')).read_bytes()
        picks = (OUT / ('variant-' + str(mode) + '-picks.bin')).read_bytes()
        if len(actual) != 22528 * 4 or picks != expected_picks:
            raise RuntimeError('Diagnostic output shape/selection differs')
        mismatches = [i // 4 for i in range(0, len(actual), 4) if actual[i:i+4] != expected[i:i+4]]
        variants.append({'variant': mode, 'weights_sha256': hashlib.sha256(actual).hexdigest(),
                         'exact': not mismatches, 'mismatching_weights': len(mismatches),
                         'first_weight_mismatch': mismatches[0] if mismatches else None})
    save('variant-comparison.json', {'variants': variants,
                                    'scope': 'Diagnostic alternatives, not a production correction or acceptance'})
    record['variants'] = variants
    record['native_capture_reproduced'] = True
    record['original_capture_reproduced'] = True
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    try:
        o.check_lease(fd, ROOT / 'coordination/gpu.lock')
        after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
        save('reference-after.json', after)
        if after['State']['Running'] or after['State']['Pid']:
            raise RuntimeError('Reference running state changed')
        if before:
            for key in ('Config', 'HostConfig', 'Image', 'Id'):
                if before[key] != after[key]:
                    raise RuntimeError('Reference changed: ' + key)
            canonical = lambda values: sorted(json.dumps(v, sort_keys=True, separators=(',', ':')) for v in values)
            if canonical(before['Mounts']) != canonical(after['Mounts']):
                raise RuntimeError('Reference mounts changed')
        if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU clients remain')
        record.update(reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
        record['exit_code'] = 125
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
