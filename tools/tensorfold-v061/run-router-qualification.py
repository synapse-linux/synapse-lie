# SPDX-License-Identifier: MIT
"""Qualify the original router arithmetic restoration under the dedicated .158 lease."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import shutil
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
          'exit_code': 125, 'errors': [], 'arms': [], 'production_files_changed': 1,
          'scope': 'Original router PTX restoration: focused CPU/sanitizer contracts, actual-input exact GPU selection and synthetic MoE/guards; no full-model or performance acceptance'}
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
    SOURCE = BUILD / 'source'
    shutil.copytree(COMPILED, SOURCE)
    updated = CAP / 'kernels/cuda/moe.cu'
    (SOURCE / 'kernels/cuda/moe.cu').write_bytes(updated.read_bytes())
    original_manifest = json.loads((COMPILED / 'source-manifest.json').read_text())
    runtime = [name for name in original_manifest if name.startswith(('src/', 'include/', 'kernels/')) or name in ('CMakeLists.txt', 'tools/cuda-bench.c')]
    changed = [name for name in runtime if digest(SOURCE / name) != original_manifest[name]]
    if len(runtime) != 179 or changed != ['kernels/cuda/moe.cu']:
        raise RuntimeError('Changes extend beyond the original router arithmetic')
    record['runtime_changes'] = changed
    record['production_files_verified'] = len(runtime)
    manifest = dict(original_manifest)
    manifest['kernels/cuda/moe.cu'] = digest(updated)
    (SOURCE / 'source-manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    record['compiled_source'] = str(SOURCE)
    record['compiled_source_manifest_sha256'] = digest(SOURCE / 'source-manifest.json')
    mounts.append((str(SOURCE), str(SOURCE), False))
    for mode, sanitizer in (('Debug', False), ('Release', False), ('Debug-ASAN', True)):
        directory = BUILD / ('cpu-' + mode.lower())
        commands = [
            ['cmake', '-S', str(SOURCE), '-B', str(directory), '-DLIE_CORE_ONLY=ON', '-DLIE_TARGET_PLATFORM=dgx-spark', '-DBUILD_TESTING=ON', '-DCMAKE_BUILD_TYPE=' + ('Debug' if sanitizer else mode), '-DLIE_SANITIZERS=' + ('ON' if sanitizer else 'OFF')],
            ['cmake', '--build', str(directory), '--parallel', '2', '--target', 'test-linear-layer', 'test-attn-layer', 'test-qwen-graph-owner', 'test-moe', 'test-expert4', 'test-round', 'test-flow', 'test-generation'],
            ['ctest', '--test-dir', str(directory), '--output-on-failure', '-R', '^(linear-layer-contract-cpu|attn-layer-contract-cpu|qwen-graph-owner-cpu|moe-contract-cpu|expert4-synthetic|reactive-round-cpu|reactive-flow|reactive-generation-cpu)$']]
        script = 'import json,subprocess,sys\ncommands=' + repr(commands) + '\nfor argv in commands:\n code=subprocess.run(argv).returncode\n print(json.dumps({"command":argv,"exit_code":code}),flush=True)\n if code:sys.exit(code)\n'
        proof = OUT / ('cpu-' + mode.lower());proof.mkdir()
        code = r.run(ROOT, COMPILED, proof, ['python3', '-B', '-c', script], mounts=mounts, env=dict(env, CUDA_VISIBLE_DEVICES='', ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1'), gpu=False, budget_mib=4096, timeout=1800, lease_fd=fd)
        record['arms'].append({'name': proof.name, 'exit_code': code});save('result.json', record)
        if code:raise RuntimeError('Focused CPU qualification failed: ' + mode)
    CUDA = BUILD / 'cuda'
    commands = [
        ['cmake', '-S', str(SOURCE), '-B', str(CUDA), '-DLIE_CORE_ONLY=ON', '-DLIE_TARGET_PLATFORM=dgx-spark', '-DLIE_CUDA_KERNELS=ON', '-DCMAKE_CUDA_ARCHITECTURES=121', '-DBUILD_TESTING=ON', '-DCMAKE_BUILD_TYPE=Release'],
        ['cmake', '--build', str(CUDA), '--parallel', '2', '--target', 'synapse-lie-bench', 'test-cuda-forward-capture', 'test-cuda-layer-guards', 'test-cuda-qsa-score', 'test-cuda-moe']]
    script = 'import json,subprocess,sys\ncommands=' + repr(commands) + '\nfor argv in commands:\n code=subprocess.run(argv).returncode\n print(json.dumps({"command":argv,"exit_code":code}),flush=True)\n if code:sys.exit(code)\n'
    proof = OUT / 'cuda-build';proof.mkdir()
    code = r.run(ROOT, COMPILED, proof, ['python3', '-B', '-c', script], mounts=mounts, env=dict(env, CUDA_VISIBLE_DEVICES=''), gpu=False, budget_mib=6144, timeout=3600, lease_fd=fd)
    record['arms'].append({'name': proof.name, 'exit_code': code});save('result.json', record)
    if code:raise RuntimeError('CUDA qualification build failed')
    body = """from pathlib import Path
import shlex,subprocess,sys
source=Path(SOURCE_VALUE);cap=Path(CAP_VALUE);qualified=Path(CUDA_VALUE);out=Path(BUILD_VALUE)
def expanded(items):
    for item in items:
        if item.startswith('@'):yield from expanded(shlex.split((qualified/item[1:]).read_text()))
        else:yield item
old=list(expanded(shlex.split((qualified/'CMakeFiles/synapse-lie-bench.dir/link.txt').read_text())))
for mode in ('release','asan'):
    flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if mode=='asan' else []
    obj=out/(mode+'.o');executable=out/('router-equal-input-'+mode)
    argv=['cc','-O2','-std=c17','-UNDEBUG']+flags+['-I'+str(source/'include'),'-I'+str(source/'src'),'-I/usr/local/cuda/include','-c',str(cap/'tests/cuda_router_weights_equal_input.c'),'-o',str(obj)]
    code=subprocess.run(argv).returncode
    if code:sys.exit(code)
    link=[];i=0
    while i<len(old):
        item=old[i]
        if item.startswith('-Wl,--dependency-file='):i+=1;continue
        if item=='-o':link.extend(['-o',str(executable)]);i+=2;continue
        if item=='CMakeFiles/synapse-lie-bench.dir/tools/cuda-bench.c.o':link.append(str(obj))
        elif item.startswith('lib') and item.endswith('.a'):link.append(str(qualified/item))
        elif item.startswith('CMakeFiles/') and item.endswith('.o'):link.append(str(qualified/item))
        else:link.append(item)
        i+=1
    code=subprocess.run(link+flags).returncode
    if code:sys.exit(code)
""".replace('SOURCE_VALUE', repr(str(SOURCE))).replace('CAP_VALUE', repr(str(CAP))).replace('CUDA_VALUE', repr(str(CUDA))).replace('BUILD_VALUE', repr(str(BUILD)))
    proof = OUT / 'equal-input-build';proof.mkdir()
    code = r.run(ROOT, COMPILED, proof, ['python3', '-B', '-c', body], mounts=mounts, env=dict(env, CUDA_VISIBLE_DEVICES=''), gpu=False, budget_mib=4096, timeout=600, lease_fd=fd)
    record['arms'].append({'name': proof.name, 'exit_code': code});save('result.json', record)
    if code:raise RuntimeError('Actual-input fixture build failed')
    command = [str(BUILD / 'router-equal-input-release'), str(PRIOR / 'original-activations')]
    cases = [('synthetic-moe', [str(CUDA / 'test-cuda-moe')]), ('gpu-layer-guards', [str(CUDA / 'test-cuda-layer-guards')]),
             ('actual-input-release', command), ('actual-input-asan', [str(BUILD / 'router-equal-input-asan'), str(PRIOR / 'original-activations')])]
    for tool in ('memcheck', 'initcheck', 'racecheck', 'synccheck'):
        cases.append(('actual-input-' + tool, ['compute-sanitizer', '--tool', tool, '--error-exitcode', '99'] + command))
    for name, argv in cases:
        proof = OUT / name;proof.mkdir()
        code = r.run(ROOT, COMPILED, proof, argv, mounts=mounts, env=dict(env, ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1'), gpu=True, budget_mib=4096, timeout=1800, lease_fd=fd, thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'].append({'name': name, 'exit_code': code});save('result.json', record)
        if code:raise RuntimeError('GPU qualification failed: ' + name)
    record['artifacts_sha256'] = {name: digest(CUDA / name) for name in ('synapse-lie-bench', 'test-cuda-forward-capture', 'test-cuda-layer-guards', 'test-cuda-qsa-score', 'test-cuda-moe')}
    record['actual_weights_compared_per_arm'] = 22528
    record['actual_picks_compared_per_arm'] = 22528
    record['actual_weights_exact'] = True
    record['actual_picks_exact'] = True
    record['reactive_runtime_preserved'] = True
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
