# SPDX-License-Identifier: MIT
"""Private original-output-slice SDK delta and ARM64 fixtures; no GPU forward."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
if a.attempt != 'native-output-slices-build-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected owned output-slices build attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
SOURCE = ROOT / 'builds/native-qwen-cycle-model-build-r2/source'
SDK = ROOT / 'builds/native-qwen-cycle-model-build-r2/cuda'
OUT = ROOT / 'evidence' / a.attempt
BUILD = ROOT / 'builds' / a.attempt
COMPILED = BUILD / 'source'
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('output_slices_observer', SOURCE / 'tools/spark-run.py')
r = module('output_slices_runner', SOURCE / 'tools/spark-container.py')
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'gpu_model_forward': False, 'gpu_devices_exposed': False,
          'algorithmic_parity_accepted': False, 'complete_model_qualified': False,
          'performance_accepted': False}
sources = [CAP, SOURCE]
artifacts = {}
before = None
acquired = False
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def preserved():
    for root in sources:
        manifest = json.loads((root / 'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(root / name) != expected:
                raise RuntimeError('Frozen source changed: ' + str(root / name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    for name, expected in artifacts.items():
        if digest(Path(name)) != expected:
            raise RuntimeError('Qualified artifact changed: ' + name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for attempt, expected in [
        ('native-qwen-cycle-model-build-r2', '5e579420d0bdc3c978ec38b8ca245d7f28385ad44ed05a40b95d4653cba2d14a'),
        ('native-qwen-cycle-performance-r2', '575ee95fc219052d96c6fe04862303c2161bf5df937d2f3c6413d2e466068a1f')]:
        path = ROOT / 'evidence' / attempt / 'result.json'
        if digest(path) != expected:
            raise RuntimeError('Retained predecessor receipt changed')
        previous = json.loads(path.read_text())
        identity = o.identity(previous['supervisor']['pid'])
        if previous['exit_code'] or not previous.get('ended_ns') or (identity and identity['start_ticks'] == previous['supervisor']['start_ticks']):
            raise RuntimeError('Predecessor did not retire successfully')
        if not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
            raise RuntimeError('Predecessor postflight is incomplete')
        artifacts[str(path)] = expected
        if attempt.endswith('build-r2'):
            artifacts.update({str(SDK / name): h for name, h in previous['candidate_artifacts_sha256'].items()})
    if digest(SOURCE / 'source-manifest.json') != 'f5e67c148dcb45649cfe33c0f8a266aae1da84a533c329ac3649e325330e3c8a':
        raise RuntimeError('SDK source manifest differs')
    preserved()
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    BUILD.mkdir(exist_ok=False)
    shutil.copytree(SOURCE, COMPILED)
    baseline = json.loads((SOURCE / 'source-manifest.json').read_text())
    manifest = dict(baseline)
    delta = json.loads((CAP / 'source-manifest.json').read_text())
    for name, h in delta.items():
        target = COMPILED / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((CAP / name).read_bytes())
        manifest[name] = h
    expected_changes = ['include/lie/cuda_attn_block.h', 'include/lie/cuda_linear_cycle.h',
                        'kernels/cuda/attn_check.cu', 'src/cuda_attn_block.c',
                        'src/cuda_attn_block_contract.c', 'src/cuda_attn_layer_contract.c',
                        'src/cuda_linear_cycle.c', 'src/cuda_linear_cycle_contract.c',
                        'src/cuda_qwen_graph.c', 'src/cuda_qwen_graph_contract.c',
                        'src/cuda_qwen_graph_internal.h']
    changed = sorted(name for name in baseline if name.startswith(('src/', 'include/', 'kernels/'))
                     and manifest[name] != baseline[name])
    added = sorted(name for name in manifest if name not in baseline and name.startswith(('src/', 'include/', 'kernels/')))
    if changed != expected_changes or added != ['src/cuda_output_projection.h']:
        raise RuntimeError('Unexpected production source delta')
    (COMPILED / 'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    sources.append(COMPILED)
    record.update(production_changes=changed, production_additions=added,
                  compiled_source=str(COMPILED), compiled_source_manifest_sha256=digest(COMPILED / 'source-manifest.json'),
                  retained_artifacts_sha256=artifacts)
    targets = ['test-linear-cycle', 'test-attn-block', 'test-attn-layer', 'test-qwen-graph-owner',
               'test-qwen-session-owner', 'test-cuda-generation-owner', 'test-cuda-bench-owner']
    pattern = '^(linear-cycle-owner-cpu|attn-block-contract-cpu|attn-layer-contract-cpu|qwen-graph-owner-cpu|qwen-session-owner-cpu|cuda-generation-owner-cpu|cuda-bench-owner-cpu)$'
    arms = []
    for mode, sanitizer in [('release', 'OFF'), ('san', 'ON')]:
        b = BUILD / mode
        commands = [
            ['cmake', '-S', str(COMPILED), '-B', str(b), '-DLIE_CORE_ONLY=ON', '-DLIE_CUDA_KERNELS=OFF',
             '-DBUILD_TESTING=ON', '-DCMAKE_BUILD_TYPE=' + ('Debug' if sanitizer == 'ON' else 'Release'), '-DLIE_SANITIZERS=' + sanitizer],
            ['cmake', '--build', str(b), '--parallel', '2', '--target'] + targets,
            ['ctest', '--test-dir', str(b), '--output-on-failure', '-R', pattern]]
        body = ('import json,subprocess,sys\ncommands=' + repr(commands) +
                '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"command":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        arms.append(('cpu-' + mode, ['python3', '-B', '-c', body]))
    arms.append(('sdk-delta', ['python3', '-B', str(CAP / 'tools/tensorfold-v061/build-output-slices.py'),
                               '--source', str(COMPILED), '--sdk', str(SDK), '--output', str(BUILD / 'cuda')]))
    mounts = [(str(x), str(x), False) for x in (CAP, SOURCE, SDK)] + [(str(x), str(x), True) for x in (BUILD, OUT)]
    for name, argv in arms:
        dest = OUT / name
        dest.mkdir()
        record['arms'].append({'name': name, 'argv': argv, 'exit_code': None})
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts,
                     env={'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
                          'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1'},
                     gpu=False, budget_mib=8192, timeout=3600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned build/fixture arm failed: ' + name)
    record['candidate_artifacts_sha256'] = json.loads((BUILD / 'cuda/artifacts.json').read_text())
    save('build-commands.json', json.loads((BUILD / 'cuda/commands.json').read_text()))
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT / 'coordination/gpu.lock')
            preserved()
            after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
                raise RuntimeError('Reference state changed')
            if before:
                for key in ('Id', 'Image', 'Config', 'HostConfig', 'Mounts'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU occupied at postflight')
            record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                          reference_configuration_preserved=True, gpu_free=True)
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
