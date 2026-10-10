# SPDX-License-Identifier: MIT
"""Qualify current ARM64 CPU fixtures against the unchanged completed CUDA SDK."""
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
if a.attempt != 'native-qwen-cycle-model-cpu-r1' or len(a.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the owned CPU qualification attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
SDK = ROOT / 'evidence/native-qwen-cycle-model-build-r2'
COMPILED = ROOT / 'builds/native-qwen-cycle-model-build-r2/source'
CUDA = ROOT / 'builds/native-qwen-cycle-model-build-r2/cuda'
BUILD = ROOT / 'builds' / a.attempt
TEST_SOURCE = BUILD / 'source'
OUT = ROOT / 'evidence' / a.attempt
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


o = module('cycle_model_cpu_observer', COMPILED / 'tools/spark-run.py')
r = module('cycle_model_cpu_runner', COMPILED / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'gpu_model_forward': False, 'gpu_devices_exposed': False,
          'complete_conversion_accepted': False, 'complete_model_qualified': False,
          'performance_accepted': False}
sources = [CAP, COMPILED]
artifacts = {}
acquired = False
before = None
targets = ['test-linear-cycle', 'test-cuda-state-owner', 'test-qwen-graph-owner',
           'test-qwen-session-owner', 'test-generation', 'test-cuda-generation-owner',
           'test-cuda-bench-owner', 'test-gdn-cycle', 'test-linear-layer']
test_pattern = '^(linear-cycle-owner-cpu|gdn-cycle-owner-cpu|cuda-bench-owner-cpu|cuda-generation-owner-cpu|reactive-generation-cpu|qwen-session-owner-cpu|qwen-graph-owner-cpu|cuda-state-owner-cpu|linear-layer-contract-cpu)$'


def preserved():
    for root in sources:
        manifest = json.loads((root / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(root / name) != h:
                raise RuntimeError('Frozen source changed: ' + str(root / name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    for name, h in artifacts.items():
        if digest(Path(name)) != h:
            raise RuntimeError('Frozen artifact changed: ' + name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease changed')
    previous = json.loads((SDK / 'result.json').read_text())
    identity = o.identity(previous['supervisor']['pid'])
    if not previous.get('ended_ns') or (identity and identity['start_ticks'] == previous['supervisor']['start_ticks']):
        raise RuntimeError('Previous SDK supervisor not retired')
    if not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
        raise RuntimeError('Previous SDK postflight incomplete')
    if [(x['name'], x['exit_code']) for x in previous['arms'][:2]] != [('sdk-configure', 0), ('sdk-build', 0)]:
        raise RuntimeError('Complete CUDA SDK was not built')
    if len(previous['arms']) != 3 or previous['arms'][2]['name'] != 'cpu-integration' or previous['arms'][2]['exit_code'] not in (0, 8):
        raise RuntimeError('Previous CPU fixture scope differs')
    manifest = json.loads((COMPILED / 'source-manifest.json').read_text())
    if digest(COMPILED / 'source-manifest.json') != previous['compiled_source_manifest_sha256']:
        raise RuntimeError('CUDA SDK source binding differs')
    record.update(sdk_result_sha256=digest(SDK / 'result.json'),
                  sdk_compiled_source_manifest_sha256=previous['compiled_source_manifest_sha256'],
                  previous_cpu_exit_code=previous['arms'][2]['exit_code'])
    sources += [Path(x) for x in previous['source_files_verified'] if Path(x) not in sources]
    artifacts.update(previous['retained_artifacts_sha256'])
    sdk_artifacts = {str(path): digest(path) for path in CUDA.iterdir() if path.is_file() and (
        path.suffix == '.a' or path.name in ['synapse-lie-bench', *targets])}
    if str(CUDA / 'synapse-lie-bench') not in sdk_artifacts or any(str(CUDA / name) not in sdk_artifacts for name in targets):
        raise RuntimeError('Completed SDK/fixture artifacts missing')
    for name, h in previous.get('candidate_artifacts_sha256', {}).items():
        if sdk_artifacts.get(str(CUDA / name)) != h:
            raise RuntimeError('Previously bound SDK artifact changed')
    artifacts.update(sdk_artifacts)
    record['native_sdk_artifacts_sha256'] = sdk_artifacts
    preserved()
    if o.reference_processes():
        raise RuntimeError('Reference active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU occupied')
    BUILD.mkdir(exist_ok=False)
    shutil.copytree(COMPILED, TEST_SOURCE)
    changed = 'tests/test_qwen_graph_owner.c'
    manifest[changed] = digest(CAP / changed)
    (TEST_SOURCE / changed).write_bytes((CAP / changed).read_bytes())
    (TEST_SOURCE / 'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2) + '\n')
    record.update(fixture_source=str(TEST_SOURCE), fixture_delta=[changed], numerical_runtime_changed=False,
                  fixture_source_manifest_sha256=digest(TEST_SOURCE / 'source-manifest.json'))
    sources.append(TEST_SOURCE)
    preserved()
    mounts = [(str(x), str(x), False) for x in sources]
    mounts += [(str(x), str(x), True) for x in (BUILD, OUT)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
           'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    for label, sanitizer in (('release', False), ('asan', True)):
        cpu = BUILD / label
        configure = ['cmake', '-S', str(TEST_SOURCE), '-B', str(cpu), '-DLIE_CORE_ONLY=ON',
                     '-DLIE_TARGET_PLATFORM=dgx-spark', '-DLIE_CUDA_KERNELS=OFF', '-DBUILD_TESTING=ON',
                     '-DCMAKE_BUILD_TYPE=Debug' if sanitizer else '-DCMAKE_BUILD_TYPE=Release']
        if sanitizer:
            configure += ['-DCMAKE_C_FLAGS=-fsanitize=address,undefined -fno-omit-frame-pointer',
                          '-DCMAKE_EXE_LINKER_FLAGS=-fsanitize=address,undefined']
        for name, argv in ((label + '-configure', configure),
                           (label + '-build', ['cmake', '--build', str(cpu), '--parallel', '2', '--target', *targets]),
                           (label + '-ctest', ['ctest', '--test-dir', str(cpu), '--output-on-failure', '-R', test_pattern])):
            dest = OUT / name
            dest.mkdir()
            record['arms'].append({'name': name, 'argv': argv, 'exit_code': None})
            save('result.json', record)
            code = r.run(ROOT, COMPILED, dest, argv, mounts=mounts, env=env, gpu=False,
                         budget_mib=8192, timeout=1800, lease_fd=fd,
                         thermal_profile='fan-controller-firmware-margin-v1')
            record['arms'][-1]['exit_code'] = code
            save('result.json', record)
            if code:
                raise RuntimeError('Owned ARM64 fixture arm failed: ' + name)
        artifacts.update({str(cpu / name): digest(cpu / name) for name in targets})
    record.update(retained_artifacts_sha256=artifacts, focused_tests_per_configuration=9,
                  cpu_configurations=['ARM64 GCC Release', 'ARM64 GCC ASan/UBSan/LSan'], exit_code=0)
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
                for key in ('Id', 'Image', 'Config', 'HostConfig'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed')
                canonical = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
                if canonical(before['Mounts']) != canonical(after['Mounts']):
                    raise RuntimeError('Reference mounts changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU occupied after run')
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
