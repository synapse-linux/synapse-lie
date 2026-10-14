# SPDX-License-Identifier: MIT
"""Build selected original multi graph and qualify ARM64 ownership; no GPU/model forward."""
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
if a.attempt != 'native-qwen-multi-graph-build-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected owned multi graph build attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/a.capsule
SOURCE = ROOT/'builds/native-attn-multi-equal-input-r5/source'
ARCHIVE_BASE = ROOT/'builds/native-attn-multi-equal-input-r5/cuda'
SDK = ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'
OUT = ROOT/'evidence'/a.attempt
BUILD = ROOT/'builds'/a.attempt
COMPILED = BUILD/'source'
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


o = module('multi_graph_observer', SOURCE/'tools/spark-run.py')
r = module('multi_graph_runner', SOURCE/'tools/spark-container.py')
record = dict(scope=__doc__, started_ns=time.time_ns(), supervisor=o.identity(os.getpid()),
    capsule=str(CAP), exit_code=125, errors=[], arms=[], gpu_model_forward=False,
    gpu_devices_exposed=False, selected_model_integration=True, complete_model_qualified=False,
    algorithmic_parity_accepted=False, performance_accepted=False, timings_usable=False)
sources = [CAP, SOURCE]
artifacts = {}
before = None
acquired = False
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def preserved():
    for root in sources:
        manifest = json.loads((root/'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(root/name) != expected:
                raise RuntimeError('Frozen source changed: '+str(root/name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    for name, expected in artifacts.items():
        if digest(Path(name)) != expected:
            raise RuntimeError('Qualified artifact changed: '+name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    previous_path = ROOT/'evidence/native-attn-multi-equal-input-r5/result.json'
    previous_sha = '6a2b652fe38b29f4c675f49003d1de85349875521874ab414af118cc5d0dc6b0'
    if digest(previous_path) != previous_sha:
        raise RuntimeError('Retained numerical qualification receipt changed')
    previous = json.loads(previous_path.read_text())
    identity = o.identity(previous['supervisor']['pid'])
    if previous['exit_code'] or not previous.get('ended_ns') or (identity and identity['start_ticks'] == previous['supervisor']['start_ticks']):
        raise RuntimeError('Numerical predecessor did not retire successfully')
    if not previous['gpu_operator_qualified'] or previous['ordinary_controls'] != 13:
        raise RuntimeError('Original multi numerical gate differs')
    if not all(previous.get(k) is True for k in ('sources_and_artifacts_preserved', 'reference_stopped', 'reference_configuration_preserved', 'gpu_free')):
        raise RuntimeError('Numerical predecessor postflight incomplete')
    artifacts[str(previous_path)] = previous_sha
    artifacts.update(previous['retained_artifacts_sha256'])
    artifacts.update({str(ARCHIVE_BASE/name): h for name, h in previous['candidate_artifacts_sha256'].items()})
    for source in previous['source_files_verified']:
        if Path(source) not in sources:
            sources.append(Path(source))
    if digest(SOURCE/'source-manifest.json') != '48c6bb982f133c6916d8f1304de077cff4a8bd6763ca32791a5e676f155c758c':
        raise RuntimeError('Qualified source manifest differs')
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
    baseline = json.loads((SOURCE/'source-manifest.json').read_text())
    manifest = dict(baseline)
    delta = json.loads((CAP/'source-manifest.json').read_text())
    for name, h in delta.items():
        target = COMPILED/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((CAP/name).read_bytes())
        manifest[name] = h
    changed = sorted(name for name in baseline if name.startswith(('src/', 'include/', 'kernels/')) and manifest[name] != baseline[name])
    added = sorted(name for name in manifest if name not in baseline and name.startswith(('src/', 'include/', 'kernels/')))
    expected_changed = sorted([
        'include/lie/cuda_attn_block.h', 'include/lie/cuda_attn_layer.h', 'include/lie/cuda_attn_multi.h',
        'include/lie/cuda_qwen_graph.h', 'src/cuda_attn_internal.h', 'src/cuda_attn_layer_contract.c',
        'src/cuda_attn_multi_contract.c', 'src/cuda_attn_multi_internal.h', 'src/cuda_qwen_graph.c',
        'src/cuda_qwen_graph_contract.c', 'src/cuda_qwen_graph_internal.h', 'src/cuda_qwen_session.c'])
    expected_added = sorted(['src/cuda_attn_block_multi.c', 'src/cuda_attn_block_multi_contract.c',
                             'src/cuda_attn_layer_multi.c', 'src/cuda_qwen_graph_tables.c'])
    if changed != expected_changed or added != expected_added:
        raise RuntimeError('Unexpected C17-only production delta')
    (COMPILED/'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
    sources.append(COMPILED)
    record.update(production_changes=changed, production_additions=added, compiled_source=str(COMPILED),
        compiled_source_manifest_sha256=digest(COMPILED/'source-manifest.json'), retained_artifacts_sha256=dict(artifacts))
    targets = ['test-qwen-graph-owner', 'test-qwen-session-owner', 'test-row-tables',
               'test-attn-multi-composition', 'test-attn-multi', 'test-attn-layer', 'test-attn-block',
               'test-cuda-bench-owner', 'test-cuda-generation-owner']
    pattern = ('^(qwen-(graph|session)-owner-cpu|cuda-(bench|generation)-owner-cpu|row-tables-contract-cpu|'
               '(attn-multi-composition|attn-multi|attn-layer|attn-block)-contract-cpu)$')
    arms = []
    for mode, sanitizer in [('release', 'OFF'), ('san', 'ON')]:
        b = BUILD/mode
        commands = [
            ['cmake', '-S', str(COMPILED), '-B', str(b), '-DLIE_CORE_ONLY=ON', '-DLIE_CUDA_KERNELS=OFF',
             '-DBUILD_TESTING=ON', '-DCMAKE_BUILD_TYPE='+('Debug' if sanitizer == 'ON' else 'Release'), '-DLIE_SANITIZERS='+sanitizer],
            ['cmake', '--build', str(b), '--parallel', '2', '--target']+targets,
            ['ctest', '--test-dir', str(b), '--output-on-failure', '-R', pattern]]
        body = ('import json,subprocess,sys\ncommands='+repr(commands)+
                '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"argv":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        arms.append(('cpu-'+mode, ['python3', '-B', '-c', body]))
    arms.append(('sdk-delta', ['python3', '-B', str(CAP/'tools/tensorfold-v061/build-qwen-multi-graph-sdk.py'),
        '--source', str(COMPILED), '--sdk', str(SDK), '--archive-base', str(ARCHIVE_BASE), '--output', str(BUILD/'cuda')]))
    mounts = [(str(x), str(x), False) for x in sources+[SDK, ARCHIVE_BASE]]
    mounts += [(str(x), str(x), True) for x in (BUILD, OUT)]
    for name, argv in arms:
        dest = OUT/name
        dest.mkdir()
        record['arms'].append(dict(name=name, argv=argv, exit_code=None))
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts,
            env=dict(LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
                     ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1'),
            gpu=False, budget_mib=8192, timeout=3600, lease_fd=fd, thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned build/fixture arm failed: '+name)
    candidates = json.loads((BUILD/'cuda/artifacts.json').read_text())
    record['candidate_artifacts_sha256'] = candidates
    save('build-commands.json', json.loads((BUILD/'cuda/commands.json').read_text()))
    save('archive-members.json', json.loads((BUILD/'cuda/members.json').read_text()))
    artifacts.update({str(BUILD/'cuda'/name): h for name, h in candidates.items()})
    unchanged = sorted(p.name for p in ARCHIVE_BASE.glob('*.a') if digest(p) == digest(BUILD/'cuda'/p.name))
    changed_archives = sorted(p.name for p in ARCHIVE_BASE.glob('*.a') if p.name not in unchanged)
    expected = sorted('lib'+x+'.a' for x in ('lie_cuda_attn_multi_contract', 'lie_cuda_attn_block_contract',
        'lie_cuda_attn_block', 'lie_cuda_attn_layer_contract', 'lie_cuda_attn_layer', 'lie_cuda_qwen_graph_contract',
        'lie_cuda_qwen_graph', 'lie_cuda_qwen_session'))
    if changed_archives != expected or len(unchanged) != 74 or len(candidates) != 83:
        raise RuntimeError('C17 SDK archive delta differs')
    record.update(unchanged_archives=unchanged, changed_archives=changed_archives,
        focused_arm64_tests_per_configuration=9, candidate_built=True, numerical_units_recompiled=0,
        compiled_production_units=9, linked_bench=True, exit_code=0)
except BaseException as error:
    record['errors'].append(dict(type=type(error).__name__, message=str(error)))
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT/'coordination/gpu.lock')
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
                raise RuntimeError('GPU occupied at postflight')
            record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                          reference_configuration_preserved=True, gpu_free=True)
        except BaseException as error:
            record['exit_code'] = 125
            record['errors'].append(dict(phase='postflight', type=type(error).__name__, message=str(error)))
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
