# SPDX-License-Identifier: MIT
"""Fresh leased ARM64/SM121 auxiliary-cache/round SDK; retained numerical kernels, no GPU forward."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--capsule', required=True)
parser.add_argument('--attempt', required=True)
args = parser.parse_args()
if args.attempt != 'native-qwen-dynamic-head-build-r1' or len(args.capsule) != 16 or any(c not in '0123456789abcdef' for c in args.capsule):
    parser.error('Expected owned current-path build attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT/'capsules'/args.capsule
SOURCE = ROOT/'builds/native-qwen-dynamic-build-r1/source'
ARCHIVES = ROOT/'builds/native-qwen-dynamic-build-r1/cuda'
SDK = ROOT/'builds/native-qwen-cycle-model-build-r2/cuda'
OUT = ROOT/'evidence'/args.attempt
BUILD = ROOT/'builds'/args.attempt
COMPILED = BUILD/'source'
OUT.mkdir(exist_ok=False)
metadata = module('current_path_sources', CAP/'tools/tensorfold-v061/qwen-dynamic-head-build-sources.py')
o = module('current_path_observer', SOURCE/'tools/spark-run.py')
r = module('current_path_runner', SOURCE/'tools/spark-container.py')
record = dict(scope=__doc__, started_ns=time.time_ns(), supervisor=o.identity(os.getpid()),
              capsule=str(CAP), exit_code=125, errors=[], arms=[], gpu_model_forward=False,
              gpu_devices_exposed=False, candidate_built=False, complete_model_qualified=False,
              algorithmic_parity_accepted=False, performance_accepted=False, timings_usable=False)
sources = [CAP, SOURCE]
artifacts = {}
before = None
acquired = False
fd = os.open(ROOT/'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def save(name, value):
    (OUT/name).write_text(json.dumps(value, indent=2)+'\n')


def preserved():
    for source in sources:
        manifest = json.loads((source/'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(source/name) != expected:
                raise RuntimeError('Frozen source changed: '+str(source/name))
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    for name, expected in artifacts.items():
        if digest(Path(name)) != expected:
            raise RuntimeError('Qualified artifact changed: '+name)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT/'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    if os.uname().machine != 'aarch64' or os.environ.get('SSH_CONNECTION', '').split()[2] != '192.168.5.158':
        raise RuntimeError('Expected dedicated .158 AArch64 SSH host')
    previous_path = ROOT/'evidence/native-qwen-dynamic-build-r1/result.json'
    previous_sha = '9640025aa341ce62ceba305dd6fb60317f811e8698e62b2e7f3ed6bec397a183'
    if digest(previous_path) != previous_sha:
        raise RuntimeError('Qualified SDK receipt changed')
    previous = json.loads(previous_path.read_text())
    identity = o.identity(previous['supervisor']['pid'])
    if previous['exit_code'] or not previous.get('ended_ns') or (identity and identity['start_ticks'] == previous['supervisor']['start_ticks']):
        raise RuntimeError('Previous SDK did not retire successfully')
    for key in ('candidate_built', 'linked_bench', 'sources_and_artifacts_preserved',
                'reference_stopped', 'reference_configuration_preserved', 'gpu_free'):
        if previous.get(key) is not True:
            raise RuntimeError('Previous SDK gate missing: '+key)
    if previous['numerical_units_recompiled'] != 0 or previous['focused_arm64_tests_per_configuration'] != 29 or previous['compiled_c17_units'] != 13:
        raise RuntimeError('Previous numerical/ownership scope differs')
    if digest(SOURCE/'source-manifest.json') != metadata.BASELINE_MANIFEST_SHA256:
        raise RuntimeError('Qualified source manifest differs')
    artifacts[str(previous_path)] = previous_sha
    artifacts.update({str(ARCHIVES/name): h for name, h in previous['candidate_artifacts_sha256'].items()})
    union = {}
    for capsule in metadata.SOURCE_CAPSULES:
        if len(capsule) != 16 or any(c not in '0123456789abcdef' for c in capsule):
            raise RuntimeError('Invalid declared source capsule')
        path = ROOT/'capsules'/capsule
        manifest = json.loads((path/'source-manifest.json').read_text())
        if hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:16] != capsule:
            raise RuntimeError('Source capsule identity differs')
        if union.keys() & manifest.keys():
            raise RuntimeError('Duplicate delta source')
        union.update(manifest)
        sources.append(path)
    if union != metadata.SOURCE_DELTA:
        raise RuntimeError('Current complete declared delta differs')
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
    for path in sources[2:]:
        for name, expected in json.loads((path/'source-manifest.json').read_text()).items():
            target = COMPILED/name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((path/name).read_bytes())
            manifest[name] = expected
    # Controller/builder sources are frozen and mounted separately, not used
    # to conceal undeclared production changes in the compiled source tree.
    (COMPILED/'source-manifest.json').write_text(json.dumps(manifest, sort_keys=True, indent=2)+'\n')
    sources.append(COMPILED)
    if digest(COMPILED/'source-manifest.json') != metadata.EXPECTED_MANIFEST_SHA256 or len(manifest) != metadata.EXPECTED_SOURCE_COUNT:
        raise RuntimeError('Expected complete source manifest differs')
    record['production_source_checkpoint'] = metadata.SOURCE_CHECKPOINT
    changed = sorted(n for n in union if n in baseline and union[n] != baseline[n])
    added = sorted(n for n in union if n not in baseline)
    record.update(source_changes=changed, source_additions=added, compiled_source=str(COMPILED),
                  compiled_source_manifest_sha256=digest(COMPILED/'source-manifest.json'),
                  retained_artifacts_sha256=dict(artifacts))
    targets = metadata.HOST_TARGETS
    pattern = '^('+'|'.join(metadata.HOST_TESTS)+')$'
    if len(targets) != 29 or len(metadata.HOST_TESTS) != 29:
        raise RuntimeError('Focused ownership matrix differs')
    arms = []
    for mode, sanitizer in [('release', 'OFF'), ('san', 'ON')]:
        build = BUILD/mode
        calls = [['cmake', '-S', str(COMPILED), '-B', str(build), '-DLIE_CORE_ONLY=ON',
                  '-DLIE_CUDA_KERNELS=OFF', '-DBUILD_TESTING=ON',
                  '-DCMAKE_BUILD_TYPE='+('Debug' if sanitizer == 'ON' else 'Release'), '-DLIE_SANITIZERS='+sanitizer],
                 ['cmake', '--build', str(build), '--parallel', '2', '--target']+targets,
                 ['ctest', '--test-dir', str(build), '--output-on-failure', '-R', pattern]]
        body = ('import json,subprocess,sys\ncommands='+repr(calls)+
                '\nfor argv in commands:\n r=subprocess.run(argv)\n print(json.dumps({"argv":argv,"exit_code":r.returncode}),flush=True)\n if r.returncode:sys.exit(r.returncode)\n')
        arms.append(('cpu-'+mode, ['python3', '-B', '-c', body]))
    arms.append(('sdk-current-dynamic', ['python3', '-B', str(CAP/'tools/tensorfold-v061/build-qwen-dynamic-head-sdk.py'),
                 '--source', str(COMPILED), '--sdk', str(SDK), '--archive-base', str(ARCHIVES), '--output', str(BUILD/'cuda')]))
    mounts = [(str(x), str(x), False) for x in sources+[SDK, ARCHIVES]]
    mounts += [(str(x), str(x), True) for x in (BUILD, OUT)]
    for name, argv in arms:
        dest = OUT/name
        dest.mkdir()
        record['arms'].append(dict(name=name, argv=argv, exit_code=None))
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts,
                     env=dict(LC_ALL='C', PYTHONDONTWRITEBYTECODE='1', CUDA_VISIBLE_DEVICES='',
                              ASAN_OPTIONS='detect_leaks=1:halt_on_error=1', UBSAN_OPTIONS='halt_on_error=1:print_stacktrace=1'),
                     gpu=False, budget_mib=8192, timeout=3600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned build/fixture arm failed: '+name)
    candidates = json.loads((BUILD/'cuda/artifacts.json').read_text())
    summary = json.loads((BUILD/'cuda/summary.json').read_text())
    record.update(candidate_artifacts_sha256=candidates, build_summary=summary)
    save('build-commands.json', json.loads((BUILD/'cuda/commands.json').read_text()))
    save('archive-members.json', json.loads((BUILD/'cuda/members.json').read_text()))
    artifacts.update({str(BUILD/'cuda'/name): h for name, h in candidates.items()})
    if summary['numerical_units_recompiled'] != 0 or summary['compiled_c17_units'] != 13 or not summary['current_bench_object_replaced'] or not summary['linked_bench']:
        raise RuntimeError('Current C17/numerical/benchmark scope differs')
    record.update(focused_arm64_tests_per_configuration=29, candidate_built=True,
                  numerical_units_recompiled=0, compiled_c17_units=summary['compiled_c17_units'],
                  linked_bench=True, exit_code=0)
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
print(json.dumps({k: record[k] for k in ('scope', 'exit_code', 'errors', 'arms', 'candidate_built')}, sort_keys=True), flush=True)
raise SystemExit(record['exit_code'])
