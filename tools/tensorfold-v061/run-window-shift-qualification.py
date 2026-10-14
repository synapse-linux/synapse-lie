# SPDX-License-Identifier: MIT
"""Private original/native GPU window-prefix qualification under fresh .158 lease.

Standalone numerical helper only; selected model and all earlier artifacts stay
unchanged. No installation, tuning, reference restart or foreign signal.
"""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import time

parser = argparse.ArgumentParser(description=__doc__)
for key in ('capsule', 'attempt'):
    parser.add_argument('--' + key, required=True)
args = parser.parse_args()
if args.attempt not in ('native-window-shift-qualification-r1',) or len(args.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in args.capsule):
    parser.error('Expected the known owned build attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / args.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CURRENT = ROOT / 'builds/native-gdn-prefill-restore-r1/source'
IO = ROOT / 'builds/native-gdn-io-build-r1'
TREE = ROOT / 'builds/native-gdn-tree-build-r1'
OUT = ROOT / 'evidence' / args.attempt
BUILD = ROOT / 'builds' / args.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


observer = module('window_shift_observer', SOURCE / 'tools/spark-run.py')
runner = module('window_shift_runner', SOURCE / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': observer.identity(os.getpid()),
          'capsule': str(CAP), 'scope': 'Private original/native GPU window-copy/barrier bytes and capture/guard controls only',
          'production_model_selection': False, 'production_files_changed': 0,
          'gpu_numerical_run': True, 'numerical_qualified': False, 'complete_conversion_accepted': False,
          'performance_accepted': False, 'exit_code': 125, 'errors': [], 'arms': []}
immutable = [CAP, BASE, SOURCE, CURRENT, ROOT / 'capsules/cbd628562405cd9b',
             ROOT / 'capsules/5d28654e6f10704b', ROOT / 'capsules/071816ac0e263ea3',
             ROOT / 'capsules/7ca968784f61c0fd', ROOT / 'capsules/047c6896b0b0fe7f']
artifacts = {}
before = None
acquired = False
immutable += [ROOT / 'capsules/b3ef50cd69789b52', ROOT / 'capsules/0b336fabb198dee2']
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = observer.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for source in immutable:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(source / name) != expected:
                raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    if digest(CURRENT / 'source-manifest.json') != '40f9b3bd1d560a4b61f687732ce1a9e83a3ec87648bfeebdfeef9aa6fd670a9c':
        raise RuntimeError('Qualified selected model source differs')
    gate_path = ROOT / 'evidence/native-gdn-multi-qualification-r2/result.json'
    if digest(gate_path) != 'bad66faf4aed5a202e8a121b310561e18de1f6ccf60220e8627a44d40c5b9c23':
        raise RuntimeError('Frozen complete numerical gate differs')
    gate = json.loads(gate_path.read_text())
    if gate['exit_code'] or not gate['numerical_qualified'] or len(gate['arms']) != 9:
        raise RuntimeError('Frozen complete numerical gate is incomplete')
    artifacts = dict(gate['retained_artifacts_sha256'])
    if len(artifacts) != 33 or artifacts.get(str(IO / 'libgdn-multi.so')) != (
            '2afcc0a477abc6a18429291ab312226eab4a27318c6e27d3bbc2bdffffbc50a5') or artifacts.get(
            str(TREE / 'libgdn-tree.so')) != '790d0d3fdb1f437cfcc6771b909c5f9bd6c5de1eaa1e5fd2c22e8f0954e8fba1':
        raise RuntimeError('Reused qualified numerical libraries differ')
    for name, expected in artifacts.items():
        if digest(Path(name)) != expected:
            raise RuntimeError('Qualified artifact changed: ' + name)
    record['retained_artifacts_sha256'] = artifacts
    for attempt,expected in (('native-gdn-cycle-build-r1', 'a3c47566601926b7b9088cc00a04c3f8cc7dc74a9bbb88b3598af8a5fe2ae7b2'), ('native-gdn-cycle-build-r2', 'aa74c80ef6f97045913cd91e57c72c7405b0234db380c1789f6dadc0270d9d40')):
        path=ROOT/'evidence'/attempt/'result.json'
        if digest(path)!=expected:raise RuntimeError('Previous private SDK gate changed: '+attempt)
        previous=json.loads(path.read_text())
        if previous['exit_code'] or len(previous['arms'])!=11:raise RuntimeError('Previous private SDK gate incomplete')
        for name,h in previous['candidate_artifacts_sha256'].items():
            physical=ROOT/'builds'/attempt/name
            if digest(physical)!=h:raise RuntimeError('Previous private artifact changed: '+name)
            artifacts[str(physical)]=h
    if len(artifacts)!=65:raise RuntimeError('Expected33 qualified plus32 private artifacts')
    record['retained_artifacts_sha256']=artifacts
    if observer.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if observer.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    free = os.statvfs(ROOT)
    record['free_disk_bytes_before'] = free.f_bavail * free.f_frsize
    if record['free_disk_bytes_before'] < 2 * 1024**3:
        raise RuntimeError('Insufficient persistent build space')
    BUILD.mkdir(exist_ok=False)
    mounts = [(str(x), str(x), False) for x in (CAP, BASE, SOURCE)]
    mounts += [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TENSORFOLD_NO_UPDATE_CHECK': '1',
           'MAX_JOBS': '2', 'TRITON_CACHE_DIR': str(BUILD/'cache/triton'), 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1',
           'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    body = '''import json,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);source=Path(SOURCE_VALUE);build=Path(BUILD_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror',
        '-I'+str(cap/'include'),'-I'+str(source/'include')]
commands=[['cc',*common,'-fPIC','-c',str(cap/'src/cuda_window_shift_contract.c'),'-o',str(build/'contract.o')],
 ['nvcc','-O3','--fmad=false','-std=c++17','-arch=sm_121','-lineinfo','-Xptxas=-v','--shared','--cudart=shared',
  '-I'+str(cap/'include'),'-I'+str(source/'include'),str(cap/'kernels/cuda/window_shift.cu'),
  str(build/'contract.o'),'-Xlinker','--no-undefined','-o',str(build/'libwindow-shift.so')]]
for sanitized in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else []
 commands.append(['cc',*common,*flags,str(cap/'src/cuda_window_shift_contract.c'),str(cap/'tests/test_window_shift.c'),
  '-o',str(build/('contract-asan' if sanitized else 'contract-ordinary'))])
for argv in commands:
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code:sys.exit(code)
'''
    for key,value in (('CAP_VALUE',CAP),('SOURCE_VALUE',SOURCE),('BUILD_VALUE',BUILD)):
        body=body.replace(key,repr(str(value)))

    def arm(name, argv, gpu=False):
        proof = OUT / name
        proof.mkdir()
        record['arms'].append({'name': name, 'argv': argv})
        save('result.json', record)
        control_env=dict(env)
        if gpu:control_env.pop('CUDA_VISIBLE_DEVICES',None)
        code = runner.run(ROOT, SOURCE, proof, argv, mounts=mounts, env=control_env, gpu=gpu,
                          budget_mib=16384, timeout=3600, lease_fd=fd,
                          thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Private window operator arm failed: ' + name)

    arm('sm121-build',['python3','-B','-c',body])
    record['candidate_artifacts_sha256']={x.name:digest(x) for x in BUILD.iterdir() if x.is_file()}
    for suffix in ('ordinary','asan'):
        arm('cpu-contract-'+suffix,[str(BUILD/('contract-'+suffix))])
    probe=[str(CAP/'tools/tensorfold-v061/probe-window-shift.py'),'--original-root',str(BASE),
           '--native-library',str(BUILD/'libwindow-shift.so')]
    for tool in (None,'memcheck','initcheck','racecheck','synccheck'):
        name='equal-input-'+(tool or 'ordinary')
        argv=['python3','-B',*probe,'--output',str(OUT/name/'operator')]
        if tool:argv=['compute-sanitizer','--tool',tool,'--error-exitcode','99',*argv]
        arm(name,argv,gpu=True)
        gate=json.loads((OUT/name/'operator/result.json').read_text())
        if gate['exit_code'] or gate['case_count']!=19 or gate['control_count']!=475:
            raise RuntimeError('Incomplete original/native numerical window controls')
    record['numerical_qualified']=True
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    if acquired:
        try:
            observer.check_lease(fd, ROOT / 'coordination/gpu.lock')
            after = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if observer.reference_processes() or after['State']['Running'] or after['State']['Pid']:
                raise RuntimeError('Reference state changed')
            if before:
                for key in ('Config', 'HostConfig', 'Image', 'Id'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed: ' + key)
                canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
                if canon(before['Mounts']) != canon(after['Mounts']):
                    raise RuntimeError('Reference mounts changed')
            for source in immutable:
                for name, expected in json.loads((source / 'source-manifest.json').read_text()).items():
                    if digest(source / name) != expected:
                        raise RuntimeError('Immutable source changed after build: ' + name)
            for name, expected in artifacts.items():
                if digest(Path(name)) != expected:
                    raise RuntimeError('Qualified artifact changed after build: ' + name)
            for name, expected in record.get('candidate_artifacts_sha256', {}).items():
                if digest(BUILD / name) != expected:
                    raise RuntimeError('Candidate artifact changed after build: ' + name)
            if observer.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('GPU clients remain')
            record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                          reference_configuration_preserved=True, gpu_free=True)
        except BaseException as error:
            record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
            record['exit_code'] = 125
    record['ended_ns'] = time.time_ns()
    save('result.json', record)
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
