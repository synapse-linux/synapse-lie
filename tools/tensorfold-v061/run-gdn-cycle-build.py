# SPDX-License-Identifier: MIT
"""Private CUDA SDK link and ARM64 lifetime simulators under fresh .158 admission.

Reuses unchanged qualified numerical libraries. No GPU/model execution, model
selection, installation, tuning, reference restart or foreign process action.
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
if args.attempt not in ('native-gdn-cycle-build-r1', 'native-gdn-cycle-build-r2') or len(args.capsule) != 16 or any(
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


observer = module('gdn_cycle_observer', SOURCE / 'tools/spark-run.py')
runner = module('gdn_cycle_runner', SOURCE / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': observer.identity(os.getpid()),
          'capsule': str(CAP), 'scope': 'Private real CUDA SDK linking and ARM64 CPU lifetime/event simulators only',
          'production_model_selection': False, 'production_files_changed': 0,
          'gpu_numerical_run': False, 'complete_conversion_accepted': False,
          'performance_accepted': False, 'exit_code': 125, 'errors': [], 'arms': []}
immutable = [CAP, BASE, SOURCE, CURRENT, ROOT / 'capsules/cbd628562405cd9b',
             ROOT / 'capsules/5d28654e6f10704b', ROOT / 'capsules/071816ac0e263ea3',
             ROOT / 'capsules/7ca968784f61c0fd', ROOT / 'capsules/047c6896b0b0fe7f']
artifacts = {}
before = None
acquired = False
if args.attempt.endswith('-r2'):
    immutable.append(ROOT / 'capsules/b3ef50cd69789b52')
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
    if args.attempt.endswith('-r2'):
        previous_path = ROOT / 'evidence/native-gdn-cycle-build-r1/result.json'
        if digest(previous_path) != 'a3c47566601926b7b9088cc00a04c3f8cc7dc74a9bbb88b3598af8a5fe2ae7b2':
            raise RuntimeError('Previous private build gate identity changed')
        previous = json.loads(previous_path.read_text())
        if previous['exit_code'] or len(previous['arms']) != 11 or any(x['exit_code'] for x in previous['arms']):
            raise RuntimeError('Previous SDK/CPU owner build differs')
        if previous['candidate_artifacts_sha256'].get('libgdn-cycle.so') != 'd8c9b4573f12155586c00eb61bc2770663fb1873afc9a99dd7e2fdaa3a4bdc11':
            raise RuntimeError('Previous private cycle library differs')
        record['preceding_build_gate_sha256'] = digest(previous_path)
        record['preceding_build_artifacts_sha256'] = previous['candidate_artifacts_sha256']
        for name, expected in previous['candidate_artifacts_sha256'].items():
            if digest(ROOT / 'builds/native-gdn-cycle-build-r1' / name) != expected:
                raise RuntimeError('Previous private cycle artifact changed: ' + name)
    current_manifest = json.loads((CAP / 'source-manifest.json').read_text())
    original_manifest = json.loads((ROOT / 'capsules/cbd628562405cd9b/source-manifest.json').read_text())
    for name in ('include/lie/cuda_gdn_io.h', 'include/lie/cuda_gdn_tree.h',
                 'include/lie/cuda_gdn_round.h', 'include/lie/cuda_gdn_tables.h',
                 'src/cuda_gdn_round.c', 'src/cuda_gdn_tables.c', 'src/cuda_gdn_io_contract.c'):
        if current_manifest[name] != original_manifest[name]:
            raise RuntimeError('Reused numerical ABI/contract differs: ' + name)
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
    mounts = [(str(x), str(x), False) for x in (CAP, SOURCE, IO, TREE)]
    mounts += [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TENSORFOLD_NO_UPDATE_CHECK': '1',
           'MAX_JOBS': '2', 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1',
           'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    body = '''import json, subprocess, sys
from pathlib import Path
cap=Path(CAP_VALUE); source=Path(SOURCE_VALUE); build=Path(BUILD_VALUE); io=Path(IO_VALUE); tree=Path(TREE_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror','-pthread',
        '-I'+str(cap/'include'),'-I'+str(cap/'src'),'-I'+str(source/'include')]
objects=('pending_rows','cuda_gdn_pending','cuda_gdn_tables','cuda_gdn_cycle_contract','cuda_gdn_cycle')
commands=[['cc',*common,'-isystem','/usr/local/cuda/include','-fPIC','-c',str(cap/('src/'+name+'.c')),
           '-o',str(build/(name+'.o'))] for name in objects]
commands.append(['nvcc','--shared','--cudart=shared','-Xcompiler=-pthread',
 *[str(build/(name+'.o')) for name in objects],'-L'+str(io),'-lgdn-multi','-L'+str(tree),'-lgdn-tree',
 '-Xlinker','-rpath','-Xlinker',str(io),'-Xlinker','-rpath','-Xlinker',str(tree),
 '-Xlinker','--no-undefined','-o',str(build/'libgdn-cycle.so')])
fixtures=(('pending',['pending_rows'],'test_pending_rows'),
 ('binding',['pending_rows','cuda_gdn_pending','cuda_gdn_tables'],'test_gdn_pending'),
 ('cycle',['pending_rows','cuda_gdn_pending','cuda_gdn_tables','cuda_gdn_cycle_contract',
           'cuda_gdn_cycle','cuda_gdn_round','cuda_gdn_io_contract','cuda_gdn_tree_contract'],'test_gdn_cycle'),
 ('round',['cuda_gdn_round','cuda_gdn_io_contract','cuda_gdn_tree_contract'],'test_gdn_io_round'),
 ('tables',['cuda_gdn_tables'],'test_gdn_tables'))
for sanitize in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitize else []
 for name,inputs,test in fixtures:
  commands.append(['cc',*common,*flags,'-I'+str(cap/'tests/cuda_gdn_cycle_stub'),
   *[str(cap/('src/'+part+'.c')) for part in inputs],str(cap/('tests/'+test+'.c')),
   '-lm','-o',str(build/(name+('-asan' if sanitize else '-ordinary')))])
for argv in commands:
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code: sys.exit(code)
'''
    for key, value in (('CAP_VALUE', CAP), ('SOURCE_VALUE', SOURCE), ('BUILD_VALUE', BUILD),
                       ('IO_VALUE', IO), ('TREE_VALUE', TREE)):
        body = body.replace(key, repr(str(value)))

    def arm(name, argv):
        proof = OUT / name
        proof.mkdir()
        record['arms'].append({'name': name, 'argv': argv})
        save('result.json', record)
        code = runner.run(ROOT, SOURCE, proof, argv, mounts=mounts, env=env, gpu=False,
                          budget_mib=4096, timeout=1800, lease_fd=fd,
                          thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Private owner build/CPU fixture failed: ' + name)

    arm('cuda-sdk-link-build', ['python3', '-B', '-c', body])
    record['candidate_artifacts_sha256'] = {x.name: digest(x) for x in BUILD.iterdir() if x.is_file()}
    for suffix in ('ordinary', 'asan'):
        for name in ('pending', 'binding', 'cycle', 'round', 'tables'):
            arm('cpu-' + name + '-' + suffix, [str(BUILD / (name + '-' + suffix))])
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
            if 'preceding_build_gate_sha256' in record and digest(ROOT / 'evidence/native-gdn-cycle-build-r1/result.json') != record['preceding_build_gate_sha256']:
                raise RuntimeError('Previous private build gate changed after build')
            for name, expected in record.get('preceding_build_artifacts_sha256', {}).items():
                if digest(ROOT / 'builds/native-gdn-cycle-build-r1' / name) != expected:
                    raise RuntimeError('Previous private cycle artifact changed after build: ' + name)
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
