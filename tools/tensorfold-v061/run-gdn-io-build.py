# SPDX-License-Identifier: MIT
"""Build original multi front/back and C17 round/tables under fresh .158 admission.

Private SM121 build and host fixtures only; no numerical/model selection.
All preceding frozen sources/artifacts and stopped reference remain immutable.
"""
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
if a.attempt != 'native-gdn-io-build-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned build attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
PRECEDING = ROOT / 'builds/native-deferred-flow-qualification-r2/cuda'
CURRENT_SOURCE = ROOT / 'builds/native-gdn-prefill-restore-r1/source'
CURRENT_CUDA = ROOT / 'builds/native-gdn-prefill-restore-r1/cuda'
TREE = ROOT / 'builds/native-gdn-tree-build-r1'
OUT = ROOT / 'evidence' / a.attempt
BUILD = ROOT / 'builds' / a.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
    return loaded


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('gdn_io_build_observer', SOURCE / 'tools/spark-run.py')
r = module('gdn_io_build_runner', SOURCE / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'capsule': str(CAP),
          'scope': 'SM121 original front/back compilation and C17 host fixtures only; no numerical/model proof',
          'production_model_selection': False, 'production_files_changed': 0,
          'gpu_numerical_run': False, 'complete_conversion_accepted': False,
          'exit_code': 125, 'errors': [], 'arms': []}
before = None
immutable = [CAP, BASE, SOURCE, CURRENT_SOURCE, ROOT / 'capsules/5d28654e6f10704b',
             ROOT / 'capsules/071816ac0e263ea3']
artifacts = {}
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for source in immutable:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, expected in manifest.items():
            if digest(source / name) != expected: raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    current_path = ROOT / 'evidence/native-gdn-prefill-restore-r1/result.json'
    if digest(current_path) != 'c17dbc899db2ed57d6d7a405ff03b2ce2ad4ed6e0a5642d9df366c225c3bbd54':
        raise RuntimeError('Frozen selected prefill qualification differs')
    gate = json.loads(current_path.read_text())
    if gate['exit_code'] or not gate['operator_numerical_qualified'] or gate['production_files_verified'] != 200:
        raise RuntimeError('Selected prefill qualification is incomplete')
    if (gate['compiled_source'] != str(CURRENT_SOURCE) or
        digest(CURRENT_SOURCE / 'source-manifest.json') != '40f9b3bd1d560a4b61f687732ce1a9e83a3ec87648bfeebdfeef9aa6fd670a9c'):
        raise RuntimeError('Current frozen source binding differs')
    for directory, key in ((PRECEDING, 'qualified_artifacts_sha256'), (CURRENT_CUDA, 'artifacts_sha256')):
        for name, h in gate[key].items(): artifacts[str(directory / name)] = h
    tree_gate = json.loads((ROOT / 'evidence/native-gdn-tree-qualification-r2/result.json').read_text())
    if tree_gate['exit_code'] or not tree_gate['numerical_qualified'] or tree_gate['operator_cases_exact'] != 154:
        raise RuntimeError('Original tree/replay qualification is incomplete')
    for name, h in tree_gate['candidate_artifacts_sha256'].items(): artifacts[str(TREE / name)] = h
    if artifacts.get(str(TREE / 'libgdn-tree.so')) != '790d0d3fdb1f437cfcc6771b909c5f9bd6c5de1eaa1e5fd2c22e8f0954e8fba1':
        raise RuntimeError('Original tree library binding differs')
    for name, h in artifacts.items():
        if digest(Path(name)) != h: raise RuntimeError('Qualified artifact changed: ' + name)
    if digest(CAP / 'include/lie/cuda_gdn_tree.h') != digest(ROOT / 'capsules/5d28654e6f10704b/include/lie/cuda_gdn_tree.h'):
        raise RuntimeError('Tree ABI differs from reused qualified library')
    record['retained_artifacts_sha256'] = artifacts
    if o.reference_processes(): raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']: raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    free = os.statvfs(ROOT); record['free_disk_bytes_before'] = free.f_bavail * free.f_frsize
    if record['free_disk_bytes_before'] < 2 * 1024**3: raise RuntimeError('Insufficient persistent build space')
    BUILD.mkdir(exist_ok=False)
    mounts = [(str(x), str(x), False) for x in (CAP, BASE, SOURCE, CURRENT_SOURCE, PRECEDING, CURRENT_CUDA, TREE)]
    mounts += [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'CUDA_VISIBLE_DEVICES': '',
           'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TENSORFOLD_NO_UPDATE_CHECK': '1',
           'MAX_JOBS': '2', 'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1',
           'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    body = '''import json, subprocess, sys
from pathlib import Path
cap=Path(CAP_VALUE); source=Path(SOURCE_VALUE); build=Path(BUILD_VALUE); tree=Path(TREE_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror',
        '-I'+str(cap/'include'),'-I'+str(source/'include')]
commands=[]
for name in ('cuda_gdn_io_contract','cuda_gdn_round','cuda_gdn_tables'):
 commands.append(['cc',*common,'-fPIC','-c',str(cap/('src/'+name+'.c')),'-o',str(build/(name+'.o'))])
commands += [['nvcc','-O3','--fmad=false','-std=c++17','-arch=sm_121','-lineinfo',
 '-Xptxas=-v','-Xcompiler=-fPIC','-I'+str(cap/'include'),'-I'+str(source/'include'),
 '-c',str(cap/'kernels/cuda/gdn_multi_io.cu'),'-o',str(build/'io.o')],
 ['nvcc','--shared','--cudart=shared',*[str(build/(n+'.o')) for n in
 ('cuda_gdn_io_contract','cuda_gdn_round','cuda_gdn_tables','io')],
 '-L'+str(tree),'-lgdn-tree','-Xlinker','-rpath','-Xlinker',str(tree),'-Xlinker','--no-undefined',
 '-o',str(build/'libgdn-multi.so')]]
for sanitized in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else []
 suffix='asan' if sanitized else 'ordinary'
 for fixture,inputs in (('round',['cuda_gdn_io_contract','cuda_gdn_round']),('tables',['cuda_gdn_tables'])):
  parts=[str(cap/('src/'+n+'.c')) for n in inputs]
  if fixture=='round': parts.append(str(ROOT_TREE_CONTRACT))
  commands.append(['cc',*common,*flags,*parts,str(cap/('tests/test_gdn_'+('io_round' if fixture=='round' else 'tables')+'.c')),
                   '-lm','-o',str(build/(fixture+'-'+suffix))])
for argv in commands:
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code: sys.exit(code)
'''.replace('CAP_VALUE', repr(str(CAP))).replace('SOURCE_VALUE', repr(str(SOURCE))).replace(
        'BUILD_VALUE', repr(str(BUILD))).replace('TREE_VALUE', repr(str(TREE))).replace(
        'ROOT_TREE_CONTRACT', repr(str(ROOT / 'capsules/5d28654e6f10704b/src/cuda_gdn_tree_contract.c')))
    # The unchanged tree C contract is a readonly fixture dependency.
    tree_cap = ROOT / 'capsules/5d28654e6f10704b'
    mounts.append((str(tree_cap), str(tree_cap), False))

    def arm(name, argv):
        proof = OUT / name; proof.mkdir()
        record['arms'].append({'name': name, 'argv': argv}); save('result.json', record)
        code = r.run(ROOT, SOURCE, proof, argv, mounts=mounts, env=env, gpu=False,
                     budget_mib=4096, timeout=1800, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code; save('result.json', record)
        if code: raise RuntimeError('Original GDN IO build/host fixture failed: ' + name)

    arm('cuda-build', ['python3', '-B', '-c', body])
    record['candidate_artifacts_sha256'] = {x.name: digest(x) for x in BUILD.iterdir() if x.is_file()}
    for suffix in ('ordinary', 'asan'):
        for fixture in ('round', 'tables'):
            arm('cpu-' + fixture + '-' + suffix, [str(BUILD / (fixture + '-' + suffix))])
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    try:
        o.check_lease(fd, ROOT / 'coordination/gpu.lock')
        after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
        save('reference-after.json', after)
        if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
            raise RuntimeError('Reference state changed')
        if before:
            for key in ('Config', 'HostConfig', 'Image', 'Id'):
                if before[key] != after[key]: raise RuntimeError('Reference configuration changed: ' + key)
            canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
            if canon(before['Mounts']) != canon(after['Mounts']): raise RuntimeError('Reference mounts changed')
        for source in immutable:
            for name, h in json.loads((source / 'source-manifest.json').read_text()).items():
                if digest(source / name) != h: raise RuntimeError('Immutable source changed after build: ' + name)
        for name, h in artifacts.items():
            if digest(Path(name)) != h: raise RuntimeError('Qualified artifact changed after build: ' + name)
        for name, h in record.get('candidate_artifacts_sha256', {}).items():
            if digest(BUILD / name) != h: raise RuntimeError('Candidate artifact changed after build: ' + name)
        if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU clients remain')
        record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                      reference_configuration_preserved=True, gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)})
        record['exit_code'] = 125
    record['ended_ns'] = time.time_ns(); save('result.json', record); os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
