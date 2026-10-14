# SPDX-License-Identifier: MIT
"""Fresh private C17 cycle/commit GPU qualification under the dedicated .158 lease."""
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
if a.attempt not in ('native-gdn-cycle-qualification-r1', 'native-gdn-cycle-qualification-r2', 'native-gdn-cycle-qualification-r3', 'native-gdn-cycle-qualification-r4', 'native-gdn-cycle-qualification-r5', 'native-gdn-cycle-qualification-r6') or len(a.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned cycle qualification/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
BASE = ROOT / 'capsules/801f56ba21ff5eba'
OLD = ROOT / 'capsules/0b336fabb198dee2'
WINDOW = ROOT / 'capsules/a6afa8490362bf21'
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CURRENT = ROOT / 'builds/native-gdn-prefill-restore-r1/source'
IO = ROOT / 'builds/native-gdn-io-build-r1'
TREE = ROOT / 'builds/native-gdn-tree-build-r1'
WINDOW_BUILD = ROOT / 'builds/native-window-shift-qualification-r1'
OUT = ROOT / 'evidence' / a.attempt
BUILD = ROOT / 'builds' / a.attempt
PRIOR = ROOT / 'evidence/native-gdn-cycle-qualification-r2'
PRIOR_BUILD = ROOT / 'builds/native-gdn-cycle-qualification-r2'
FROZEN_CONTROLS = a.attempt in ('native-gdn-cycle-qualification-r3', 'native-gdn-cycle-qualification-r4', 'native-gdn-cycle-qualification-r5', 'native-gdn-cycle-qualification-r6')
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, data):
    (OUT / name).write_text(json.dumps(data, indent=2) + '\n')


o = module('cycle_qualification_observer', SOURCE / 'tools/spark-run.py')
r = module('cycle_qualification_runner', SOURCE / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'capsule': str(CAP),
          'scope': 'Private actual C17 cycle/events/accepted convolution and complete original pending-state GPU bytes only',
          'gpu_numerical_run': False, 'gpu_control_admitted': False, 'numerical_qualified': False, 'production_model_selection': False,
          'complete_conversion_accepted': False, 'performance_accepted': False,
          'graph_owner_qualified': False, 'hardware_cuda_fault_qualified': False,
          'exit_code': 125, 'errors': [], 'arms': []}
immutable = [CAP, BASE, OLD, WINDOW, SOURCE, CURRENT]
artifacts = {}
before = None
acquired = False
try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    acquired = True
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    gate_path = ROOT / 'evidence/native-window-shift-qualification-r1/result.json'
    if digest(gate_path) != '2bf4d0b3060c102d44eb418697f43eba2bf8dc0df04ef2d6360c00f45315320c':
        raise RuntimeError('Frozen numerical window qualification changed')
    gate = json.loads(gate_path.read_text())
    if gate['exit_code'] or not gate['numerical_qualified'] or len(gate['arms']) != 8:
        raise RuntimeError('Frozen numerical qualification is incomplete')
    immutable += [Path(x) for x in gate['source_files_verified'] if Path(x) not in immutable]
    artifacts = dict(gate['retained_artifacts_sha256'])
    artifacts.update({str(WINDOW_BUILD / name): h for name, h in gate['candidate_artifacts_sha256'].items()})
    if len(artifacts) != 69:
        raise RuntimeError('Expected unchanged previous artifact inventory')
    if FROZEN_CONTROLS:
        if digest(PRIOR / 'result.json') != '4c8a666ff074d9fc58f0f975f7fbb0f4571456b40c746b05291b0a58a78ebc65':
            raise RuntimeError('Previous immutable observer failure changed')
        previous = json.loads((PRIOR / 'result.json').read_text())
        if previous['exit_code'] != 125 or previous['numerical_qualified'] or (
                [(x['name'], x['exit_code']) for x in previous['arms']] != [
                    ('sdk-build', 0), ('cpu-cycle-ordinary', 0), ('cpu-cycle-asan', 0),
                    ('equal-input-ordinary', 0), ('equal-input-memcheck', 125)]):
            raise RuntimeError('Previous observer failure scope differs')
        if digest(PRIOR / 'equal-input-ordinary/operator/result.json') != '88358289e96e7afff52b492c6a0267c7f549b7fa05805e77e81db9acb9665d4e':
            raise RuntimeError('Previous complete frozen numerical inventory changed')
        frozen = json.loads((PRIOR / 'equal-input-ordinary/operator/result.json').read_text())
        if frozen['exit_code'] or frozen['errors'] or frozen['case_count'] != 8 or frozen['rounds'] != 72 or frozen['fields_exact'] != 1032:
            raise RuntimeError('Previous complete original/native frozen witnesses are missing')
        artifacts.update({str(PRIOR_BUILD / name): h for name, h in previous['candidate_artifacts_sha256'].items()})
        if len(artifacts) != 79:
            raise RuntimeError('Previous cycle candidate artifact inventory differs')
        immutable += [Path(x) for x in previous['source_files_verified'] if Path(x) not in immutable]
        record.update(frozen_witness=str(PRIOR / 'equal-input-ordinary/operator'),
                      frozen_witness_result_sha256=digest(PRIOR / 'equal-input-ordinary/operator/result.json'),
                      previous_observer_failure_sha256=digest(PRIOR / 'result.json'))
    if a.attempt in ('native-gdn-cycle-qualification-r4','native-gdn-cycle-qualification-r5', 'native-gdn-cycle-qualification-r6'):
        missing_mount = ROOT / 'evidence/native-gdn-cycle-qualification-r3/result.json'
        if digest(missing_mount) != '7509a6d010d369abe5a522359a7ffc9aac469cfe08070461a925269814b658eb':
            raise RuntimeError('Previous immutable witness-mount failure changed')
        previous = json.loads(missing_mount.read_text())
        if previous['exit_code'] != 125 or previous['gpu_numerical_run'] or (
                [(x['name'], x['exit_code']) for x in previous['arms']] != [
                    ('sdk-build', 0), ('cpu-cycle-ordinary', 0), ('cpu-cycle-asan', 0), ('equal-input-ordinary', 125)]):
            raise RuntimeError('Previous witness-mount failure scope differs')
        previous_build = ROOT / 'builds/native-gdn-cycle-qualification-r3'
        artifacts.update({str(previous_build / name): h for name, h in previous['candidate_artifacts_sha256'].items()})
        if len(artifacts) != 89:
            raise RuntimeError('Previous immutable build artifact inventory differs')
        immutable += [Path(x) for x in previous['source_files_verified'] if Path(x) not in immutable]
        record['previous_witness_mount_failure_sha256'] = digest(missing_mount)
    if a.attempt in ('native-gdn-cycle-qualification-r5','native-gdn-cycle-qualification-r6'):
        failed=ROOT/'evidence/native-gdn-cycle-qualification-r4/result.json'
        if digest(failed)!='5e580f42ceb586271bc7278ae609c24632513ff52a39b527f78620cf08e637bc':raise RuntimeError('Prior initcheck observer failure changed')
        previous=json.loads(failed.read_text());old=o.identity(previous['supervisor']['pid'])
        if previous['exit_code']!=125 or not previous.get('ended_ns') or (old and old['start_ticks']==previous['supervisor']['start_ticks']):raise RuntimeError('Prior cycle qualification not retired')
        artifacts.update({str(ROOT/'builds/native-gdn-cycle-qualification-r4'/name):h for name,h in previous['candidate_artifacts_sha256'].items()})
        if len(artifacts)!=99:raise RuntimeError('Prior build inventory differs')
        immutable += [Path(x) for x in previous['source_files_verified'] if Path(x) not in immutable]
        observer=ROOT/'evidence/native-cuda-event-observer-r2/result.json'
        if digest(observer)!='d83f5a1d4d02c11f0f542217ec46bdb8df42fa9c7891788a95a267867d5a9d57':raise RuntimeError('API observer proof changed')
        obs=json.loads(observer.read_text())
        if obs['exit_code'] or obs['observations']['ordinary']['actual_not_ready'] is not True or obs['observations']['initcheck']['synchronized_api']!=['cudaMemcpyAsync']:raise RuntimeError('API synchronization proof missing')
        immutable += [Path(x) for x in obs['source_files_verified'] if Path(x) not in immutable]
        record.update(previous_initcheck_observer_failure_sha256=digest(failed),api_observer_sha256=digest(observer),numerical_coverage_reduced=False)
    if a.attempt=='native-gdn-cycle-qualification-r6':
        failed=ROOT/'evidence/native-gdn-cycle-qualification-r5/result.json'
        if digest(failed)!='ab793354962bf581f2aa2847ba25871368d7c754f1ef246beec6f8d65ad71cd3':raise RuntimeError('Prior missing diagnostic sibling failure changed')
        previous=json.loads(failed.read_text());old=o.identity(previous['supervisor']['pid'])
        if previous['exit_code']!=125 or previous['gpu_numerical_run'] or not previous.get('ended_ns') or (old and old['start_ticks']==previous['supervisor']['start_ticks']):raise RuntimeError('Prior diagnostic campaign not retired')
        if [(x['name'],x['exit_code']) for x in previous['arms']]!=[('sdk-build',0),('cpu-cycle-ordinary',0),('cpu-cycle-asan',0),('equal-input-ordinary',1)]:raise RuntimeError('Prior missing sibling failure scope differs')
        artifacts.update({str(ROOT/'builds/native-gdn-cycle-qualification-r5'/name):h for name,h in previous['candidate_artifacts_sha256'].items()})
        if len(artifacts)!=109:raise RuntimeError('Prior immutable cycle build inventory differs')
        immutable += [Path(x) for x in previous['source_files_verified'] if Path(x) not in immutable]
        record['previous_missing_sibling_failure_sha256']=digest(failed)
    for name, h in artifacts.items():
        if digest(Path(name)) != h:
            raise RuntimeError('Qualified artifact changed: ' + name)
    record['retained_artifacts_sha256'] = artifacts
    for source in immutable:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(source / name) != h:
                raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    for relative in ('include/lie/pending_rows.h', 'include/lie/cuda_gdn_pending.h', 'include/lie/cuda_gdn_io.h',
                     'include/lie/cuda_gdn_tree.h', 'include/lie/cuda_gdn_round.h', 'include/lie/cuda_gdn_tables.h'):
        # Used headers are unchanged original-qualified contracts; only the
        # separate opaque cycle interface/layout/submission owner changes.
        if digest(OLD / relative) != json.loads((OLD / 'source-manifest.json').read_text())[relative]:
            raise RuntimeError('Reused numerical/core ABI differs')
    if o.reference_processes():
        raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    free = os.statvfs(ROOT)
    record['free_disk_bytes_before'] = free.f_bavail * free.f_frsize
    if record['free_disk_bytes_before'] < 32 * 1024**3:
        raise RuntimeError('Insufficient persistent witness/build space')
    BUILD.mkdir(exist_ok=False)
    mounts = [(str(x), str(x), False) for x in (CAP, BASE, OLD, WINDOW, SOURCE, IO, TREE, WINDOW_BUILD)]
    if FROZEN_CONTROLS:
        mounts.append((str(PRIOR), str(PRIOR), False))
    mounts += [(str(x), str(x), True) for x in (OUT, BUILD)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1',
           'TRANSFORMERS_OFFLINE': '1', 'TENSORFOLD_NO_UPDATE_CHECK': '1', 'MAX_JOBS': '2',
           'TORCH_EXTENSIONS_DIR': str(BUILD / 'cache/torch'), 'TRITON_CACHE_DIR': str(BUILD / 'cache/triton'),
           'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    body = '''import json,subprocess,sys
from pathlib import Path
cap=Path(CAP_VALUE);old=Path(OLD_VALUE);window=Path(WINDOW_VALUE);source=Path(SOURCE_VALUE);build=Path(BUILD_VALUE)
io=Path(IO_VALUE);tree=Path(TREE_VALUE);windows=Path(WINDOW_BUILD_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror','-pthread',
 '-I'+str(cap/'include'),'-I'+str(cap/'src'),'-I'+str(old/'include'),'-I'+str(old/'src'),
 '-I'+str(window/'include'),'-I'+str(source/'include')]
def file(name):return (cap if name in ('cuda_gdn_cycle','cuda_gdn_cycle_contract') else old)/('src/'+name+'.c')
names=('pending_rows','cuda_gdn_pending','cuda_gdn_tables','cuda_gdn_cycle_contract','cuda_gdn_cycle')
commands=[['cc',*common,'-isystem','/usr/local/cuda/include','-fPIC','-c',str(file(name)),'-o',str(build/(name+'.o'))] for name in names]
commands.append(['nvcc','--shared','--cudart=shared','-Xcompiler=-pthread',*[str(build/(name+'.o')) for name in names],
 '-L'+str(io),'-lgdn-multi','-L'+str(tree),'-lgdn-tree','-L'+str(windows),'-lwindow-shift',
 '-Xlinker','-rpath','-Xlinker',str(io),'-Xlinker','-rpath','-Xlinker',str(tree),
 '-Xlinker','-rpath','-Xlinker',str(windows),'-Xlinker','--no-undefined','-o',str(build/'libgdn-cycle.so')])
commands.append(['cc',*common,str(cap/'tests/probe_gdn_cycle_abi.c'),'-o',str(build/'abi-probe')])
fixtures=('pending_rows','cuda_gdn_pending','cuda_gdn_tables','cuda_gdn_cycle_contract','cuda_gdn_cycle',
          'cuda_gdn_round','cuda_gdn_io_contract','cuda_gdn_tree_contract')
for san in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if san else []
 commands.append(['cc',*common,*flags,'-I'+str(old/'tests/cuda_gdn_cycle_stub'),
  *[str(file(name)) for name in fixtures],str(window/'src/cuda_window_shift_contract.c'),str(cap/'tests/test_gdn_cycle.c'),
  '-lm','-o',str(build/('cycle-asan' if san else 'cycle-ordinary'))])
for argv in commands:
 code=subprocess.run(argv).returncode;print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code:sys.exit(code)
abi=subprocess.run([str(build/'abi-probe')],capture_output=True)
(build/'abi.json').write_bytes(abi.stdout)
if abi.returncode:sys.exit(abi.returncode)
print(json.dumps({'abi_probe_exit_code':abi.returncode}),flush=True)
'''
    values = {'CAP_VALUE': CAP, 'OLD_VALUE': OLD, 'WINDOW_VALUE': WINDOW, 'SOURCE_VALUE': SOURCE,
              'BUILD_VALUE': BUILD, 'IO_VALUE': IO, 'TREE_VALUE': TREE, 'WINDOW_BUILD_VALUE': WINDOW_BUILD}
    for key, value in sorted(values.items(), key=lambda item: len(item[0]), reverse=True):
        body = body.replace(key, repr(str(value)))
    compile(body, '<private-owned-SDK-build>', 'exec')

    def arm(name, argv, gpu=False):
        dest = OUT / name
        dest.mkdir()
        record['arms'].append({'name': name, 'argv': argv})
        if gpu:
            record['gpu_control_admitted'] = True
        save('result.json', record)
        code = r.run(ROOT, SOURCE, dest, argv, mounts=mounts, env=env if gpu else dict(env, CUDA_VISIBLE_DEVICES=''),
                     gpu=gpu, budget_mib=16384, timeout=3600, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code
        save('result.json', record)
        if code:
            raise RuntimeError('Owned cycle qualification arm failed: ' + name)

    arm('sdk-build', ['python3', '-B', '-c', body])
    record['candidate_artifacts_sha256'] = {path.name: digest(path) for path in BUILD.iterdir() if path.is_file()}
    for name in ('ordinary', 'asan'):
        arm('cpu-cycle-' + name, [str(BUILD / ('cycle-' + name))])
    probe = [str(CAP / 'tools/tensorfold-v061/probe-gdn-cycle.py'), '--original-root', str(BASE),
             '--native-library', str(BUILD / 'libgdn-cycle.so'), '--window-probe', str(WINDOW / 'tools/tensorfold-v061/probe-window-shift.py'),
             '--abi-witness', str(BUILD / 'abi.json')]
    original_compiler = None
    for tool in (None, 'memcheck', 'initcheck', 'racecheck', 'synccheck'):
        name = 'equal-input-' + (tool or 'ordinary')
        argv = ['python3', '-B', *probe, '--output', str(OUT / name / 'operator')]
        if tool or FROZEN_CONTROLS:
            argv += ['--frozen-witness', record.get('frozen_witness', str(OUT / 'equal-input-ordinary/operator'))]
        if tool=='initcheck' and a.attempt in ('native-gdn-cycle-qualification-r5','native-gdn-cycle-qualification-r6'):
            argv += ['--event-observer','api-synchronized']
        if tool:
            argv = ['compute-sanitizer', '--tool', tool, '--error-exitcode', '99', *argv]
        arm(name, argv, gpu=True)
        result = json.loads((OUT / name / 'operator/result.json').read_text())
        if result['exit_code'] or result['case_count'] != 8 or result['rounds'] != 72 or result['fields_exact'] != 1032:
            raise RuntimeError('Complete numerical/event sequence coverage differs')
        record['gpu_numerical_run'] = True
        if original_compiler is None:
            original_compiler = result['original_compiler']
        elif original_compiler != result['original_compiler']:
            raise RuntimeError('Original compiler artifacts changed across controls')
    record.update(numerical_qualified=True, original_compiler=original_compiler, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    if acquired:
        try:
            o.check_lease(fd, ROOT / 'coordination/gpu.lock')
            after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
            save('reference-after.json', after)
            if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
                raise RuntimeError('Reference state changed')
            if before:
                for key in ('Config', 'HostConfig', 'Image', 'Id'):
                    if before[key] != after[key]:
                        raise RuntimeError('Reference configuration changed')
                canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
                if canon(before['Mounts']) != canon(after['Mounts']):
                    raise RuntimeError('Reference mounts changed')
            for source in immutable:
                for name, h in json.loads((source / 'source-manifest.json').read_text()).items():
                    if digest(source / name) != h:
                        raise RuntimeError('Immutable source changed after qualification: ' + name)
            for name, h in artifacts.items():
                if digest(Path(name)) != h:
                    raise RuntimeError('Previous qualified artifact changed')
            for name, h in record.get('candidate_artifacts_sha256', {}).items():
                if digest(BUILD / name) != h:
                    raise RuntimeError('Candidate artifact changed')
            if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
                raise RuntimeError('Owned GPU clients remain')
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
