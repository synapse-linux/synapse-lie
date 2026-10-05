# SPDX-License-Identifier: MIT
"""Fresh .158 complete-original multi operator bytes, guards and captured replay.

Reuses immutable qualified numerical libraries. No model/performance selection,
installation, tuning or foreign signal. Full conversion remains a separate gate.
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
for key in ('capsule', 'attempt'): p.add_argument('--' + key, required=True)
a = p.parse_args()
if a.attempt not in ('native-gdn-multi-qualification-r1', 'native-gdn-multi-qualification-r2') or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned qualification/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
OLD_CAP = ROOT / 'capsules/cbd628562405cd9b'
BASE = ROOT / 'capsules/801f56ba21ff5eba'
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CURRENT_SOURCE = ROOT / 'builds/native-gdn-prefill-restore-r1/source'
CANDIDATE = ROOT / 'builds/native-gdn-io-build-r1'
TREE = ROOT / 'builds/native-gdn-tree-build-r1'
OUT = ROOT / 'evidence' / a.attempt
BUILD = ROOT / 'builds' / a.attempt
OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec); spec.loader.exec_module(loaded)
    return loaded


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def save(name, value): (OUT / name).write_text(json.dumps(value, indent=2) + '\n')


o = module('gdn_multi_qualification_observer', SOURCE / 'tools/spark-run.py')
r = module('gdn_multi_qualification_runner', SOURCE / 'tools/spark-container.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'capsule': str(CAP),
          'scope': 'Complete original Tables/block private GPU bytes, whole state/scratch banks, guards and replay; no model/performance acceptance',
          'production_model_selection': False, 'production_files_changed': 0, 'gpu_numerical_run': True,
          'numerical_qualified': False, 'complete_conversion_accepted': False, 'performance_accepted': False,
          'exit_code': 125, 'errors': [], 'arms': []}
before = None; artifacts = {}
immutable = [CAP, OLD_CAP, BASE, SOURCE, CURRENT_SOURCE,
             ROOT / 'capsules/5d28654e6f10704b', ROOT / 'capsules/071816ac0e263ea3']
reuse = a.attempt.endswith('-r2')
prior_campaign = ROOT / 'evidence/native-gdn-multi-qualification-r1'
prior_build = ROOT / 'builds/native-gdn-multi-qualification-r1'
if reuse: immutable.append(ROOT / 'capsules/7ca968784f61c0fd')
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
    build_path = ROOT / 'evidence/native-gdn-io-build-r1/result.json'
    if digest(build_path) != 'da41e0c92154471a35760c44e07e07bb436a402af534dcb4f65c103459810241':
        raise RuntimeError('Frozen IO build gate differs')
    gate = json.loads(build_path.read_text())
    if gate['exit_code'] or len(gate['arms']) != 5 or any(x['exit_code'] for x in gate['arms']):
        raise RuntimeError('Complete original IO build gate is incomplete')
    artifacts = dict(gate['retained_artifacts_sha256'])
    for name, h in gate['candidate_artifacts_sha256'].items(): artifacts[str(CANDIDATE / name)] = h
    if artifacts.get(str(CANDIDATE / 'libgdn-multi.so')) != '2afcc0a477abc6a18429291ab312226eab4a27318c6e27d3bbc2bdffffbc50a5':
        raise RuntimeError('Complete original multi library differs')
    for name, h in artifacts.items():
        if digest(Path(name)) != h: raise RuntimeError('Qualified artifact changed: ' + name)
    record['retained_artifacts_sha256'] = artifacts
    if reuse:
        prior_path = prior_campaign / 'result.json'
        if digest(prior_path) != '59dce26e4651f31a7c492a4486c4e4d1d92aa8a96b6b08a43c348e55183d007e':
            raise RuntimeError('Preserved parser-cap failure differs')
        prior = json.loads(prior_path.read_text())
        expected = [('diagnostic-build', 0), ('unchanged-original', 0), ('comparison-negative', 99), ('equal-input-ordinary', 125)]
        if prior['exit_code'] != 125 or [(x['name'], x['exit_code']) for x in prior['arms']] != expected:
            raise RuntimeError('Original preserved failure coverage differs')
        for name, h in prior['diagnostic_artifacts_sha256'].items():
            if digest(prior_build / name) != h: raise RuntimeError('Prior diagnostic artifact changed')
            artifacts[str(prior_build / name)] = h
        fixtures = prior_campaign / 'original-fixtures'
        if digest(fixtures / 'result.json') != '3d11ad03382c2da6e2fd340c8aaf4968a8aeb134dc68b9f9f1058ca72f416fb7':
            raise RuntimeError('Original complete fixture binding differs')
        report = json.loads((fixtures / 'result.json').read_text())
        if report['exit_code'] or report['case_count'] != 34: raise RuntimeError('Original fixture is incomplete')
        for name, item in report['fixture_manifest'].items():
            if digest(fixtures / name) != item['sha256'] or (fixtures / name).stat().st_size != item['bytes']:
                raise RuntimeError('Prior original fixture changed: ' + name)
        for name, module_name in (('gdn', 'tensorfold_gdn_v2'), ('io', 'tensorfold_qwen4_exp_gdn_io')):
            paths = list((prior_build / 'cache/torch').rglob(module_name + '.so'))
            if len(paths) != 1 or digest(paths[0]) != report['compiler'][name]['extension_sha256'] or (
                    digest(paths[0].parent / 'build.ninja') != report['compiler'][name]['ninja_sha256']):
                raise RuntimeError('Preserved original extension/build flags differ: ' + name)
            artifacts[str(paths[0])] = report['compiler'][name]['extension_sha256']
            artifacts[str(paths[0].parent / 'build.ninja')] = report['compiler'][name]['ninja_sha256']
        record['fixture_origin_attempt'] = prior_campaign.name
        record['preserved_failure_sha256'] = digest(prior_path)
    current = json.loads((CAP / 'source-manifest.json').read_text())
    old = json.loads((OLD_CAP / 'source-manifest.json').read_text())
    for name in ('include/lie/cuda_gdn_tree.h', 'include/lie/cuda_gdn_io.h',
                 'include/lie/cuda_gdn_round.h', 'include/lie/cuda_gdn_tables.h'):
        if current[name] != old[name]: raise RuntimeError('Numerical library ABI source differs: ' + name)
    if reuse:
        prior_manifest = json.loads((ROOT / 'capsules/7ca968784f61c0fd/source-manifest.json').read_text())
        if current['tools/tensorfold-v061/probe-gdn-multi.py'] != prior_manifest['tools/tensorfold-v061/probe-gdn-multi.py']:
            raise RuntimeError('Unchanged original observer source differs')
    if o.reference_processes(): raise RuntimeError('Reference is active')
    before = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    save('reference-before.json', before)
    if before['State']['Running'] or before['State']['Pid']: raise RuntimeError('Reference must remain stopped')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    free = os.statvfs(ROOT); record['free_disk_bytes_before'] = free.f_bavail * free.f_frsize
    if record['free_disk_bytes_before'] < 8 * 1024**3: raise RuntimeError('Insufficient persistent evidence space')
    BUILD.mkdir(exist_ok=False)
    mounts = [(str(x), str(x), False) for x in (CAP, OLD_CAP, BASE, SOURCE, CURRENT_SOURCE, CANDIDATE, TREE)]
    mounts += [(str(x), str(x), True) for x in (OUT, BUILD)]
    if reuse: mounts += [(str(x), str(x), False) for x in (prior_campaign, prior_build)]
    env = {'LC_ALL': 'C', 'PYTHONDONTWRITEBYTECODE': '1', 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
           'TENSORFOLD_NO_UPDATE_CHECK': '1', 'TORCH_EXTENSIONS_DIR': str(BUILD / 'cache/torch'),
           'TRITON_CACHE_DIR': str(BUILD / 'cache/triton'), 'MAX_JOBS': '2',
           'ASAN_OPTIONS': 'detect_leaks=1:halt_on_error=1', 'UBSAN_OPTIONS': 'halt_on_error=1:print_stacktrace=1'}
    body = '''import json, subprocess, sys
from pathlib import Path
cap=Path(CAP_VALUE); source=Path(SOURCE_VALUE); build=Path(BUILD_VALUE); candidate=Path(CANDIDATE_VALUE); tree=Path(TREE_VALUE)
common=['-std=c17','-O3','-g','-UNDEBUG','-Wall','-Wextra','-Wpedantic','-Werror',
 '-I'+str(cap/'include'),'-I'+str(source/'include'),'-I/usr/local/cuda/include']
for sanitized in (False,True):
 flags=['-fsanitize=address,undefined','-fno-omit-frame-pointer'] if sanitized else []
 suffix='asan' if sanitized else 'ordinary'
 argv=['cc',*common,*flags,str(cap/'tests/cuda_gdn_multi_equal_input.c'),'-L'+str(candidate),'-lgdn-multi',
  '-L'+str(tree),'-lgdn-tree','-L/usr/local/cuda/lib64','-lcudart',
  '-Wl,-rpath,'+str(candidate),'-Wl,-rpath,'+str(tree),'-Wl,-rpath,/usr/local/cuda/lib64',
  '-o',str(build/('equal-input-'+suffix))]
 code=subprocess.run(argv).returncode
 print(json.dumps({'argv':argv,'exit_code':code}),flush=True)
 if code: sys.exit(code)
'''.replace('CAP_VALUE', repr(str(CAP))).replace('SOURCE_VALUE', repr(str(SOURCE))).replace(
        'BUILD_VALUE', repr(str(BUILD))).replace('CANDIDATE_VALUE', repr(str(CANDIDATE))).replace('TREE_VALUE', repr(str(TREE)))

    def arm(name, argv, gpu, expected=0):
        proof = OUT / name; proof.mkdir()
        record['arms'].append({'name': name, 'argv': argv}); save('result.json', record)
        code = r.run(ROOT, SOURCE, proof, argv, mounts=mounts,
                     env=env if gpu else dict(env, CUDA_VISIBLE_DEVICES=''), gpu=gpu,
                     budget_mib=8192, timeout=1800, lease_fd=fd,
                     thermal_profile='fan-controller-firmware-margin-v1')
        record['arms'][-1]['exit_code'] = code; save('result.json', record)
        if code != expected: raise RuntimeError('Multi qualification arm differs: ' + name)

    arm('diagnostic-build', ['python3', '-B', '-c', body], False)
    record['diagnostic_artifacts_sha256'] = {x.name: digest(x) for x in BUILD.iterdir() if x.is_file()}
    fixtures = prior_campaign / 'original-fixtures' if reuse else OUT / 'original-fixtures'
    native = OUT / 'native-fields'; native.mkdir()
    if reuse:
        check = '''from pathlib import Path
import hashlib,json
root=Path(FIXTURES_VALUE); report=json.loads((root/'result.json').read_text())
assert report['exit_code']==0 and report['case_count']==34
for name,item in report['fixture_manifest'].items():
 p=root/name; assert p.stat().st_size==item['bytes']
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
 assert h.hexdigest()==item['sha256'],name
print(json.dumps({'exit_code':0,'original_cases_verified':34,'source_unchanged':True,'gpu_run':False}))
'''.replace('FIXTURES_VALUE', repr(str(fixtures)))
        arm('preserved-original-verification', ['python3', '-B', '-c', check], False)
    else:
        arm('unchanged-original', ['python3', '-B', str(CAP / 'tools/tensorfold-v061/probe-gdn-multi.py'),
                                 '--original-root', str(BASE), '--output', str(fixtures)], True)
    report = json.loads((fixtures / 'result.json').read_text())
    if report['exit_code'] or report['case_count'] != 34 or len(report['cases']) != 34:
        raise RuntimeError('Complete original fixture coverage differs')
    record['fixture_report_sha256'] = digest(fixtures / 'result.json')
    command = [str(BUILD / 'equal-input-ordinary'), str(fixtures)]
    arm('comparison-negative', command + ['--corrupt-expected'], True, expected=99)
    arm('equal-input-ordinary', command + [str(native)], True)
    arm('equal-input-asan', [str(BUILD / 'equal-input-asan'), str(fixtures)], True)
    for tool in ('memcheck', 'initcheck', 'racecheck', 'synccheck'):
        arm('equal-input-' + tool, ['compute-sanitizer', '--tool', tool, '--error-exitcode', '99'] + command, True)
    record['actual_controls'] = {}
    for suffix in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck'):
        log = OUT / ('equal-input-' + suffix) / 'command.log'
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases = [x for x in rows if 'case' in x]; done = [x for x in rows if 'exit_code' in x]
        if len(cases) != 34 or {x['case'] for x in cases} != set(range(34)) or any(not x['all_bytes_exact'] or x['passes'] != 13 for x in cases):
            raise RuntimeError('Actual native case/guard/replay coverage differs: ' + suffix)
        if len(done) != 1 or done[0]['exit_code'] or done[0]['cases'] != 34 or done[0]['passes'] != 442 or done[0]['fields_exact'] != 8364:
            raise RuntimeError('Actual native completion differs: ' + suffix)
        record['actual_controls'][suffix] = dict(done[0], command_log_sha256=digest(log))
    record['native_field_manifest'] = {}
    for item in report['cases']:
        name = 'case-' + str(item['index']).zfill(3) + '-native.bin'
        actual = native / name; original = fixtures / name.replace('-native.bin', '-original.bin')
        if actual.stat().st_size != item['expected_bytes'] or digest(actual) != item['sha256'] or digest(original) != item['sha256']:
            raise RuntimeError('Complete native raw fields differ: ' + name)
        with actual.open('rb') as x, original.open('rb') as y:
            for block in iter(lambda: x.read(1024 * 1024), b''):
                if block != y.read(len(block)): raise RuntimeError('Direct raw bytes differ: ' + name)
            if y.read(1): raise RuntimeError('Original raw length differs: ' + name)
        record['native_field_manifest'][name] = {'bytes': actual.stat().st_size, 'sha256': digest(actual)}
    for name, item in report['fixture_manifest'].items():
        if digest(fixtures / name) != item['sha256'] or (fixtures / name).stat().st_size != item['bytes']:
            raise RuntimeError('Original fixture changed: ' + name)
    record.update(fixture_files_verified=len(report['fixture_manifest']), operator_cases_exact=34,
                  native_witnesses_verified=34, numerical_qualified=True, all_fields_exact=True, exit_code=0)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    try:
        o.check_lease(fd, ROOT / 'coordination/gpu.lock')
        after = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]; save('reference-after.json', after)
        if o.reference_processes() or after['State']['Running'] or after['State']['Pid']:
            raise RuntimeError('Reference state changed')
        if before:
            for key in ('Config', 'HostConfig', 'Image', 'Id'):
                if before[key] != after[key]: raise RuntimeError('Reference configuration changed: ' + key)
            canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
            if canon(before['Mounts']) != canon(after['Mounts']): raise RuntimeError('Reference mounts changed')
        for source in immutable:
            for name, h in json.loads((source / 'source-manifest.json').read_text()).items():
                if digest(source / name) != h: raise RuntimeError('Immutable source changed after qualification: ' + name)
        for name, h in artifacts.items():
            if digest(Path(name)) != h: raise RuntimeError('Qualified artifact changed after qualification: ' + name)
        for name, h in record.get('diagnostic_artifacts_sha256', {}).items():
            if digest(BUILD / name) != h: raise RuntimeError('Diagnostic artifact changed: ' + name)
        if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
            raise RuntimeError('GPU clients remain')
        record.update(sources_and_artifacts_preserved=True, reference_stopped=True,
                      reference_configuration_preserved=True, gpu_free=True)
    except BaseException as error:
        record['errors'].append({'phase': 'postflight', 'type': type(error).__name__, 'message': str(error)}); record['exit_code'] = 125
    record['ended_ns'] = time.time_ns(); save('result.json', record); os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
