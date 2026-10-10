# SPDX-License-Identifier: MIT
"""Verify and archive actual GDN operator witnesses and owned process retirement."""
from pathlib import Path
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import tarfile
import time

p = argparse.ArgumentParser(description=__doc__)
for key in ('capsule', 'attempt'):
    p.add_argument('--' + key, required=True)
p.add_argument('--postflight', action='store_true')
a = p.parse_args()
if a.attempt not in ('native-gdn-tree-collection-r1', 'native-gdn-tree-collection-r2') or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned GDN collection/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
QUALIFIED = ROOT / 'builds/native-deferred-flow-qualification-r2/cuda'
BUILD = ROOT / 'builds/native-gdn-tree-build-r1'
extended = a.attempt.endswith('-r2')
name = 'native-gdn-tree-qualification-r2' if extended else 'native-gdn-tree-qualification-r1'
cases_count = 154 if extended else 142
DIAGNOSTIC = ROOT / 'builds' / name
CAMPAIGN = ROOT / 'evidence' / name
OUT = ROOT / 'evidence' / a.attempt
if a.postflight:
    OUT.resolve(strict=True)
else:
    OUT.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('gdn_tree_collection_observer', SOURCE / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'exit_code': 125, 'errors': [],
          'scope': 'Immutable evidence, artifact and process-retirement verification only', 'postflight': a.postflight,
          'production_model_selection': False, 'complete_conversion_accepted': False, 'performance_accepted': False}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save(name, value):
    with (OUT / name).open('x') as handle:
        handle.write(json.dumps(value, indent=2) + '\n')


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    gate = json.loads((CAMPAIGN / 'result.json').read_text())
    expected = [('diagnostic-build', 0), ('unchanged-original', 0), ('comparison-negative', 99)]
    expected += [('equal-input-' + name, 0) for name in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')]
    if gate['exit_code'] or not gate.get('ended_ns') or [(x['name'], x['exit_code']) for x in gate['arms']] != expected:
        raise RuntimeError('Actual qualification arm coverage differs')
    if not gate['all_fields_exact'] or not gate['numerical_qualified'] or gate['operator_cases_exact'] != cases_count or gate['production_model_selection'] or gate['complete_conversion_accepted']:
        raise RuntimeError('Qualification scope differs')
    for name, h in gate['qualified_artifacts_sha256'].items():
        if digest(QUALIFIED / name) != h:
            raise RuntimeError('Qualified artifact changed: ' + name)
    for directory, key in ((BUILD, 'candidate_artifacts_sha256'), (DIAGNOSTIC, 'diagnostic_artifacts_sha256')):
        for name, h in gate[key].items():
            if digest(directory / name) != h:
                raise RuntimeError('Candidate diagnostic artifact changed: ' + name)
    names = ['801f56ba21ff5eba', '5d28654e6f10704b', 'a6e9482b97a3a69d', a.capsule]
    if extended:
        names.append('071816ac0e263ea3')
    caps = [ROOT / 'capsules' / name for name in names]
    for source in (*caps, SOURCE):
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(source / name) != h:
                raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    frozen = CAMPAIGN / 'original-fixtures'
    original = json.loads((frozen / 'result.json').read_text())
    if original['exit_code'] or original['case_count'] != cases_count or digest(frozen / 'result.json') != gate['fixture_report_sha256']:
        raise RuntimeError('Original fixture binding differs')
    if {x['params'][8] for x in original['cases'] if x['kind'] == 'tree'} != ({0, 1, 2, 4, 8, 16, 32} if extended else {0, 2, 4, 8, 16, 32}) or {x['params'][7] for x in original['cases']} != {0, 1}:
        raise RuntimeError('Original slot/key coverage differs')
    for name, item in original['fixture_manifest'].items():
        path = frozen / name
        if path.is_symlink() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise RuntimeError('Original operand/witness changed: ' + name)
    extension = list((DIAGNOSTIC / 'cache/torch').rglob('tensorfold_gdn_v2.so'))
    if len(extension) != 1 or digest(extension[0]) != original['original_extension_sha256']:
        raise RuntimeError('Actual original extension changed')
    if digest(extension[0].parent / 'build.ninja') != original['original_build_ninja_sha256']:
        raise RuntimeError('Actual original compiler flags changed')
    record['actual_controls'] = {}
    for suffix in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck'):
        log = CAMPAIGN / ('equal-input-' + suffix) / 'command.log'
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases = [x for x in rows if 'case' in x]
        complete = [x for x in rows if 'exit_code' in x]
        if len(cases) != cases_count or {x['case'] for x in cases} != set(range(cases_count)) or any(not x['all_bytes_exact'] or x['passes'] != 10 for x in cases):
            raise RuntimeError('Actual native coverage differs: ' + suffix)
        if len(complete) != 1 or complete[0]['exit_code'] or complete[0]['cases'] != cases_count or complete[0]['passes'] != cases_count*10:
            raise RuntimeError('Actual completion differs: ' + suffix)
        value = dict(complete[0], command_log_sha256=digest(log))
        if gate['actual_controls'][suffix] != value:
            raise RuntimeError('Actual comparison report changed')
        record['actual_controls'][suffix] = value
    for item in original['cases']:
        name = 'case-' + str(item['index']).zfill(3)
        actual = CAMPAIGN / 'native-fields' / (name + '-native.bin')
        old = frozen / (name + '-original.bin')
        if actual.read_bytes() != old.read_bytes() or actual.stat().st_size != item['expected_bytes'] or digest(actual) != item['original_sha256']:
            raise RuntimeError('Actual native bytes differ: ' + name)
    if extended:
        prior_root = ROOT / 'evidence/native-gdn-tree-qualification-r1/original-fixtures'
        prior = json.loads((prior_root / 'result.json').read_text())
        if prior['exit_code'] or prior['case_count'] != 142:
            raise RuntimeError('Preceding matrix differs')
        for i in range(142):
            name = 'case-' + str(i).zfill(3)
            for suffix in ('.bin', '-original.bin'):
                old, new = prior_root / (name + suffix), frozen / (name + suffix)
                if old.read_bytes() != new.read_bytes():
                    raise RuntimeError('Original prefix operands/outputs changed')
        stress = original['cases'][142:]
        expected_live = {(slots, keys) for slots in (1, 2, 4, 8, 16, 32) for keys in (0, 1)}
        if len(stress) != 12 or {(x['params'][8], x['params'][7]) for x in stress} != expected_live or any(x['params'][19] != x['params'][8] for x in stress):
            raise RuntimeError('Actual live-slot coverage differs')
        record.update(preceding_operand_output_pairs_unchanged=142, actual_live_slot_cases_exact=12)
    record.update(operator_cases_exact=cases_count, original_native_raw_pairs_verified=cases_count,
                  original_fixture_files_verified=len(original['fixture_manifest']), qualification_sha256=digest(CAMPAIGN / 'result.json'))
    before = json.loads((CAMPAIGN / 'reference-before.json').read_text())
    current = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:
        raise RuntimeError('Reference is active')
    for key in ('Config', 'HostConfig', 'Image', 'Id'):
        if before[key] != current[key]:
            raise RuntimeError('Reference configuration changed')
    canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
    if canon(before['Mounts']) != canon(current['Mounts']):
        raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU occupied')
    record.update(reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    if a.postflight:
        prior = json.loads((OUT / 'verification.json').read_text())
        if prior['exit_code']:
            raise RuntimeError('Collection was not verified')
        files, identities = prior['files'], prior['identities'] + [prior['supervisor']]
        for name, h in files.items():
            if digest(ROOT / 'evidence' / name) != h:
                raise RuntimeError('Archived evidence changed')
        if digest(OUT / 'evidence.tar.gz') != prior['archive_sha256']:
            raise RuntimeError('Archive changed')
        record.update(archive_bytes=prior['archive_bytes'], archive_sha256=prior['archive_sha256'])
    else:
        files, identities = {}, []
        for path in sorted(CAMPAIGN.rglob('*')):
            if path.is_symlink():
                raise RuntimeError('Evidence symlink refused')
            if not path.is_file():
                continue
            files[str(path.relative_to(ROOT / 'evidence'))] = digest(path)
            if path.name.endswith('result.json'):
                item = json.loads(path.read_text())
                possible = [item.get(k) for k in ('supervisor', 'child', 'collector')] + item.get('owned_processes', [])
                identities.extend(x for x in possible if x and 'pid' in x and 'start_ticks' in x)
    unique = {(x['pid'], x['start_ticks']): x for x in identities}
    for pid, ticks in unique:
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks:
            raise RuntimeError('Recorded owned process remains')
    record.update(owned_identities_absent=len(unique), files_verified=len(files))
    if not a.postflight:
        record.update(files=files, identities=identities)
        with tarfile.open(OUT / 'evidence.tar.gz', 'w:gz') as tf:
            for name in files:
                tf.add(ROOT / 'evidence' / name, arcname=name, recursive=False)
        record['archive_bytes'] = (OUT / 'evidence.tar.gz').stat().st_size
        if record['archive_bytes'] > 4 * 1024**3:
            raise RuntimeError('Archive exceeds bounded transport')
        record['archive_sha256'] = digest(OUT / 'evidence.tar.gz')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    save('postflight.json' if a.postflight else 'verification.json', record)
    os.close(fd)
print(json.dumps({k: v for k, v in record.items() if k not in ('files', 'identities')}), flush=True)
raise SystemExit(record['exit_code'])
