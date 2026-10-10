# SPDX-License-Identifier: MIT
"""Immutable multi packets/raw witnesses and independent owned retirement checks."""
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
for key in ('capsule', 'attempt'): p.add_argument('--' + key, required=True)
p.add_argument('--postflight', action='store_true')
a = p.parse_args()
allowed = {f'native-gdn-multi-{mode}-collection-r1': mode for mode in ('packets', 'original', 'native')}
if a.attempt not in allowed or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned multi collection/capsule')
mode = allowed[a.attempt]
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
PRIOR = ROOT / 'evidence/native-gdn-multi-qualification-r1'
CAMPAIGN = ROOT / 'evidence/native-gdn-multi-qualification-r2'
FROZEN = PRIOR / 'original-fixtures'
OUT = ROOT / 'evidence' / a.attempt
if a.postflight: OUT.resolve(strict=True)
else: OUT.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('gdn_multi_collection_observer', SOURCE / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec); spec.loader.exec_module(o)
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'exit_code': 125, 'errors': [],
          'scope': 'Immutable evidence, artifact and process-retirement verification only',
          'postflight': a.postflight, 'mode': mode, 'production_model_selection': False,
          'complete_conversion_accepted': False, 'performance_accepted': False}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''): h.update(block)
    return h.hexdigest()


def save(name, value):
    with (OUT / name).open('x') as handle: handle.write(json.dumps(value, indent=2) + '\n')


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    gate = json.loads((CAMPAIGN / 'result.json').read_text())
    expected = [('diagnostic-build', 0), ('preserved-original-verification', 0), ('comparison-negative', 99)]
    expected += [('equal-input-' + name, 0) for name in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck')]
    if gate['exit_code'] or not gate.get('ended_ns') or [(x['name'], x['exit_code']) for x in gate['arms']] != expected:
        raise RuntimeError('Actual multi qualification arm coverage differs')
    if not gate['all_fields_exact'] or not gate['numerical_qualified'] or gate['operator_cases_exact'] != 34 or (
            gate['production_model_selection'] or gate['complete_conversion_accepted'] or gate['performance_accepted']):
        raise RuntimeError('Qualification acceptance scope differs')
    for name, h in gate['retained_artifacts_sha256'].items():
        if digest(Path(name)) != h: raise RuntimeError('Retained artifact changed: ' + name)
    build = ROOT / 'builds/native-gdn-multi-qualification-r2'
    for name, h in gate['diagnostic_artifacts_sha256'].items():
        if digest(build / name) != h: raise RuntimeError('Qualified diagnostic changed: ' + name)
    names = [a.capsule, '801f56ba21ff5eba', 'cbd628562405cd9b', '7ca968784f61c0fd',
             '047c6896b0b0fe7f', '5d28654e6f10704b', '071816ac0e263ea3']
    for source in [ROOT / 'capsules' / name for name in names] + [SOURCE, ROOT / 'builds/native-gdn-prefill-restore-r1/source']:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(source / name) != h: raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    if digest(PRIOR / 'result.json') != '59dce26e4651f31a7c492a4486c4e4d1d92aa8a96b6b08a43c348e55183d007e':
        raise RuntimeError('Preserved parser failure differs')
    original = json.loads((FROZEN / 'result.json').read_text())
    if original['exit_code'] or original['case_count'] != 34 or digest(FROZEN / 'result.json') != gate['fixture_report_sha256']:
        raise RuntimeError('Original fixture binding differs')
    if {x['params'][5] for x in original['cases']} != {24, 48} or {x['layers'] for x in original['cases']} != {1, 2, 36} or (
            {x['params'][2] for x in original['cases']} != {1, 3} or {x['pending_mode'] for x in original['cases']} != {'none', 'mixed', 'all'}):
        raise RuntimeError('Original multi geometry coverage differs')
    for name, item in original['fixture_manifest'].items():
        path = FROZEN / name
        if path.is_symlink() or path.stat().st_size != item['bytes'] or digest(path) != item['sha256']:
            raise RuntimeError('Original operands/witness changed: ' + name)
    record['actual_controls'] = {}
    for suffix in ('ordinary', 'asan', 'memcheck', 'initcheck', 'racecheck', 'synccheck'):
        log = CAMPAIGN / ('equal-input-' + suffix) / 'command.log'
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.startswith('{')]
        cases = [x for x in rows if 'case' in x]; done = [x for x in rows if 'exit_code' in x]
        if len(cases) != 34 or {x['case'] for x in cases} != set(range(34)) or any(not x['all_bytes_exact'] or x['passes'] != 13 for x in cases):
            raise RuntimeError('Actual native multi case/replay coverage differs: ' + suffix)
        if len(done) != 1 or done[0]['exit_code'] or done[0]['cases'] != 34 or done[0]['passes'] != 442 or done[0]['fields_exact'] != 8364:
            raise RuntimeError('Actual native completion differs: ' + suffix)
        value = dict(done[0], command_log_sha256=digest(log))
        if gate['actual_controls'][suffix] != value: raise RuntimeError('Actual comparison report changed')
        if suffix in ('memcheck', 'initcheck', 'synccheck') and 'ERROR SUMMARY: 0 errors' not in log.read_text():
            raise RuntimeError('Actual CUDA sanitizer summary differs: ' + suffix)
        if suffix == 'racecheck' and '0 errors, 0 warnings' not in log.read_text():
            raise RuntimeError('Actual racecheck summary differs')
        record['actual_controls'][suffix] = value
    raw_bytes = 0
    for item in original['cases']:
        name = 'case-' + str(item['index']).zfill(3)
        native = CAMPAIGN / 'native-fields' / (name + '-native.bin')
        old = FROZEN / (name + '-original.bin')
        if native.stat().st_size != item['expected_bytes'] or digest(native) != item['sha256'] or digest(old) != item['sha256']:
            raise RuntimeError('Complete native raw binding differs: ' + name)
        with native.open('rb') as x, old.open('rb') as y:
            for block in iter(lambda: x.read(1024 * 1024), b''):
                if block != y.read(len(block)): raise RuntimeError('Actual native raw bytes differ: ' + name)
            if y.read(1): raise RuntimeError('Actual original raw length differs')
        raw_bytes += 2 * item['expected_bytes']
        if item['index'] < 32:
            prior_native = PRIOR / 'native-fields' / (name + '-native.bin')
            if prior_native.stat().st_size != item['expected_bytes'] or digest(prior_native) != item['sha256']:
                raise RuntimeError('Preserved preceding raw comparison differs: ' + name)
    before = json.loads((CAMPAIGN / 'reference-before.json').read_text())
    current = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    if o.reference_processes() or current['State']['Running'] or current['State']['Pid']:
        raise RuntimeError('Reference is active')
    for key in ('Config', 'HostConfig', 'Image', 'Id'):
        if before[key] != current[key]: raise RuntimeError('Reference configuration changed')
    canon = lambda xs: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in xs)
    if canon(before['Mounts']) != canon(current['Mounts']): raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU is occupied')
    record.update(operator_cases_exact=34, original_native_raw_pairs_verified=34,
                  direct_raw_bytes_compared_including_both_sides=raw_bytes, qualification_sha256=digest(CAMPAIGN / 'result.json'),
                  preceding_complete_raw_pairs_preserved=32,
                  reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    files = {}; identities = []
    # Every collection carries both attempts' metadata, complete original flags/
    # manifests and its selected raw part. Authoritative originals stay in r1.
    for campaign in (PRIOR, CAMPAIGN):
        for path in sorted(campaign.rglob('*')):
            if path.is_symlink(): raise RuntimeError('Evidence symlink refused')
            if not path.is_file(): continue
            selected = path.suffix in ('.json', '.jsonl', '.log', '.ninja', '.txt')
            if path.suffix == '.bin':
                selected = ((mode == 'packets' and path.parent == FROZEN and path.name.endswith('.bin') and '-original' not in path.name) or
                            (mode == 'original' and path.parent == FROZEN and path.name.endswith('-original.bin')) or
                            (mode == 'native' and path.parent in (CAMPAIGN / 'native-fields', PRIOR / 'native-fields') and path.name.endswith('-native.bin')))
            if selected: files[str(path.relative_to(ROOT / 'evidence'))] = digest(path)
            if path.name.endswith('result.json'):
                item = json.loads(path.read_text())
                candidates = [item.get(k) for k in ('supervisor', 'child', 'collector')] + item.get('owned_processes', [])
                identities.extend(x for x in candidates if x and 'pid' in x and 'start_ticks' in x)
    if a.postflight:
        prior = json.loads((OUT / 'verification.json').read_text())
        if prior['exit_code'] or files != prior['files']: raise RuntimeError('Archived evidence changed')
        if digest(OUT / 'evidence.tar.gz') != prior['archive_sha256']: raise RuntimeError('Archive changed')
        identities.append(prior['supervisor'])
        record.update(archive_bytes=prior['archive_bytes'], archive_sha256=prior['archive_sha256'])
    unique = {(x['pid'], x['start_ticks']): x for x in identities}
    for pid, ticks in unique:
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks: raise RuntimeError('Recorded owned process remains')
    record.update(owned_identities_absent=len(unique), files_verified=len(files))
    if not a.postflight:
        record.update(files=files, identities=identities)
        with tarfile.open(OUT / 'evidence.tar.gz', 'w:gz', compresslevel=1) as tf:
            for name in files: tf.add(ROOT / 'evidence' / name, arcname=name, recursive=False)
        record['archive_bytes'] = (OUT / 'evidence.tar.gz').stat().st_size
        if record['archive_bytes'] > 4 * 1024**3: raise RuntimeError('Archive exceeds bounded transport')
        record['archive_sha256'] = digest(OUT / 'evidence.tar.gz')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns(); save('postflight.json' if a.postflight else 'verification.json', record); os.close(fd)
print(json.dumps({k: v for k, v in record.items() if k not in ('files', 'identities')}), flush=True)
raise SystemExit(record['exit_code'])
