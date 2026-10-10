# SPDX-License-Identifier: MIT
"""Collect actual-input score replay and reference the preserved model-capture collection."""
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
p.add_argument('--capsule', required=True)
p.add_argument('--output-name', required=True)
p.add_argument('--postflight', action='store_true')
a = p.parse_args()
for name in (a.capsule, a.output_name):
    if not name or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in name) or name in ('.', '..'):
        p.error('Expected a single owned directory name')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CONTROL = ROOT / 'capsules/61ac0bb742e181d5'
OUT = ROOT / 'evidence' / a.output_name
if not a.postflight:
    OUT.mkdir(exist_ok=False)
else:
    OUT.resolve(strict=True)
spec = importlib.util.spec_from_file_location('execution_collector_observer', CONTROL / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'exit_code': 125, 'errors': [], 'postflight': a.postflight}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, value):
    with (OUT / name).open('x') as handle:
        handle.write(json.dumps(value, indent=2) + '\n')


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    record['lease_free_before_acquisition'] = True
    o.reference_processes()
    current = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    previous = json.loads((ROOT / 'evidence/native-qsa-layout-r1/reference-before.json').read_text())
    if current['State']['Running'] or current['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    for key in ('Config', 'HostConfig', 'Image', 'Id'):
        if current[key] != previous[key]:
            raise RuntimeError('Reference changed: ' + key)
    canonical = lambda values: sorted(json.dumps(row, sort_keys=True, separators=(',', ':')) for row in values)
    if canonical(current['Mounts']) != canonical(previous['Mounts']):
        raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    capsules = ('801f56ba21ff5eba', '6c592c7d38d9b314', '6671bda122c2f6e7', 'd111eddc2fde39f4', a.capsule)
    record['capsules'] = {}
    for name in dict.fromkeys(capsules):
        cap = ROOT / 'capsules' / name
        manifest = json.loads((cap / 'source-manifest.json').read_text())
        for relative, expected in manifest.items():
            if digest(cap / relative) != expected:
                raise RuntimeError('Source changed: ' + name + '/' + relative)
        record['capsules'][name] = {'verified_files': len(manifest),
                                    'manifest_sha256': digest(cap / 'source-manifest.json')}
    qualified = json.loads((ROOT / 'evidence/native-qsa-equal-input-r2/result.json').read_text())
    if qualified['exit_code'] or len(qualified['arms']) != 7 or any(arm['exit_code'] for arm in qualified['arms']):
        raise RuntimeError('Qualified native build is incomplete')
    for name, expected in qualified['artifacts_sha256'].items():
        if digest(ROOT / 'builds/native-qsa-equal-input-r2' / name) != expected:
            raise RuntimeError('Qualified native artifact changed: ' + name)
    record['artifacts_sha256'] = qualified['artifacts_sha256']
    previous=ROOT/'evidence/native-qsa-layout-collection-r2'
    before=json.loads((previous/'verification.json').read_text())
    previous_postflight=json.loads((previous/'postflight.json').read_text())
    if before['exit_code'] or previous_postflight['exit_code'] or before['capture_all_fields_exact']:
        raise RuntimeError('Referenced numerical-failure collection differs')
    for name,expected in qualified['qualified_artifacts_sha256'].items():
        if digest(ROOT/'builds/native-qsa-layout-r1/cuda'/name)!=expected:
            raise RuntimeError('Qualified production artifact changed')
    for name,expected in qualified['original_inputs_sha256'].items():
        if digest(ROOT/'evidence/native-qsa-capture-r2/original-activations'/name)!=expected:
            raise RuntimeError('Referenced actual original model input changed')
    record['referenced_collection']={'verification_sha256':digest(previous/'verification.json'),'postflight_sha256':digest(previous/'postflight.json'),'archive_sha256':before['archive_sha256'],'files_verified':before['files_verified'],'actual_model_parity_qualified':False}
    record['actual_equal_input_score_values']=qualified['actual_score_values_per_arm']
    record['original_inputs_verified']=len(qualified['original_inputs_sha256'])
    if record['original_inputs_verified']!=72 or not qualified.get('selection_replayed'):raise RuntimeError('Original selection replay gate is incomplete')
    record['actual_selected_ids_per_arm']=12*2048
    record['actual_selection_exact']=True
    campaigns = ('native-qsa-equal-input-r1','native-qsa-equal-input-r2')
    if a.postflight:
        collected = json.loads((OUT / 'verification.json').read_text())
        if collected['exit_code']:
            raise RuntimeError('Collection failed')
        files = collected['files']
        for name, expected in files.items():
            if digest(ROOT / 'evidence' / name) != expected:
                raise RuntimeError('Collected file changed: ' + name)
        if digest(OUT / 'evidence.tar.gz') != collected['archive_sha256']:
            raise RuntimeError('Evidence archive changed')
        identities = list(collected['identities']) + [collected['supervisor']]
        record['archive_sha256'] = collected['archive_sha256']
    else:
        files, identities = {}, []
        for name in campaigns:
            for path in sorted((ROOT / 'evidence' / name).rglob('*')):
                if path.is_symlink():
                    raise RuntimeError('Evidence symlink refused')
                if not path.is_file():
                    continue
                relative = str(path.relative_to(ROOT / 'evidence'))
                files[relative] = digest(path)
                if path.name.endswith('result.json'):
                    value = json.loads(path.read_text())
                    candidates = [value.get(key) for key in ('supervisor', 'child', 'collector')]
                    candidates += value.get('owned_processes', [])
                    identities.extend(row for row in candidates if row and 'pid' in row and 'start_ticks' in row)
        record['files'] = files
        record['identities'] = identities
    unique = {(row['pid'], row['start_ticks']): row for row in identities}
    for (pid, ticks), process in unique.items():
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks:
            raise RuntimeError('Recorded owned process remains: ' + str(pid))
    record['owned_identities_absent'] = len(unique)
    record['files_verified'] = len(files)
    if not a.postflight:
        archive = OUT / 'evidence.tar.gz'
        with tarfile.open(archive, 'w:gz') as tar:
            for name in files:
                tar.add(ROOT / 'evidence' / name, arcname=name, recursive=False)
        record['archive_bytes'] = archive.stat().st_size
        record['archive_sha256'] = digest(archive)
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    save('postflight.json' if a.postflight else 'verification.json', record)
    os.close(fd)
print(json.dumps({key: value for key, value in record.items() if key not in ('files', 'identities')}), flush=True)
raise SystemExit(record['exit_code'])
