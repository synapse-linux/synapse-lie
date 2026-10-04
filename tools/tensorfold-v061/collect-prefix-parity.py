# SPDX-License-Identifier: MIT
"""Verify owned prefix counterexamples without accepting failed numerical gates."""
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
p.add_argument('--attempt', required=True)
p.add_argument('--postflight', action='store_true')
a = p.parse_args()
for value in (a.capsule, a.attempt):
    if not value or value in ('.', '..') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-.' for c in value):
        p.error('Expected a single owned directory name')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
COMPILED = ROOT / 'capsules/6c592c7d38d9b314'
OUT = ROOT / 'evidence' / a.attempt
if not a.postflight:
    OUT.mkdir(exist_ok=False)
else:
    OUT.resolve(strict=True)
spec = importlib.util.spec_from_file_location('prefix_collector_observer', COMPILED / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'exit_code': 125, 'errors': [], 'postflight': a.postflight,
          'numerical_conversion_accepted': False, 'performance_accepted': False,
          'scope': 'Immutable evidence, artifact and process-retirement verification only'}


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
    if o.reference_processes():
        raise RuntimeError('Reference process remains')
    current = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    previous = json.loads((ROOT / 'evidence/native-qsa-layout-r1/reference-before.json').read_text())
    if current['State']['Running'] or current['State']['Pid']:
        raise RuntimeError('Reference must remain stopped')
    for key in ('Config', 'HostConfig', 'Image', 'Id'):
        if current[key] != previous[key]:
            raise RuntimeError('Reference changed: ' + key)
    canonical = lambda values: sorted(json.dumps(v, sort_keys=True, separators=(',', ':')) for v in values)
    if canonical(current['Mounts']) != canonical(previous['Mounts']):
        raise RuntimeError('Reference mounts changed')
    if o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU clients remain')
    record.update(reference_stopped=True, reference_configuration_preserved=True,
                  gpu_free=True, lease_free_before_acquisition=True)
    qualified = json.loads((ROOT / 'evidence/native-qsa-layout-r1/result.json').read_text())
    if qualified['exit_code'] or len(qualified['arms']) != 20 or any(v['exit_code'] for v in qualified['arms']):
        raise RuntimeError('Qualified native build is incomplete')
    for name, expected in qualified['artifacts_sha256'].items():
        if digest(ROOT / 'builds/native-qsa-layout-r1/cuda' / name) != expected:
            raise RuntimeError('Qualified native artifact changed: ' + name)
    record['qualified_artifacts_sha256'] = qualified['artifacts_sha256']
    counterexamples = ('native-qsa-prefix-capture-r1', 'native-gdn-prefix-capture-r1',
                      'native-attn-hc-prefix-capture-r1', 'native-moe-prefix-capture-r1')
    successful = ('native-router-weights-r1', 'native-router-qualification-r1',
                  'native-router-prefix-parity-r1', 'native-router-128k-capture-r1',
                  'native-router-128k-parity-r1')
    campaigns = counterexamples + successful
    record['campaigns'] = {}
    capsules = {'801f56ba21ff5eba', '6c592c7d38d9b314', a.capsule}
    for name in counterexamples:
        root = ROOT / 'evidence' / name
        receipt = json.loads((root / 'result.json').read_text())
        if receipt['exit_code'] != 125 or len(receipt['arms']) != 3 or any(v['exit_code'] for v in receipt['arms']):
            raise RuntimeError('Expected preserved failed numerical gate with successful arms: ' + name)
        if not receipt.get('ended_ns') or not receipt.get('gpu_free') or not receipt.get('reference_configuration_preserved'):
            raise RuntimeError('Campaign postflight incomplete: ' + name)
        if receipt['compiled_runtime_files_identical'] != 179 or receipt['production_files_changed']:
            raise RuntimeError('Campaign changed production: ' + name)
        if receipt['prompt_file_sha256'] != '9e7cc32e8557b2b939b3941b94fdab6751bba545f2033d4a99a772479d9d49a7':
            raise RuntimeError('Actual4K prompt differs: ' + name)
        observer = ROOT / 'builds' / name / 'test-cuda-qsa-prefix-capture'
        if digest(observer) != receipt['observer_executable_sha256']:
            raise RuntimeError('Observer executable changed: ' + name)
        source = Path(receipt['capsule'])
        if source.parent != ROOT / 'capsules':
            raise RuntimeError('Unexpected diagnostic source location')
        capsules.add(source.name)
        manifest = json.loads((root / 'activation-manifest.json').read_text())
        for relative, expected in manifest.items():
            path = Path(relative)
            if path.is_absolute() or '..' in path.parts or (root / path).is_symlink():
                raise RuntimeError('Unexpected activation path')
            if digest(root / path) != expected:
                raise RuntimeError('Captured activation changed: ' + name + '/' + relative)
        fields = json.loads((root / 'field-comparison.json').read_text())['fields']
        if not fields or all(v['exact'] for v in fields):
            raise RuntimeError('Expected actual numerical counterexample: ' + name)
        for field in fields:
            for side in ('native', 'original'):
                if manifest[side + '-activations/' + field['name']] != field[side + '_sha256']:
                    raise RuntimeError('Captured field binding differs')
            if field['exact'] != (field['native_sha256'] == field['original_sha256']):
                raise RuntimeError('Captured equality claim differs')
        record['campaigns'][name] = {'exit_code': 125, 'fields_compared': len(fields),
                                     'exact_fields': sum(v['exact'] for v in fields),
                                     'activation_files_verified': len(manifest),
                                     'observer_executable_sha256': receipt['observer_executable_sha256'],
                                     'first_output_equal': receipt.get('first_output_equal'),
                                     'errors': receipt['errors']}
    correction = json.loads((ROOT / 'evidence/native-router-qualification-r1/result.json').read_text())
    if correction['runtime_changes'] != ['kernels/cuda/moe.cu'] or correction['production_files_verified'] != 179:
        raise RuntimeError('Correction scope differs')
    source = Path(correction['compiled_source'])
    if source != ROOT / 'builds/native-router-qualification-r1/source':
        raise RuntimeError('Unexpected correction source root')
    if digest(source / 'source-manifest.json') != correction['compiled_source_manifest_sha256']:
        raise RuntimeError('Correction source manifest differs')
    manifest = json.loads((source / 'source-manifest.json').read_text())
    for relative, expected in manifest.items():
        if digest(source / relative) != expected:
            raise RuntimeError('Correction source changed: ' + relative)
    record['corrected_source_files_verified'] = len(manifest)
    for name, expected in correction['artifacts_sha256'].items():
        if digest(ROOT / 'builds/native-router-qualification-r1/cuda' / name) != expected:
            raise RuntimeError('Corrected artifact changed: ' + name)
    record['corrected_artifacts_sha256'] = correction['artifacts_sha256']
    for name in successful:
        root = ROOT / 'evidence' / name
        receipt = json.loads((root / 'result.json').read_text())
        if receipt['exit_code'] or any(v['exit_code'] for v in receipt['arms']) or not receipt.get('ended_ns'):
            raise RuntimeError('Successful component/control incomplete: ' + name)
        if not receipt.get('gpu_free') or not receipt.get('reference_configuration_preserved'):
            raise RuntimeError('Successful campaign postflight incomplete: ' + name)
        # The first isolated probe/qualifier records verified source IDs,
        # rather than a redundant capsule path. Preserve those receipts.
        if receipt.get('capsule'):
            cap = Path(receipt['capsule'])
        else:
            names = set(receipt['source_files_verified']) - {'801f56ba21ff5eba', '6c592c7d38d9b314'}
            if len(names) != 1:
                raise RuntimeError('Ambiguous diagnostic source binding')
            cap = ROOT / 'capsules' / names.pop()
        if cap.parent != ROOT / 'capsules':
            raise RuntimeError('Unexpected successful campaign capsule')
        capsules.add(cap.name)
        if receipt.get('observer_executable_sha256'):
            executable = ROOT / 'builds' / name / ('test-cuda-qsa-capture' if '128k' in name else 'test-cuda-qsa-prefix-capture')
            if digest(executable) != receipt['observer_executable_sha256']:
                raise RuntimeError('Successful observer artifact changed')
        comparison = root / 'field-comparison.json'
        if comparison.exists():
            fields = json.loads(comparison.read_text())['fields']
            if not receipt['all_fields_exact'] or not all(v['exact'] for v in fields):
                raise RuntimeError('Successful model field gate differs')
            for field in fields:
                filename = field.get('name') or f"layer-{field['layer']:02d}-{field['field']}.bin"
                for side in ('native', 'original'):
                    if digest(root / (side + '-activations') / filename) != field[side + '_sha256']:
                        raise RuntimeError('Successful model field changed')
        if name.endswith('128k-parity-r1') and (not receipt['all_full_ids_equal'] or receipt['full_output_witnesses'] != 2):
            raise RuntimeError('Complete256-output control differs')
        record['campaigns'][name] = {'exit_code': 0, 'arms': len(receipt['arms']),
                                     'fields_compared': receipt.get('fields_compared'),
                                     'all_fields_exact': receipt.get('all_fields_exact'),
                                     'all_full_ids_equal': receipt.get('all_full_ids_equal')}
    record['capsules'] = {}
    for name in sorted(capsules):
        cap = ROOT / 'capsules' / name
        manifest = json.loads((cap / 'source-manifest.json').read_text())
        for relative, expected in manifest.items():
            if digest(cap / relative) != expected:
                raise RuntimeError('Immutable source changed: ' + name + '/' + relative)
        record['capsules'][name] = {'verified_files': len(manifest),
                                    'manifest_sha256': digest(cap / 'source-manifest.json')}
    if a.postflight:
        collected = json.loads((OUT / 'verification.json').read_text())
        if collected['exit_code']:
            raise RuntimeError('Collection failed')
        files = collected['files']
        identities = list(collected['identities']) + [collected['supervisor']]
        for name, expected in files.items():
            if digest(ROOT / 'evidence' / name) != expected:
                raise RuntimeError('Collected proof changed: ' + name)
        if digest(OUT / 'evidence.tar.gz') != collected['archive_sha256']:
            raise RuntimeError('Evidence archive changed')
        record['archive_sha256'] = collected['archive_sha256']
        record['archive_bytes'] = collected['archive_bytes']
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
                    identities.extend(v for v in candidates if v and 'pid' in v and 'start_ticks' in v)
        record['files'] = files
        record['identities'] = identities
    unique = {(v['pid'], v['start_ticks']): v for v in identities}
    for pid, ticks in unique:
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks:
            raise RuntimeError('Recorded owned process remains: ' + str(pid))
    record['owned_identities_absent'] = len(unique)
    record['files_verified'] = len(files)
    if not a.postflight:
        archive = OUT / 'evidence.tar.gz'
        with tarfile.open(archive, 'w:gz') as tf:
            for name in files:
                tf.add(ROOT / 'evidence' / name, arcname=name, recursive=False)
        record['archive_bytes'] = archive.stat().st_size
        record['archive_sha256'] = digest(archive)
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    save('postflight.json' if a.postflight else 'verification.json', record)
    os.close(fd)
print(json.dumps({k: v for k, v in record.items() if k not in ('files', 'identities')}), flush=True)
raise SystemExit(record['exit_code'])
