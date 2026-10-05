# SPDX-License-Identifier: MIT
"""Immutable window witnesses and independent owned process/lease postflight."""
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
if a.attempt != 'native-window-shift-collection-r1' or len(a.capsule) != 16 or any(
        c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned window collection/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CAMPAIGN = ROOT / 'evidence/native-window-shift-qualification-r1'
BUILD = ROOT / 'builds/native-window-shift-qualification-r1'
OUT = ROOT / 'evidence' / a.attempt
if a.postflight:
    OUT.resolve(strict=True)
else:
    OUT.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('window_collection_observer', SOURCE / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
spec = importlib.util.spec_from_file_location('window_collection_evidence',
    ROOT / 'capsules' / a.capsule / 'tools/tensorfold-v061/window-shift-evidence.py')
e = importlib.util.module_from_spec(spec)
spec.loader.exec_module(e)
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'exit_code': 125, 'errors': [],
          'scope': 'Immutable evidence, artifact and process-retirement verification only',
          'postflight': a.postflight, 'production_model_selection': False,
          'complete_conversion_accepted': False, 'performance_accepted': False}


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
    if digest(CAMPAIGN / 'result.json') != '2bf4d0b3060c102d44eb418697f43eba2bf8dc0df04ef2d6360c00f45315320c':
        raise RuntimeError('Frozen original/native numerical qualification changed')
    gate = json.loads((CAMPAIGN / 'result.json').read_text())
    expected = [('sm121-build', 0), ('cpu-contract-ordinary', 0), ('cpu-contract-asan', 0)]
    modes = ('ordinary', 'memcheck', 'initcheck', 'racecheck', 'synccheck')
    expected += [('equal-input-' + mode, 0) for mode in modes]
    if gate['exit_code'] or not gate.get('ended_ns') or [(x['name'], x['exit_code']) for x in gate['arms']] != expected:
        raise RuntimeError('Actual qualification arm coverage differs')
    if not gate['numerical_qualified'] or not gate['sources_and_artifacts_preserved'] or (
            gate['production_model_selection'] or gate['complete_conversion_accepted'] or gate['performance_accepted']):
        raise RuntimeError('Qualification acceptance scope differs')
    for name, _ in expected:
        arm = json.loads((CAMPAIGN / name / 'result.json').read_text())
        if arm['exit_code'] or arm['errors'] or arm.get('signals') or not arm['container_removed'] or (
                arm['container_exit_code'] or arm['state_after']['Running'] or arm['state_after']['Pid'] or
                arm['state_after']['ExitCode'] or arm['gpu'] != name.startswith('equal-input-') or
                arm['image'] != 'sha256:05620ace4085baa58e1e4049cd6e9512c5c54959d32744019766672a5d2c824a'):
            raise RuntimeError('Owned container result/retirement differs: ' + name)
    record['owned_containers_removed'] = len(expected)
    for name, h in gate['retained_artifacts_sha256'].items():
        if digest(Path(name)) != h:
            raise RuntimeError('Retained artifact changed: ' + name)
    if len(gate['retained_artifacts_sha256']) != 65:
        raise RuntimeError('Preserved artifact inventory differs')
    for name, h in gate['candidate_artifacts_sha256'].items():
        if digest(BUILD / name) != h:
            raise RuntimeError('Qualified candidate artifact changed: ' + name)
    sources = [Path(name) for name in gate['source_files_verified']]
    sources.append(ROOT / 'capsules' / a.capsule)
    if Path(gate['capsule']).name != 'a6afa8490362bf21':
        raise RuntimeError('Qualified numerical source capsule differs')
    for source in sources:
        manifest = json.loads((source / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(source / name) != h:
                raise RuntimeError('Immutable source changed: ' + name)
        record.setdefault('source_files_verified', {})[str(source)] = len(manifest)
    record.update(e.audit_operators(CAMPAIGN))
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
        raise RuntimeError('GPU is occupied')
    record.update(qualification_sha256=digest(CAMPAIGN / 'result.json'),
                  reference_stopped=True, reference_configuration_preserved=True, gpu_free=True)
    files = {}
    identities = [gate['supervisor']]
    for path in sorted(CAMPAIGN.rglob('*')):
        if path.is_symlink():
            raise RuntimeError('Evidence symlink refused')
        if not path.is_file():
            continue
        if path.suffix not in ('.json', '.jsonl', '.log', '.gz'):
            raise RuntimeError('Uninventoried qualified evidence member')
        files[str(path.relative_to(ROOT / 'evidence'))] = digest(path)
        if path.name.endswith('result.json'):
            item = json.loads(path.read_text())
            candidates = [item.get(k) for k in ('supervisor', 'child', 'collector')] + item.get('owned_processes', [])
            identities.extend(x for x in candidates if x and 'pid' in x and 'start_ticks' in x)
    record['original_jit_artifacts_sha256'] = {str(path.relative_to(BUILD)): digest(path)
        for path in sorted((BUILD / 'cache').rglob('*')) if path.is_file() and not path.is_symlink()}
    if a.postflight:
        prior = json.loads((OUT / 'verification.json').read_text())
        if prior['exit_code'] or files != prior['files'] or (
                record['original_jit_artifacts_sha256'] != prior['original_jit_artifacts_sha256']):
            raise RuntimeError('Archived evidence/compiler artifacts changed')
        if digest(OUT / 'evidence.tar.gz') != prior['archive_sha256']:
            raise RuntimeError('Archive changed')
        identities.append(prior['supervisor'])
        record.update(archive_bytes=prior['archive_bytes'], archive_sha256=prior['archive_sha256'])
    unique = {(x['pid'], x['start_ticks']): x for x in identities}
    for pid, ticks in unique:
        live = o.identity(pid)
        if live and live['start_ticks'] == ticks:
            raise RuntimeError('Recorded owned process remains')
    record.update(owned_identities_absent=len(unique), files_verified=len(files))
    if not a.postflight:
        record.update(files=files, identities=identities)
        with tarfile.open(OUT / 'evidence.tar.gz', 'w:gz', compresslevel=1) as tf:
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
print(json.dumps({k: v for k, v in record.items() if k not in ('files', 'identities', 'original_jit_artifacts_sha256')}), flush=True)
raise SystemExit(record['exit_code'])
