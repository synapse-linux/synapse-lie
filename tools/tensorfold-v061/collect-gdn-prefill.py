# SPDX-License-Identifier: MIT
"""Collect the selected prefill proof after all owned GPU arms retire."""
from pathlib import Path
import argparse
import fcntl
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
if a.attempt != 'native-gdn-prefill-collection-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected the known owned prefill collection/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
CAP = ROOT / 'capsules' / a.capsule
SOURCE = ROOT / 'builds/native-deferred-flow-qualification-r2/source'
CAMPAIGN = ROOT / 'evidence/native-gdn-prefill-restore-r1'
OUT = ROOT / 'evidence' / a.attempt
if a.postflight:
    OUT.resolve(strict=True)
else:
    OUT.mkdir(exist_ok=False)


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


o = module('gdn_prefill_collection_observer', SOURCE / 'tools/spark-run.py')
v = module('gdn_prefill_collection_verifier', CAP / 'tools/tensorfold-v061/gdn-prefill-evidence.py')
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)
record = {'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()), 'exit_code': 125, 'errors': [],
          'scope': 'Immutable evidence, artifact and process-retirement verification only', 'postflight': a.postflight,
          'production_model_selection': False, 'complete_conversion_accepted': False, 'performance_accepted': False}


def save(name, value):
    with (OUT / name).open('x') as handle:
        handle.write(json.dumps(value, indent=2) + '\n')


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    for name, h in v.read(CAP / 'source-manifest.json').items():
        if v.digest(CAP / name) != h:
            raise RuntimeError('Immutable collection source changed')
    proof = v.verify_binding(ROOT)
    record.update({k: value for k, value in proof.items() if k != 'raw_fields'})
    before = v.read(CAMPAIGN / 'reference-before.json')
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
        prior = v.read(OUT / 'verification.json')
        if prior['exit_code'] or prior['qualification_sha256'] != record['qualification_sha256']:
            raise RuntimeError('Collection was not verified or qualification changed')
        files, identities = prior['files'], prior['identities'] + [prior['supervisor']]
        for name, h in files.items():
            if v.digest(ROOT / 'evidence' / name) != h:
                raise RuntimeError('Archived prefill evidence changed')
        if v.digest(OUT / 'evidence.tar.gz') != prior['archive_sha256']:
            raise RuntimeError('Prefill archive changed')
        record.update(archive_bytes=prior['archive_bytes'], archive_sha256=prior['archive_sha256'])
    else:
        files, identities = {}, []
        for path in sorted(CAMPAIGN.rglob('*')):
            if path.is_symlink():
                raise RuntimeError('Evidence symlink refused')
            if not path.is_file():
                continue
            files[str(path.relative_to(ROOT / 'evidence'))] = v.digest(path)
            if path.name.endswith('result.json'):
                item = v.read(path)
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
        record['archive_sha256'] = v.digest(OUT / 'evidence.tar.gz')
    record['exit_code'] = 0
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    save('postflight.json' if a.postflight else 'verification.json', record)
    os.close(fd)
print(json.dumps({k: value for k, value in record.items() if k not in ('files', 'identities')}), flush=True)
raise SystemExit(record['exit_code'])
