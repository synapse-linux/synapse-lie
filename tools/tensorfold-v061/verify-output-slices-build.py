# SPDX-License-Identifier: MIT
"""Read-only postflight of the completed SDK delta; retain its failed receipt."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--capsule', required=True)
p.add_argument('--attempt', required=True)
a = p.parse_args()
if a.attempt != 'native-output-slices-verify-r1' or len(a.capsule) != 16 or any(c not in '0123456789abcdef' for c in a.capsule):
    p.error('Expected owned postflight attempt/capsule')
ROOT = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
SOURCE = ROOT / 'builds/native-qwen-cycle-model-build-r2/source'
PRIOR = ROOT / 'evidence/native-output-slices-build-r1'
BUILD = ROOT / 'builds/native-output-slices-build-r1'
CAP = ROOT / 'capsules' / a.capsule
OUT = ROOT / 'evidence' / a.attempt
OUT.mkdir(exist_ok=False)
spec = importlib.util.spec_from_file_location('slices_verify_observer', SOURCE / 'tools/spark-run.py')
o = importlib.util.module_from_spec(spec)
spec.loader.exec_module(o)
record = {'scope': __doc__, 'started_ns': time.time_ns(), 'supervisor': o.identity(os.getpid()),
          'capsule': str(CAP), 'exit_code': 125, 'errors': [], 'arms': [],
          'gpu_model_forward': False, 'algorithmic_parity_accepted': False,
          'performance_accepted': False}
fd = os.open(ROOT / 'coordination/gpu.lock', os.O_RDWR | os.O_NOFOLLOW)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def absent(item):
    now = o.identity(item['pid'])
    if now and now['start_ticks'] == item['start_ticks']:
        raise RuntimeError('Owned predecessor identity is still live')


def canonical(mounts):
    return sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in mounts)


try:
    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    record['lease'] = o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    if (record['lease']['device'], record['lease']['inode']) != (66306, 35395086):
        raise RuntimeError('Persistent lease identity changed')
    failure = digest(PRIOR / 'result.json')
    if failure != '328f6deaadb6bdc5b63199bdc0d8eb1504c1fc475ee51306891b0dfdd94da22b':
        raise RuntimeError('Retained failed postflight changed')
    previous = json.loads((PRIOR / 'result.json').read_text())
    if previous['exit_code'] != 125 or not previous['ended_ns'] or previous['errors'] != [
            {'phase': 'postflight', 'type': 'RuntimeError', 'message': 'Reference configuration changed'}]:
        raise RuntimeError('Unexpected predecessor failure')
    if [(x['name'], x['exit_code']) for x in previous['arms']] != [('cpu-release', 0), ('cpu-san', 0), ('sdk-delta', 0)]:
        raise RuntimeError('Build and ARM64 fixtures are not complete')
    absent(previous['supervisor'])
    for arm in previous['arms']:
        start = json.loads((PRIOR / arm['name'] / 'start.json').read_text())
        absent(start['child'])
    for root in [Path(x) for x in previous['source_files_verified']] + [CAP]:
        manifest = json.loads((root / 'source-manifest.json').read_text())
        for name, h in manifest.items():
            if digest(root / name) != h:
                raise RuntimeError('Frozen source changed: ' + str(root / name))
        record.setdefault('source_files_verified', {})[str(root)] = len(manifest)
    artifacts = dict(previous['retained_artifacts_sha256'])
    artifacts.update({str(BUILD / 'cuda' / name): h for name, h in previous['candidate_artifacts_sha256'].items()})
    for path, expected in artifacts.items():
        if digest(Path(path)) != expected:
            raise RuntimeError('Retained/candidate artifact changed: ' + path)
    reference = json.loads(o.query(['docker', 'inspect', o.REFERENCE_CONTAINER]))[0]
    (OUT / 'reference.json').write_text(json.dumps(reference, indent=2) + '\n')
    before = json.loads((PRIOR / 'reference-before.json').read_text())
    after = json.loads((PRIOR / 'reference-after.json').read_text())
    for snapshot in (after, reference):
        for key in ('Id', 'Image', 'Config', 'HostConfig'):
            if before[key] != snapshot[key]:
                raise RuntimeError('Reference configuration changed: ' + key)
        if canonical(before['Mounts']) != canonical(snapshot['Mounts']):
            raise RuntimeError('Reference mounts changed beyond list ordering')
        if snapshot['State']['Running'] or snapshot['State']['Pid']:
            raise RuntimeError('Reference is active')
    if o.reference_processes() or o.query(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader,nounits']).strip():
        raise RuntimeError('GPU/reference is active')
    if digest(PRIOR / 'result.json') != failure:
        raise RuntimeError('Previous failed receipt changed during verification')
    o.check_lease(fd, ROOT / 'coordination/gpu.lock')
    record.update(exit_code=0, retained_failure_sha256=failure, predecessor_supervisor_retired=True,
                  mount_difference='List ordering only; all mount fields and multiplicities identical',
                  artifacts_sha256=artifacts, candidate_artifacts_sha256=previous['candidate_artifacts_sha256'],
                  compiled_source_manifest_sha256=previous['compiled_source_manifest_sha256'],
                  sources_and_artifacts_preserved=True, reference_stopped=True,
                  reference_configuration_preserved=True, gpu_free=True)
except BaseException as error:
    record['errors'].append({'type': type(error).__name__, 'message': str(error)})
finally:
    record['ended_ns'] = time.time_ns()
    (OUT / 'result.json').write_text(json.dumps(record, indent=2) + '\n')
    os.close(fd)
print(json.dumps(record), flush=True)
raise SystemExit(record['exit_code'])
