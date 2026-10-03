# SPDX-License-Identifier: MIT
from pathlib import Path
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import time
import urllib.request

root = Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/dgx-spark')
cap = root / 'capsules/a8b94a2ec7105a01'
proof = root / 'evidence/tensorfold-path-long-r2'
window = json.loads((proof / 'result.json').read_text())
assert window['exit_code'] == 0 and window['restored'], window
spec = importlib.util.spec_from_file_location('postflight_observer', cap / 'tools/spark-run.py')
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)
lock = root / 'coordination/gpu.lock'
lease = os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
record = {'collector': observer.identity(os.getpid()), 'time_ns': time.time_ns(),
          'lease': observer.check_lease(lease, lock), 'owned_identities': [], 'qualification': []}
assert (record['lease']['device'], record['lease']['inode']) == (66306, 35395086)
directories = [root / 'evidence' / name for name in [
    'tensorfold-fan-driver-r1', 'tensorfold-fan-build-r1', 'tensorfold-path-long-driver-r1',
    'tensorfold-path-long-r1', 'tensorfold-path-long-driver-r2', 'tensorfold-path-long-r2']]
seen = set()
for directory in directories:
    for path in directory.rglob('result.json'):
        receipt = json.loads(path.read_text())
        record['qualification'].append({'path': str(path.relative_to(root / 'evidence')),
                                        'exit_code': receipt['exit_code'],
                                        'container_exit_code': receipt.get('container_exit_code'),
                                        'container_removed': receipt.get('container_removed')})
        for item in [receipt.get('supervisor'), receipt.get('child')] + receipt.get('owned_processes', []):
            if not item or (item['pid'], item['start_ticks']) in seen:
                continue
            seen.add((item['pid'], item['start_ticks']))
            now = observer.identity(item['pid'])
            absent = not now or now['start_ticks'] != item['start_ticks']
            record['owned_identities'].append({**item, 'absent': absent})
            assert absent, ('Recorded owned identity remains', item, now)
manifest = json.loads((cap / 'SOURCE-MANIFEST.json').read_text())
for name, digest in manifest.items():
    assert hashlib.sha256((cap / name).read_bytes()).hexdigest() == digest, name
record['capsules'] = [{'id': cap.name, 'files': len(manifest), 'unchanged': True}]
prior = root / 'capsules/39d6a2b094e6993b'
prior_manifest = json.loads((prior / 'SOURCE-MANIFEST.json').read_text())
for name, digest in prior_manifest.items():
    assert hashlib.sha256((prior / name).read_bytes()).hexdigest() == digest, name
record['capsules'].append({'id': prior.name, 'files': len(prior_manifest), 'unchanged': True})
record['binary_sha256'] = hashlib.sha256((root / 'builds/tensorfold-path-r1/release/synapse-lie-bench').read_bytes()).hexdigest()
assert record['binary_sha256'] == window['executable_sha256']
observer.REFERENCE = observer.reference_processes()
after = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
(proof / 'reference-postflight.json').write_text(json.dumps(after, indent=2) + '\n')
before = json.loads((proof / 'reference-before.json').read_text())
for field in ['Config', 'HostConfig', 'Image', 'Id']:
    assert before[field] == after[field], field
canonical = lambda entries: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in entries)
assert canonical(before['Mounts']) == canonical(after['Mounts'])
with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5) as stream:
    health = json.load(stream)
assert health.get('ok') and not health.get('busy') and health.get('requests_running') == 0
record.update(reference_after=observer.identity(after['State']['Pid']), reference_preserved=True, health=health)
with (proof / 'postflight.jsonl').open('x') as log:
    observer.sample(log, observer.sensors())
os.close(lease)
lease = os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
record['lease_free'] = True
os.close(lease)
(proof / 'postflight.json').write_text(json.dumps(record, indent=2) + '\n')
collection = {str(path.relative_to(root / 'evidence')): hashlib.sha256(path.read_bytes()).hexdigest()
              for directory in directories for path in sorted(directory.rglob('*')) if path.is_file()}
(proof / 'collection-manifest.json').write_text(json.dumps(collection, indent=2) + '\n')
archive = root / 'evidence/tensorfold-fan-collected-r1.tar.gz'
subprocess.run(['tar', '-czf', str(archive), '-C', str(root / 'evidence')] + [x.name for x in directories], check=True)
print(json.dumps({'files': len(collection), 'owned_identities': len(seen),
                  'lease_free': True, 'reference': record['reference_after'],
                  'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}), flush=True)
