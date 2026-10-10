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
spec = importlib.util.spec_from_file_location('final_observer', cap / 'tools/spark-run.py')
observer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(observer)
record = json.loads((proof / 'postflight.json').read_text())
item = record['collector']
now = observer.identity(item['pid'])
assert not now or now['start_ticks'] != item['start_ticks']
record['collector_absent'] = True
record['owned_identities'].append({**item, 'absent': True})
record['time_ns'] = time.time_ns()
lock = root / 'coordination/gpu.lock'
lease = os.open(lock, os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
assert observer.check_lease(lease, lock) == record['lease']
for item in record['owned_identities']:
    now = observer.identity(item['pid'])
    assert not now or now['start_ticks'] != item['start_ticks']
for name, digest in json.loads((cap / 'SOURCE-MANIFEST.json').read_text()).items():
    assert hashlib.sha256((cap / name).read_bytes()).hexdigest() == digest
observer.REFERENCE = observer.reference_processes()
after = json.loads(observer.query(['docker', 'inspect', observer.REFERENCE_CONTAINER]))[0]
before = json.loads((proof / 'reference-before.json').read_text())
for field in ['Config', 'HostConfig', 'Image', 'Id']:
    assert before[field] == after[field]
canonical = lambda entries: sorted(json.dumps(x, sort_keys=True, separators=(',', ':')) for x in entries)
assert canonical(before['Mounts']) == canonical(after['Mounts'])
with urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=5) as stream:
    health = json.load(stream)
assert health.get('ok') and not health.get('busy') and health.get('requests_running') == 0
record['health'] = health
record['reference_after'] = observer.identity(after['State']['Pid'])
observation = observer.observe(observer.sensors())
assert not observation['violations']
record['final_observation'] = observation
os.close(lease)
(proof / 'postflight-final.json').write_text(json.dumps(record, indent=2) + '\n')
directories = [root / 'evidence' / name for name in ['tensorfold-fan-driver-r1', 'tensorfold-fan-build-r1', 'tensorfold-path-long-driver-r1',
    'tensorfold-path-long-r1', 'tensorfold-path-long-driver-r2', 'tensorfold-path-long-r2']]
files = {str(path.relative_to(root / 'evidence')): hashlib.sha256(path.read_bytes()).hexdigest()
         for directory in directories for path in sorted(directory.rglob('*')) if path.is_file()}
(proof / 'collection-final-manifest.json').write_text(json.dumps(files, indent=2) + '\n')
archive = root / 'evidence/tensorfold-fan-collected-final-r1.tar.gz'
subprocess.run(['tar', '-czf', str(archive), '-C', str(root / 'evidence')] + [x.name for x in directories], check=True)
print(json.dumps({'time_ns': record['time_ns'], 'owned_identities': len(record['owned_identities']),
                  'files': len(files), 'collector_absent': True, 'lease_free': True,
                  'archive_sha256': hashlib.sha256(archive.read_bytes()).hexdigest()}), flush=True)
