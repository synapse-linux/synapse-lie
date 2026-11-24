# SPDX-License-Identifier: MIT
"""Freeze the new Mini against the actual isolated HTTP build release."""
import hashlib
import json
from pathlib import Path
import subprocess

H = Path(__file__).resolve().parent
R = H.parents[1]
B = R / 'evidence/q2-ar-prefill-recovery-20261019/r866-mini-context-server-build'
read = lambda p: json.loads(Path(p).read_bytes())
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
assert not (H / 'window-plan.json').exists()
v = read(B / 'verification.json')
old = read(B / 'masked-build-plan.json')
ext = read(B / 'external-check.json')
closed = B / old['label']
assert v['passed'] and v['external_passed'] and ext['passed']
assert sha(closed / 'strong-closure.json') == v['strong_sha256']
assert sha(closed / 'release.json') == v['release_sha256']
for name, pin in read(closed / 'strong-closure.json')['artifact_hashes'].items():
    assert sha(closed / name) == pin, name
checks = read(H / 'host-controls.json')
assert checks['passed'] and not checks['GPU_used']
for name, pin in checks['source_sha256'].items():
    assert sha(H / name) == pin, name
p = read(H / 'plan-draft.json')
for name, local in p['local_inputs'].items():
    assert sha(R / local) == p['staged_sha256'][name], name
tail = ext['registry_tail']
p.update(previous_registry_event=tail,
    previous_strong_path=str(Path(tail['receipt']).parent / 'strong-closure.json'),
    previous_strong_sha256=v['strong_sha256'])
runner = (H / 'window-runner.py').read_text().split("if __name__ == '__main__':")[0]
source = 'P=' + repr(p) + '\n' + runner + r'''
import shutil,socket
raw=Path(P['registry_path']).read_bytes()
assert json.loads(raw.splitlines()[-1])==P['previous_registry_event'],'Registry predecessor changed'
P['previous_registry_sha256']=digest(raw)
before=precheck(P)
assert not (Path('/home/paperboy/workspace/projects/synapse-linux/synapse-lie/run')/P['label']).exists()
assert shutil.disk_usage(Path(P['registry_path']).parents[3]).free>=P['collection_limits']['remote_disk_floor_bytes']
for name,pin in P['benchmark_source_manifest']['files'].items():
 f=Path(P['benchmark_source'])/name
 assert f.is_file() and not f.is_symlink() and sha_file(f)==pin,name
for name,pin in P['harbor_original_sources'].items():
 assert sha_file(Path(P['harbor_original_source_root'])/name)==pin,name
assert sha_file(P['harbor_executable'])==P['harbor_executable_sha256']
for port in (8000,19880):
 with socket.socket()as s:s.bind(('127.0.0.1',port))
precheck(P,before)
print(json.dumps(dict(passed=True,previous_registry_sha256=digest(before),previous_registry_event=P['previous_registry_event'],
 empty_KFD=True,ports_available=True,model_metadata_unchanged=True,original_Mini_and_Harbor_verified=True,
 remote_stage=False,GPU_used=False,temperatures=thermal(P['cpu_limit_mc']))))
'''
command = ['ssh', '-F', '/dev/null', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
    '-o', 'StrictHostKeyChecking=yes', 'paperboy@192.168.5.157',
    'env HIP_VISIBLE_DEVICES=-1 ROCR_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=-1 python3 -B -']
result = subprocess.run(command, input=source.encode(), capture_output=True, timeout=55)
(H / 'fresh-predecessor.json').write_bytes(result.stdout)
(H / 'fresh-predecessor.stderr').write_bytes(result.stderr)
(H / 'fresh-predecessor-exit.json').write_text(json.dumps(dict(actual_exit_code=result.returncode)) + '\n')
assert result.returncode == 0, result.stderr.decode(errors='replace')
live = json.loads(result.stdout)
p['previous_registry_sha256'] = live['previous_registry_sha256']
p['local_validation'] = {n:sha(H/n) for n in ['freeze.py', 'host-controls.json', 'preparation.json']}
(H / 'window-plan.json').write_text(json.dumps(p, sort_keys=True, indent=2) + '\n')
(H / 'window-plan.sha256').write_text(sha(H / 'window-plan.json') + '\n')
print(json.dumps(dict(frozen=True, plan_sha256=sha(H / 'window-plan.json'), label=p['label'], admitted=False)))
